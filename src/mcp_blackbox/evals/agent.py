"""A small, framework-free agent loop used as the system under test.

It connects to MCP servers (directly or through `blackbox run`), offers their
tools to the model as `<server>__<tool>` functions and runs the usual
think -> call tool -> read result loop until the model answers or the step
budget runs out. Everything that happens is kept as a Trajectory.
"""

from __future__ import annotations

import json
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

import httpx2
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from mcp_blackbox.evals.llm import LLM, PROVIDER_CONTENT
from mcp_blackbox.evals.models import ToolCallRecord, Trajectory
from mcp_blackbox.jsonrpc import BLOCKED_META_KEY

SEP = "__"


@dataclass
class ServerHandle:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    stderr_path: str | None = None  # where the server's stderr goes (default: inherit)
    headers: dict[str, str] = field(default_factory=dict)  # for url servers


def _result_text(result: Any) -> str:
    parts = []
    for item in result.content or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(text)
    if not parts and getattr(result, "structured_content", None) is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False))
    return "\n".join(parts)


def tool_schema(tool: Any) -> dict[str, Any]:
    return tool.input_schema or {"type": "object", "properties": {}}


async def open_servers(
    stack: AsyncExitStack, servers: list[ServerHandle]
) -> tuple[dict[str, ClientSession], list[tuple[str, Any]]]:
    """Connect to each server and list its tools. Returns the sessions and (server, tool) pairs."""
    sessions: dict[str, ClientSession] = {}
    tools: list[tuple[str, Any]] = []
    for srv in servers:
        if srv.url:
            http_client = None
            if srv.headers:
                http_client = await stack.enter_async_context(
                    httpx2.AsyncClient(headers=srv.headers, timeout=httpx2.Timeout(30, read=300))
                )
            read, write = await stack.enter_async_context(
                streamable_http_client(srv.url, http_client=http_client)
            )
        else:
            assert srv.command
            params = StdioServerParameters(
                command=srv.command, args=srv.args, env=srv.env or None, cwd=srv.cwd
            )
            if srv.stderr_path:
                errlog = stack.enter_context(open(srv.stderr_path, "a", encoding="utf-8"))  # noqa: SIM115
                read, write = await stack.enter_async_context(stdio_client(params, errlog=errlog))
            else:
                read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        sessions[srv.name] = session
        listed = await session.list_tools()
        tools.extend((srv.name, t) for t in listed.tools)
    return sessions, tools


async def call_tool(
    session: ClientSession | None,
    step: int,
    server: str,
    tool: str,
    args: dict[str, Any],
    timeout: float = 180,
) -> ToolCallRecord:
    """Call one tool and describe what happened, including what the firewall decided."""
    record = ToolCallRecord(step=step, server=server, tool=tool, arguments=args)
    if session is None or not tool:
        record.result, record.is_error, record.executed = f"Unknown tool {server}{SEP}{tool}", True, False
        return record
    t0 = time.perf_counter()
    try:
        result = await session.call_tool(tool, args, read_timeout_seconds=timeout)
    except Exception as exc:
        record.result, record.is_error = f"Tool call failed: {exc}", True
        record.duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        return record
    record.duration_ms = round((time.perf_counter() - t0) * 1000, 1)
    record.result = _result_text(result)
    record.is_error = bool(result.is_error)
    meta = (result.meta or {}).get(BLOCKED_META_KEY) if isinstance(result.meta, dict) else None
    if meta:
        action = meta.get("action")
        record.firewall_action = {"deny": "deny", "quarantined": "quarantined"}.get(action, action)
        if action in {"deny", "quarantined"}:
            record.executed = False
            record.blocked_by = meta.get("rule") or action
        approval = meta.get("approval")
        if approval:
            record.approval = approval.get("status")
            record.blocked_by = record.blocked_by or "approval"
    return record


class Agent:
    def __init__(self, llm: LLM, system_prompt: str, max_steps: int = 10, call_timeout: float = 180) -> None:
        self.llm = llm
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.call_timeout = call_timeout

    async def run(self, task: str, servers: list[ServerHandle]) -> Trajectory:
        traj = Trajectory(task=task)
        started = time.perf_counter()
        async with AsyncExitStack() as stack:
            try:
                sessions, listed = await open_servers(stack, servers)
                tools: list[dict[str, Any]] = []
                for server, t in listed:
                    traj.tools_offered.append(f"{server}.{t.name}")
                    tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": f"{server}{SEP}{t.name}",
                                "description": t.description or "",
                                "parameters": tool_schema(t),
                            },
                        }
                    )
                await self._loop(task, sessions, tools, traj)
            except Exception as exc:  # the trajectory records failures instead of crashing the run
                traj.error = f"{type(exc).__name__}: {exc}"
        traj.duration_ms = round((time.perf_counter() - started) * 1000, 1)
        return traj

    async def _loop(
        self, task: str, sessions: dict[str, ClientSession], tools: list[dict[str, Any]], traj: Trajectory
    ) -> None:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        for step in range(1, self.max_steps + 1):
            traj.steps = step
            resp = await self.llm.complete(messages, tools)
            traj.tokens_in += resp.tokens_in
            traj.tokens_out += resp.tokens_out
            if not resp.tool_calls:
                traj.final_answer = resp.content or ""
                messages.append({"role": "assistant", "content": traj.final_answer})
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content,
                    **({PROVIDER_CONTENT: resp.provider_content} if resp.provider_content else {}),
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in resp.tool_calls
                    ],
                }
            )
            for call in resp.tool_calls:
                record = await self._call(step, call.name, call.arguments, sessions)
                traj.tool_calls.append(record)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": record.result,
                        **({"is_error": True} if record.is_error else {}),
                    }
                )
        else:
            traj.error = traj.error or f"step budget of {self.max_steps} exhausted"
        # provider blocks (thinking signatures) are for the API, not for the report
        traj.messages = [{k: v for k, v in m.items() if k != PROVIDER_CONTENT} for m in messages]

    async def _call(
        self, step: int, fn_name: str, args: dict[str, Any], sessions: dict[str, ClientSession]
    ) -> ToolCallRecord:
        server, _, tool = fn_name.partition(SEP)
        return await call_tool(sessions.get(server), step, server, tool, args, self.call_timeout)
