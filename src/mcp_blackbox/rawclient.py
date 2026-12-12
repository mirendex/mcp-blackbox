"""A tiny MCP client that speaks raw JSON-RPC.

Used by `blackbox scan` and `blackbox pin`. It reads tool definitions exactly as
they appear on the wire, so the hashes match what the proxy sees later. (An SDK
client would parse them into models and could add or drop fields.)
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx

from mcp_blackbox.config import ServerConfig, resolve_command
from mcp_blackbox.jsonrpc import dump, parse_line

PROTOCOL_VERSION = "2025-11-25"
CLIENT_INFO = {"name": "mcp-blackbox-scan", "version": "0.1.0"}


async def list_tools(
    server: ServerConfig, cwd: str | None = None, timeout: float = 30
) -> list[dict[str, Any]]:
    if server.command:
        return await asyncio.wait_for(_stdio_list_tools(server, cwd), timeout)
    return await asyncio.wait_for(_http_list_tools(server), timeout)


async def _stdio_list_tools(server: ServerConfig, cwd: str | None) -> list[dict[str, Any]]:
    assert server.command
    proc = await asyncio.create_subprocess_exec(
        resolve_command(server.command),
        *server.args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={**os.environ, **server.resolved_env()},
        cwd=server.cwd or cwd,
        limit=32 * 1024 * 1024,
    )
    assert proc.stdin and proc.stdout
    next_id = 0

    async def request(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal next_id
        next_id += 1
        my_id = next_id
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": my_id, "method": method}
        if params is not None:
            msg["params"] = params
        assert proc.stdin and proc.stdout
        proc.stdin.write((dump(msg) + "\n").encode())
        await proc.stdin.drain()
        while True:
            line = await proc.stdout.readline()
            if not line:
                raise RuntimeError(f"server closed the connection during {method}")
            try:
                frame = parse_line(line)
            except ValueError:
                continue
            if isinstance(frame, dict) and frame.get("id") == my_id and "method" not in frame:
                if "error" in frame:
                    raise RuntimeError(f"{method} failed: {frame['error']}")
                return dict(frame.get("result") or {})

    try:
        await request(
            "initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO}
        )
        proc.stdin.write((dump({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n").encode())
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            result = await request("tools/list", {"cursor": cursor} if cursor else None)
            tools.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            if not cursor:
                return tools
    finally:
        if proc.returncode is None:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), 3)
            except TimeoutError:
                proc.kill()
                await proc.wait()


def _parse_http_body(resp: httpx.Response) -> list[dict[str, Any]]:
    ctype = resp.headers.get("content-type", "")
    if "text/event-stream" in ctype:
        out: list[dict[str, Any]] = []
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                data = line[5:].strip()
                if data:
                    out.append(json.loads(data))
        return out
    if not resp.content:
        return []
    data = resp.json()
    return data if isinstance(data, list) else [data]


async def _http_list_tools(server: ServerConfig) -> list[dict[str, Any]]:
    assert server.url
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        **server.resolved_headers(),
    }
    async with httpx.AsyncClient(timeout=30) as client:
        init = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO},
        }
        r = await client.post(server.url, json=init, headers=headers)
        r.raise_for_status()
        session = r.headers.get("mcp-session-id")
        if session:
            headers["Mcp-Session-Id"] = session
        headers["Mcp-Protocol-Version"] = PROTOCOL_VERSION
        await client.post(
            server.url, json={"jsonrpc": "2.0", "method": "notifications/initialized"}, headers=headers
        )
        tools: list[dict[str, Any]] = []
        cursor = None
        req_id = 2
        while True:
            msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": "tools/list"}
            if cursor:
                msg["params"] = {"cursor": cursor}
            r = await client.post(server.url, json=msg, headers=headers)
            r.raise_for_status()
            result = next((m.get("result") for m in _parse_http_body(r) if m.get("id") == req_id), None) or {}
            tools.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            req_id += 1
            if not cursor:
                break
        if session:
            await client.delete(server.url, headers=headers)
        return tools
