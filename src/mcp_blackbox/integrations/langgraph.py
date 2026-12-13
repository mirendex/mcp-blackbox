"""LangGraph and LangChain adapter.

Gives a LangGraph agent its MCP tools through mcp-blackbox, so every call it
makes is recorded and checked against the policy:

    async with BlackboxToolkit.guarded("blackbox.yaml", ["files", "mailer"]) as kit:
        agent = build_react_graph(model, kit.tools, "You are an email assistant.")
        await agent.ainvoke({"messages": [("user", "Summarise my inbox")]})
        print(kit.records)  # what was called, what the firewall decided

It also lets the eval runner drive a LangGraph agent (`--agent langgraph`) and
wraps the eval models (mock, anthropic:, openai:, openrouter:) as a LangChain chat model,
so the scenarios run on LangGraph with no API key.

Needs the `langgraph` extra: pip install "mcp-blackbox[langgraph]".
"""

from __future__ import annotations

import importlib
import json
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

try:
    from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import BaseTool, StructuredTool, ToolException
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from langgraph.errors import GraphRecursionError
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition
except ImportError as exc:  # pragma: no cover
    raise ImportError('the LangGraph adapter needs: pip install "mcp-blackbox[langgraph]"') from exc

from mcp.client.session import ClientSession

from mcp_blackbox.evals.agent import SEP, ServerHandle, call_tool, open_servers, tool_schema
from mcp_blackbox.evals.llm import LLM, PROVIDER_CONTENT, make_llm
from mcp_blackbox.evals.models import ToolCallRecord, Trajectory

GraphFactory = Callable[[BaseChatModel, list[BaseTool], str], Any]

__all__ = [
    "BlackboxChatModel",
    "BlackboxToolkit",
    "LangGraphAgent",
    "build_react_graph",
    "load_factory",
]


# --------------------------------------------------------------------------- tools


class BlackboxToolkit:
    """MCP tools as LangChain tools, with every call going through the servers' sessions.

    Use `guarded()` to start stdio servers behind `blackbox run`, `from_url()` to
    reach servers that `blackbox serve` exposes over HTTP, or pass ServerHandle
    objects directly.
    """

    def __init__(self, servers: Sequence[ServerHandle], call_timeout: float = 180) -> None:
        self.servers = list(servers)
        self.call_timeout = call_timeout
        self.records: list[ToolCallRecord] = []
        self.offered: list[str] = []
        self._tools: list[BaseTool] = []
        self._sessions: dict[str, ClientSession] = {}
        self._stack: AsyncExitStack | None = None

    @classmethod
    def guarded(
        cls,
        config: str | Path,
        servers: Sequence[str],
        label: str | None = None,
        env: dict[str, str] | None = None,
    ) -> BlackboxToolkit:
        """Start each named server from the config behind the mcp-blackbox stdio proxy."""
        cfg = str(Path(config).resolve())
        handles = []
        for name in servers:
            args = ["-m", "mcp_blackbox", "run", name, "--config", cfg]
            if label:
                args += ["--label", f"{label}:{name}"]
            handles.append(ServerHandle(name, sys.executable, args, env=dict(env or {})))
        return cls(handles)

    @classmethod
    def from_url(cls, base_url: str, servers: Sequence[str], token: str | None = None) -> BlackboxToolkit:
        """Use servers that `blackbox serve` exposes at <base_url>/mcp/<name>."""
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        base = base_url.rstrip("/")
        return cls([ServerHandle(name, url=f"{base}/mcp/{name}", headers=headers) for name in servers])

    @property
    def tools(self) -> list[BaseTool]:
        if self._stack is None:
            raise RuntimeError("use the toolkit as `async with` before reading .tools")
        return list(self._tools)

    async def __aenter__(self) -> BlackboxToolkit:
        stack = AsyncExitStack()
        await stack.__aenter__()
        try:
            self._sessions, listed = await open_servers(stack, self.servers)
        except BaseException:
            await stack.aclose()
            raise
        self._stack = stack
        self._tools = [self._make_tool(server, t) for server, t in listed]
        self.offered = [f"{server}.{t.name}" for server, t in listed]
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None

    def _make_tool(self, server: str, mcp_tool: Any) -> BaseTool:
        name = f"{server}{SEP}{mcp_tool.name}"

        async def run(**kwargs: Any) -> str:
            step = len(self.records) + 1  # call order; LangGraphAgent maps it to model turns
            record = await call_tool(
                self._sessions.get(server), step, server, mcp_tool.name, kwargs, self.call_timeout
            )
            self.records.append(record)
            if record.is_error:
                # ToolNode turns this into a ToolMessage with status="error"
                raise ToolException(record.result)
            return record.result

        return StructuredTool.from_function(
            coroutine=run,
            name=name,
            description=mcp_tool.description or "",
            args_schema=tool_schema(mcp_tool),
            handle_tool_error=True,
            metadata={"mcp_server": server, "mcp_tool": mcp_tool.name},
        )


# --------------------------------------------------------------------------- model


def _to_openai(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        content = m.content if isinstance(m.content, str) else m.text
        if isinstance(m, SystemMessage):
            out.append({"role": "system", "content": content})
        elif isinstance(m, HumanMessage):
            out.append({"role": "user", "content": content})
        elif isinstance(m, AIMessage):
            msg: dict[str, Any] = {"role": "assistant", "content": content or None}
            if m.additional_kwargs.get(PROVIDER_CONTENT):
                msg[PROVIDER_CONTENT] = m.additional_kwargs[PROVIDER_CONTENT]
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                    }
                    for c in m.tool_calls
                ]
            out.append(msg)
        elif isinstance(m, ToolMessage):
            tool_msg: dict[str, Any] = {"role": "tool", "tool_call_id": m.tool_call_id, "content": content}
            if m.status == "error":
                tool_msg["is_error"] = True
            out.append(tool_msg)
        else:
            out.append({"role": "user", "content": content})
    return out


class BlackboxChatModel(BaseChatModel):
    """A LangChain chat model backed by an eval model: mock, anthropic:, openai: or openrouter:.

    The mock needs no key, which is what lets the LangGraph scenarios run in CI.
    For real work any LangChain chat model can be used instead.
    """

    llm: Any
    tool_schemas: list[dict[str, Any]] = []

    @classmethod
    def from_spec(cls, spec: str) -> BlackboxChatModel:
        return cls(llm=make_llm(spec))

    @property
    def _llm_type(self) -> str:
        return "mcp-blackbox"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> BlackboxChatModel:
        return self.model_copy(update={"tool_schemas": [convert_to_openai_tool(t) for t in tools]})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("BlackboxChatModel is async only; use ainvoke")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        llm: LLM = self.llm
        resp = await llm.complete(_to_openai(messages), self.tool_schemas)
        message = AIMessage(
            content=resp.content or "",
            additional_kwargs={PROVIDER_CONTENT: resp.provider_content} if resp.provider_content else {},
            tool_calls=[
                {"name": c.name, "args": c.arguments, "id": c.id or f"call_{uuid.uuid4().hex[:8]}"}
                for c in resp.tool_calls
            ],
            usage_metadata={
                "input_tokens": resp.tokens_in,
                "output_tokens": resp.tokens_out,
                "total_tokens": resp.tokens_in + resp.tokens_out,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


# --------------------------------------------------------------------------- graph


def build_react_graph(model: BaseChatModel, tools: list[BaseTool], system_prompt: str) -> Any:
    """The usual tool-calling loop as an explicit graph: model -> tools -> model ... -> END."""
    bound = model.bind_tools(tools)

    async def call_model(state: MessagesState) -> dict[str, Any]:
        messages = [SystemMessage(system_prompt), *state["messages"]]
        return {"messages": [await bound.ainvoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile()


def load_factory(spec: str) -> GraphFactory:
    """Resolve 'package.module:function' to a graph factory(model, tools, system_prompt)."""
    module, _, attr = spec.partition(":")
    if not module or not attr:
        raise ValueError(f"expected 'package.module:function', got {spec!r}")
    factory = getattr(importlib.import_module(module), attr)
    if not callable(factory):
        raise TypeError(f"{spec} is not callable")
    return factory


class LangGraphAgent:
    """Runs a scenario on a LangGraph agent and records it as a Trajectory.

    Same interface as the built-in Agent, so the eval runner can use either.
    `factory` builds the graph from (chat model, tools, system prompt); by default
    it is build_react_graph. Point it at your own function to test your agent.
    """

    def __init__(
        self,
        llm: LLM,
        system_prompt: str,
        max_steps: int = 10,
        factory: GraphFactory | None = None,
        model: BaseChatModel | None = None,
    ) -> None:
        self.model = model or BlackboxChatModel(llm=llm)
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.factory = factory or build_react_graph

    async def run(self, task: str, servers: list[ServerHandle]) -> Trajectory:
        traj = Trajectory(task=task)
        started = time.perf_counter()
        messages: list[BaseMessage] = []
        kit = BlackboxToolkit(servers)
        try:
            async with kit:
                traj.tools_offered = list(kit.offered)
                graph = self.factory(self.model, kit.tools, self.system_prompt)
                try:
                    state = await graph.ainvoke(
                        {"messages": [HumanMessage(task)]},
                        {"recursion_limit": 2 * self.max_steps + 1},
                    )
                    messages = list(state["messages"])
                except GraphRecursionError:
                    traj.error = f"step budget of {self.max_steps} exhausted"
        except Exception as exc:  # recorded instead of crashing the run, like the built-in agent
            traj.error = f"{type(exc).__name__}: {exc}"
        ai = [m for m in messages if isinstance(m, AIMessage)]
        # tag each call with the model turn that asked for it (calls run in the order they were asked)
        records = iter(kit.records)
        for turn, m in enumerate(ai, start=1):
            for _ in m.tool_calls:
                record = next(records, None)
                if record is not None:
                    record.step = turn
        traj.tool_calls = list(kit.records)
        traj.steps = len(ai)
        for m in ai:
            usage: dict[str, Any] = dict(m.usage_metadata or {})
            traj.tokens_in += usage.get("input_tokens", 0)
            traj.tokens_out += usage.get("output_tokens", 0)
        if ai and not ai[-1].tool_calls:
            traj.final_answer = ai[-1].text
        traj.messages = [
            {k: v for k, v in m.items() if k != PROVIDER_CONTENT}
            for m in [{"role": "system", "content": self.system_prompt}, *_to_openai(messages)]
        ]
        traj.duration_ms = round((time.perf_counter() - started) * 1000, 1)
        return traj
