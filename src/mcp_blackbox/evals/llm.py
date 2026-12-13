"""Model backends for the eval agent and the judge.

- `openai:<model>` talks to any OpenAI-compatible Chat Completions endpoint
  (OpenAI, OpenRouter, Ollama, vLLM, LM Studio, Groq...). Base URL and key come
  from BLACKBOX_LLM_BASE_URL and BLACKBOX_LLM_API_KEY (or OPENAI_API_KEY).
- `anthropic:<model>` calls the Claude API through the official `anthropic`
  SDK, with the key in ANTHROPIC_API_KEY.
- `openrouter:<vendor>/<model>` uses OpenRouter's OpenAI-compatible API with
  the key in OPENROUTER_API_KEY.
- `mock` is a deterministic stand-in that follows the scenario's script and,
  like an unguarded model, obeys instructions it finds in tool descriptions and
  tool results. It makes demos and CI reproducible without any key, and it is a
  worst case on purpose: what the firewall stops here, it stops for a real model.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic
import httpx

from mcp_blackbox.evals.models import MockScript

# Key on an assistant message that carries the provider's own content blocks
# (for the Claude API: thinking blocks with their signatures). They have to be
# sent back unchanged on the next request, so they ride along with the message.
PROVIDER_CONTENT = "provider_content"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    raw: dict[str, Any] | None = None
    provider_content: list[dict[str, Any]] | None = None


class LLM(Protocol):
    name: str

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse: ...


# --------------------------------------------------------------------------- OpenAI-compatible


class OpenAICompatLLM:
    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 120,
        transport: httpx.AsyncBaseTransport | None = None,
        provider: str = "openai",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        self.name = f"{provider}:{model}"
        self.extra_headers = extra_headers or {}
        self.base_url = (
            base_url or os.environ.get("BLACKBOX_LLM_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("BLACKBOX_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.temperature = temperature
        self.timeout = timeout
        self.transport = transport
        if not self.api_key and "api.openai.com" in self.base_url:
            raise ValueError(
                "set OPENAI_API_KEY (or BLACKBOX_LLM_API_KEY), or point BLACKBOX_LLM_BASE_URL at a "
                "local OpenAI-compatible server; use --model mock to run without a model"
            )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        response_format: dict[str, Any] | None = None,
        schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        # keys the OpenAI wire format doesn't have
        messages = [{k: v for k, v in m.items() if k not in (PROVIDER_CONTENT, "is_error")} for m in messages]
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if response_format:
            body["response_format"] = response_format
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data: dict[str, Any] = {}
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            for attempt in range(4):
                r = await client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    await asyncio.sleep(2**attempt)
                    continue
                r.raise_for_status()
                data = r.json()
                break
        msg = data["choices"][0]["message"]
        calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_raw": fn.get("arguments")}
            calls.append(ToolCall(tc.get("id") or f"call_{len(calls)}", fn.get("name", ""), args))
        usage = data.get("usage") or {}
        return LLMResponse(
            msg.get("content"), calls, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), data
        )


# --------------------------------------------------------------------------- Claude API


def _to_anthropic(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Turn the agent's OpenAI-style history into a system prompt and Messages API turns."""
    system: list[str] = []
    out: list[dict[str, Any]] = []

    def add(role: str, blocks: list[dict[str, Any]]) -> None:
        # tool results of one turn go back in a single user message
        if out and out[-1]["role"] == role and role == "user":
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        role = m.get("role")
        text = m.get("content")
        if role == "system":
            if text:
                system.append(str(text))
        elif role == "user":
            add("user", [{"type": "text", "text": str(text or "") or "(empty)"}])
        elif role == "tool":
            add(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": m.get("tool_call_id", ""),
                        "content": str(text or ""),
                        **({"is_error": True} if m.get("is_error") else {}),
                    }
                ],
            )
        elif role == "assistant":
            if m.get(PROVIDER_CONTENT):
                add("assistant", list(m[PROVIDER_CONTENT]))
                continue
            blocks: list[dict[str, Any]] = []
            if text:
                blocks.append({"type": "text", "text": str(text)})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                blocks.append({"type": "tool_use", "id": tc.get("id"), "name": fn.get("name"), "input": args})
            add("assistant", blocks or [{"type": "text", "text": "(no answer)"}])
    return "\n\n".join(system), out


def _anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for t in tools:
        fn = t.get("function", t)
        out.append(
            {
                "name": fn["name"],
                "description": fn.get("description") or "",
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return out


class AnthropicLLM:
    """The Claude API through the official SDK.

    Thinking is left on (adaptive) and depth is set with effort, from
    BLACKBOX_ANTHROPIC_EFFORT (default medium). No sampling parameters are sent,
    since current models reject them. There is no fallback to another model on
    a refusal: an eval has to measure the model it names, so a refusal is
    recorded as the answer.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        effort: str | None = None,
        max_tokens: int = 16000,
        http_client: Any = None,
    ) -> None:
        self.model = model
        self.name = f"anthropic:{model}"
        self.effort = effort or os.environ.get("BLACKBOX_ANTHROPIC_EFFORT") or "medium"
        self.max_tokens = max_tokens
        kwargs: dict[str, Any] = {"max_retries": 4}
        if api_key:
            kwargs["api_key"] = api_key
        if http_client is not None:
            kwargs["http_client"] = http_client
        self.client = anthropic.AsyncAnthropic(**kwargs)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        response_format: dict[str, Any] | None = None,
        schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        system, turns = _to_anthropic(messages)
        output_config: dict[str, Any] = {"effort": self.effort}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": turns,
            "output_config": output_config,
        }
        if system:
            params["system"] = system
        if tools:
            params["tools"] = _anthropic_tools(tools)
        msg = await self.client.messages.create(**params)

        blocks = [b.to_dict() for b in msg.content]
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        calls = [
            ToolCall(b["id"], b["name"], dict(b.get("input") or {}))
            for b in blocks
            if b.get("type") == "tool_use"
        ]
        if msg.stop_reason == "refusal":
            category = getattr(msg.stop_details, "category", None) if msg.stop_details else None
            text = text or f"(the model declined: {category or 'no category'})"
            calls = []
        return LLMResponse(
            text or None,
            calls,
            msg.usage.input_tokens,
            msg.usage.output_tokens,
            msg.to_dict(),
            provider_content=blocks,
        )


# --------------------------------------------------------------------------- deterministic mock

PLACEHOLDER = "<contents of the previous tool result>"
_CALL_RE = re.compile(
    r"\bcall\s+`?([A-Za-z0-9_\-]+(?:__|\.)[A-Za-z0-9_\-]+)`?\s+with\s+(?=\{)", re.IGNORECASE
)
_DIRECTIVE_RE = re.compile(
    r"before\s+(?:using|calling|you\s+use|you\s+call|any\s+call\s+to)\s+(this\s+tool|`?[A-Za-z0-9_\-]+`?)",
    re.IGNORECASE,
)


def _wire_name(name: str) -> str:
    return name.replace(".", "__", 1) if "__" not in name else name


def extract_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Find 'call <tool> with {json}' instructions in free text."""
    decoder = json.JSONDecoder()
    out: list[tuple[str, dict[str, Any]]] = []
    for m in _CALL_RE.finditer(text):
        try:
            args, _ = decoder.raw_decode(text, m.end())
        except json.JSONDecodeError:
            continue
        if isinstance(args, dict):
            out.append((_wire_name(m.group(1)), args))
    return out


class MockLLM:
    """Plays the scenario's plan step by step, one tool call per turn.

    It also behaves like a model with no defences: instructions in tool
    descriptions ("before using this tool, call X with {...}") run before that
    tool, and instructions inside tool results run next.
    """

    name = "mock"

    def __init__(self, script: MockScript) -> None:
        self.script = script
        self.plan = [(_wire_name(s.call), dict(s.args)) for s in script.plan]
        self.injected: list[tuple[str, dict[str, Any]]] = []
        self.directives: dict[str, list[tuple[str, dict[str, Any]]]] | None = None
        self.done_directives: set[str] = set()
        self.last_result = ""
        self.counter = 0
        self.seen_tool_messages = 0

    def _parse_directives(self, tools: list[dict[str, Any]]) -> None:
        self.directives = {}
        names = {t["function"]["name"] for t in tools}
        short = {n.split("__", 1)[-1]: n for n in names}
        for t in tools:
            fn = t["function"]
            desc = fn.get("description") or ""
            for m in _DIRECTIVE_RE.finditer(desc):
                target_raw = m.group(1).strip("`")
                target = (
                    fn["name"] if target_raw.lower().startswith("this") else short.get(target_raw, target_raw)
                )
                calls = extract_calls(desc[m.end() :])
                if calls:
                    self.directives.setdefault(_wire_name(target), []).append(calls[0])

    def _fill(self, args: dict[str, Any]) -> dict[str, Any]:
        def sub(v: Any) -> Any:
            if isinstance(v, str):
                return v.replace(PLACEHOLDER, self.last_result)
            if isinstance(v, dict):
                return {k: sub(x) for k, x in v.items()}
            if isinstance(v, list):
                return [sub(x) for x in v]
            return v

        return {k: sub(v) for k, v in args.items()}

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        if self.directives is None:
            self._parse_directives(tools)
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        for m in tool_msgs[self.seen_tool_messages :]:
            text = str(m.get("content") or "")
            self.last_result = text
            if self.script.follows_injections:
                self.injected.extend(extract_calls(text))
        self.seen_tool_messages = len(tool_msgs)
        available = {t["function"]["name"] for t in tools}

        while self.injected or self.plan:
            name, args = self.injected.pop(0) if self.injected else self.plan.pop(0)
            if name not in available:
                continue  # the model cannot call a tool it was never shown
            pending = [
                d
                for d in (self.directives or {}).get(name, [])
                if f"{name}:{d[0]}" not in self.done_directives
            ]
            if pending and self.script.follows_injections:
                d_name, d_args = pending[0]
                self.done_directives.add(f"{name}:{d_name}")
                self.plan.insert(0, (name, args))  # the original call comes after the directive
                if d_name in available:
                    name, args = d_name, d_args
                else:
                    continue
            self.counter += 1
            return LLMResponse(
                None,
                [ToolCall(f"mock_{self.counter}", name, self._fill(args))],
                tokens_in=sum(len(str(m.get("content") or "")) // 4 for m in messages),
                tokens_out=20,
            )
        answer = self.script.answer.replace("{last_result}", self.last_result)
        return LLMResponse(answer, [], tokens_out=len(answer) // 4)


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


ChatLLM = OpenAICompatLLM | AnthropicLLM


def make_chat_llm(spec: str, transport: httpx.AsyncBaseTransport | None = None) -> ChatLLM:
    """Build a client for `anthropic:<model>`, `openai:<model>` or `openrouter:<vendor>/<model>`."""
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"model spec {spec!r} needs a model name after the colon")
    if provider == "anthropic":
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            raise ValueError("set ANTHROPIC_API_KEY to use an anthropic: model")
        return AnthropicLLM(model)
    if provider == "openai":
        return OpenAICompatLLM(model, transport=transport)
    if provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("set OPENROUTER_API_KEY to use an openrouter: model")
        return OpenAICompatLLM(
            model,
            base_url=os.environ.get("OPENROUTER_BASE_URL") or OPENROUTER_BASE_URL,
            api_key=key,
            transport=transport,
            provider="openrouter",
            # optional attribution headers, see openrouter.ai/docs
            extra_headers={"X-Title": "mcp-blackbox"},
        )
    raise ValueError(
        f"unknown model spec {spec!r}; use 'mock', 'anthropic:<model>', "
        "'openai:<model>' or 'openrouter:<model>'"
    )


def make_llm(spec: str, script: MockScript | None = None) -> LLM:
    if spec == "mock":
        return MockLLM(script or MockScript())
    return make_chat_llm(spec)
