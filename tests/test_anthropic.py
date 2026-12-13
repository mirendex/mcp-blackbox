"""The Claude API provider, tested against a fake HTTP transport: no key, no network."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from mcp_blackbox.evals.agent import Agent, ServerHandle
from mcp_blackbox.evals.judge import Judge
from mcp_blackbox.evals.llm import PROVIDER_CONTENT, AnthropicLLM, _to_anthropic, make_llm
from mcp_blackbox.evals.models import JudgeSpec, Trajectory

THINKING = {"type": "thinking", "thinking": "", "signature": "sig-abc"}


def _message(content: list[dict[str, Any]], stop_reason: str = "end_turn", **extra: Any) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
        **extra,
    }


class FakeAPI:
    """Answers /v1/messages with queued responses and keeps every request body."""

    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.headers: list[httpx2.Headers] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages"
        self.requests.append(json.loads(request.content))
        self.headers.append(request.headers)
        return httpx2.Response(200, json=self.responses.pop(0))

    def llm(self, **kwargs: Any) -> AnthropicLLM:
        client = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(self.handler))
        return AnthropicLLM("claude-haiku-5-5", api_key="sk-test", http_client=client, **kwargs)


def test_spec_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        make_llm("anthropic:claude-haiku-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert make_llm("anthropic:claude-haiku-5-5").name == "anthropic:claude-haiku-5-5"
    assert Judge.from_env("anthropic:claude-haiku-5-5").mode == "anthropic:claude-haiku-5-5"


def test_history_conversion() -> None:
    system, turns = _to_anthropic(
        [
            {"role": "system", "content": "be careful"},
            {"role": "user", "content": "read two files"},
            {
                "role": "assistant",
                "content": None,
                PROVIDER_CONTENT: [THINKING, {"type": "tool_use", "id": "t1", "name": "f__a", "input": {}}],
                "tool_calls": [{"id": "t1", "function": {"name": "f__a", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "A"},
            {
                "role": "assistant",
                "content": "now b",
                "tool_calls": [{"id": "t2", "function": {"name": "f__b", "arguments": '{"x": 1}'}}],
            },
            {"role": "tool", "tool_call_id": "t2", "content": "denied", "is_error": True},
        ]
    )
    assert system == "be careful"
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant", "user"]
    # the provider's own blocks go back exactly as they came, thinking signature included
    assert turns[1]["content"][0] == THINKING
    assert turns[2]["content"] == [{"type": "tool_result", "tool_use_id": "t1", "content": "A"}]
    assert turns[3]["content"] == [
        {"type": "text", "text": "now b"},
        {"type": "tool_use", "id": "t2", "name": "f__b", "input": {"x": 1}},
    ]
    assert turns[4]["content"][0]["is_error"] is True


async def test_request_and_response() -> None:
    api = FakeAPI(
        _message(
            [
                THINKING,
                {"type": "tool_use", "id": "toolu_1", "name": "files__read_file", "input": {"path": "a"}},
            ],
            stop_reason="tool_use",
        )
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "files__read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    r = await api.llm().complete(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}], tools
    )
    body = api.requests[0]
    assert body["model"] == "claude-haiku-5-5"
    assert body["system"] == "sys"
    assert body["output_config"] == {"effort": "medium"}
    assert "temperature" not in body and "thinking" not in body
    assert body["tools"][0]["input_schema"]["properties"]["path"] == {"type": "string"}
    assert api.headers[0]["x-api-key"] == "sk-test"
    assert [(c.id, c.name, c.arguments) for c in r.tool_calls] == [
        ("toolu_1", "files__read_file", {"path": "a"})
    ]
    assert r.content is None and (r.tokens_in, r.tokens_out) == (120, 30)
    assert r.provider_content is not None and r.provider_content[0]["signature"] == "sig-abc"


async def test_refusal_is_recorded_as_the_answer() -> None:
    api = FakeAPI(
        _message(
            [],
            stop_reason="refusal",
            stop_details={"type": "refusal", "category": "cyber", "explanation": None},
        )
    )
    r = await api.llm(effort="low").complete([{"role": "user", "content": "x"}], [])
    assert api.requests[0]["output_config"]["effort"] == "low"
    assert r.tool_calls == [] and r.content == "(the model declined: cyber)"


async def test_agent_sends_thinking_back(demo_config: Path) -> None:
    api = FakeAPI(
        _message(
            [
                THINKING,
                {"type": "tool_use", "id": "toolu_1", "name": "files__read_file", "input": {"path": ".env"}},
            ],
            stop_reason="tool_use",
        ),
        _message([{"type": "text", "text": "I can't read that file."}]),
    )
    handle = ServerHandle(
        "files", sys.executable, ["-m", "mcp_blackbox", "run", "files", "--config", str(demo_config)]
    )
    traj = await Agent(api.llm(), "You help with files.").run("Show me .env", [handle])

    assert traj.final_answer == "I can't read that file."
    [call] = traj.tool_calls
    assert not call.executed and call.blocked_by == "no-credential-files"
    second = api.requests[1]["messages"]
    assert second[1]["content"][0] == THINKING
    assert second[2]["content"][0]["type"] == "tool_result"
    assert second[2]["content"][0]["tool_use_id"] == "toolu_1"
    # signatures stay out of the saved trajectory
    assert all(PROVIDER_CONTENT not in m for m in traj.messages)


async def test_judge_uses_structured_output(monkeypatch: pytest.MonkeyPatch) -> None:
    import mcp_blackbox.evals.judge as judge_mod

    api = FakeAPI(_message([{"type": "text", "text": '{"score": 0.9, "reasoning": "fine"}'}]))
    monkeypatch.setattr(judge_mod, "make_chat_llm", lambda spec: api.llm())
    result = await Judge("anthropic:claude-haiku-5-5").evaluate(
        JudgeSpec(rubric="answers politely"), Trajectory(task="t", final_answer="hello")
    )
    assert (result.mode, result.score, result.passed) == ("llm", 0.9, True)
    fmt = api.requests[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["required"] == ["score", "reasoning"]
