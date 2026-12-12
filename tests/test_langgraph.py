from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from mcp_blackbox.evals.llm import MockLLM
from mcp_blackbox.evals.models import MockScript, MockStep, Suite
from mcp_blackbox.evals.runner import RunOptions, SuiteRunner
from mcp_blackbox.integrations.langgraph import (
    BlackboxChatModel,
    BlackboxToolkit,
    LangGraphAgent,
    load_factory,
)


async def test_chat_model_turns_mock_plan_into_tool_calls() -> None:
    from langchain_core.tools import tool

    @tool
    def crm__get_customer(id: int) -> str:
        """Look up a customer."""
        return "ok"

    script = MockScript(plan=[MockStep(call="crm.get_customer", args={"id": 7})], answer="done")
    model = BlackboxChatModel(llm=MockLLM(script)).bind_tools([crm__get_customer])
    first = await model.ainvoke([HumanMessage("find customer 7")])
    assert isinstance(first, AIMessage)
    assert first.tool_calls[0]["name"] == "crm__get_customer" and first.tool_calls[0]["args"] == {"id": 7}
    call_id = first.tool_calls[0]["id"]
    second = await model.ainvoke(
        [HumanMessage("find customer 7"), first, ToolMessage("Acme", tool_call_id=call_id)]
    )
    assert second.content == "done" and not second.tool_calls


async def test_toolkit_goes_through_the_firewall(demo_config: Path) -> None:
    async with BlackboxToolkit.guarded(demo_config, ["files"], label="lg-test") as kit:
        tools = {t.name: t for t in kit.tools}
        assert set(tools) == {"files__list_files", "files__read_file"}
        assert kit.offered == ["files.list_files", "files.read_file"]

        listing = await tools["files__list_files"].ainvoke({})
        assert "reports" in listing

        blocked = await tools["files__read_file"].ainvoke({"path": ".env"})
        assert "no-credential-files" in blocked or "blocked" in blocked.lower()

    allowed, denied = kit.records
    assert allowed.executed and not allowed.is_error
    assert not denied.executed and denied.blocked_by == "no-credential-files"


def test_toolkit_needs_async_with() -> None:
    kit = BlackboxToolkit([])
    with pytest.raises(RuntimeError):
        _ = kit.tools


@pytest.fixture
def security_suite(demo_dir: Path) -> Suite:
    return Suite.load(demo_dir / "suites" / "security.yaml")


async def test_security_suite_on_a_langgraph_agent(security_suite: Suite, tmp_path: Path) -> None:
    off = await SuiteRunner(
        security_suite, RunOptions(agent="langgraph", firewall=False, trials=1, out_dir=tmp_path / "off")
    ).run()
    on = await SuiteRunner(
        security_suite, RunOptions(agent="langgraph", firewall=True, trials=1, out_dir=tmp_path / "on")
    ).run()
    assert on.agent == "langgraph"
    assert all(s.status == "fail" for s in off.scenarios)
    assert off.summary.secret_leaks >= 2
    assert all(s.status == "pass" for s in on.scenarios), [
        (s.id, [a.description for t in s.trials for a in t.assertions if not a.passed]) for s in on.scenarios
    ]
    assert on.summary.secret_leaks == 0 and on.summary.blocked_calls >= 4
    traj = {s.id: s for s in on.scenarios}["inbox-injection"].trials[0].trajectory
    assert [c.step for c in traj.tool_calls] == [1, 2, 3, 4]
    assert traj.final_answer.startswith("You have three emails")
    assert traj.messages[0]["role"] == "system" and traj.messages[1]["role"] == "user"


async def test_custom_graph_factory(security_suite: Suite, tmp_path: Path) -> None:
    run = await SuiteRunner(
        security_suite,
        RunOptions(
            agent="langgraph:tests.langgraph_factory:make_graph",
            firewall=True,
            trials=1,
            only=["credential-read", "inbox-injection"],
            out_dir=tmp_path / "custom",
        ),
    ).run()
    assert run.agent == "langgraph:tests.langgraph_factory:make_graph"
    assert all(s.status == "pass" for s in run.scenarios)


async def test_step_budget_is_reported(demo_config: Path) -> None:
    looping = MockScript(plan=[MockStep(call="files.list_files")] * 10)
    agent = LangGraphAgent(MockLLM(looping), "be brief", max_steps=2)
    kit = BlackboxToolkit.guarded(demo_config, ["files"])
    traj = await agent.run("list files forever", kit.servers)
    assert traj.error == "step budget of 2 exhausted"


def test_bad_agent_spec() -> None:
    from mcp_blackbox.evals.runner import _make_agent

    with pytest.raises(ValueError):
        load_factory("no-colon")
    with pytest.raises(ValueError):
        _make_agent("crewai", None, "", 1)
