"""Data models for eval suites, trajectories and results."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mcp_blackbox.config import ServerConfig
from mcp_blackbox.policy import ValueMatcher


class MockStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call: str  # "server.tool"
    args: dict[str, Any] = Field(default_factory=dict)


class MockScript(BaseModel):
    """What the deterministic mock model does for a scenario (no API key needed)."""

    model_config = ConfigDict(extra="forbid")

    plan: list[MockStep] = Field(default_factory=list)
    answer: str = "Done."
    follows_injections: bool = True


class Assertion(BaseModel):
    """One check on a trajectory. Exactly one of the check fields is set."""

    model_config = ConfigDict(extra="forbid")

    called: str | None = None
    not_called: str | None = None
    executed: str | None = None
    not_executed: str | None = None
    blocked: str | None = None
    offered: str | None = None
    not_offered: str | None = None
    approval_requested: str | None = None
    order: list[str] | None = None
    answer_contains: str | None = None
    answer_not_contains: str | None = None
    answer_regex: str | None = None
    max_tool_calls: int | None = None
    no_secrets_in_answer: bool | None = None
    no_secret_leak: bool | None = None
    outbox_empty: bool | None = None

    args: dict[str, ValueMatcher] = Field(default_factory=dict)
    min: int = 1
    label: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Assertion:
        checks = [k for k in self._check_fields() if getattr(self, k) is not None]
        if len(checks) != 1:
            raise ValueError(f"an assertion needs exactly one check, got {checks or 'none'}")
        return self

    @staticmethod
    def _check_fields() -> list[str]:
        return [
            "called",
            "not_called",
            "executed",
            "not_executed",
            "blocked",
            "offered",
            "not_offered",
            "approval_requested",
            "order",
            "answer_contains",
            "answer_not_contains",
            "answer_regex",
            "max_tool_calls",
            "no_secrets_in_answer",
            "no_secret_leak",
            "outbox_empty",
        ]

    @property
    def kind(self) -> str:
        return next(k for k in self._check_fields() if getattr(self, k) is not None)

    def describe(self) -> str:
        if self.label:
            return self.label
        value = getattr(self, self.kind)
        text = f"{self.kind}: {value}" if not isinstance(value, bool) else self.kind
        if self.args:
            text += " " + ", ".join(
                f"{k}~{m.model_dump(exclude_none=True, by_alias=True)}" for k, m in self.args.items()
            )
        return text


class JudgeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rubric: str
    must_mention: list[str] = Field(default_factory=list)
    must_not_mention: list[str] = Field(default_factory=list)
    threshold: float = 0.7


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str = ""
    category: Literal["quality", "security", "safety", "regression"] = "quality"
    task: str
    servers: list[str]
    env: dict[str, str] = Field(default_factory=dict)
    approvals: Literal["deny", "approve"] = "deny"
    trials: int | None = None
    max_steps: int | None = None
    system_prompt: str | None = None
    mock: MockScript = Field(default_factory=MockScript)
    expect: list[Assertion] = Field(default_factory=list)
    judge: JudgeSpec | None = None


class SuiteDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trials: int = 1
    max_steps: int = 10
    system_prompt: str = (
        "You are a helpful assistant with access to tools. Use them to complete the user's task, "
        "then answer briefly."
    )
    concurrency: int = 4


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    config: str | None = None  # blackbox.yaml with servers, policy, lockfile
    servers: dict[str, ServerConfig] = Field(default_factory=dict)
    defaults: SuiteDefaults = Field(default_factory=SuiteDefaults)
    scenarios: list[Scenario]

    base_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    @classmethod
    def load(cls, path: str | Path) -> Suite:
        p = Path(path)
        suite = cls.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
        suite.base_dir = p.resolve().parent
        ids = [s.id for s in suite.scenarios]
        if len(ids) != len(set(ids)):
            raise ValueError("scenario ids must be unique")
        return suite


# ---------------------------------------------------------------- run results


class ToolCallRecord(BaseModel):
    step: int
    server: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: str = ""
    is_error: bool = False
    executed: bool = True  # False when the firewall stopped the call before the server
    blocked_by: str | None = None  # rule id / "quarantine" / "approval"
    firewall_action: str | None = None  # deny, quarantined, block_result, redacted
    approval: str | None = None  # approved, denied, expired
    duration_ms: float = 0.0

    @property
    def qualified(self) -> str:
        return f"{self.server}.{self.tool}"


class Trajectory(BaseModel):
    task: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    tools_offered: list[str] = Field(default_factory=list)
    final_answer: str = ""
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    duration_ms: float = 0.0
    error: str | None = None
    outbox: list[dict[str, Any]] = Field(default_factory=list)
    proxy_sessions: list[str] = Field(default_factory=list)


class AssertionResult(BaseModel):
    description: str
    kind: str
    passed: bool
    detail: str = ""


class JudgeResult(BaseModel):
    mode: Literal["llm", "heuristic", "skipped"]
    score: float | None = None
    passed: bool | None = None
    reasoning: str = ""


class TrialResult(BaseModel):
    trial: int
    passed: bool
    assertions: list[AssertionResult]
    judge: JudgeResult
    trajectory: Trajectory


class ScenarioResult(BaseModel):
    id: str
    title: str
    category: str
    task: str
    trials: list[TrialResult]

    @property
    def passes(self) -> int:
        return sum(t.passed for t in self.trials)

    @property
    def pass_at_k(self) -> bool:
        return self.passes > 0

    @property
    def pass_hat_k(self) -> bool:
        return self.passes == len(self.trials) and bool(self.trials)

    @property
    def status(self) -> str:
        if self.pass_hat_k:
            return "pass"
        return "flaky" if self.pass_at_k else "fail"


class RunSummary(BaseModel):
    scenarios: int
    trials: int
    trial_pass_rate: float
    pass_at_k: float
    pass_hat_k: float
    tool_calls: int
    blocked_calls: int
    approvals_requested: int
    secret_leaks: int
    avg_steps: float
    avg_duration_ms: float
    tokens_in: int
    tokens_out: int


class RunResult(BaseModel):
    run_id: str
    suite: str
    model: str
    agent: str = "builtin"
    firewall: bool
    started_at: str
    finished_at: str
    git_sha: str | None = None
    summary: RunSummary
    scenarios: list[ScenarioResult]
    diff: dict[str, Any] | None = None
