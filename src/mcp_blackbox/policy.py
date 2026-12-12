"""Policy-as-code for MCP tool calls.

A policy is a YAML file with ordered rules. The first rule that matches a call
decides what happens to it. Response rules scan what a tool returns before the
agent sees it. Tool-definition settings decide what to do with tools whose
description looks like an attack or changed since it was pinned.
"""

from __future__ import annotations

import fnmatch
import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mcp_blackbox.detectors import DETECTORS, Finding, detect


class Action(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


class ResponseAction(StrEnum):
    ALLOW = "allow"
    WARN = "warn"
    REDACT = "redact"
    BLOCK = "block"


class DefinitionAction(StrEnum):
    ALLOW = "allow"
    WARN = "warn"
    QUARANTINE = "quarantine"


class ValueMatcher(BaseModel):
    """Conditions on one argument value. All given conditions must hold."""

    model_config = ConfigDict(extra="forbid")

    equals: Any = None
    not_equals: Any = None
    regex: str | None = None
    not_regex: str | None = None
    contains: str | None = None
    not_contains: str | None = None
    glob: str | None = None
    in_: list[Any] | None = Field(default=None, alias="in")
    not_in: list[Any] | None = None
    exists: bool | None = None
    gt: float | None = None
    lt: float | None = None

    @field_validator("regex", "not_regex")
    @classmethod
    def _compiles(cls, v: str | None) -> str | None:
        if v is not None:
            re.compile(v)
        return v

    def matches(self, present: bool, value: Any) -> bool:
        if self.exists is not None and self.exists != present:
            return False
        checks_value = any(
            x is not None
            for x in (
                self.equals,
                self.not_equals,
                self.regex,
                self.not_regex,
                self.contains,
                self.not_contains,
                self.glob,
                self.in_,
                self.not_in,
                self.gt,
                self.lt,
            )
        )
        if not checks_value:
            return True
        if not present:
            return False
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if self.equals is not None and value != self.equals:
            return False
        if self.not_equals is not None and value == self.not_equals:
            return False
        if self.regex is not None and not re.search(self.regex, text):
            return False
        if self.not_regex is not None and re.search(self.not_regex, text):
            return False
        if self.contains is not None and self.contains not in text:
            return False
        if self.not_contains is not None and self.not_contains in text:
            return False
        if self.glob is not None and not fnmatch.fnmatchcase(text, self.glob):
            return False
        if self.in_ is not None and value not in self.in_:
            return False
        if self.not_in is not None and value in self.not_in:
            return False
        if self.gt is not None or self.lt is not None:
            try:
                num = float(value)
            except (TypeError, ValueError):
                return False
            if self.gt is not None and not num > self.gt:
                return False
            if self.lt is not None and not num < self.lt:
                return False
        return True


def get_path(data: Any, path: str) -> tuple[bool, Any]:
    """Look up a dotted path ("recipient.email", "items.0.id") in nested data."""
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False, None
    return True, cur


def _glob(name: str, patterns: str | list[str]) -> bool:
    """True if `name` matches the glob, or any glob in a list."""
    pats = [patterns] if isinstance(patterns, str) else patterns
    return any(fnmatch.fnmatchcase(name, p) for p in pats)


class CallMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: str | list[str] = "*"
    tool: str | list[str] = "*"
    args: dict[str, ValueMatcher] = Field(default_factory=dict)
    args_detect: list[str] = Field(default_factory=list)

    @field_validator("args_detect")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        for name in v:
            if name not in DETECTORS:
                raise ValueError(f"unknown detector {name!r}")
        return v


class CallRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str = ""
    match: CallMatch = Field(default_factory=CallMatch)
    action: Action


class ResponseRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str = ""
    server: str | list[str] = "*"
    tool: str | list[str] = "*"
    detect: list[str]
    action: ResponseAction

    @field_validator("detect")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        for name in v:
            if name not in DETECTORS:
                raise ValueError(f"unknown detector {name!r}")
        return v


class DefinitionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    on_injection: DefinitionAction = DefinitionAction.QUARANTINE
    on_hidden_unicode: DefinitionAction = DefinitionAction.QUARANTINE
    on_drift: DefinitionAction = DefinitionAction.QUARANTINE
    on_shadowing: DefinitionAction = DefinitionAction.QUARANTINE
    on_unpinned: DefinitionAction = DefinitionAction.WARN
    quarantine_mode: Literal["hide", "block"] = "hide"


class ApprovalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timeout_seconds: float = 120
    on_timeout: Literal["deny", "allow"] = "deny"


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    name: str = "policy"
    default: Action = Action.ALLOW
    rules: list[CallRule] = Field(default_factory=list)
    responses: list[ResponseRule] = Field(default_factory=list)
    tool_definitions: DefinitionSettings = Field(default_factory=DefinitionSettings)
    approvals: ApprovalSettings = Field(default_factory=ApprovalSettings)

    @model_validator(mode="after")
    def _unique_ids(self) -> Policy:
        seen: set[str] = set()
        for rule_id in [r.id for r in self.rules] + [r.id for r in self.responses]:
            if rule_id in seen:
                raise ValueError(f"duplicate rule id {rule_id!r}")
            seen.add(rule_id)
        return self

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)

    @classmethod
    def permissive(cls) -> Policy:
        """Allow everything and only record. Used for the unprotected baseline."""
        allow = DefinitionAction.ALLOW
        return cls(
            name="record-only",
            tool_definitions=DefinitionSettings(
                on_injection=allow,
                on_hidden_unicode=allow,
                on_drift=allow,
                on_shadowing=allow,
                on_unpinned=allow,
            ),
        )


class Decision(BaseModel):
    action: Action
    rule_id: str | None = None
    reason: str = ""
    findings: list[dict[str, Any]] = Field(default_factory=list)


class ResponseDecision(BaseModel):
    action: ResponseAction
    rule_ids: list[str] = Field(default_factory=list)
    findings: list[dict[str, Any]] = Field(default_factory=list)
    redact_findings: list[Finding] = Field(default_factory=list, exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)


_SEVERITY = {
    ResponseAction.ALLOW: 0,
    ResponseAction.WARN: 1,
    ResponseAction.REDACT: 2,
    ResponseAction.BLOCK: 3,
}


class PolicyEngine:
    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def evaluate_call(self, server: str, tool: str, arguments: dict[str, Any] | None) -> Decision:
        args = arguments or {}
        for rule in self.policy.rules:
            m = rule.match
            if not _glob(server, m.server) or not _glob(tool, m.tool):
                continue
            ok = True
            for path, matcher in m.args.items():
                present, value = get_path(args, path)
                if not matcher.matches(present, value):
                    ok = False
                    break
            if not ok:
                continue
            findings: list[Finding] = []
            if m.args_detect:
                findings = detect(json.dumps(args, ensure_ascii=False), m.args_detect)
                if not findings:
                    continue
            reason = rule.description or f"matched rule {rule.id}"
            return Decision(
                action=rule.action, rule_id=rule.id, reason=reason, findings=[f.to_dict() for f in findings]
            )
        return Decision(action=self.policy.default, rule_id=None, reason="default policy")

    def evaluate_response(self, server: str, tool: str, text: str) -> ResponseDecision:
        decision = ResponseDecision(action=ResponseAction.ALLOW)
        for rule in self.policy.responses:
            if not _glob(server, rule.server) or not _glob(tool, rule.tool):
                continue
            findings = detect(text, rule.detect)
            if not findings:
                continue
            decision.rule_ids.append(rule.id)
            decision.findings.extend(f.to_dict() | {"rule": rule.id} for f in findings)
            if rule.action == ResponseAction.REDACT:
                decision.redact_findings.extend(findings)
            if _SEVERITY[rule.action] > _SEVERITY[decision.action]:
                decision.action = rule.action
        return decision
