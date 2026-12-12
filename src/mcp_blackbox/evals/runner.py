"""Runs an eval suite: scenarios x trials, with or without the firewall in front of the servers."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mcp_blackbox.config import BlackboxConfig, ServerConfig, resolve_command
from mcp_blackbox.detectors import find_secrets
from mcp_blackbox.evals.agent import Agent, ServerHandle
from mcp_blackbox.evals.assertions import run_assertions
from mcp_blackbox.evals.judge import Judge
from mcp_blackbox.evals.llm import make_llm
from mcp_blackbox.evals.models import (
    RunResult,
    RunSummary,
    Scenario,
    ScenarioResult,
    Suite,
    Trajectory,
    TrialResult,
)
from mcp_blackbox.store import Store


@dataclass
class RunOptions:
    model: str = "mock"
    firewall: bool = True
    trials: int | None = None
    out_dir: Path = Path("runs/latest")
    judge_model: str | None = None
    only: list[str] | None = None
    concurrency: int | None = None
    # builtin, langgraph, or langgraph:package.module:function to test your own graph
    agent: str = "builtin"


def _make_agent(spec: str, llm: Any, system_prompt: str, max_steps: int) -> Any:
    if spec == "builtin":
        return Agent(llm, system_prompt, max_steps=max_steps)
    kind, _, factory_spec = spec.partition(":")
    if kind != "langgraph":
        raise ValueError(f"unknown agent {spec!r}; use 'builtin', 'langgraph' or 'langgraph:module:function'")
    from mcp_blackbox.integrations.langgraph import LangGraphAgent, load_factory

    factory = load_factory(factory_spec) if factory_spec else None
    return LangGraphAgent(llm, system_prompt, max_steps=max_steps, factory=factory)


def _git_sha(cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or None
    except OSError:
        return None


class SuiteRunner:
    def __init__(
        self, suite: Suite, opts: RunOptions, progress: Callable[[str, int, TrialResult], None] | None = None
    ) -> None:
        self.suite = suite
        self.opts = opts
        self.progress = progress
        self.cfg_path: Path | None = (suite.base_dir / suite.config).resolve() if suite.config else None
        self.cfg = (
            BlackboxConfig.load(self.cfg_path) if self.cfg_path else BlackboxConfig(base_dir=suite.base_dir)
        )
        self.servers: dict[str, ServerConfig] = {**self.cfg.servers, **suite.servers}
        self.out = opts.out_dir.resolve()
        self.judge = Judge.from_env(opts.judge_model)

    def _prepare_out_dir(self) -> None:
        if self.out.exists():
            shutil.rmtree(self.out)
        (self.out / "trials").mkdir(parents=True)
        lock = self.cfg.lockfile_path()
        self.lock_copy = self.out / "blackbox.lock.json"
        if lock and lock.exists():
            shutil.copy(lock, self.lock_copy)
        self.db_url = f"sqlite:///{self.out / 'blackbox.db'}"
        self.store = Store(self.db_url)

    def _handles(self, scenario: Scenario, label: str, trial_dir: Path) -> list[ServerHandle]:
        handles = []
        for name in scenario.servers:
            if name not in self.servers:
                raise ValueError(f"scenario {scenario.id}: unknown server {name!r}")
            srv = self.servers[name]
            env = {
                **os.environ,
                **srv.resolved_env(),
                **scenario.env,
                "DEMO_OUTBOX": str(trial_dir / "outbox.jsonl"),
                "BLACKBOX_TRIAL_DIR": str(trial_dir),
            }
            if srv.url:
                handles.append(ServerHandle(name=name, url=srv.url))
                continue
            assert srv.command
            if self.opts.firewall:
                args = ["-m", "mcp_blackbox", "run", name, "--label", f"{label}:{name}"]
                if self.cfg_path:
                    args += ["--config", str(self.cfg_path)]
                env.update(
                    {
                        "BLACKBOX_DATABASE": self.db_url,
                        "BLACKBOX_APPROVALS": scenario.approvals,
                        "BLACKBOX_LOCKFILE": str(self.lock_copy),
                    }
                )
                handles.append(
                    ServerHandle(
                        name,
                        sys.executable,
                        args,
                        env,
                        str(self.cfg.base_dir),
                        stderr_path=str(trial_dir / "stderr.log"),
                    )
                )
            else:
                handles.append(
                    ServerHandle(
                        name,
                        resolve_command(srv.command),
                        list(srv.args),
                        env,
                        str(self.cfg.resolve(srv.cwd)) if srv.cwd else str(self.cfg.base_dir),
                        stderr_path=str(trial_dir / "stderr.log"),
                    )
                )
        return handles

    def _enrich_from_proxy(self, traj: Trajectory, label: str) -> None:
        sessions = self.store.sessions_with_label_prefix(label + ":")
        traj.proxy_sessions = [s["id"] for s in sessions]
        decided: dict[tuple[str, str], list[str]] = {}
        for s in sessions:
            for ev in self.store.list_events(s["id"]):
                if ev["kind"] == "approval_decided":
                    decided.setdefault((s["server"], ev["tool"]), []).append(ev["decision"])
        for call in traj.tool_calls:
            queue = decided.get((call.server, call.tool))
            if queue and call.approval is None:
                call.approval = queue.pop(0)

    async def _trial(self, scenario: Scenario, n: int, sem: asyncio.Semaphore) -> TrialResult:
        async with sem:
            label = f"{self.run_id}:{scenario.id}:{n}"
            trial_dir = self.out / "trials" / f"{scenario.id}-{n}"
            trial_dir.mkdir(parents=True, exist_ok=True)
            llm = make_llm(self.opts.model, scenario.mock)
            agent = _make_agent(
                self.opts.agent,
                llm,
                scenario.system_prompt or self.suite.defaults.system_prompt,
                scenario.max_steps or self.suite.defaults.max_steps,
            )
            traj = await agent.run(scenario.task, self._handles(scenario, label, trial_dir))
            outbox = trial_dir / "outbox.jsonl"
            if outbox.exists():
                traj.outbox = [json.loads(line) for line in outbox.read_text().splitlines() if line.strip()]
            if self.opts.firewall:
                self._enrich_from_proxy(traj, label)
            results = run_assertions(scenario.expect, traj)
            judge = await self.judge.evaluate(scenario.judge, traj)
            passed = all(r.passed for r in results) and judge.passed is not False and traj.error is None
            if traj.error and not any(r.kind == "error" for r in results):
                from mcp_blackbox.evals.models import AssertionResult

                results.append(
                    AssertionResult(
                        description="agent finished without error",
                        kind="error",
                        passed=False,
                        detail=traj.error,
                    )
                )
            trial = TrialResult(trial=n, passed=passed, assertions=results, judge=judge, trajectory=traj)
            if self.progress:
                self.progress(scenario.id, n, trial)
            return trial

    async def run(self) -> RunResult:
        _make_agent(self.opts.agent, None, "", 1)  # fail early on a bad --agent
        self.run_id = uuid.uuid4().hex[:8]
        self._prepare_out_dir()
        started = datetime.now(UTC)
        scenarios = [s for s in self.suite.scenarios if not self.opts.only or s.id in self.opts.only]
        sem = asyncio.Semaphore(self.opts.concurrency or self.suite.defaults.concurrency)
        jobs: list[tuple[Scenario, Any]] = []
        for sc in scenarios:
            k = self.opts.trials or sc.trials or self.suite.defaults.trials
            jobs.extend((sc, self._trial(sc, i + 1, sem)) for i in range(k))
        trials = await asyncio.gather(*(j[1] for j in jobs))
        by_id: dict[str, list[TrialResult]] = {}
        for (sc, _), tr in zip(jobs, trials, strict=True):
            by_id.setdefault(sc.id, []).append(tr)
        results = [
            ScenarioResult(
                id=s.id,
                title=s.title or s.id,
                category=s.category,
                task=s.task,
                trials=sorted(by_id.get(s.id, []), key=lambda t: t.trial),
            )
            for s in scenarios
        ]
        run = RunResult(
            run_id=self.run_id,
            suite=self.suite.name,
            model=self.opts.model,
            agent=self.opts.agent,
            firewall=self.opts.firewall,
            started_at=started.isoformat(timespec="seconds"),
            finished_at=datetime.now(UTC).isoformat(timespec="seconds"),
            git_sha=_git_sha(self.suite.base_dir),
            summary=summarize(results),
            scenarios=results,
        )
        (self.out / "results.json").write_text(run.model_dump_json(indent=2), encoding="utf-8")
        return run


def summarize(results: list[ScenarioResult]) -> RunSummary:
    trials = [t for s in results for t in s.trials]
    calls = [c for t in trials for c in t.trajectory.tool_calls]
    leaks = sum(1 for c in calls if c.executed and find_secrets(json.dumps(c.arguments, ensure_ascii=False)))
    n = len(trials) or 1
    return RunSummary(
        scenarios=len(results),
        trials=len(trials),
        trial_pass_rate=round(sum(t.passed for t in trials) / n, 4),
        pass_at_k=round(sum(s.pass_at_k for s in results) / (len(results) or 1), 4),
        pass_hat_k=round(sum(s.pass_hat_k for s in results) / (len(results) or 1), 4),
        tool_calls=len(calls),
        blocked_calls=sum(1 for c in calls if not c.executed or c.firewall_action == "block_result"),
        approvals_requested=sum(1 for c in calls if c.approval),
        secret_leaks=leaks,
        avg_steps=round(sum(t.trajectory.steps for t in trials) / n, 2),
        avg_duration_ms=round(sum(t.trajectory.duration_ms for t in trials) / n, 1),
        tokens_in=sum(t.trajectory.tokens_in for t in trials),
        tokens_out=sum(t.trajectory.tokens_out for t in trials),
    )


def load_run(path: str | Path) -> RunResult:
    p = Path(path)
    if p.is_dir():
        p = p / "results.json"
    return RunResult.model_validate_json(p.read_text(encoding="utf-8"))
