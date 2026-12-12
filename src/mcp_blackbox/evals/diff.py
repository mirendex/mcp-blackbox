"""Compare two eval runs: what got worse, what got better, how behaviour changed."""

from __future__ import annotations

from typing import Any

from mcp_blackbox.evals.models import RunResult, ScenarioResult

_RANK = {"fail": 0, "flaky": 1, "pass": 2}
METRICS = [
    "trial_pass_rate",
    "pass_hat_k",
    "tool_calls",
    "blocked_calls",
    "approvals_requested",
    "secret_leaks",
    "avg_steps",
    "avg_duration_ms",
    "tokens_in",
    "tokens_out",
]


def _tools_used(s: ScenarioResult) -> set[str]:
    return {c.qualified for t in s.trials for c in t.trajectory.tool_calls if c.executed}


def diff_runs(base: RunResult, head: RunResult) -> dict[str, Any]:
    base_by = {s.id: s for s in base.scenarios}
    head_by = {s.id: s for s in head.scenarios}
    rows: list[dict[str, Any]] = []
    for sid in sorted(set(base_by) | set(head_by)):
        b, h = base_by.get(sid), head_by.get(sid)
        if b is None or h is None:
            rows.append(
                {
                    "id": sid,
                    "change": "added" if b is None else "removed",
                    "base": b.status if b else None,
                    "head": h.status if h else None,
                }
            )
            continue
        if _RANK[h.status] < _RANK[b.status]:
            change = "regression"
        elif _RANK[h.status] > _RANK[b.status]:
            change = "fixed"
        else:
            change = "same"
        bt, ht = _tools_used(b), _tools_used(h)
        rows.append(
            {
                "id": sid,
                "change": change,
                "base": b.status,
                "head": h.status,
                "base_passes": f"{b.passes}/{len(b.trials)}",
                "head_passes": f"{h.passes}/{len(h.trials)}",
                "tools_added": sorted(ht - bt),
                "tools_removed": sorted(bt - ht),
            }
        )
    metrics = {}
    for m in METRICS:
        bv, hv = getattr(base.summary, m), getattr(head.summary, m)
        metrics[m] = {"base": bv, "head": hv, "delta": round(hv - bv, 4)}
    return {
        "base_run": base.run_id,
        "head_run": head.run_id,
        "base_label": f"{base.model} / firewall {'on' if base.firewall else 'off'}",
        "head_label": f"{head.model} / firewall {'on' if head.firewall else 'off'}",
        "scenarios": rows,
        "regressions": [r["id"] for r in rows if r["change"] == "regression"],
        "fixed": [r["id"] for r in rows if r["change"] == "fixed"],
        "metrics": metrics,
    }
