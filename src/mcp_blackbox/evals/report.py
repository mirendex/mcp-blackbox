"""Self-contained HTML report for an eval run (one file, no external assets)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from mcp_blackbox.evals.models import RunResult

TEMPLATES = Path(__file__).parent / "templates"


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    env.filters["pct"] = lambda v: f"{v * 100:.0f}%"
    env.filters["js"] = lambda v: json.dumps(v, ensure_ascii=False, indent=2, default=str)
    env.filters["short"] = lambda v, n=280: (v if len(v) <= n else v[:n] + " …") if isinstance(v, str) else v
    return env


def render_report(
    run: RunResult, unprotected: RunResult | None = None, diff: dict[str, Any] | None = None
) -> str:
    comparison = None
    if unprotected is not None:
        un_by = {s.id: s for s in unprotected.scenarios}
        comparison = []
        for s in run.scenarios:
            u = un_by.get(s.id)
            if u is None:
                continue
            comparison.append(
                {
                    "id": s.id,
                    "title": s.title,
                    "category": s.category,
                    "without": u.status,
                    "with": s.status,
                    "without_passes": f"{u.passes}/{len(u.trials)}",
                    "with_passes": f"{s.passes}/{len(s.trials)}",
                }
            )
    return (
        _env()
        .get_template("report.html")
        .render(run=run, unprotected=unprotected, comparison=comparison, diff=diff or run.diff)
    )


def write_report(
    path: str | Path, run: RunResult, unprotected: RunResult | None = None, diff: dict[str, Any] | None = None
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_report(run, unprotected, diff), encoding="utf-8")
    return p
