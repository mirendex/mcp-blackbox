"""Command line interface: `blackbox ...`."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from mcp_blackbox import __version__

if TYPE_CHECKING:
    from mcp_blackbox.config import BlackboxConfig
    from mcp_blackbox.store import Store

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Record, guard and test what AI agents do through MCP tools.",
)
sessions_app = typer.Typer(no_args_is_help=True, help="Recorded sessions.")
approvals_app = typer.Typer(no_args_is_help=True, help="Pending and past approvals.")
audit_app = typer.Typer(no_args_is_help=True, help="Check that the audit log was not changed.")
replay_app = typer.Typer(no_args_is_help=True, help="Turn a recorded session into an offline server.")
eval_app = typer.Typer(no_args_is_help=True, help="Run scenario suites against an agent and compare runs.")
app.add_typer(sessions_app, name="sessions")
app.add_typer(approvals_app, name="approvals")
app.add_typer(audit_app, name="audit")
app.add_typer(replay_app, name="replay")
app.add_typer(eval_app, name="eval")

out = Console()
err = Console(stderr=True)

AgentOpt = typer.Option(
    envvar="BLACKBOX_AGENT",
    help="builtin, langgraph, or langgraph:package.module:function to test your own LangGraph graph",
)
ConfigOpt = Annotated[
    Path | None,
    typer.Option("--config", "-c", envvar="BLACKBOX_CONFIG", help="blackbox.yaml (default: ./blackbox.yaml)"),
]


def _cfg(path: Path | None) -> BlackboxConfig:
    from mcp_blackbox.config import BlackboxConfig

    return BlackboxConfig.load(path)


def _store(path: Path | None) -> Store:
    from mcp_blackbox.runtime import get_store

    return get_store(_cfg(path).database_url())


def _version(value: bool) -> None:
    if value:
        out.print(f"mcp-blackbox {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False,
) -> None:
    """mcp-blackbox."""


# ---------------------------------------------------------------- proxy


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run(
    ctx: typer.Context,
    server: Annotated[
        str, typer.Argument(help="Server name from the config, or any name when a command follows --")
    ],
    config: ConfigOpt = None,
    label: Annotated[str | None, typer.Option(help="Label stored with the session")] = None,
) -> None:
    """Guard one stdio MCP server. Put this in your MCP client config instead of the server command.

    \b
      blackbox run files -c blackbox.yaml
      blackbox run github -- npx -y @modelcontextprotocol/server-github
    """
    from mcp_blackbox.config import resolve_command
    from mcp_blackbox.proxy_stdio import StdioProxy
    from mcp_blackbox.runtime import build_interceptor

    cfg = _cfg(config)
    extra = list(ctx.args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    if extra:
        command, args, env, cwd = resolve_command(extra[0]), extra[1:], {}, None
    else:
        srv = cfg.servers.get(server)
        if srv is None:
            err.print(f"[red]unknown server {server!r}[/]; known: {', '.join(cfg.servers) or 'none'}")
            raise typer.Exit(2)
        if srv.url:
            err.print(
                "[red]this server speaks HTTP; use `blackbox serve` and point the client at /mcp/<name>[/]"
            )
            raise typer.Exit(2)
        assert srv.command
        command, args, env = resolve_command(srv.command), list(srv.args), srv.resolved_env()
        cwd = str(cfg.resolve(srv.cwd)) if srv.cwd else str(cfg.base_dir)
    ic = build_interceptor(cfg, server, "stdio", label=label)
    code = asyncio.run(StdioProxy(ic, command, args, env=env, cwd=cwd).run())
    raise typer.Exit(code)


@app.command()
def serve(
    config: ConfigOpt = None,
    host: Annotated[str, typer.Option(envvar="BLACKBOX_HOST")] = "127.0.0.1",
    port: Annotated[int, typer.Option(envvar="BLACKBOX_PORT")] = 8765,
) -> None:
    """Start the web UI and the Streamable HTTP proxy (/mcp/<server>)."""
    import uvicorn

    from mcp_blackbox.web.app import create_app

    cfg = _cfg(config)
    if host not in {"127.0.0.1", "localhost", "::1"} and not os.environ.get("BLACKBOX_UI_TOKEN"):
        err.print(
            "[yellow]warning: listening on a public address without BLACKBOX_UI_TOKEN; "
            "anyone who can reach it can approve tool calls[/]"
        )
    out.print(f"mcp-blackbox UI on http://{host}:{port}  (database: {cfg.database_url()})")
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="warning")


# ---------------------------------------------------------------- tool definitions


def _scan(cfg: Any, names: list[str]) -> list[tuple[str, dict[str, Any], Any]]:
    from mcp_blackbox.pinning import Lockfile, analyse_tool
    from mcp_blackbox.rawclient import list_tools

    lock_path = cfg.lockfile_path()
    lockfile = Lockfile(lock_path) if lock_path else None
    targets = names or list(cfg.servers)
    listed: dict[str, list[dict[str, Any]]] = {}
    for name in targets:
        if name not in cfg.servers:
            raise typer.BadParameter(f"unknown server {name!r}")
        listed[name] = asyncio.run(list_tools(cfg.servers[name], cwd=str(cfg.base_dir)))
    # every tool name of every scanned or pinned server, for shadowing checks
    owners: dict[str, str] = lockfile.tools_of_other_servers("") if lockfile else {}
    for name, tools in listed.items():
        for t in tools:
            owners[str(t.get("name"))] = name
    rows = []
    for name, tools in listed.items():
        others = {t: s for t, s in owners.items() if s != name}
        for t in tools:
            # "strict" never writes to the lockfile, so scanning stays read-only
            rows.append((name, t, analyse_tool(name, t, lockfile, "strict", others)))
    return rows


@app.command()
def scan(
    servers: Annotated[list[str] | None, typer.Argument(help="Servers to scan (default: all)")] = None,
    config: ConfigOpt = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Check tool definitions for injected instructions, hidden text, shadowing and drift.

    Exits with code 1 if any tool is flagged, so it can gate CI.
    """
    cfg = _cfg(config)
    rows = _scan(cfg, servers or [])
    flagged = [r for r in rows if r[2].issues and r[2].issues != ["unpinned"]]
    if as_json:
        print(
            json.dumps(
                [
                    {
                        "server": s,
                        "tool": r.name,
                        "hash": r.hash,
                        "pin": r.pin_status.value,
                        "issues": r.issues,
                        "findings": [f.to_dict() for f in r.findings],
                    }
                    for s, _, r in rows
                ],
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        table = Table(title="Tool definitions")
        for col in ("server", "tool", "pin", "issues", "evidence"):
            table.add_column(col)
        for s, _, r in rows:
            issues = ", ".join(r.issues) or "-"
            colour = "red" if r in [f[2] for f in flagged] else ("yellow" if r.issues else "green")
            evidence = " ".join(r.findings[0].excerpt.split())[:60] if r.findings else ""
            table.add_row(s, r.name, r.pin_status.value, f"[{colour}]{issues}[/]", evidence)
        out.print(table)
        out.print(f"{len(rows)} tools, {len(flagged)} flagged")
    raise typer.Exit(1 if flagged else 0)


@app.command()
def pin(
    servers: Annotated[list[str] | None, typer.Argument(help="Servers to pin (default: all)")] = None,
    config: ConfigOpt = None,
    force: Annotated[bool, typer.Option(help="Also pin tools that have findings")] = False,
) -> None:
    """Write the current tool definitions to the lockfile. Flagged tools are skipped unless --force."""
    from mcp_blackbox.pinning import Lockfile

    cfg = _cfg(config)
    path = cfg.lockfile_path()
    if not path:
        err.print("[red]no lockfile configured[/]")
        raise typer.Exit(2)
    lock = Lockfile(path)
    pinned = skipped = 0
    for server, tool, report in _scan(cfg, servers or []):
        bad = [i for i in report.issues if i not in {"unpinned", "drift"}]
        if bad and not force:
            err.print(f"[yellow]skip {server}.{report.name}: {', '.join(bad)}[/]")
            skipped += 1
            continue
        lock.pin(server, tool)
        pinned += 1
    out.print(f"pinned {pinned} tool(s) to {path}" + (f", skipped {skipped}" if skipped else ""))


# ---------------------------------------------------------------- sessions, approvals, audit


@sessions_app.command("list")
def sessions_list(
    config: ConfigOpt = None, limit: int = 30, as_json: Annotated[bool, typer.Option("--json")] = False
) -> None:
    rows = _store(config).list_sessions(limit=limit)
    if as_json:
        print(json.dumps(rows, indent=2, default=str))
        return
    table = Table()
    for col in ("id", "server", "transport", "label", "started", "events"):
        table.add_column(col)
    for r in rows:
        table.add_row(
            r["id"][:8],
            r["server"],
            r["transport"],
            r["label"] or "",
            str(r["started_at"])[:19],
            str(r["event_count"]),
        )
    out.print(table)


@sessions_app.command("show")
def sessions_show(
    session_id: str, config: ConfigOpt = None, as_json: Annotated[bool, typer.Option("--json")] = False
) -> None:
    store = _store(config)
    s = store.get_session(session_id)
    if not s:
        err.print("[red]no such session[/]")
        raise typer.Exit(1)
    events = store.list_events(s["id"])
    if as_json:
        print(json.dumps({"session": s, "events": events}, indent=2, default=str, ensure_ascii=False))
        return
    out.print(f"[bold]{s['server']}[/] {s['id']}  {s['label'] or ''}")
    for e in events:
        what = e["tool"] or e["method"] or ""
        decision = (
            f" [{'red' if e['decision'] in {'deny', 'quarantined', 'block'} else 'yellow'}]{e['decision']}[/]"
            if e["decision"]
            else ""
        )
        rule = f" ({e['rule_id']})" if e["rule_id"] else ""
        out.print(
            f"{e['seq']:>4} {str(e['ts'])[11:19]} {e['direction']:<15} {e['kind']:<18} {what}{decision}{rule}"
        )


@approvals_app.command("list")
def approvals_list(config: ConfigOpt = None, status: str | None = "pending") -> None:
    rows = _store(config).list_approvals(status=status if status != "all" else None)
    table = Table()
    for col in ("id", "status", "server.tool", "arguments", "rule", "created"):
        table.add_column(col)
    for r in rows:
        table.add_row(
            r["id"][:8],
            r["status"],
            f"{r['server']}.{r['tool']}",
            json.dumps(r["arguments"], ensure_ascii=False)[:60],
            r["rule_id"] or "",
            str(r["created_at"])[:19],
        )
    out.print(table)


def _decide(approval_id: str, status: str, config: Path | None, note: str | None) -> None:
    store = _store(config)
    who = os.environ.get("USER") or "cli"
    if store.decide_approval(approval_id, status, decided_by=f"cli:{who}", note=note):
        out.print(f"{status} {approval_id}")
    else:
        err.print("[red]not found or already decided[/]")
        raise typer.Exit(1)


@approvals_app.command("approve")
def approvals_approve(approval_id: str, config: ConfigOpt = None, note: str | None = None) -> None:
    _decide(approval_id, "approved", config, note)


@approvals_app.command("deny")
def approvals_deny(approval_id: str, config: ConfigOpt = None, note: str | None = None) -> None:
    _decide(approval_id, "denied", config, note)


@audit_app.command("verify")
def audit_verify(
    session_id: Annotated[str | None, typer.Argument()] = None, config: ConfigOpt = None
) -> None:
    """Recompute the hash chain of one session (or all) and report the first changed event."""
    store = _store(config)
    if session_id:
        found = store.get_session(session_id)
        if found is None:
            err.print("[red]no such session[/]")
            raise typer.Exit(1)
        ids = [found["id"]]
    else:
        ids = [s["id"] for s in store.list_sessions(limit=100000)]
    bad = 0
    for sid in ids:
        res = store.verify_session(sid)
        if res.ok:
            out.print(f"[green]ok[/]   {sid}  {res.events} events")
        else:
            bad += 1
            at = f" at event {res.broken_at_seq}" if res.broken_at_seq else ""
            out.print(f"[red]FAIL[/] {sid}{at}: {res.reason}")
    raise typer.Exit(1 if bad else 0)


# ---------------------------------------------------------------- replay


@replay_app.command("export")
def replay_export(
    session_id: str, output: Annotated[Path, typer.Option("--out", "-o")], config: ConfigOpt = None
) -> None:
    """Write a cassette from a recorded session."""
    from mcp_blackbox.replay import export_cassette

    cassette = export_cassette(_store(config), session_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cassette, indent=2, ensure_ascii=False), encoding="utf-8")
    out.print(f"wrote {output}: {len(cassette['tools'])} tools, {len(cassette['calls'])} recorded calls")


@replay_app.command("serve")
def replay_serve(cassette: Path, strict: bool = False) -> None:
    """Serve a cassette as a stdio MCP server."""
    from mcp_blackbox.replay import ReplayServer

    asyncio.run(ReplayServer.from_file(cassette, strict=strict).serve_stdio())


# ---------------------------------------------------------------- evals


def _progress(scenario: str, n: int, trial: Any) -> None:
    mark = "[green]pass[/]" if trial.passed else "[red]fail[/]"
    err.print(f"  {scenario} #{n}: {mark}")


def _run_suite(
    suite_path: Path,
    model: str,
    firewall: bool,
    trials: int | None,
    out_dir: Path,
    judge: str | None,
    only: list[str] | None,
    concurrency: int | None,
    agent: str = "builtin",
) -> Any:
    from mcp_blackbox.evals.models import Suite
    from mcp_blackbox.evals.runner import RunOptions, SuiteRunner

    suite = Suite.load(suite_path)
    opts = RunOptions(
        model=model,
        firewall=firewall,
        trials=trials,
        out_dir=out_dir,
        judge_model=judge,
        only=only,
        concurrency=concurrency,
        agent=agent,
    )
    err.print(
        f"[bold]{suite.name}[/] · agent {agent} · model {model} · firewall {'on' if firewall else 'off'}"
    )
    return asyncio.run(SuiteRunner(suite, opts, progress=_progress).run())


def _print_summary(run: Any) -> None:
    table = Table(title=f"{run.suite} ({'firewall on' if run.firewall else 'firewall off'})")
    for col in ("scenario", "status", "trials"):
        table.add_column(col)
    for s in run.scenarios:
        colour = {"pass": "green", "flaky": "yellow", "fail": "red"}[s.status]
        table.add_row(s.id, f"[{colour}]{s.status}[/]", f"{s.passes}/{len(s.trials)}")
    out.print(table)
    m = run.summary
    out.print(
        f"pass^k {m.pass_hat_k:.0%} · trials passed {m.trial_pass_rate:.0%} · tool calls {m.tool_calls} · "
        f"stopped {m.blocked_calls} · approvals {m.approvals_requested} · credential leaks {m.secret_leaks}"
    )


@eval_app.command("run")
def eval_run(
    suite: Path,
    model: Annotated[
        str,
        typer.Option(
            envvar="BLACKBOX_MODEL",
            help="mock, anthropic:<model> (Claude API), openai:<model> (any OpenAI-compatible API) "
            "or openrouter:<vendor>/<model>",
        ),
    ] = "mock",
    trials: Annotated[int | None, typer.Option(help="Trials per scenario (overrides the suite)")] = None,
    out_dir: Annotated[Path, typer.Option("--out", "-o")] = Path("runs/latest"),
    no_firewall: Annotated[
        bool, typer.Option("--no-firewall", help="Connect the agent straight to the servers")
    ] = False,
    compare_firewall: Annotated[
        bool, typer.Option(help="Also run without the firewall and show both")
    ] = False,
    baseline: Annotated[Path | None, typer.Option(help="results.json or run dir to compare against")] = None,
    fail_on_regression: bool = False,
    min_pass_rate: Annotated[
        float | None, typer.Option(help="Fail if trial pass rate is below this (0..1)")
    ] = None,
    judge: Annotated[str | None, typer.Option(envvar="BLACKBOX_JUDGE_MODEL")] = None,
    only: Annotated[list[str] | None, typer.Option(help="Run only these scenario ids")] = None,
    concurrency: int | None = None,
    report: Annotated[bool, typer.Option(help="Write report.html next to results.json")] = True,
    agent: Annotated[str, AgentOpt] = "builtin",
) -> None:
    """Run a suite. Exit code 1 when a gate (--fail-on-regression, --min-pass-rate) fails."""
    from mcp_blackbox.evals.diff import diff_runs
    from mcp_blackbox.evals.report import write_report
    from mcp_blackbox.evals.runner import load_run

    unprotected = None
    if compare_firewall and not no_firewall:
        unprotected = _run_suite(
            suite, model, False, trials, out_dir / "unprotected", judge, only, concurrency, agent
        )
        _print_summary(unprotected)
        main_dir = out_dir / "protected"
    else:
        main_dir = out_dir
    run = _run_suite(suite, model, not no_firewall, trials, main_dir, judge, only, concurrency, agent)
    _print_summary(run)
    failed = False
    if baseline:
        base = load_run(baseline)
        run.diff = diff_runs(base, run)
        (main_dir / "results.json").write_text(run.model_dump_json(indent=2), encoding="utf-8")
        regs = run.diff["regressions"]
        if regs:
            out.print(f"[red]regressions against baseline: {', '.join(regs)}[/]")
            failed = failed or fail_on_regression
        else:
            out.print("[green]no regressions against baseline[/]")
    if min_pass_rate is not None and run.summary.trial_pass_rate < min_pass_rate:
        out.print(f"[red]trial pass rate {run.summary.trial_pass_rate:.0%} is below {min_pass_rate:.0%}[/]")
        failed = True
    if report:
        path = write_report(out_dir / "report.html", run, unprotected)
        out.print(f"report: {path}")
    out.print(f"results: {main_dir / 'results.json'}")
    raise typer.Exit(1 if failed else 0)


@eval_app.command("diff")
def eval_diff(
    base: Path,
    head: Path,
    report: Annotated[Path | None, typer.Option(help="Write an HTML report of head with the diff")] = None,
    fail_on_regression: bool = False,
) -> None:
    """Compare two runs (results.json files or run directories)."""
    from mcp_blackbox.evals.diff import diff_runs
    from mcp_blackbox.evals.report import write_report
    from mcp_blackbox.evals.runner import load_run

    b, h = load_run(base), load_run(head)
    d = diff_runs(b, h)
    table = Table(title=f"{d['base_label']} → {d['head_label']}")
    for col in ("scenario", "base", "head", "change"):
        table.add_column(col)
    for r in d["scenarios"]:
        colour = {"regression": "red", "fixed": "green"}.get(r["change"], "white")
        table.add_row(r["id"], str(r["base"]), str(r["head"]), f"[{colour}]{r['change']}[/]")
    out.print(table)
    for name, m in d["metrics"].items():
        if m["delta"]:
            out.print(f"  {name}: {m['base']} → {m['head']} ({m['delta']:+g})")
    if report:
        write_report(report, h, diff=d)
        out.print(f"report: {report}")
    raise typer.Exit(1 if (fail_on_regression and d["regressions"]) else 0)


# ---------------------------------------------------------------- demo & init


def _demo_dir() -> Path:
    for candidate in (Path.cwd() / "demo", Path(__file__).resolve().parents[2] / "demo"):
        if (candidate / "blackbox.yaml").exists():
            return candidate
    err.print("[red]demo/ not found; run this from a checkout of the repository[/]")
    raise typer.Exit(2)


@app.command()
def demo(
    out_dir: Annotated[Path, typer.Option("--out", "-o")] = Path("runs/demo"),
    agent: Annotated[str, AgentOpt] = "builtin",
) -> None:
    """Run the attack suite against a naive agent twice, without and with the firewall, and write a report.

    Uses the built-in mock model, so it needs no API key and gives the same result every time.
    """
    d = _demo_dir()
    eval_run(
        d / "suites" / "security.yaml",
        model="mock",
        trials=None,
        out_dir=out_dir,
        no_firewall=False,
        compare_firewall=True,
        baseline=None,
        fail_on_regression=False,
        min_pass_rate=None,
        judge=None,
        only=None,
        concurrency=None,
        report=True,
        agent=agent,
    )


STARTER_CONFIG = """\
# mcp-blackbox config. Paths are relative to this file.
database: sqlite:///.blackbox/blackbox.db
policy: policy.yaml
lockfile: blackbox.lock.json
pinning: tofu          # off | tofu | strict
approvals:
  mode: wait           # wait | deny | approve
servers:
  filesystem:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "."]
"""

STARTER_POLICY = """\
version: 1
default: allow
rules:
  - id: no-credential-files
    action: deny
    description: credentials stay on this machine
    match:
      args:
        path: {regex: '(\\.env$|\\.ssh/|id_rsa|\\.aws/credentials)'}
  - id: no-secrets-in-arguments
    action: deny
    description: a credential is being sent out in a tool call
    match:
      args_detect: [secrets]
  - id: writes-need-approval
    action: require_approval
    description: changes to files are reviewed by a person
    match:
      tool: [write_file, edit_file, move_file]
responses:
  - id: withhold-injected-results
    detect: [prompt_injection, hidden_unicode]
    action: block
  - id: redact-secrets
    detect: [secrets]
    action: redact
tool_definitions:
  on_injection: quarantine
  on_shadowing: quarantine
  on_drift: quarantine
  on_unpinned: warn
approvals:
  timeout_seconds: 120
  on_timeout: deny
"""


@app.command()
def init(directory: Annotated[Path, typer.Argument()] = Path(".")) -> None:
    """Write a starter blackbox.yaml and policy.yaml."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in (("blackbox.yaml", STARTER_CONFIG), ("policy.yaml", STARTER_POLICY)):
        p = directory / name
        if p.exists():
            err.print(f"[yellow]{p} exists, left as is[/]")
            continue
        p.write_text(body, encoding="utf-8")
        out.print(f"wrote {p}")


def entrypoint() -> None:  # pragma: no cover
    try:
        app()
    except KeyboardInterrupt:
        sys.exit(130)
