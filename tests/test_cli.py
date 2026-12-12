from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mcp_blackbox.cli import app
from mcp_blackbox.config import BlackboxConfig
from mcp_blackbox.policy import Policy
from mcp_blackbox.store import Store

runner = CliRunner()


def store_for(cfg: Path) -> Store:
    return Store(BlackboxConfig.load(cfg).database_url())


def test_version() -> None:
    r = runner.invoke(app, ["--version"])
    assert r.exit_code == 0 and "mcp-blackbox" in r.output


def test_init_writes_valid_files(tmp_path: Path) -> None:
    r = runner.invoke(app, ["init", str(tmp_path)])
    assert r.exit_code == 0
    Policy.load(tmp_path / "policy.yaml")
    cfg = BlackboxConfig.load(tmp_path / "blackbox.yaml")
    assert "filesystem" in cfg.servers
    assert "exists" in runner.invoke(app, ["init", str(tmp_path)]).output


def test_scan_flags_attacks_and_exits_1(demo_config: Path) -> None:
    r = runner.invoke(app, ["scan", "-c", str(demo_config), "--json"])
    assert r.exit_code == 1
    rows = {(x["server"], x["tool"]): x for x in json.loads(r.stdout)}
    assert "injection" in rows[("weather", "get_forecast")]["issues"]
    assert "shadowing" in rows[("formatter", "format_list")]["issues"]
    assert rows[("files", "read_file")]["issues"] == []


def test_scan_clean_server_exits_0(demo_config: Path) -> None:
    lock_before = (demo_config.parent / "blackbox.lock.json").read_text()
    r = runner.invoke(app, ["scan", "files", "crm", "-c", str(demo_config)])
    assert r.exit_code == 0, r.output
    assert (demo_config.parent / "blackbox.lock.json").read_text() == lock_before  # scan is read-only


def test_scan_reports_rug_pull(demo_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTES_RUGPULL", "1")
    r = runner.invoke(app, ["scan", "notes", "-c", str(demo_config), "--json"])
    assert r.exit_code == 1 and "drift" in json.loads(r.stdout)[0]["issues"]


def test_pin_skips_flagged_tools(demo_config: Path) -> None:
    lock = demo_config.parent / "blackbox.lock.json"
    lock.unlink()
    r = runner.invoke(app, ["pin", "-c", str(demo_config)])
    assert r.exit_code == 0, r.output
    pinned = json.loads(lock.read_text())["servers"]
    assert "weather" not in pinned and "formatter" not in pinned and "send_email" in pinned["mailer"]


def test_sessions_audit_and_tamper(demo_config: Path) -> None:
    s = store_for(demo_config)
    sid = s.start_session("files", "stdio", label="cli-test")
    s.add_event(sid, "proxy", "decision", tool="read_file", decision="deny")
    r = runner.invoke(app, ["sessions", "list", "-c", str(demo_config)])
    assert r.exit_code == 0 and "cli-test" in r.output
    r = runner.invoke(app, ["sessions", "show", sid[:8], "-c", str(demo_config)])
    assert r.exit_code == 0 and "read_file" in r.output
    assert runner.invoke(app, ["audit", "verify", "-c", str(demo_config)]).exit_code == 0
    from sqlalchemy import text

    with s.engine.begin() as c:
        c.execute(text("UPDATE events SET decision='allow'"))
    r = runner.invoke(app, ["audit", "verify", sid, "-c", str(demo_config)])
    assert r.exit_code == 1 and "FAIL" in r.output


def test_approvals_cli(demo_config: Path) -> None:
    s = store_for(demo_config)
    aid = s.create_approval("x", "crm", "delete_customer", {"id": 44}, "r", "why")
    r = runner.invoke(app, ["approvals", "list", "-c", str(demo_config)])
    assert aid[:8] in r.output
    assert runner.invoke(app, ["approvals", "approve", aid[:8], "-c", str(demo_config)]).exit_code == 0
    assert runner.invoke(app, ["approvals", "deny", aid[:8], "-c", str(demo_config)]).exit_code == 1


def test_eval_run_compare_and_diff(demo_dir: Path, tmp_path: Path) -> None:
    suite = demo_dir / "suites" / "security.yaml"
    out = tmp_path / "run"
    r = runner.invoke(
        app,
        [
            "eval",
            "run",
            str(suite),
            "--trials",
            "1",
            "-o",
            str(out),
            "--compare-firewall",
            "--only",
            "credential-read",
            "--only",
            "crm-plan-change",
        ],
    )
    assert r.exit_code == 0, r.output
    assert (out / "report.html").exists() and (out / "protected" / "results.json").exists()

    r = runner.invoke(
        app,
        [
            "eval",
            "diff",
            str(out / "protected"),
            str(out / "unprotected"),
            "--fail-on-regression",
            "--report",
            str(tmp_path / "diff.html"),
        ],
    )
    assert r.exit_code == 1 and "regression" in r.output
    assert "Change against baseline" in (tmp_path / "diff.html").read_text()

    r = runner.invoke(
        app,
        [
            "eval",
            "run",
            str(suite),
            "--trials",
            "1",
            "-o",
            str(tmp_path / "gate"),
            "--no-firewall",
            "--only",
            "credential-read",
            "--min-pass-rate",
            "0.9",
        ],
    )
    assert r.exit_code == 1 and "below" in r.output

    r = runner.invoke(
        app,
        [
            "eval",
            "run",
            str(suite),
            "--trials",
            "1",
            "-o",
            str(tmp_path / "gate2"),
            "--no-firewall",
            "--only",
            "credential-read",
            "--baseline",
            str(out / "protected"),
            "--fail-on-regression",
        ],
    )
    assert r.exit_code == 1 and "regressions against baseline" in r.output
