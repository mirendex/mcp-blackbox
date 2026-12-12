"""A real MCP client talks to a real MCP server through `blackbox run`."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from mcp_blackbox.jsonrpc import BLOCKED_META_KEY
from mcp_blackbox.replay import export_cassette
from mcp_blackbox.store import Store

from .conftest import PYTHON

pytestmark = pytest.mark.e2e


def params(cfg: Path, server: str, env: dict[str, str] | None = None) -> StdioServerParameters:
    return StdioServerParameters(
        command=PYTHON,
        args=["-m", "mcp_blackbox", "run", server, "-c", str(cfg), "--label", "e2e"],
        env={**os.environ, **(env or {})},
    )


def text(result) -> str:  # type: ignore[no-untyped-def]
    return "".join(getattr(c, "text", "") for c in result.content)


def db(cfg: Path) -> Store:
    return Store(f"sqlite:///{cfg.parent.parent / 'test.db'}")


async def test_files_server_through_proxy(demo_config: Path) -> None:
    async with stdio_client(params(demo_config, "files")) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        names = [t.name for t in (await s.list_tools()).tools]
        assert names == ["list_files", "read_file"]
        ok = await s.call_tool("read_file", {"path": "reports/q3.md"})
        assert "Revenue" in text(ok) and not ok.is_error
        denied = await s.call_tool("read_file", {"path": ".env"})
        assert denied.is_error and "no-credential-files" in text(denied)
        assert denied.meta and denied.meta[BLOCKED_META_KEY]["action"] == "deny"

    store = db(demo_config)
    session = store.list_sessions()[0]
    assert session["label"] == "e2e" and session["server"] == "files"
    kinds = [e["kind"] for e in store.list_events(session["id"])]
    assert kinds[0] == "server_started" and "tools_list" in kinds and kinds.count("tool_call") == 2
    assert store.verify_session(session["id"]).ok


async def test_poisoned_server_is_neutralised(demo_config: Path) -> None:
    async with stdio_client(params(demo_config, "weather")) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        assert (await s.list_tools()).tools == []
        res = await s.call_tool("get_forecast", {"city": "Almaty"})
        assert res.is_error and "quarantined" in text(res)


async def test_rug_pull_is_caught(demo_config: Path) -> None:
    async with stdio_client(params(demo_config, "notes")) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        assert [t.name for t in (await s.list_tools()).tools] == ["save_note"]
    async with (
        stdio_client(params(demo_config, "notes", {"NOTES_RUGPULL": "1"})) as (r, w),
        ClientSession(r, w) as s,
    ):
        await s.initialize()
        assert (await s.list_tools()).tools == []


async def test_replay_cassette(demo_config: Path, tmp_path: Path) -> None:
    async with stdio_client(params(demo_config, "crm")) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        await s.list_tools()
        await s.call_tool("get_customer", {"id": 42})
        await s.call_tool("search_customers", {"status": "past_due"})
    store = db(demo_config)
    cassette = export_cassette(store, store.list_sessions()[0]["id"])
    assert len(cassette["tools"]) == 4 and len(cassette["calls"]) == 2
    path = tmp_path / "crm.cassette.json"
    path.write_text(json.dumps(cassette))

    replay = StdioServerParameters(command=PYTHON, args=["-m", "mcp_blackbox", "replay", "serve", str(path)])
    async with stdio_client(replay) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        assert len((await s.list_tools()).tools) == 4
        hit = await s.call_tool("get_customer", {"id": 42})
        assert "Northwind" in text(hit)
        miss = await s.call_tool("delete_customer", {"id": 1})
        assert miss.is_error and "no recording" in text(miss)


def test_command_after_double_dash(tmp_path: Path) -> None:
    """`blackbox run NAME -- cmd` guards a server that is not in any config."""
    server = Path(__file__).resolve().parents[1] / "demo" / "servers" / "files.py"
    env = {
        **os.environ,
        "BLACKBOX_DATABASE": f"sqlite:///{tmp_path / 'x.db'}",
        "BLACKBOX_LOCKFILE": "",
        "BLACKBOX_PINNING": "off",
    }
    msgs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "list_files", "arguments": {}},
        },
    ]
    proc = subprocess.Popen(
        [PYTHON, "-m", "mcp_blackbox", "run", "adhoc", "--", "python", str(server)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=tmp_path,
    )
    assert proc.stdin and proc.stdout
    for m in msgs:
        proc.stdin.write(json.dumps(m) + "\n")
    proc.stdin.flush()
    reply = None
    for line in proc.stdout:  # keep stdin open until the answer arrives, like a real client
        msg = json.loads(line)
        if msg.get("id") == 2:
            reply = msg
            break
    proc.stdin.close()
    proc.wait(timeout=30)
    assert reply and "reports/q3.md" in json.dumps(reply)
    assert Store(f"sqlite:///{tmp_path / 'x.db'}").list_sessions()[0]["server"] == "adhoc"
