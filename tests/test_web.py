from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mcp_blackbox.config import BlackboxConfig
from mcp_blackbox.store import Store
from mcp_blackbox.web.app import create_app


@pytest.fixture
def setup(demo_config: Path) -> tuple[TestClient, Store]:
    cfg = BlackboxConfig.load(demo_config)
    store = Store(cfg.database_url())
    return TestClient(create_app(cfg)), store


def _seed(store: Store) -> tuple[str, str]:
    sid = store.start_session("mailer", "stdio", label="web")
    store.add_event(
        sid,
        "client->server",
        "tool_call",
        tool="send_email",
        rpc_id=1,
        payload={"arguments": {"to": "partner@x.example"}},
    )
    store.add_event(sid, "proxy", "approval_requested", tool="send_email", rpc_id=1, rule_id="r")
    aid = store.create_approval(
        sid, "mailer", "send_email", {"to": "partner@x.example"}, "r", "outside email"
    )
    store.upsert_tool("weather", "get_forecast", "h", "poisoned", "new", ["injection"], True)
    return sid, aid


def test_pages_render(setup: tuple[TestClient, Store]) -> None:
    client, store = setup
    sid, _ = _seed(store)
    for path in ["/", "/sessions", f"/sessions/{sid}", "/approvals", "/tools", "/healthz"]:
        r = client.get(path)
        assert r.status_code == 200, path
    assert "partner@x.example" in client.get(f"/sessions/{sid}").text
    assert "get_forecast" in client.get("/tools").text


def test_api_and_approval_decision(setup: tuple[TestClient, Store]) -> None:
    client, store = setup
    sid, aid = _seed(store)
    assert client.get("/api/sessions").json()[0]["id"] == sid
    assert len(client.get(f"/api/sessions/{sid}/events").json()) == 2
    assert client.get(f"/api/sessions/{sid}/verify").json()["ok"] is True
    assert client.get("/api/approvals?status=pending").json()[0]["id"] == aid
    r = client.post(f"/api/approvals/{aid}", json={"decision": "approve", "by": "test"})
    assert r.status_code == 200
    assert store.get_approval(aid)["status"] == "approved"
    assert client.post(f"/api/approvals/{aid}", json={"decision": "deny"}).status_code == 409


def test_form_decision(setup: tuple[TestClient, Store]) -> None:
    client, store = setup
    _, aid = _seed(store)
    r = client.post(f"/approvals/{aid}", data={"decision": "deny"}, follow_redirects=False)
    assert r.status_code in (302, 303)
    assert store.get_approval(aid)["status"] == "denied"


def test_token_protects_everything(demo_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLACKBOX_UI_TOKEN", "s3cret-token")
    client = TestClient(create_app(BlackboxConfig.load(demo_config)))
    assert client.get("/api/approvals").status_code == 401
    assert client.get("/api/approvals", headers={"Authorization": "Bearer s3cret-token"}).status_code == 200
    assert client.get("/healthz").status_code == 200


def test_proxy_token(demo_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLACKBOX_PROXY_TOKEN", "proxy-secret")
    client = TestClient(create_app(BlackboxConfig.load(demo_config)))
    ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    assert client.post("/mcp/files", json=ping).status_code == 401
    # right token, but `files` is a stdio server, so the HTTP proxy has nothing to forward to
    r = client.post("/mcp/files", json=ping, headers={"Authorization": "Bearer proxy-secret"})
    assert r.status_code == 404
