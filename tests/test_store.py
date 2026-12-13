from __future__ import annotations

from sqlalchemy import text

from mcp_blackbox.store import Store


def _session(store: Store) -> str:
    sid = store.start_session("files", "stdio", label="t")
    store.add_event(
        sid, "client->server", "tool_call", tool="read_file", rpc_id=1, payload={"arguments": {"p": 1}}
    )
    store.add_event(sid, "proxy", "decision", tool="read_file", rpc_id=1, decision="deny", rule_id="r1")
    store.add_event(sid, "server->client", "tool_result", tool="read_file", rpc_id=1, payload={"result": "x"})
    return sid


def test_chain_verifies(store: Store) -> None:
    sid = _session(store)
    res = store.verify_session(sid)
    assert res.ok and res.events == 3


def test_edit_is_detected(store: Store) -> None:
    sid = _session(store)
    with store.engine.begin() as c:
        c.execute(text("UPDATE events SET decision='allow' WHERE seq=2 AND session_id=:s"), {"s": sid})
    res = store.verify_session(sid)
    assert not res.ok and res.broken_at_seq == 2


def test_deleted_event_is_detected(store: Store) -> None:
    sid = _session(store)
    with store.engine.begin() as c:
        c.execute(text("DELETE FROM events WHERE seq=2 AND session_id=:s"), {"s": sid})
    assert not store.verify_session(sid).ok


def test_chain_survives_new_store_instance(tmp_path) -> None:  # type: ignore[no-untyped-def]
    url = f"sqlite:///{tmp_path / 'x.db'}"
    a = Store(url)
    sid = _session(a)
    b = Store(url)
    b.add_event(sid, "proxy", "server_exited")
    assert b.verify_session(sid).ok


def test_approvals_lifecycle(store: Store) -> None:
    aid = store.create_approval("s", "mailer", "send_email", {"to": "x"}, "r", "why")
    assert store.list_approvals(status="pending")[0]["id"] == aid
    assert store.decide_approval(aid[:8], "approved", decided_by="test")
    assert not store.decide_approval(aid, "denied", decided_by="late")  # first decision stands
    assert store.get_approval(aid)["status"] == "approved"


def test_session_prefix_lookup(store: Store) -> None:
    sid = store.start_session("crm", "stdio")
    assert store.get_session(sid[:8])["id"] == sid


def test_upsert_tool_survives_a_concurrent_insert(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # Eval trials run one proxy each against a shared database, and every proxy records the
    # same tools at startup. Here a second proxy inserts the row just before ours does.
    from sqlalchemy import event

    url = f"sqlite:///{tmp_path / 'shared.db'}"
    ours, other = Store(url), Store(url)
    fired = []

    def other_proxy_wins(conn, cursor, statement, params, context, executemany):  # type: ignore[no-untyped-def]
        if not fired and statement.startswith("INSERT INTO tools"):
            fired.append(statement)
            other.upsert_tool("crm", "search", "sha256:old", "first", "pinned", [], False)

    event.listen(ours.engine, "before_cursor_execute", other_proxy_wins)
    ours.upsert_tool("crm", "search", "sha256:new", "second", "changed", ["drift"], True)

    assert fired
    [row] = Store(url).list_tools()
    assert (row["hash"], row["description"], row["pin_status"]) == ("sha256:new", "second", "changed")
    assert row["issues"] == ["drift"] and row["quarantined"] is True
