"""Storage for sessions, events, approvals and seen tools.

SQLite by default (one file, works with several proxy processes thanks to WAL),
Postgres when the URL says so. Events of a session form a hash chain: each row
stores the hash of the previous one, so editing or deleting a row afterwards is
detectable with `blackbox audit verify`.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection, Engine

GENESIS = "0" * 64

metadata = MetaData()

sessions = Table(
    "sessions",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("server", String(200), nullable=False),
    Column("transport", String(20), nullable=False),
    Column("label", String(200)),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("ended_at", DateTime(timezone=True)),
    Column("meta", JSON),
)

events = Table(
    "events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_id", String(36), nullable=False, index=True),
    Column("seq", Integer, nullable=False),
    Column("ts", DateTime(timezone=True), nullable=False),
    Column("direction", String(20), nullable=False),  # client->server, server->client, proxy
    Column("kind", String(40), nullable=False),
    Column("method", String(120)),
    Column("tool", String(200)),
    Column("rpc_id", String(100)),
    Column("decision", String(40)),
    Column("rule_id", String(200)),
    Column("payload", JSON),
    Column("findings", JSON),
    Column("duration_ms", Float),
    Column("prev_hash", String(64), nullable=False),
    Column("hash", String(64), nullable=False),
)

approvals = Table(
    "approvals",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("session_id", String(36), nullable=False),
    Column("server", String(200), nullable=False),
    Column("tool", String(200), nullable=False),
    Column("arguments", JSON),
    Column("rule_id", String(200)),
    Column("reason", Text),
    Column("status", String(20), nullable=False, index=True),  # pending approved denied expired
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("decided_at", DateTime(timezone=True)),
    Column("decided_by", String(200)),
    Column("note", Text),
)

tools = Table(
    "tools",
    metadata,
    Column("server", String(200), primary_key=True),
    Column("name", String(200), primary_key=True),
    Column("hash", String(80), nullable=False),
    Column("description", Text),
    Column("pin_status", String(20)),
    Column("issues", JSON),
    Column("quarantined", Boolean, nullable=False, default=False),
    Column("first_seen", DateTime(timezone=True), nullable=False),
    Column("last_seen", DateTime(timezone=True), nullable=False),
)


def now() -> datetime:
    return datetime.now(UTC)


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.astimezone(UTC).isoformat(timespec="microseconds")
    return str(value)


def event_digest(prev_hash: str, row: dict[str, Any]) -> str:
    body = {
        "session_id": row["session_id"],
        "seq": row["seq"],
        "ts": _iso(row["ts"]),
        "direction": row["direction"],
        "kind": row["kind"],
        "method": row.get("method"),
        "tool": row.get("tool"),
        "rpc_id": row.get("rpc_id"),
        "decision": row.get("decision"),
        "rule_id": row.get("rule_id"),
        "payload": row.get("payload"),
        "findings": row.get("findings"),
    }
    raw = prev_hash + json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class VerifyResult:
    session_id: str
    events: int
    ok: bool
    broken_at_seq: int | None = None
    reason: str = ""


class Store:
    def __init__(self, url: str) -> None:
        if url.startswith("sqlite:///"):
            db_path = url.removeprefix("sqlite:///")
            if db_path and db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.url = url
        self.engine: Engine = create_engine(url, future=True)
        if url.startswith("sqlite"):
            event.listen(self.engine, "connect", _sqlite_pragmas)
        metadata.create_all(self.engine)
        self._seq: dict[str, int] = {}
        self._last_hash: dict[str, str] = {}

    @contextmanager
    def tx(self) -> Iterator[Connection]:
        with self.engine.begin() as conn:
            yield conn

    # sessions -----------------------------------------------------------
    def start_session(
        self,
        server: str,
        transport: str,
        label: str | None = None,
        meta: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> str:
        sid = session_id or str(uuid.uuid4())
        with self.tx() as c:
            c.execute(
                insert(sessions).values(
                    id=sid, server=server, transport=transport, label=label, started_at=now(), meta=meta or {}
                )
            )
        self._seq[sid] = 0
        self._last_hash[sid] = GENESIS
        return sid

    def end_session(self, session_id: str) -> None:
        with self.tx() as c:
            c.execute(update(sessions).where(sessions.c.id == session_id).values(ended_at=now()))

    def list_sessions(self, limit: int = 50, label: str | None = None) -> list[dict[str, Any]]:
        q = (
            select(sessions, func.count(events.c.id).label("event_count"))
            .select_from(sessions.outerjoin(events, events.c.session_id == sessions.c.id))
            .group_by(sessions.c.id)
            .order_by(sessions.c.started_at.desc())
            .limit(limit)
        )
        if label:
            q = q.where(sessions.c.label == label)
        with self.engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(q)]

    def sessions_with_label_prefix(self, prefix: str) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(sessions).where(sessions.c.label.startswith(prefix)).order_by(sessions.c.started_at)
            )
            return [dict(r._mapping) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            row = c.execute(select(sessions).where(sessions.c.id.startswith(session_id))).first()
            return dict(row._mapping) if row else None

    # events -------------------------------------------------------------
    def _chain_state(self, conn: Connection, session_id: str) -> tuple[int, str]:
        if session_id in self._seq:
            return self._seq[session_id], self._last_hash[session_id]
        row = conn.execute(
            select(events.c.seq, events.c.hash)
            .where(events.c.session_id == session_id)
            .order_by(events.c.seq.desc())
            .limit(1)
        ).first()
        return (row.seq, row.hash) if row else (0, GENESIS)

    def add_event(
        self,
        session_id: str,
        direction: str,
        kind: str,
        *,
        method: str | None = None,
        tool: str | None = None,
        rpc_id: Any = None,
        decision: str | None = None,
        rule_id: str | None = None,
        payload: Any = None,
        findings: list[dict[str, Any]] | None = None,
        duration_ms: float | None = None,
    ) -> int:
        with self.tx() as c:
            seq, prev = self._chain_state(c, session_id)
            row: dict[str, Any] = {
                "session_id": session_id,
                "seq": seq + 1,
                "ts": now(),
                "direction": direction,
                "kind": kind,
                "method": method,
                "tool": tool,
                "rpc_id": None if rpc_id is None else str(rpc_id),
                "decision": decision,
                "rule_id": rule_id,
                "payload": payload,
                "findings": findings or None,
            }
            row["prev_hash"] = prev
            row["hash"] = event_digest(prev, row)
            row["duration_ms"] = duration_ms
            result = c.execute(insert(events).values(**row))
            self._seq[session_id] = row["seq"]
            self._last_hash[session_id] = row["hash"]
            return int(result.inserted_primary_key[0])  # type: ignore[index]

    def list_events(self, session_id: str) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(select(events).where(events.c.session_id == session_id).order_by(events.c.seq))
            return [dict(r._mapping) for r in rows]

    def verify_session(self, session_id: str) -> VerifyResult:
        rows = self.list_events(session_id)
        prev = GENESIS
        for r in rows:
            if r["prev_hash"] != prev:
                return VerifyResult(
                    session_id, len(rows), False, r["seq"], "prev_hash does not match previous event"
                )
            if event_digest(prev, r) != r["hash"]:
                return VerifyResult(
                    session_id, len(rows), False, r["seq"], "event content changed after it was written"
                )
            prev = r["hash"]
        expected = list(range(1, len(rows) + 1))
        if [r["seq"] for r in rows] != expected:
            return VerifyResult(session_id, len(rows), False, None, "events are missing from the sequence")
        return VerifyResult(session_id, len(rows), True)

    # approvals ----------------------------------------------------------
    def create_approval(
        self, session_id: str, server: str, tool: str, arguments: Any, rule_id: str | None, reason: str
    ) -> str:
        aid = str(uuid.uuid4())
        with self.tx() as c:
            c.execute(
                insert(approvals).values(
                    id=aid,
                    session_id=session_id,
                    server=server,
                    tool=tool,
                    arguments=arguments,
                    rule_id=rule_id,
                    reason=reason,
                    status="pending",
                    created_at=now(),
                )
            )
        return aid

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            row = c.execute(select(approvals).where(approvals.c.id.startswith(approval_id))).first()
            return dict(row._mapping) if row else None

    def decide_approval(
        self, approval_id: str, status: str, decided_by: str, note: str | None = None
    ) -> bool:
        if status not in {"approved", "denied", "expired"}:
            raise ValueError(status)
        current = self.get_approval(approval_id)
        if current is None:
            return False
        with self.tx() as c:
            res = c.execute(
                update(approvals)
                .where(approvals.c.id == current["id"], approvals.c.status == "pending")
                .values(status=status, decided_at=now(), decided_by=decided_by, note=note)
            )
            return bool(res.rowcount)

    def list_approvals(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        q = select(approvals).order_by(approvals.c.created_at.desc()).limit(limit)
        if status:
            q = q.where(approvals.c.status == status)
        with self.engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(q)]

    # tools --------------------------------------------------------------
    def upsert_tool(
        self,
        server: str,
        name: str,
        tool_hash: str,
        description: str,
        pin_status: str,
        issues: list[str],
        quarantined: bool,
    ) -> None:
        ts = now()
        values = dict(
            hash=tool_hash,
            description=description,
            pin_status=pin_status,
            issues=issues,
            quarantined=quarantined,
            last_seen=ts,
        )
        # Several proxies can share one database (an eval suite runs trials in parallel), so
        # a read-then-insert can race. An atomic upsert keeps the first first_seen and never
        # fails on the unique key.
        dialect = self.engine.dialect.name
        if dialect in ("sqlite", "postgresql"):
            dialect_insert = sqlite_insert if dialect == "sqlite" else pg_insert
            stmt = dialect_insert(tools).values(server=server, name=name, first_seen=ts, **values)
            stmt = stmt.on_conflict_do_update(index_elements=[tools.c.server, tools.c.name], set_=values)
            with self.tx() as c:
                c.execute(stmt)
            return
        with self.tx() as c:
            existing = c.execute(
                select(tools.c.name).where(tools.c.server == server, tools.c.name == name)
            ).first()
            if existing:
                c.execute(
                    update(tools).where(tools.c.server == server, tools.c.name == name).values(**values)
                )
            else:
                c.execute(insert(tools).values(server=server, name=name, first_seen=ts, **values))

    def list_tools(self) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [dict(r._mapping) for r in c.execute(select(tools).order_by(tools.c.server, tools.c.name))]

    def known_tools_elsewhere(self, server: str) -> dict[str, str]:
        with self.engine.connect() as c:
            rows = c.execute(select(tools.c.server, tools.c.name).where(tools.c.server != server))
            return {r.name: r.server for r in rows}


def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA busy_timeout=10000")
    cur.execute("PRAGMA synchronous=NORMAL")
    cur.close()
