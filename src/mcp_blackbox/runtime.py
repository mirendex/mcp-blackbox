"""Builds an Interceptor for one guarded server from the config."""

from __future__ import annotations

from mcp_blackbox import otel
from mcp_blackbox.config import BlackboxConfig
from mcp_blackbox.interceptor import Interceptor
from mcp_blackbox.pinning import Lockfile
from mcp_blackbox.store import Store

_stores: dict[str, Store] = {}


def get_store(url: str) -> Store:
    if url not in _stores:
        _stores[url] = Store(url)
    return _stores[url]


def build_interceptor(
    cfg: BlackboxConfig, server: str, transport: str, label: str | None = None, session_id: str | None = None
) -> Interceptor:
    otel.setup(cfg.otel)
    store = get_store(cfg.database_url())
    lock_path = cfg.lockfile_path()
    lockfile = Lockfile(lock_path) if (lock_path and cfg.pinning != "off") else None
    sid = store.start_session(
        server,
        transport,
        label=label,
        session_id=session_id,
        meta={"policy": cfg.policy, "pinning": cfg.pinning, "approvals": cfg.approvals.mode},
    )
    return Interceptor(
        server,
        store,
        cfg.load_policy(),
        session_id=sid,
        lockfile=lockfile,
        pinning=cfg.pinning,
        approval_mode=cfg.approvals.mode,
    )
