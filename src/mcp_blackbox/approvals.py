"""Human approval of risky tool calls.

The proxy writes a pending approval to the database and waits. Anyone with the
web UI or the CLI can approve or deny it. Nothing is approved by silence: when
the timeout passes, the policy's `on_timeout` applies (deny by default).
"""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass
from typing import Any

from mcp_blackbox.policy import ApprovalSettings
from mcp_blackbox.store import Store


@dataclass
class ApprovalOutcome:
    approval_id: str
    status: str  # approved, denied, expired
    approved: bool
    decided_by: str | None


async def request_approval(
    store: Store,
    *,
    session_id: str,
    server: str,
    tool: str,
    arguments: Any,
    rule_id: str | None,
    reason: str,
    mode: str,
    settings: ApprovalSettings,
    poll_interval: float = 0.25,
) -> ApprovalOutcome:
    approval_id = store.create_approval(session_id, server, tool, arguments, rule_id, reason)
    if mode in {"approve", "deny"}:
        status = "approved" if mode == "approve" else "denied"
        store.decide_approval(approval_id, status, decided_by=f"auto:{mode}")
        return ApprovalOutcome(approval_id, status, status == "approved", f"auto:{mode}")

    print(
        f"[mcp-blackbox] approval needed for {server}.{tool} (id {approval_id[:8]}). "
        f"Approve in the web UI or run: blackbox approvals approve {approval_id[:8]}",
        file=sys.stderr,
        flush=True,
    )
    deadline = time.monotonic() + settings.timeout_seconds
    while time.monotonic() < deadline:
        row = store.get_approval(approval_id)
        if row and row["status"] != "pending":
            return ApprovalOutcome(approval_id, row["status"], row["status"] == "approved", row["decided_by"])
        await asyncio.sleep(poll_interval)
    if not store.decide_approval(approval_id, "expired", decided_by="timeout"):
        row = store.get_approval(approval_id)  # decided in the last moment
        if row and row["status"] != "pending":
            return ApprovalOutcome(approval_id, row["status"], row["status"] == "approved", row["decided_by"])
    return ApprovalOutcome(approval_id, "expired", settings.on_timeout == "allow", "timeout")
