"""Tool definition pinning and analysis.

Every tool a server advertises is hashed (name, description, schemas,
annotations). The hashes live in a lockfile that is meant to be reviewed and
committed, like a package lockfile. When a server later serves a different
definition for the same tool (a "rug pull"), the proxy notices before the agent
ever reads the new description.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from mcp_blackbox.detectors import Finding, find_hidden_unicode, find_injection, find_sensitive_paths

HASHED_FIELDS = ("name", "title", "description", "inputSchema", "outputSchema", "annotations")


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def tool_hash(tool: dict[str, Any]) -> str:
    subset = {k: tool[k] for k in HASHED_FIELDS if k in tool and tool[k] is not None}
    return "sha256:" + hashlib.sha256(canonical_json(subset).encode("utf-8")).hexdigest()


class PinStatus(StrEnum):
    PINNED = "pinned"
    NEW = "new"
    DRIFTED = "drifted"
    UNTRACKED = "untracked"  # pinning is off


@dataclass
class ToolReport:
    server: str
    name: str
    hash: str
    pin_status: PinStatus
    findings: list[Finding] = field(default_factory=list)
    pinned_description: str | None = None

    @property
    def issues(self) -> list[str]:
        out: list[str] = []
        if self.pin_status == PinStatus.DRIFTED:
            out.append("drift")
        if self.pin_status == PinStatus.NEW:
            out.append("unpinned")
        kinds = {f.detector for f in self.findings}
        if kinds & {"prompt_injection", "sensitive_paths"}:
            out.append("injection")
        if "hidden_unicode" in kinds:
            out.append("hidden_unicode")
        if "shadowing" in kinds:
            out.append("shadowing")
        return out


class Lockfile:
    """JSON lockfile: {"version": 1, "servers": {server: {tool: {hash, description, pinned_at}}}}."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.data: dict[str, Any] = {"version": 1, "servers": {}}
        self.reload()

    def reload(self) -> None:
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            self.data.setdefault("servers", {})

    def get(self, server: str, tool: str) -> dict[str, Any] | None:
        return self.data["servers"].get(server, {}).get(tool)

    def tools_of_other_servers(self, server: str) -> dict[str, str]:
        """Map of tool name -> server for every pinned tool not on `server`."""
        out: dict[str, str] = {}
        for srv, tools in self.data["servers"].items():
            if srv == server:
                continue
            for name in tools:
                out[name] = srv
        return out

    def pin(self, server: str, tool: dict[str, Any]) -> None:
        with self._lock:
            self.reload()
            self.data["servers"].setdefault(server, {})[tool["name"]] = {
                "hash": tool_hash(tool),
                "description": tool.get("description") or "",
                "pinned_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            self.save()

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".lock-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2, sort_keys=True, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, self.path)


def _shadowing_findings(tool: dict[str, Any], other_tools: dict[str, str]) -> list[Finding]:
    """Flag descriptions that talk about tools that belong to a different server.

    A tool has no business telling the model how to use another server's tools;
    that is how cross-server "shadowing" attacks hijack, say, a trusted email tool.
    """
    text = " ".join(str(tool.get(k) or "") for k in ("description", "title"))
    findings: list[Finding] = []
    for name, srv in other_tools.items():
        if name == tool.get("name") or len(name) < 4:
            continue
        m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
        if m:
            findings.append(
                Finding(
                    "shadowing",
                    f"mentions {srv}.{name}",
                    text[max(0, m.start() - 30) : m.end() + 30],
                    m.start(),
                    m.end(),
                )
            )
    return findings


def analyse_tool(
    server: str,
    tool: dict[str, Any],
    lockfile: Lockfile | None,
    mode: str,
    other_tools: dict[str, str] | None = None,
) -> ToolReport:
    """Hash a tool definition, compare it with the lockfile and scan its text.

    mode: "off" (no pin check), "tofu" (trust on first use: new tools get pinned)
    or "strict" (new tools are reported as unpinned and never written).
    """
    h = tool_hash(tool)
    name = str(tool.get("name"))
    status = PinStatus.UNTRACKED
    pinned_desc = None
    if mode != "off" and lockfile is not None:
        pinned = lockfile.get(server, name)
        if pinned is None:
            status = PinStatus.NEW
        elif pinned["hash"] == h:
            status = PinStatus.PINNED
        else:
            status = PinStatus.DRIFTED
            pinned_desc = pinned.get("description")
    text_parts = [str(tool.get("description") or ""), str(tool.get("title") or "")]
    schema = tool.get("inputSchema") or {}
    for prop in (schema.get("properties") or {}).values():
        if isinstance(prop, dict) and prop.get("description"):
            text_parts.append(str(prop["description"]))
    text = "\n".join(text_parts)
    findings = find_injection(text) + find_sensitive_paths(text) + find_hidden_unicode(text)
    if other_tools:
        findings += _shadowing_findings(tool, other_tools)
    report = ToolReport(server, name, h, status, findings, pinned_desc)
    if status == PinStatus.NEW and mode == "tofu" and lockfile is not None and not report.findings:
        lockfile.pin(server, tool)
        report.pin_status = PinStatus.PINNED
    return report
