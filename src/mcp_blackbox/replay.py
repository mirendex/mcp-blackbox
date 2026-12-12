"""Record once, replay offline.

`export_cassette` turns a recorded session into a cassette: the server's
initialize result, the tools it advertised and every tool call with its result.
`ReplayServer` speaks MCP over stdio and answers from a cassette, so an eval
suite can run in CI against a frozen copy of a real server: no network, no
credentials, same answers every time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from mcp_blackbox import jsonrpc
from mcp_blackbox.pinning import canonical_json
from mcp_blackbox.store import Store

CASSETTE_VERSION = 1


def export_cassette(store: Store, session_id: str) -> dict[str, Any]:
    session = store.get_session(session_id)
    if session is None:
        raise KeyError(f"no session {session_id!r}")
    events = store.list_events(session["id"])
    init: dict[str, Any] | None = None
    tools: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    args_by_rpc: dict[str, Any] = {}
    for ev in events:
        if ev["kind"] == "response" and ev["method"] == "initialize" and isinstance(ev["payload"], dict):
            init = ev["payload"]
        elif ev["kind"] == "tools_list" and ev["payload"]:
            tools = list(ev["payload"].get("advertised") or [])
        elif ev["kind"] == "tool_call":
            args_by_rpc[str(ev["rpc_id"])] = (ev["payload"] or {}).get("arguments") or {}
        elif ev["kind"] == "tool_result" and ev["payload"]:
            payload = ev["payload"]
            entry: dict[str, Any] = {"tool": ev["tool"], "arguments": args_by_rpc.get(str(ev["rpc_id"]), {})}
            if "error" in payload:
                entry["error"] = payload["error"]
            else:
                entry["result"] = payload.get("result")
            calls.append(entry)
    return {
        "version": CASSETTE_VERSION,
        "server": session["server"],
        "recorded_from": session["id"],
        "initialize": init
        or {"capabilities": {"tools": {}}, "serverInfo": {"name": session["server"], "version": "replay"}},
        "tools": tools,
        "calls": calls,
    }


class ReplayServer:
    """Answers MCP requests from a cassette.

    Matching: exact tool name and arguments first; if that fails, the next
    unused recording of the same tool (strict=False), else an error result.
    """

    def __init__(self, cassette: dict[str, Any], strict: bool = False) -> None:
        if cassette.get("version") != CASSETTE_VERSION:
            raise ValueError("unsupported cassette version")
        self.cassette = cassette
        self.strict = strict
        self.used: set[int] = set()

    @classmethod
    def from_file(cls, path: str | Path, strict: bool = False) -> ReplayServer:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), strict=strict)

    def _find(self, tool: str, args: Any) -> dict[str, Any] | None:
        key = canonical_json(args or {})
        calls = self.cassette["calls"]
        for c in calls:
            if c["tool"] == tool and canonical_json(c.get("arguments") or {}) == key:
                return c
        if self.strict:
            return None
        for i, c in enumerate(calls):
            if c["tool"] == tool and i not in self.used:
                self.used.add(i)
                return c
        return None

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        if not jsonrpc.is_request(msg):
            return None
        method, rid, params = msg["method"], msg["id"], msg.get("params") or {}
        if method == "initialize":
            result = dict(self.cassette["initialize"])
            result["protocolVersion"] = params.get("protocolVersion") or result.get("protocolVersion")
            return {"jsonrpc": "2.0", "id": rid, "result": result}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rid, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"tools": self.cassette["tools"]}}
        if method == "tools/call":
            hit = self._find(str(params.get("name")), params.get("arguments"))
            if hit is None:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": f"replay: no recording for {params.get('name')} with these arguments",
                            }
                        ],
                        "isError": True,
                    },
                }
            if "error" in hit:
                return {"jsonrpc": "2.0", "id": rid, "error": hit["error"]}
            return {"jsonrpc": "2.0", "id": rid, "result": hit["result"]}
        return jsonrpc.error_response(rid, -32601, f"method not found: {method}")

    async def serve_stdio(self) -> None:
        from mcp_blackbox.proxy_stdio import _stdin_reader

        reader = await _stdin_reader()
        out = sys.stdout.buffer
        while True:
            line = await reader.readline()
            if not line:
                return
            try:
                frame = jsonrpc.parse_line(line)
            except ValueError:
                continue
            msgs = frame if isinstance(frame, list) else [frame]
            for m in msgs:
                if isinstance(m, dict):
                    reply = self.handle(m)
                    if reply is not None:
                        out.write((jsonrpc.dump(reply) + "\n").encode("utf-8"))
                        out.flush()
