"""Small helpers for JSON-RPC 2.0 messages as used by MCP.

The proxy works on raw JSON-RPC instead of SDK types on purpose: it has to pass
through messages from any protocol revision (2025-11-25, 2026-07-28 and whatever
comes next) without understanding all of them.
"""

from __future__ import annotations

import json
from typing import Any

Message = dict[str, Any]

BLOCKED_META_KEY = "io.mcp-blackbox/decision"


def is_request(msg: Message) -> bool:
    return "method" in msg and "id" in msg


def is_notification(msg: Message) -> bool:
    return "method" in msg and "id" not in msg


def is_response(msg: Message) -> bool:
    return "method" not in msg and "id" in msg and ("result" in msg or "error" in msg)


def parse_line(line: str | bytes) -> Message | list[Message] | None:
    """Parse one newline-delimited JSON-RPC frame. Returns None for blank lines."""
    text = line.decode("utf-8") if isinstance(line, bytes) else line
    text = text.strip()
    if not text:
        return None
    data = json.loads(text)
    if not isinstance(data, dict | list):
        raise ValueError("JSON-RPC frame must be an object or a batch array")
    return data


def dump(msg: Message | list[Message]) -> str:
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":"))


def tool_error_result(request_id: Any, text: str, decision: dict[str, Any]) -> Message:
    """A tools/call result that tells the agent the call did not run.

    A tool result with isError=true (instead of a JSON-RPC error) lets the model
    read the reason and continue, which is what the MCP spec recommends for
    tool-level failures.
    """
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {
            "content": [{"type": "text", "text": text}],
            "isError": True,
            "_meta": {BLOCKED_META_KEY: decision},
        },
    }


def error_response(request_id: Any, code: int, message: str) -> Message:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def result_text(result: dict[str, Any]) -> str:
    """Concatenate the text parts of a tools/call result."""
    parts: list[str] = []
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
        elif isinstance(item, dict) and item.get("type") == "resource":
            res = item.get("resource") or {}
            if "text" in res:
                parts.append(str(res["text"]))
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts)
