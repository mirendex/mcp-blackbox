"""Streamable HTTP proxy: POST/GET/DELETE /mcp/{server} forwards to the configured URL.

Requests and responses go through the same Interceptor as in stdio mode. JSON
responses are rewritten whole; SSE streams are rewritten event by event. The
client's Authorization header is not forwarded unless the server config says so,
because passing a user's token through to an upstream it was not issued for is
the "token passthrough" anti-pattern from the MCP security guidance. Upstream
credentials come from the config (environment variables) instead.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from mcp_blackbox.config import BlackboxConfig
from mcp_blackbox.interceptor import Interceptor
from mcp_blackbox.runtime import build_interceptor

FORWARD_REQUEST_HEADERS = {
    "accept",
    "content-type",
    "mcp-session-id",
    "mcp-protocol-version",
    "mcp-method",
    "mcp-name",
    "last-event-id",
}
RETURN_RESPONSE_HEADERS = {"mcp-session-id", "mcp-protocol-version"}


class HttpProxy:
    def __init__(self, cfg: BlackboxConfig) -> None:
        self.cfg = cfg
        self.interceptors: dict[tuple[str, str], Interceptor] = {}
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(30, read=300))
        self.router = APIRouter()
        self.router.add_api_route("/mcp/{server}", self.post, methods=["POST"])
        self.router.add_api_route("/mcp/{server}", self.get, methods=["GET"])
        self.router.add_api_route("/mcp/{server}", self.delete, methods=["DELETE"])

    async def aclose(self) -> None:
        await self.client.aclose()

    def _server(self, name: str) -> Any:
        server = self.cfg.servers.get(name)
        if server is None or not server.url:
            raise HTTPException(404, f"no HTTP server named {name!r} in the config")
        return server

    def _interceptor(self, name: str, request: Request) -> Interceptor:
        session = request.headers.get("mcp-session-id")
        if not session:
            ua = request.headers.get("user-agent", "")
            host = request.client.host if request.client else ""
            session = "anon-" + hashlib.sha256(f"{host}|{ua}".encode()).hexdigest()[:12]
        key = (name, session)
        if key not in self.interceptors:
            ic = build_interceptor(self.cfg, name, "http", label=request.headers.get("x-blackbox-label"))
            # tools quarantined in one HTTP session stay quarantined for all sessions of the server
            for (srv, _), other in self.interceptors.items():
                if srv == name:
                    ic.quarantined = other.quarantined
                    break
            self.interceptors[key] = ic
        return self.interceptors[key]

    def _adopt_session(self, name: str, request: Request, upstream: httpx.Response, ic: Interceptor) -> None:
        """The first request (initialize) has no session id yet. Once the server assigns one,
        file the interceptor under it so the whole MCP session lands in one recorded session."""
        sid = upstream.headers.get("mcp-session-id")
        if not sid or request.headers.get("mcp-session-id"):
            return
        for key, value in list(self.interceptors.items()):
            if value is ic and key[1].startswith("anon-"):
                del self.interceptors[key]
        self.interceptors[(name, sid)] = ic

    def _upstream_headers(self, server: Any, request: Request) -> dict[str, str]:
        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() in FORWARD_REQUEST_HEADERS or k.lower().startswith("mcp-param-")
        }
        if server.forward_client_auth and "authorization" in request.headers:
            headers["authorization"] = request.headers["authorization"]
        headers.update(server.resolved_headers())
        return headers

    @staticmethod
    def _response_headers(upstream: httpx.Response) -> dict[str, str]:
        return {k: v for k, v in upstream.headers.items() if k.lower() in RETURN_RESPONSE_HEADERS}

    async def post(self, server: str, request: Request) -> Response:
        cfg = self._server(server)
        ic = self._interceptor(server, request)
        try:
            body = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(400, "body is not JSON") from exc
        batch = isinstance(body, list)
        forward: list[Any] = []
        replies: list[Any] = []
        for msg in body if batch else [body]:
            res = await ic.from_client(msg)
            forward.extend(res.forward)
            replies.extend(res.reply)
        if not forward:
            if not replies:
                return Response(status_code=202)
            return JSONResponse(replies if batch else replies[0])

        payload = forward if batch else forward[0]
        req = self.client.build_request(
            "POST", cfg.url, json=payload, headers=self._upstream_headers(cfg, request)
        )
        upstream = await self.client.send(req, stream=True)
        self._adopt_session(server, request, upstream, ic)
        ctype = upstream.headers.get("content-type", "")
        headers = self._response_headers(upstream)
        if "text/event-stream" in ctype:
            return StreamingResponse(
                self._rewrite_sse(upstream, ic, replies),
                status_code=upstream.status_code,
                media_type="text/event-stream",
                headers=headers,
            )
        raw = await upstream.aread()
        await upstream.aclose()
        if upstream.status_code in (202, 204) or not raw:
            if replies:
                return JSONResponse(replies if batch else replies[0], headers=headers)
            return Response(status_code=upstream.status_code, headers=headers)
        if "application/json" not in ctype:
            return Response(raw, status_code=upstream.status_code, media_type=ctype or None, headers=headers)
        data = json.loads(raw)
        items = data if isinstance(data, list) else [data]
        out = [m for m in (ic.from_server(x) for x in items) if m is not None] + replies
        return JSONResponse(
            out if (batch or len(out) > 1) else out[0], status_code=upstream.status_code, headers=headers
        )

    async def get(self, server: str, request: Request) -> Response:
        cfg = self._server(server)
        ic = self._interceptor(server, request)
        req = self.client.build_request("GET", cfg.url, headers=self._upstream_headers(cfg, request))
        upstream = await self.client.send(req, stream=True)
        if "text/event-stream" not in upstream.headers.get("content-type", ""):
            raw = await upstream.aread()
            await upstream.aclose()
            return Response(raw, status_code=upstream.status_code, headers=self._response_headers(upstream))
        return StreamingResponse(
            self._rewrite_sse(upstream, ic, []),
            status_code=upstream.status_code,
            media_type="text/event-stream",
            headers=self._response_headers(upstream),
        )

    async def delete(self, server: str, request: Request) -> Response:
        cfg = self._server(server)
        upstream = await self.client.delete(cfg.url, headers=self._upstream_headers(cfg, request))
        session = request.headers.get("mcp-session-id")
        ic = self.interceptors.pop((server, session), None) if session else None
        if ic:
            ic.store.end_session(ic.session_id)
        return Response(upstream.content, status_code=upstream.status_code)

    async def _rewrite_sse(
        self, upstream: httpx.Response, ic: Interceptor, replies: list[Any]
    ) -> AsyncIterator[bytes]:
        try:
            for reply in replies:
                yield _sse_event(reply, None)
            event_id: str | None = None
            data_lines: list[str] = []
            async for line in upstream.aiter_lines():
                if line == "":
                    if data_lines:
                        text = "\n".join(data_lines)
                        try:
                            msg = json.loads(text)
                        except json.JSONDecodeError:
                            yield f"data: {text}\n\n".encode()
                        else:
                            items = msg if isinstance(msg, list) else [msg]
                            out = [m for m in (ic.from_server(x) for x in items) if m is not None]
                            if out:
                                yield _sse_event(out if isinstance(msg, list) else out[0], event_id)
                    elif event_id is not None:
                        yield f"id: {event_id}\ndata: \n\n".encode()  # priming event, keep resumability
                    event_id, data_lines = None, []
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
                elif line.startswith("id:"):
                    event_id = line[3:].strip()
                elif line.startswith("retry:"):
                    yield f"{line}\n\n".encode()
        finally:
            await upstream.aclose()


def _sse_event(msg: Any, event_id: str | None) -> bytes:
    prefix = f"id: {event_id}\n" if event_id else ""
    return f"{prefix}event: message\ndata: {json.dumps(msg, ensure_ascii=False)}\n\n".encode()
