"""Web UI and HTTP endpoints: sessions, approval queue, tool registry, MCP HTTP proxy."""

from __future__ import annotations

import hmac
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from mcp_blackbox import __version__
from mcp_blackbox.config import BlackboxConfig
from mcp_blackbox.proxy_http import HttpProxy
from mcp_blackbox.runtime import get_store

HERE = Path(__file__).parent


def _fmt_time(value: Any) -> str:
    if not isinstance(value, datetime):
        return str(value or "")
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")


def _pretty(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


class DecisionIn(BaseModel):
    decision: str
    note: str | None = None
    by: str = "api"


def create_app(cfg: BlackboxConfig) -> FastAPI:
    store = get_store(cfg.database_url())
    proxy = HttpProxy(cfg)
    token = os.environ.get("BLACKBOX_UI_TOKEN")
    proxy_token = os.environ.get("BLACKBOX_PROXY_TOKEN")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await proxy.aclose()

    app = FastAPI(title="mcp-blackbox", version=__version__, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["t"] = _fmt_time
    templates.env.filters["pretty"] = _pretty
    app.include_router(proxy.router)

    @app.middleware("http")
    async def auth(request: Request, call_next: Any) -> Response:
        path = request.url.path
        if path.startswith("/mcp/"):
            # MCP clients authenticate to the proxy with their own token. It is checked here and
            # never forwarded upstream (see proxy_http).
            if proxy_token:
                given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
                if not hmac.compare_digest(given, proxy_token):
                    return JSONResponse({"detail": "proxy token required"}, status_code=401)
            return await call_next(request)
        if not token or path.startswith(("/static/", "/healthz")):
            return await call_next(request)
        supplied = (
            request.cookies.get("bb_token")
            or request.query_params.get("token")
            or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        )
        if not supplied or not hmac.compare_digest(supplied, token):
            return JSONResponse({"detail": "token required"}, status_code=401)
        response: Response = await call_next(request)
        if request.query_params.get("token"):
            response.set_cookie("bb_token", token, httponly=True, samesite="strict")
        return response

    def render(request: Request, name: str, **ctx: Any) -> HTMLResponse:
        pending = len(store.list_approvals("pending"))
        return templates.TemplateResponse(
            request, name, {"pending_count": pending, "version": __version__, **ctx}
        )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        tools = store.list_tools()
        return render(
            request,
            "index.html",
            sessions=store.list_sessions(limit=15),
            approvals=store.list_approvals("pending"),
            quarantined=[t for t in tools if t["quarantined"]],
            tool_count=len(tools),
            servers=cfg.servers,
        )

    @app.get("/sessions", response_class=HTMLResponse)
    def sessions_page(request: Request) -> HTMLResponse:
        return render(request, "sessions.html", sessions=store.list_sessions(limit=200))

    @app.get("/sessions/{session_id}", response_class=HTMLResponse)
    def session_page(request: Request, session_id: str) -> HTMLResponse:
        session = store.get_session(session_id)
        if not session:
            raise HTTPException(404, "session not found")
        return render(
            request,
            "session.html",
            session=session,
            events=store.list_events(session["id"]),
            audit=store.verify_session(session["id"]),
        )

    @app.get("/approvals", response_class=HTMLResponse)
    def approvals_page(request: Request) -> HTMLResponse:
        return render(
            request,
            "approvals.html",
            pending=store.list_approvals("pending"),
            recent=[a for a in store.list_approvals(limit=50) if a["status"] != "pending"],
        )

    @app.post("/approvals/{approval_id}")
    def decide_form(approval_id: str, decision: str = Form(...), note: str = Form("")) -> RedirectResponse:
        _decide(approval_id, decision, "web", note or None)
        return RedirectResponse("/approvals", status_code=303)

    @app.get("/tools", response_class=HTMLResponse)
    def tools_page(request: Request) -> HTMLResponse:
        return render(request, "tools.html", tools=store.list_tools())

    # JSON API ---------------------------------------------------------------
    @app.get("/api/sessions")
    def api_sessions(limit: int = 50) -> list[dict[str, Any]]:
        return store.list_sessions(limit=limit)

    @app.get("/api/sessions/{session_id}/events")
    def api_events(session_id: str) -> list[dict[str, Any]]:
        session = store.get_session(session_id)
        if not session:
            raise HTTPException(404, "session not found")
        return store.list_events(session["id"])

    @app.get("/api/sessions/{session_id}/verify")
    def api_verify(session_id: str) -> dict[str, Any]:
        session = store.get_session(session_id)
        if not session:
            raise HTTPException(404, "session not found")
        return store.verify_session(session["id"]).__dict__

    @app.get("/api/approvals")
    def api_approvals(status: str | None = None) -> list[dict[str, Any]]:
        return store.list_approvals(status)

    @app.post("/api/approvals/{approval_id}")
    def api_decide(approval_id: str, body: DecisionIn) -> dict[str, Any]:
        _decide(approval_id, body.decision, body.by, body.note)
        return store.get_approval(approval_id) or {}

    @app.get("/api/tools")
    def api_tools() -> list[dict[str, Any]]:
        return store.list_tools()

    def _decide(approval_id: str, decision: str, by: str, note: str | None) -> None:
        status = {"approve": "approved", "approved": "approved", "deny": "denied", "denied": "denied"}.get(
            decision
        )
        if status is None:
            raise HTTPException(400, "decision must be approve or deny")
        if not store.decide_approval(approval_id, status, decided_by=by, note=note):
            raise HTTPException(409, "approval not found or already decided")

    return app
