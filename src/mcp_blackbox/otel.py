"""Optional OpenTelemetry export using the GenAI semantic conventions.

Every guarded tools/call becomes an `execute_tool {name}` span with gen_ai.* and
mcp.* attributes, so the traces show up in Langfuse, Phoenix or any OTLP backend
next to the model spans the agent framework already emits. If the SDK is not
installed this module turns into a no-op.
"""

from __future__ import annotations

from typing import Any

from mcp_blackbox.config import OtelConfig

_tracer: Any = None


def setup(cfg: OtelConfig) -> None:
    global _tracer
    if not cfg.enabled:
        return
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    except ImportError:  # pragma: no cover - optional extra
        return
    provider = TracerProvider(resource=Resource.create({"service.name": cfg.service_name}))
    if cfg.endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError:  # pragma: no cover
            return
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=cfg.endpoint)))
    else:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("mcp_blackbox")


def use_tracer(tracer: Any) -> None:
    """Inject a tracer directly (tests, or when the host app already configured OTel)."""
    global _tracer
    _tracer = tracer


def start_tool_span(server: str, tool: str, call_id: Any, session_id: str) -> Any:
    """Start an `execute_tool` span. The caller ends it when the response arrives."""
    if _tracer is None:
        return None
    return _tracer.start_span(
        f"execute_tool {tool}",
        attributes={
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool,
            "gen_ai.tool.type": "extension",
            "gen_ai.tool.call.id": str(call_id),
            "mcp.method.name": "tools/call",
            "mcp.session.id": session_id,
            "server.address": server,
        },
    )


def end_span(span: Any, error: str | None = None, **attrs: Any) -> None:
    if span is None:
        return
    for key, value in attrs.items():
        if value is not None:
            span.set_attribute(key, value)
    if error:
        from opentelemetry.trace import Status, StatusCode

        span.set_attribute("error.type", error)
        span.set_status(Status(StatusCode.ERROR, error))
    span.end()
