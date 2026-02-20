"""PostgreSQL span exporter for OpenTelemetry.

Exports spans directly to PostgreSQL using psycopg3.
"""

from __future__ import annotations

import json
import logging
from typing import Sequence

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import format_span_id, format_trace_id
from psycopg_pool import ConnectionPool

logger = logging.getLogger("agent_ops_sdk.transport.pg_exporter")

_DDL = """
CREATE TABLE IF NOT EXISTS spans (
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    parent_span_id TEXT,
    name TEXT NOT NULL,
    kind TEXT DEFAULT 'INTERNAL',
    status_code TEXT DEFAULT 'UNSET',
    status_message TEXT,
    start_time_unix_nano BIGINT NOT NULL,
    end_time_unix_nano BIGINT,
    attributes JSONB DEFAULT '{}',
    resource JSONB DEFAULT '{}',
    events JSONB DEFAULT '[]',
    links JSONB DEFAULT '[]',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (trace_id, span_id)
);
CREATE TABLE IF NOT EXISTS scores (
    id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    span_id TEXT,
    name TEXT NOT NULL,
    value DOUBLE PRECISION,
    string_value TEXT,
    data_type TEXT DEFAULT 'NUMERIC',
    comment TEXT,
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);
"""

_INSERT_SPAN_SQL = """
INSERT INTO spans (
    trace_id, span_id, parent_span_id, name, kind,
    status_code, status_message,
    start_time_unix_nano, end_time_unix_nano,
    attributes, resource, events, links
) VALUES (
    %(trace_id)s, %(span_id)s, %(parent_span_id)s, %(name)s, %(kind)s,
    %(status_code)s, %(status_message)s,
    %(start_time_unix_nano)s, %(end_time_unix_nano)s,
    %(attributes)s, %(resource)s, %(events)s, %(links)s
) ON CONFLICT (trace_id, span_id) DO NOTHING
"""


def _event_to_dict(event: object) -> dict:
    """Convert an OTel Event to a serialisable dict."""
    return {
        "name": getattr(event, "name", ""),
        "timestamp": getattr(event, "timestamp", None),
        "attributes": dict(getattr(event, "attributes", {}) or {}),
    }


def _link_to_dict(link: object) -> dict:
    """Convert an OTel Link to a serialisable dict."""
    ctx = getattr(link, "context", None)
    return {
        "trace_id": format_trace_id(ctx.trace_id) if ctx else "",
        "span_id": format_span_id(ctx.span_id) if ctx else "",
        "attributes": dict(getattr(link, "attributes", {}) or {}),
    }


class PostgreSQLSpanExporter(SpanExporter):
    """Export spans to PostgreSQL via psycopg3 connection pool."""

    def __init__(
        self,
        db_url: str,
        *,
        auto_create_tables: bool = True,
    ) -> None:
        self._pool = ConnectionPool(conninfo=db_url, min_size=1, max_size=4)
        if auto_create_tables:
            self._ensure_tables()

    def _ensure_tables(self) -> None:
        """Create tables if they don't exist."""
        try:
            with self._pool.connection() as conn:
                conn.execute(_DDL)
                conn.commit()
        except Exception:
            logger.warning("Failed to auto-create tables", exc_info=True)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Export a batch of spans to PostgreSQL."""
        rows = [self._span_to_row(s) for s in spans]
        try:
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.executemany(_INSERT_SPAN_SQL, rows)
                conn.commit()
            return SpanExportResult.SUCCESS
        except Exception:
            logger.warning("Failed to export spans", exc_info=True)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        """Close the connection pool."""
        try:
            self._pool.close()
        except Exception:
            logger.warning("Error closing connection pool", exc_info=True)

    def force_flush(self, timeout_millis: int | None = None) -> bool:
        """No-op; all exports are synchronous within BatchSpanProcessor."""
        return True

    @staticmethod
    def _span_to_row(span: ReadableSpan) -> dict:
        """Convert a ReadableSpan to a dict for INSERT."""
        ctx = span.get_span_context()
        parent = span.parent
        return {
            "trace_id": format_trace_id(ctx.trace_id),
            "span_id": format_span_id(ctx.span_id),
            "parent_span_id": format_span_id(parent.span_id) if parent else None,
            "name": span.name,
            "kind": span.kind.name if span.kind else "INTERNAL",
            "status_code": span.status.status_code.name if span.status else "UNSET",
            "status_message": (
                span.status.description if span.status else None
            ),
            "start_time_unix_nano": span.start_time,
            "end_time_unix_nano": span.end_time,
            "attributes": json.dumps(
                dict(span.attributes or {}), default=str
            ),
            "resource": json.dumps(
                dict(span.resource.attributes) if span.resource else {},
                default=str,
            ),
            "events": json.dumps(
                [_event_to_dict(e) for e in (span.events or [])], default=str
            ),
            "links": json.dumps(
                [_link_to_dict(lnk) for lnk in (span.links or [])], default=str
            ),
        }
