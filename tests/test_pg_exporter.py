"""Tests for PostgreSQLSpanExporter."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from opentelemetry.sdk.trace.export import SpanExportResult

from agent_ops_sdk.transport.pg_exporter import PostgreSQLSpanExporter, _DDL


class TestPostgreSQLSpanExporter:
    def _make_mock_span(
        self,
        *,
        trace_id: int = 0x1234,
        span_id: int = 0x5678,
        parent_span_id: int | None = None,
        name: str = "test-span",
    ) -> MagicMock:
        """Create a mock ReadableSpan."""
        span = MagicMock()
        ctx = MagicMock()
        ctx.trace_id = trace_id
        ctx.span_id = span_id
        span.get_span_context.return_value = ctx

        if parent_span_id is not None:
            parent = MagicMock()
            parent.span_id = parent_span_id
            span.parent = parent
        else:
            span.parent = None

        span.name = name
        span.kind = MagicMock()
        span.kind.name = "INTERNAL"
        span.status = MagicMock()
        span.status.status_code = MagicMock()
        span.status.status_code.name = "OK"
        span.status.description = None
        span.start_time = 1000000
        span.end_time = 2000000
        span.attributes = {"agentops.observation_type": "agent"}
        span.resource = MagicMock()
        span.resource.attributes = {"service.name": "test"}
        span.events = []
        span.links = []
        return span

    @patch("agent_ops_sdk.transport.pg_exporter.ConnectionPool")
    def test_init_creates_pool(self, mock_pool_cls: MagicMock):
        mock_pool = MagicMock()
        mock_pool_cls.return_value = mock_pool
        conn = MagicMock()
        mock_pool.connection.return_value.__enter__ = MagicMock(return_value=conn)
        mock_pool.connection.return_value.__exit__ = MagicMock(return_value=False)

        PostgreSQLSpanExporter(
            "postgresql://localhost/test",
            auto_create_tables=True,
        )

        mock_pool_cls.assert_called_once_with(
            conninfo="postgresql://localhost/test",
            min_size=1,
            max_size=4,
        )
        # DDL should have been executed
        conn.execute.assert_called_once_with(_DDL)
        conn.commit.assert_called_once()

    @patch("agent_ops_sdk.transport.pg_exporter.ConnectionPool")
    def test_init_skip_ddl(self, mock_pool_cls: MagicMock):
        mock_pool = MagicMock()
        mock_pool_cls.return_value = mock_pool

        PostgreSQLSpanExporter(
            "postgresql://localhost/test",
            auto_create_tables=False,
        )

        # No connection should be opened for DDL
        mock_pool.connection.assert_not_called()

    @patch("agent_ops_sdk.transport.pg_exporter.ConnectionPool")
    def test_export_success(self, mock_pool_cls: MagicMock):
        mock_pool = MagicMock()
        mock_pool_cls.return_value = mock_pool
        conn = MagicMock()
        cursor = MagicMock()
        mock_pool.connection.return_value.__enter__ = MagicMock(return_value=conn)
        mock_pool.connection.return_value.__exit__ = MagicMock(return_value=False)
        conn.cursor.return_value.__enter__ = MagicMock(return_value=cursor)
        conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

        exporter = PostgreSQLSpanExporter(
            "postgresql://localhost/test",
            auto_create_tables=False,
        )

        span = self._make_mock_span()
        result = exporter.export([span])

        assert result == SpanExportResult.SUCCESS
        cursor.executemany.assert_called_once()
        conn.commit.assert_called_once()

    @patch("agent_ops_sdk.transport.pg_exporter.ConnectionPool")
    def test_export_failure(self, mock_pool_cls: MagicMock):
        mock_pool = MagicMock()
        mock_pool_cls.return_value = mock_pool
        conn = MagicMock()
        cursor = MagicMock()
        cursor.executemany.side_effect = RuntimeError("DB error")
        mock_pool.connection.return_value.__enter__ = MagicMock(return_value=conn)
        mock_pool.connection.return_value.__exit__ = MagicMock(return_value=False)
        conn.cursor.return_value.__enter__ = MagicMock(return_value=cursor)
        conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

        exporter = PostgreSQLSpanExporter(
            "postgresql://localhost/test",
            auto_create_tables=False,
        )

        span = self._make_mock_span()
        result = exporter.export([span])

        assert result == SpanExportResult.FAILURE

    @patch("agent_ops_sdk.transport.pg_exporter.ConnectionPool")
    def test_shutdown_closes_pool(self, mock_pool_cls: MagicMock):
        mock_pool = MagicMock()
        mock_pool_cls.return_value = mock_pool

        exporter = PostgreSQLSpanExporter(
            "postgresql://localhost/test",
            auto_create_tables=False,
        )
        exporter.shutdown()

        mock_pool.close.assert_called_once()

    @patch("agent_ops_sdk.transport.pg_exporter.ConnectionPool")
    def test_force_flush_returns_true(self, mock_pool_cls: MagicMock):
        mock_pool = MagicMock()
        mock_pool_cls.return_value = mock_pool

        exporter = PostgreSQLSpanExporter(
            "postgresql://localhost/test",
            auto_create_tables=False,
        )

        assert exporter.force_flush() is True

    def test_span_to_row_basic(self):
        span = self._make_mock_span(name="test-op")
        row = PostgreSQLSpanExporter._span_to_row(span)

        assert row["name"] == "test-op"
        assert row["kind"] == "INTERNAL"
        assert row["status_code"] == "OK"
        assert row["start_time_unix_nano"] == 1000000
        assert row["end_time_unix_nano"] == 2000000
        assert row["parent_span_id"] is None

        attrs = json.loads(row["attributes"])
        assert attrs["agentops.observation_type"] == "agent"

    def test_span_to_row_with_parent(self):
        span = self._make_mock_span(parent_span_id=0xABCD)
        row = PostgreSQLSpanExporter._span_to_row(span)

        assert row["parent_span_id"] is not None
