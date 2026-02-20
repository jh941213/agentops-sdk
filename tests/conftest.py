"""Shared test fixtures."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agent_ops_sdk.types import AgentOpsConfig


@pytest.fixture()
def mock_config() -> AgentOpsConfig:
    """Return a test configuration with tracing disabled."""
    return AgentOpsConfig(
        db_url="",
        service_name="test-sdk",
        enabled=False,
        debug=True,
    )


@pytest.fixture()
def mock_pg_pool() -> MagicMock:
    """Return a mock psycopg connection pool."""
    pool = MagicMock()
    conn = MagicMock()
    pool.connection.return_value.__enter__ = MagicMock(return_value=conn)
    pool.connection.return_value.__exit__ = MagicMock(return_value=False)
    conn.execute = MagicMock()
    conn.commit = MagicMock()
    conn.cursor.return_value.__enter__ = MagicMock(return_value=MagicMock())
    conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
    return pool
