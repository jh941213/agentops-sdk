"""Tests for module-level compatibility APIs."""

from __future__ import annotations

from agent_ops_sdk import end_trace, get_client, init, start_trace
from agent_ops_sdk.client import AgentOpsClient


class TestCompatInit:
    def setup_method(self):
        # Reset singleton state between tests
        import agent_ops_sdk.compat as compat

        if compat._client is not None:
            compat._client.shutdown()
        compat._client = None

    def teardown_method(self):
        import agent_ops_sdk.compat as compat

        if compat._client is not None:
            compat._client.shutdown()
        compat._client = None

    def test_init_creates_client(self):
        client = init(enabled=False)
        assert isinstance(client, AgentOpsClient)
        assert get_client() is client

    def test_init_replaces_existing_client(self):
        first = init(enabled=False, service_name="svc-1")
        second = init(enabled=False, service_name="svc-2")

        assert first is not second
        assert second.config.service_name == "svc-2"


class TestCompatTrace:
    def setup_method(self):
        import agent_ops_sdk.compat as compat

        if compat._client is not None:
            compat._client.shutdown()
        compat._client = None

    def teardown_method(self):
        import agent_ops_sdk.compat as compat

        if compat._client is not None:
            compat._client.shutdown()
        compat._client = None

    def test_start_end_trace(self):
        ctx = start_trace("test-session", tags=["a", "b"])
        assert ctx.ended is False

        end_trace(ctx, end_state="success")
        assert ctx.ended is True

    def test_trace_context_manager_error_path(self):
        ctx = start_trace("test-session")
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            end_trace(ctx, end_state="error")

        assert ctx.ended is True
