"""Tests for AgentOpsClient."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from opentelemetry import baggage, context

from agent_ops_sdk.client import AgentOpsClient
from agent_ops_sdk.eval.auto_metrics import TraceStats
from agent_ops_sdk.types import AgentOpsConfig


class TestAgentOpsClient:
    def test_creation_with_config(self, mock_config: AgentOpsConfig):
        client = AgentOpsClient(config=mock_config)
        assert client.config.db_url == ""
        assert client.config.enabled is False

    def test_creation_with_kwargs(self):
        client = AgentOpsClient(
            db_url="",
            service_name="test-svc",
            enabled=False,
        )
        assert client.config.service_name == "test-svc"
        assert client.config.enabled is False
        assert client._exporter is None
        assert client._provider is None

    def test_creation_disabled_no_provider(self):
        client = AgentOpsClient(enabled=False)
        assert client._provider is None
        assert client._exporter is None

    def test_context_manager(self, mock_config: AgentOpsConfig):
        with AgentOpsClient(config=mock_config) as client:
            assert client.config.enabled is False


class TestClientScoring:
    def _make_client_with_mock(self) -> tuple[AgentOpsClient, MagicMock]:
        config = AgentOpsConfig(enabled=False)
        client = AgentOpsClient(config=config)
        client._scorer = MagicMock()
        return client, client._scorer

    def test_score_calls_scorer(self):
        client, mock_scorer = self._make_client_with_mock()

        client.score("tcr", 0.95, trace_id="trace-1")

        mock_scorer.submit_score.assert_called_once()
        score_input = mock_scorer.submit_score.call_args[0][0]
        assert score_input.name == "tcr"
        assert score_input.value == 0.95
        assert score_input.trace_id == "trace-1"

    def test_score_with_all_params(self):
        client, mock_scorer = self._make_client_with_mock()

        client.score(
            "accuracy",
            0.88,
            trace_id="trace-2",
            observation_id="obs-1",
            comment="good",
            metadata={"model": "gpt-4o"},
        )

        score_input = mock_scorer.submit_score.call_args[0][0]
        assert score_input.observation_id == "obs-1"
        assert score_input.comment == "good"
        assert score_input.metadata == {"model": "gpt-4o"}

    def test_score_batch(self):
        client, mock_scorer = self._make_client_with_mock()

        client.score_batch(
            [
                {"name": "tcr", "value": 0.95},
                {"name": "accuracy", "value": 0.88},
            ],
            trace_id="trace-3",
        )

        assert mock_scorer.submit_score.call_count == 2


class TestClientSemiAutoMetrics:
    def _make_client_with_mock(self) -> tuple[AgentOpsClient, MagicMock]:
        config = AgentOpsConfig(enabled=False)
        client = AgentOpsClient(config=config)
        client._scorer = MagicMock()
        return client, client._scorer

    def test_submit_tool_efficiency(self):
        client, mock_scorer = self._make_client_with_mock()
        stats = TraceStats(total_tool_calls=10, successful_tool_calls=9)

        result = client.submit_tool_efficiency(stats, trace_id="t1")

        assert result == 0.9
        mock_scorer.submit_score.assert_called_once()

    def test_submit_retry_rate(self):
        client, mock_scorer = self._make_client_with_mock()
        stats = TraceStats(total_tool_calls=20, retried_tool_calls=2)

        result = client.submit_retry_rate(stats, trace_id="t2")

        assert result == 0.1

    def test_submit_error_rate(self):
        client, mock_scorer = self._make_client_with_mock()
        stats = TraceStats(total_spans=10, error_spans=1)

        result = client.submit_error_rate(stats, trace_id="t3")

        assert result == 0.1

    def test_submit_turns_to_completion(self):
        client, mock_scorer = self._make_client_with_mock()
        stats = TraceStats(total_spans=5)

        result = client.submit_turns_to_completion(stats, trace_id="t4")

        assert result == 5

    def test_submit_workflow_execution(self):
        client, mock_scorer = self._make_client_with_mock()
        stats = TraceStats(total_spans=5, error_spans=0, workflow_errors=0)

        result = client.submit_workflow_execution(stats, trace_id="t5")

        assert result == "success"

    def test_submit_all_auto_metrics(self):
        client, mock_scorer = self._make_client_with_mock()
        stats = TraceStats(
            total_tool_calls=10,
            successful_tool_calls=9,
            retried_tool_calls=1,
            total_spans=5,
            error_spans=0,
            workflow_errors=0,
        )

        result = client.submit_all_auto_metrics(stats, trace_id="t6")

        assert result["tool_efficiency"] == 0.9
        assert result["retry_rate"] == 0.1
        assert result["error_rate"] == 0.0
        assert result["turns_to_completion"] == 5
        assert result["workflow_execution"] == "success"
        assert mock_scorer.submit_score.call_count == 5


class TestClientNonBreaking:
    """SDK errors must NEVER crash the user's application."""

    @patch("agent_ops_sdk.client.PostgreSQLSpanExporter")
    def test_db_init_failure_non_breaking(self, mock_exporter_cls):
        """DB unreachable → client created, tracing disabled, no crash."""
        mock_exporter_cls.side_effect = RuntimeError("Connection refused")

        client = AgentOpsClient(
            db_url="postgresql://bad-host/db", enabled=True
        )

        assert client._exporter is None
        assert client._provider is None
        assert client._processor is None
        # scorer should be a no-op scorer (pool=None)
        client.score("tcr", 0.95, trace_id="trace-1")  # Should not raise

    @patch("agent_ops_sdk.client.PostgreSQLSpanExporter")
    def test_db_init_failure_shutdown_safe(self, mock_exporter_cls):
        """DB init failure → shutdown still works."""
        mock_exporter_cls.side_effect = ConnectionError("timeout")

        client = AgentOpsClient(
            db_url="postgresql://bad-host/db", enabled=True
        )
        client.flush()     # Should not raise
        client.shutdown()  # Should not raise

    @patch("agent_ops_sdk.client.PostgreSQLSpanExporter")
    def test_db_init_failure_context_manager(self, mock_exporter_cls):
        """DB init failure → context manager still works."""
        mock_exporter_cls.side_effect = OSError("DNS resolution failed")

        with AgentOpsClient(
            db_url="postgresql://bad-host/db", enabled=True
        ) as client:
            client.score("accuracy", 0.5, trace_id="t1")  # No crash


class TestClientLifecycle:
    def test_flush_noop_when_disabled(self):
        client = AgentOpsClient(enabled=False)
        client.flush()  # Should not raise

    def test_shutdown_noop_when_disabled(self):
        client = AgentOpsClient(enabled=False)
        client.shutdown()  # Should not raise

    @patch("agent_ops_sdk.client.PostgreSQLSpanExporter")
    @patch("agent_ops_sdk.client.BatchSpanProcessor")
    @patch("agent_ops_sdk.client.TracerProvider")
    def test_flush_delegates_to_processor(
        self, mock_tp_cls, mock_bsp_cls, mock_exporter_cls
    ):
        mock_processor = MagicMock()
        mock_bsp_cls.return_value = mock_processor
        mock_exporter = MagicMock()
        mock_exporter._pool = MagicMock()
        mock_exporter_cls.return_value = mock_exporter

        client = AgentOpsClient(
            db_url="postgresql://localhost/test", enabled=True
        )
        client.flush()

        mock_processor.force_flush.assert_called_once()

    @patch("agent_ops_sdk.client.PostgreSQLSpanExporter")
    @patch("agent_ops_sdk.client.BatchSpanProcessor")
    @patch("agent_ops_sdk.client.TracerProvider")
    def test_shutdown_delegates_to_provider(
        self, mock_tp_cls, mock_bsp_cls, mock_exporter_cls
    ):
        mock_provider = MagicMock()
        mock_tp_cls.return_value = mock_provider
        mock_exporter = MagicMock()
        mock_exporter._pool = MagicMock()
        mock_exporter_cls.return_value = mock_exporter

        client = AgentOpsClient(
            db_url="postgresql://localhost/test", enabled=True
        )
        client.shutdown()

        mock_provider.shutdown.assert_called_once()


class TestClientDefaultBaggage:
    """Tests for client-level default baggage (user_id, tenant_id, etc.)."""

    def test_no_baggage_when_no_params(self):
        client = AgentOpsClient(enabled=False)
        assert client._baggage_token is None
        client.shutdown()

    def test_user_id_sets_baggage(self):
        client = AgentOpsClient(enabled=False, user_id="user-001")
        try:
            val = baggage.get_baggage("agentops.user_id")
            assert val == "user-001"
        finally:
            client.shutdown()

    def test_multiple_baggage_keys(self):
        client = AgentOpsClient(
            enabled=False,
            user_id="u1",
            session_id="s1",
            tenant_id="t1",
            request_id="r1",
            workflow_id="w1",
        )
        try:
            assert baggage.get_baggage("agentops.user_id") == "u1"
            assert baggage.get_baggage("agentops.session_id") == "s1"
            assert baggage.get_baggage("agentops.tenant_id") == "t1"
            assert baggage.get_baggage("agentops.request_id") == "r1"
            assert baggage.get_baggage("agentops.workflow_id") == "w1"
        finally:
            client.shutdown()

    def test_metadata_serialized_as_json(self):
        client = AgentOpsClient(
            enabled=False, metadata={"env": "prod", "version": 2}
        )
        try:
            import json

            raw = baggage.get_baggage("agentops.metadata")
            assert json.loads(raw) == {"env": "prod", "version": 2}
        finally:
            client.shutdown()

    def test_tags_serialized_as_json(self):
        client = AgentOpsClient(
            enabled=False, tags=["alpha", "beta"]
        )
        try:
            import json

            raw = baggage.get_baggage("agentops.tags")
            assert json.loads(raw) == ["alpha", "beta"]
        finally:
            client.shutdown()

    def test_shutdown_detaches_baggage(self):
        client = AgentOpsClient(enabled=False, user_id="user-x")
        assert client._baggage_token is not None
        client.shutdown()
        assert client._baggage_token is None
        # After shutdown, baggage should be detached
        val = baggage.get_baggage("agentops.user_id")
        assert val is None

    def test_context_manager_detaches_baggage(self):
        with AgentOpsClient(enabled=False, tenant_id="acme") as client:
            assert baggage.get_baggage("agentops.tenant_id") == "acme"
        # After exit, baggage detached
        val = baggage.get_baggage("agentops.tenant_id")
        assert val is None
