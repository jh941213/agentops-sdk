"""Tests for the Scorer class."""

from __future__ import annotations

from unittest.mock import MagicMock

from agent_ops_sdk.eval.scorer import Scorer
from agent_ops_sdk.types import ScoreInput


class TestScorer:
    def test_submit_numeric_score(self, mock_pg_pool: MagicMock):
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(
            name="tcr",
            value=0.95,
            trace_id="trace-1",
        )
        scorer.submit_score(score_input)

        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        conn.execute.assert_called_once()
        call_args = conn.execute.call_args[0]
        params = call_args[1]
        assert params["name"] == "tcr"
        assert params["value"] == 0.95
        assert params["trace_id"] == "trace-1"
        assert params["data_type"] == "NUMERIC"
        assert params["string_value"] is None

    def test_submit_boolean_score(self, mock_pg_pool: MagicMock):
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(
            name="ragas_policy_compliance",
            value=True,
            trace_id="trace-2",
        )
        scorer.submit_score(score_input)

        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        params = conn.execute.call_args[0][1]
        assert params["value"] == 1.0  # True -> 1.0
        assert params["data_type"] == "BOOLEAN"

    def test_submit_boolean_false(self, mock_pg_pool: MagicMock):
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(
            name="positive_completion_signal",
            value=False,
            trace_id="trace-3",
        )
        scorer.submit_score(score_input)

        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        params = conn.execute.call_args[0][1]
        assert params["value"] == 0.0  # False -> 0.0

    def test_submit_categorical_score(self, mock_pg_pool: MagicMock):
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(
            name="workflow_execution",
            value="success",
            trace_id="trace-4",
        )
        scorer.submit_score(score_input)

        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        params = conn.execute.call_args[0][1]
        assert params["string_value"] == "success"
        assert params["value"] is None
        assert params["data_type"] == "CATEGORICAL"

    def test_submit_with_observation_id(self, mock_pg_pool: MagicMock):
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(
            name="accuracy",
            value=0.88,
            trace_id="trace-5",
            observation_id="obs-1",
            comment="test comment",
        )
        scorer.submit_score(score_input)

        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        params = conn.execute.call_args[0][1]
        assert params["span_id"] == "obs-1"
        assert params["comment"] == "test comment"

    def test_submit_with_metadata(self, mock_pg_pool: MagicMock):
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(
            name="accuracy",
            value=0.88,
            trace_id="trace-6",
            metadata={"model": "gpt-4o"},
        )
        scorer.submit_score(score_input)

        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        params = conn.execute.call_args[0][1]
        assert '"model": "gpt-4o"' in params["metadata"]

    def test_custom_metric_uses_numeric_default(self, mock_pg_pool: MagicMock):
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(
            name="my_custom_metric",
            value=42.0,
            trace_id="trace-7",
        )
        scorer.submit_score(score_input)

        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        params = conn.execute.call_args[0][1]
        assert params["data_type"] == "NUMERIC"
        assert params["value"] == 42.0

    def test_numeric_metric_with_string_value_fallback(self, mock_pg_pool: MagicMock):
        """NUMERIC 메트릭에 string을 넘기면 CATEGORICAL로 fallback."""
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(
            name="response_quality",  # NUMERIC 메트릭
            value="good",  # string 값
            trace_id="trace-fallback",
        )
        scorer.submit_score(score_input)

        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        params = conn.execute.call_args[0][1]
        assert params["string_value"] == "good"
        assert params["value"] is None
        assert params["data_type"] == "CATEGORICAL"

    def test_unknown_metric_with_string_value_fallback(self, mock_pg_pool: MagicMock):
        """미등록 메트릭에 string을 넘기면 CATEGORICAL로 fallback."""
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(
            name="unknown_metric",
            value="excellent",
            trace_id="trace-unknown",
        )
        scorer.submit_score(score_input)

        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        params = conn.execute.call_args[0][1]
        assert params["string_value"] == "excellent"
        assert params["value"] is None
        assert params["data_type"] == "CATEGORICAL"

    def test_db_pool_unavailable_no_error(self):
        scorer = Scorer(None)
        score_input = ScoreInput(name="tcr", value=0.9, trace_id="trace-8")
        # Should not raise
        scorer.submit_score(score_input)

    def test_db_error_non_breaking(self, mock_pg_pool: MagicMock):
        conn = mock_pg_pool.connection.return_value.__enter__.return_value
        conn.execute.side_effect = RuntimeError("network error")
        scorer = Scorer(mock_pg_pool)

        score_input = ScoreInput(name="tcr", value=0.9, trace_id="trace-9")
        # Should not raise
        scorer.submit_score(score_input)
