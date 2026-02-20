"""Tests for semi-auto metric calculators."""

from agent_ops_sdk.eval.auto_metrics import (
    TraceStats,
    error_rate,
    retry_rate,
    tool_efficiency,
    turns_to_completion,
    workflow_execution,
)


class TestToolEfficiency:
    def test_all_successful(self):
        stats = TraceStats(total_tool_calls=10, successful_tool_calls=10)
        assert tool_efficiency(stats) == 1.0

    def test_partial_success(self):
        stats = TraceStats(total_tool_calls=10, successful_tool_calls=7)
        assert tool_efficiency(stats) == 0.7

    def test_no_calls(self):
        stats = TraceStats(total_tool_calls=0, successful_tool_calls=0)
        assert tool_efficiency(stats) == 1.0


class TestRetryRate:
    def test_no_retries(self):
        stats = TraceStats(total_tool_calls=5, retried_tool_calls=0)
        assert retry_rate(stats) == 0.0

    def test_some_retries(self):
        stats = TraceStats(total_tool_calls=10, retried_tool_calls=2)
        assert retry_rate(stats) == 0.2

    def test_no_calls(self):
        stats = TraceStats(total_tool_calls=0, retried_tool_calls=0)
        assert retry_rate(stats) == 0.0


class TestErrorRate:
    def test_no_errors(self):
        stats = TraceStats(total_spans=5, error_spans=0)
        assert error_rate(stats) == 0.0

    def test_some_errors(self):
        stats = TraceStats(total_spans=10, error_spans=3)
        assert error_rate(stats) == 0.3

    def test_no_spans(self):
        stats = TraceStats(total_spans=0, error_spans=0)
        assert error_rate(stats) == 0.0


class TestTurnsToCompletion:
    def test_returns_total_spans(self):
        stats = TraceStats(total_spans=7)
        assert turns_to_completion(stats) == 7


class TestWorkflowExecution:
    def test_success(self):
        stats = TraceStats(total_spans=5, error_spans=0, workflow_errors=0)
        assert workflow_execution(stats) == "success"

    def test_partial(self):
        stats = TraceStats(total_spans=5, error_spans=2, workflow_errors=0)
        assert workflow_execution(stats) == "partial"

    def test_fail_all_errors(self):
        stats = TraceStats(total_spans=5, error_spans=5)
        assert workflow_execution(stats) == "fail"

    def test_fail_no_spans(self):
        stats = TraceStats(total_spans=0)
        assert workflow_execution(stats) == "fail"
