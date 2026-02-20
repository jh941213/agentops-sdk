"""Tests for validate_trace_spans (P4)."""

from __future__ import annotations

from unittest.mock import patch

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk.instrument.decorator import instrument
from agent_ops_sdk.validation import (
    ValidationIssue,
    ValidationResult,
    validate_trace_spans,
)


class TestValidateTraceSpansValid:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_valid_single_span(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            def my_agent():
                return "done"

            my_agent()

        result = validate_trace_spans(self.exporter.get_finished_spans())
        assert result.valid
        assert result.span_count == 1
        assert len(result.issues) == 0

    def test_valid_nested_spans(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="tool")
            def my_tool():
                return "result"

            @instrument(as_type="agent")
            def my_agent():
                return my_tool()

            my_agent()

        result = validate_trace_spans(self.exporter.get_finished_spans())
        assert result.valid
        assert result.span_count == 2

    def test_valid_str_representation(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            def my_agent():
                return "done"

            my_agent()

        result = validate_trace_spans(self.exporter.get_finished_spans())
        assert "Valid" in str(result)


class TestValidateTraceSpansInvalid:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_missing_observation_type(self):
        """A plain OTel span without agentops.observation_type should be flagged."""
        with self._tracer.start_as_current_span("plain-span"):
            pass

        result = validate_trace_spans(self.exporter.get_finished_spans())
        assert not result.valid
        assert any(i.issue_type == "missing_attribute" for i in result.issues)

    def test_invalid_str_representation(self):
        with self._tracer.start_as_current_span("plain-span"):
            pass

        result = validate_trace_spans(self.exporter.get_finished_spans())
        assert "Invalid" in str(result)
        assert "missing_attribute" in str(result)


class TestValidateEmptySpans:
    def test_empty_list_is_valid(self):
        result = validate_trace_spans([])
        assert result.valid
        assert result.span_count == 0
        assert len(result.trace_ids) == 0


class TestValidationResult:
    def test_frozen(self):
        result = ValidationResult(
            valid=True,
            issues=(),
            span_count=0,
            trace_ids=frozenset(),
        )
        assert result.valid

    def test_issue_frozen(self):
        issue = ValidationIssue(
            span_id="abc",
            span_name="test",
            issue_type="missing_attribute",
            message="test message",
        )
        assert issue.span_id == "abc"


class TestTraceIdCollection:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_collects_trace_ids(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            def my_agent():
                return "done"

            my_agent()

        result = validate_trace_spans(self.exporter.get_finished_spans())
        assert len(result.trace_ids) == 1

    def test_multiple_traces(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            def agent1():
                return "a"

            @instrument(as_type="agent")
            def agent2():
                return "b"

            agent1()
            agent2()

        result = validate_trace_spans(self.exporter.get_finished_spans())
        # Two independent calls = two trace IDs
        assert len(result.trace_ids) == 2
