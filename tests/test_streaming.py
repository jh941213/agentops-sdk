"""Tests for streaming support in @instrument (P1)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk.instrument.decorator import instrument


class TestSyncGeneratorInstrument:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_generator_yields_all_values(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="generation")
            def stream_tokens():
                yield "Hello"
                yield " "
                yield "world"

            result = list(stream_tokens())
            assert result == ["Hello", " ", "world"]

    def test_generator_creates_span(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="generation", name="stream-test")
            def stream_tokens():
                yield "a"
                yield "b"

            list(stream_tokens())

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "stream-test"
        assert spans[0].attributes["agentops.observation_type"] == "generation"

    def test_generator_captures_output(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="tool", name="chunk-output")
            def get_chunks():
                yield {"id": 1}
                yield {"id": 2}

            list(get_chunks())

        spans = self.exporter.get_finished_spans()
        output = json.loads(spans[0].attributes["agentops.output"])
        assert len(output) == 2
        assert output[0]["id"] == 1

    def test_generator_captures_input(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="generation")
            def stream(prompt: str, n: int = 3):
                for i in range(n):
                    yield f"chunk-{i}"

            list(stream("hello", n=2))

        spans = self.exporter.get_finished_spans()
        input_data = json.loads(spans[0].attributes["agentops.input"])
        assert input_data["prompt"] == "hello"
        assert input_data["n"] == 2

    def test_generator_error_records_status(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="generation")
            def failing_stream():
                yield "ok"
                raise RuntimeError("stream error")

            try:
                list(failing_stream())
            except RuntimeError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes["error.type"] == "RuntimeError"

    def test_generator_extracts_llm_from_last_chunk(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="generation")
            def stream_with_usage():
                yield {"content": "Hello"}
                yield {
                    "model": "gpt-4o",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                    "choices": [{"finish_reason": "stop"}],
                }

            list(stream_with_usage())

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.request.model"] == "gpt-4o"
        assert attrs["gen_ai.usage.input_tokens"] == 10

    def test_bare_generator_decorator(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument
            def simple_gen():
                yield 1
                yield 2

            assert list(simple_gen()) == [1, 2]


class TestAsyncGeneratorInstrument:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_async_generator_yields_all_values(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="generation")
            async def async_stream():
                yield "Hello"
                yield " world"

            async def consume():
                return [chunk async for chunk in async_stream()]

            result = asyncio.run(consume())
            assert result == ["Hello", " world"]

    def test_async_generator_creates_span(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="generation", name="async-stream")
            async def async_stream():
                yield "a"
                yield "b"

            async def consume():
                return [c async for c in async_stream()]

            asyncio.run(consume())

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "async-stream"

    def test_async_generator_error(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="generation")
            async def failing_async_stream():
                yield "ok"
                raise ValueError("async stream error")

            async def consume():
                return [c async for c in failing_async_stream()]

            try:
                asyncio.run(consume())
            except ValueError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes["error.type"] == "ValueError"

    def test_async_generator_captures_output(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            async def async_gen():
                yield {"step": 1}
                yield {"step": 2}

            async def consume():
                return [c async for c in async_gen()]

            asyncio.run(consume())

        spans = self.exporter.get_finished_spans()
        output = json.loads(spans[0].attributes["agentops.output"])
        assert len(output) == 2
