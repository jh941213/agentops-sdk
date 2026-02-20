"""Tests for class decorating support (P3)."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk.instrument.decorator import instrument


class TestClassDecorator:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_class_call_creates_span(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            class MyAgent:
                def __call__(self, query: str) -> str:
                    return f"answer: {query}"

            agent_instance = MyAgent()
            result = agent_instance("test")

        assert result == "answer: test"
        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "MyAgent"
        assert spans[0].attributes["agentops.observation_type"] == "agent"

    def test_class_with_custom_name(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent", name="support-bot")
            class SupportAgent:
                def __call__(self, msg: str) -> str:
                    return "helped"

            SupportAgent()("hi")

        spans = self.exporter.get_finished_spans()
        assert spans[0].name == "support-bot"

    def test_class_captures_input_without_self(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="tool")
            class SearchTool:
                def __call__(self, query: str, top_k: int = 5) -> list:
                    return ["result"]

            SearchTool()("test query", top_k=3)

        spans = self.exporter.get_finished_spans()
        input_data = json.loads(spans[0].attributes["agentops.input"])
        assert input_data["query"] == "test query"
        assert input_data["top_k"] == 3
        assert "self" not in input_data

    def test_class_captures_output(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            class Agent:
                def __call__(self) -> dict:
                    return {"status": "done"}

            Agent()()

        spans = self.exporter.get_finished_spans()
        output = json.loads(spans[0].attributes["agentops.output"])
        assert output["status"] == "done"

    def test_class_error_handling(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            class FailingAgent:
                def __call__(self):
                    raise ValueError("agent error")

            try:
                FailingAgent()()
            except ValueError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes["error.type"] == "ValueError"

    def test_class_preserves_init(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            class StatefulAgent:
                def __init__(self, name: str):
                    self.name = name

                def __call__(self, query: str) -> str:
                    return f"{self.name}: {query}"

            agent_instance = StatefulAgent("Bot")
            result = agent_instance("hello")

        assert result == "Bot: hello"
        assert agent_instance.name == "Bot"

    def test_class_generation_extracts_llm(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="generation")
            class LLMCaller:
                def __call__(self, prompt: str):
                    return {
                        "model": "gpt-4o",
                        "usage": {"prompt_tokens": 50, "completion_tokens": 100},
                    }

            LLMCaller()("hello")

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.request.model"] == "gpt-4o"
        assert attrs["gen_ai.usage.input_tokens"] == 50

    def test_class_without_call_returns_unchanged(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            class NoCallAgent:
                pass

            instance = NoCallAgent()
            assert isinstance(instance, NoCallAgent)

    def test_class_sets_operation_name(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            class MyAgent:
                def __call__(self):
                    return "done"

            MyAgent()()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.operation.name"] == "invoke_agent"


class TestAsyncClassDecorator:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_async_class_call(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            class AsyncAgent:
                async def __call__(self, query: str) -> str:
                    return f"async: {query}"

            result = asyncio.run(AsyncAgent()("test"))

        assert result == "async: test"
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "agent"

    def test_async_class_error(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @instrument(as_type="agent")
            class FailAsync:
                async def __call__(self):
                    raise RuntimeError("async error")

            try:
                asyncio.run(FailAsync()())
            except RuntimeError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["error.type"] == "RuntimeError"
