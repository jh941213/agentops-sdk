"""Tests for convenience decorators (P2)."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk.instrument.shortcuts import (
    agent,
    generation,
    guardrail,
    retriever,
    task,
    tool,
    workflow,
)


class TestShortcutDecorators:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_agent_bare(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @agent
            def my_agent(query: str) -> str:
                return f"answer to {query}"

            result = my_agent("test")

        assert result == "answer to test"
        assert my_agent.__name__ == "my_agent"
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "agent"

    def test_agent_with_name(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @agent(name="support-bot")
            def my_agent():
                return "done"

            my_agent()

        spans = self.exporter.get_finished_spans()
        assert spans[0].name == "support-bot"
        assert spans[0].attributes["agentops.observation_type"] == "agent"

    def test_tool_bare(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @tool
            def search(query: str) -> list:
                return ["result"]

            result = search("test")

        assert result == ["result"]
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "tool"
        assert spans[0].attributes["gen_ai.operation.name"] == "execute_tool"

    def test_tool_with_name(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @tool(name="web-search")
            def search():
                return []

            search()

        spans = self.exporter.get_finished_spans()
        assert spans[0].name == "web-search"

    def test_task_bare(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @task
            def process_data():
                return "processed"

            assert process_data() == "processed"

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "span"

    def test_workflow_bare(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @workflow
            def pipeline():
                return "complete"

            assert pipeline() == "complete"

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "span"

    def test_guardrail_bare(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @guardrail
            def check_safety(text: str) -> bool:
                return True

            assert check_safety("hello") is True

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "guardrail"

    def test_generation_bare(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @generation
            def call_llm(prompt: str) -> str:
                return "response"

            assert call_llm("hello") == "response"

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "generation"
        assert spans[0].attributes["gen_ai.operation.name"] == "chat"

    def test_retriever_bare(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @retriever
            def fetch_docs(query: str) -> list:
                return ["doc1", "doc2"]

            result = fetch_docs("search")

        assert result == ["doc1", "doc2"]
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "retriever"

    def test_async_agent(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @agent
            async def async_agent(query: str) -> str:
                return f"async: {query}"

            result = asyncio.run(async_agent("test"))

        assert result == "async: test"
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "agent"

    def test_generation_with_llm_response(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @generation
            def call_openai():
                return {
                    "model": "gpt-4o",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                    "choices": [{"finish_reason": "stop"}],
                }

            call_openai()

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.request.model"] == "gpt-4o"
        assert attrs["gen_ai.usage.input_tokens"] == 10

    def test_multiple_decorators_compose(self):
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):

            @agent
            def my_agent():
                return search_tool("query")

            @tool
            def search_tool(q: str) -> str:
                return "found"

            result = my_agent()

        assert result == "found"
        spans = self.exporter.get_finished_spans()
        assert len(spans) == 2
        types = {s.attributes["agentops.observation_type"] for s in spans}
        assert types == {"agent", "tool"}
