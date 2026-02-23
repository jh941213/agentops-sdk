"""Tests for callback integrations."""

from __future__ import annotations

from types import SimpleNamespace

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk.integration.callbacks import (
    DSPyCallbackHandler,
    LangChainCallbackHandler,
)


class TestLangChainCallbackHandler:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))

    def teardown_method(self):
        self.provider.shutdown()

    def test_records_chain_and_llm_spans(self):
        handler = LangChainCallbackHandler()
        handler._tracer = self.provider.get_tracer("test-langchain")

        handler.on_chain_start({"id": "chain"}, {"q": "hello"}, run_id="c1")
        handler.on_llm_start({"id": "llm"}, ["hello"], run_id="l1", parent_run_id="c1")
        handler.on_llm_end(
            SimpleNamespace(
                model="gpt-4o",
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2),
            ),
            run_id="l1",
        )
        handler.on_chain_end({"result": "ok"}, run_id="c1")

        spans = self.exporter.get_finished_spans()
        names = {s.name for s in spans}
        assert "langchain.chain" in names
        assert "langchain.llm" in names


class TestDSPyCallbackHandler:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))

    def teardown_method(self):
        self.provider.shutdown()

    def test_records_module_and_lm_spans(self):
        handler = DSPyCallbackHandler()
        handler._tracer = self.provider.get_tracer("test-dspy")

        class _Module:
            pass

        class _LM:
            pass

        handler.on_module_start("m1", instance=_Module(), inputs={})
        handler.on_lm_start("l1", instance=_LM(), parent_call_id="m1")
        handler.on_lm_end("l1", outputs={"answer": "ok"})
        handler.on_module_end("m1", outputs={"done": True})

        spans = self.exporter.get_finished_spans()
        names = {s.name for s in spans}
        assert "dspy.module" in names
        assert "dspy.lm" in names
