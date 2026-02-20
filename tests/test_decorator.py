"""Tests for the @instrument decorator."""

from __future__ import annotations

import asyncio
import json

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk.instrument.context import (
    trace_context,
    update_current_observation,
)
from agent_ops_sdk.instrument.decorator import instrument
from agent_ops_sdk.instrument.span_types import validate_observation_type


class TestValidateObservationType:
    def test_valid_types(self):
        assert validate_observation_type("agent") == "agent"
        assert validate_observation_type("tool") == "tool"
        assert validate_observation_type("generation") == "generation"
        assert validate_observation_type("span") == "span"

    def test_invalid_falls_back_to_span(self):
        assert validate_observation_type("unknown") == "span"
        assert validate_observation_type("") == "span"


class TestInstrumentDecorator:
    def setup_method(self):
        """Set up a fresh TracerProvider with InMemorySpanExporter for each test."""
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        trace.set_tracer_provider(self.provider)

    def teardown_method(self):
        self.provider.shutdown()

    def test_sync_function(self):
        @instrument
        def add(a: int, b: int) -> int:
            return a + b

        assert add(2, 3) == 5

    def test_sync_function_with_args(self):
        @instrument(as_type="tool", name="my-add")
        def add(a: int, b: int) -> int:
            return a + b

        assert add(2, 3) == 5

    def test_async_function(self):
        @instrument(as_type="generation")
        async def async_add(a: int, b: int) -> int:
            return a + b

        result = asyncio.run(async_add(2, 3))
        assert result == 5

    def test_preserves_function_name(self):
        @instrument(as_type="agent")
        def my_agent():
            pass

        assert my_agent.__name__ == "my_agent"

    def test_preserves_return_value(self):
        @instrument(as_type="span")
        def get_data() -> dict:
            return {"key": "value"}

        assert get_data() == {"key": "value"}

    def test_propagates_exception(self):
        @instrument(as_type="tool")
        def failing_tool():
            raise ValueError("tool error")

        try:
            failing_tool()
            assert False, "Should have raised"
        except ValueError as e:
            assert str(e) == "tool error"

    def test_bare_decorator(self):
        @instrument
        def bare():
            return 42

        assert bare() == 42


class TestInstrumentCreatesSpans:
    """Test that @instrument creates proper OTel spans."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_creates_span_with_observation_type(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="agent", name="my-agent")
            def my_agent():
                return "done"

            my_agent()

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "my-agent"
        assert spans[0].attributes["agentops.observation_type"] == "agent"

    def test_span_type_defaults_to_span(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument
            def my_function():
                return "result"

            my_function()

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "my_function"
        assert spans[0].attributes["agentops.observation_type"] == "span"

    def test_invalid_type_falls_back_to_span(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="invalid", name="test")
            def do_work():
                return "done"

            do_work()

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].attributes["agentops.observation_type"] == "span"

    def test_error_sets_span_status(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="tool")
            def failing():
                raise RuntimeError("oops")

            try:
                failing()
            except RuntimeError:
                pass

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].status.status_code.name == "ERROR"

    def test_captures_function_input(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="agent", name="input-test")
            def greet(name: str, greeting: str = "hello") -> str:
                return f"{greeting} {name}"

            greet("Alice", greeting="hi")

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        raw = spans[0].attributes.get("agentops.input")
        assert raw is not None
        parsed = json.loads(raw)
        assert parsed["name"] == "Alice"
        assert parsed["greeting"] == "hi"

    def test_captures_function_output(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="agent", name="output-test")
            def compute(x: int) -> dict:
                return {"result": x * 2}

            compute(5)

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        raw = spans[0].attributes.get("agentops.output")
        assert raw is not None
        parsed = json.loads(raw)
        assert parsed["result"] == 10

    def test_tool_type_captures_tool_io(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="tool", name="tool-io-test")
            def search(query: str) -> list:
                return [{"title": "Result 1"}]

            search("test query")

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert "agentops.input" in attrs
        assert "agentops.output" in attrs
        assert "agentops.tool_input" in attrs
        assert "agentops.tool_output" in attrs
        assert json.loads(attrs["agentops.tool_input"])["query"] == "test query"
        assert json.loads(attrs["agentops.tool_output"])[0]["title"] == "Result 1"

    def test_retriever_type_auto_sets_retrieved_docs(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="retriever", name="rag-search")
            def retrieve(query: str) -> list:
                return ["doc1: relevant info", "doc2: more info"]

            retrieve("search query")

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        attrs = spans[0].attributes
        assert "agentops.retrieved_docs" in attrs
        docs = json.loads(attrs["agentops.retrieved_docs"])
        assert len(docs) == 2
        assert "relevant info" in docs[0]


class TestTraceContextNewFields:
    """Test tenant_id, request_id, workflow_id in trace_context."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_tenant_id_propagates(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="agent")
            def my_agent():
                return "done"

            with trace_context(tenant_id="tenant-abc"):
                my_agent()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes.get("agentops.tenant_id") == "tenant-abc"

    def test_request_id_propagates(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="agent")
            def my_agent():
                return "done"

            with trace_context(request_id="req-123"):
                my_agent()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes.get("agentops.request_id") == "req-123"

    def test_workflow_id_propagates(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="agent")
            def my_agent():
                return "done"

            with trace_context(workflow_id="wf-pipeline-001"):
                my_agent()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes.get("agentops.workflow_id") == "wf-pipeline-001"

    def test_all_ids_together(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="agent")
            def my_agent():
                return "done"

            with trace_context(
                user_id="user-1",
                session_id="sess-1",
                tenant_id="tenant-x",
                request_id="req-99",
                workflow_id="wf-main",
            ):
                my_agent()

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["agentops.user_id"] == "user-1"
        assert attrs["agentops.session_id"] == "sess-1"
        assert attrs["agentops.tenant_id"] == "tenant-x"
        assert attrs["agentops.request_id"] == "req-99"
        assert attrs["agentops.workflow_id"] == "wf-main"


class TestUpdateCurrentObservationNewFields:
    """Test prompt_template_id, prompt_hash, cache_hit, cost, provider, etc."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_prompt_template_and_hash(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def call_llm(prompt: str):
                update_current_observation(
                    model="gpt-4o",
                    prompt_template_id="tmpl-customer-support-v2",
                    prompt_hash="abc123def456",
                )
                return "response"

            call_llm("hello")

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["agentops.prompt_template_id"] == "tmpl-customer-support-v2"
        assert attrs["agentops.prompt_hash"] == "abc123def456"
        assert attrs["gen_ai.request.model"] == "gpt-4o"

    def test_cache_hit(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def cached_call():
                update_current_observation(cache_hit=True)
                return "cached response"

            cached_call()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.cache_hit"] is True

    def test_cost(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def expensive_call():
                update_current_observation(
                    model="gpt-4o",
                    cost=0.0035,
                    usage_input_tokens=500,
                    usage_output_tokens=200,
                )
                return "result"

            expensive_call()

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["agentops.cost"] == 0.0035
        assert attrs["gen_ai.usage.input_tokens"] == 500
        assert attrs["gen_ai.usage.output_tokens"] == 200
        assert attrs["gen_ai.usage.total_tokens"] == 700

    def test_provider_and_genai_params(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def llm_call():
                update_current_observation(
                    provider="openai",
                    temperature=0.7,
                    max_tokens=1024,
                    finish_reason="stop",
                )
                return "done"

            llm_call()

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.system"] == "openai"
        assert attrs["gen_ai.request.temperature"] == 0.7
        assert attrs["gen_ai.request.max_tokens"] == 1024
        assert attrs["gen_ai.response.finish_reason"] == "stop"


class TestLLMExtractorEnrichment:
    """Test auto-detection of provider and finish_reason."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider_otel = TracerProvider()
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        self.provider_otel.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider_otel.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider_otel.shutdown()

    def test_dict_response_detects_openai_provider(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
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
        assert attrs["gen_ai.system"] == "openai"
        assert attrs["gen_ai.response.finish_reason"] == "stop"
        assert attrs["gen_ai.usage.input_tokens"] == 10
        assert attrs["gen_ai.usage.output_tokens"] == 20

    def test_dict_response_detects_anthropic_provider(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def call_claude():
                return {
                    "model": "claude-3-opus",
                    "usage": {"input_tokens": 50, "output_tokens": 100},
                    "stop_reason": "end_turn",
                }

            call_claude()

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.request.model"] == "claude-3-opus"
        assert attrs["gen_ai.system"] == "anthropic"
        assert attrs["gen_ai.response.finish_reason"] == "end_turn"


class TestOperationNameAutoSet:
    """Test gen_ai.operation.name is auto-set based on observation type."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_generation_maps_to_chat(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def llm_call():
                return "response"

            llm_call()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.operation.name"] == "chat"

    def test_tool_maps_to_execute_tool(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="tool")
            def my_tool():
                return "result"

            my_tool()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.operation.name"] == "execute_tool"

    def test_agent_maps_to_invoke_agent(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="agent")
            def my_agent():
                return "done"

            my_agent()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.operation.name"] == "invoke_agent"

    def test_embedding_maps_to_embeddings(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="embedding")
            def embed():
                return [0.1, 0.2, 0.3]

            embed()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.operation.name"] == "embeddings"

    def test_span_type_has_no_operation_name(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="span")
            def plain_work():
                return "ok"

            plain_work()

        spans = self.exporter.get_finished_spans()
        assert "gen_ai.operation.name" not in spans[0].attributes


class TestErrorTypeCaptured:
    """Test error.type is auto-captured from exception class name."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_sync_error_type(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="tool")
            def failing():
                raise ValueError("bad value")

            try:
                failing()
            except ValueError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["error.type"] == "ValueError"

    def test_async_error_type(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            async def async_failing():
                raise RuntimeError("timeout")

            try:
                asyncio.run(async_failing())
            except RuntimeError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["error.type"] == "RuntimeError"


class TestResponseIdAutoExtracted:
    """Test gen_ai.response.id is auto-extracted from LLM responses."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_dict_response_id(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def call_llm():
                return {
                    "id": "chatcmpl-abc123",
                    "model": "gpt-4o",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                    "choices": [{"finish_reason": "stop"}],
                }

            call_llm()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.response.id"] == "chatcmpl-abc123"

    def test_object_response_id(self):
        from unittest.mock import patch

        class FakeResponse:
            id = "resp-xyz789"
            model = "gpt-4o-mini"
            usage = type("U", (), {"prompt_tokens": 5, "completion_tokens": 10})()

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def call_llm():
                return FakeResponse()

            call_llm()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.response.id"] == "resp-xyz789"


class TestUpdateObservationGenAIParams:
    """Test manually setting GenAI Recommended params via update_current_observation."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("agent_ops_sdk")

    def teardown_method(self):
        self.provider.shutdown()

    def test_top_p_and_penalties(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def call_llm():
                update_current_observation(
                    top_p=0.9,
                    frequency_penalty=0.5,
                    presence_penalty=0.3,
                )
                return "response"

            call_llm()

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.request.top_p"] == 0.9
        assert attrs["gen_ai.request.frequency_penalty"] == 0.5
        assert attrs["gen_ai.request.presence_penalty"] == 0.3

    def test_response_id_and_model_manual(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def call_llm():
                update_current_observation(
                    response_id="chatcmpl-manual-123",
                    response_model="gpt-4o-2024-08-06",
                )
                return "response"

            call_llm()

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.response.id"] == "chatcmpl-manual-123"
        assert attrs["gen_ai.response.model"] == "gpt-4o-2024-08-06"

    def test_conversation_id(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def call_llm():
                update_current_observation(
                    conversation_id="conv-thread-456",
                )
                return "response"

            call_llm()

        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.conversation.id"] == "conv-thread-456"

    def test_provider_sets_both_system_and_provider_name(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def call_llm():
                update_current_observation(provider="anthropic")
                return "response"

            call_llm()

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.system"] == "anthropic"
        assert attrs["gen_ai.provider.name"] == "anthropic"

    def test_finish_reason_sets_both_singular_and_tuple(self):
        from unittest.mock import patch
        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=self._tracer):
            @instrument(as_type="generation")
            def call_llm():
                update_current_observation(finish_reason="stop")
                return "response"

            call_llm()

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.response.finish_reason"] == "stop"
        assert attrs["gen_ai.response.finish_reasons"] == ("stop",)
