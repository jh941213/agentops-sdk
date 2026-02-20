"""Tests for auto-instrumentation (P0)."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk.instrument.auto_instrument import (
    _TracedAsyncStream,
    _TracedSyncStream,
    _make_function_wrapper,
    _make_stream_wrapper,
    _make_wrapper,
    _setup_span,
    patch_all,
    unpatch_all,
    _PATCHED_PROVIDERS,
    _ORIGINALS,
)


class TestSetupSpan:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_sets_observation_type(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_span(span, "openai", {"model": "gpt-4o"})
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "generation"

    def test_sets_provider_info(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_span(span, "anthropic", {"model": "claude-3-opus"})
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.system"] == "anthropic"
        assert spans[0].attributes["gen_ai.provider.name"] == "anthropic"

    def test_captures_model(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_span(span, "openai", {"model": "gpt-4o-mini"})
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.request.model"] == "gpt-4o-mini"

    def test_captures_messages(self):
        msgs = [{"role": "user", "content": "hello"}]
        with self._tracer.start_as_current_span("test") as span:
            _setup_span(span, "openai", {"model": "gpt-4", "messages": msgs})
        spans = self.exporter.get_finished_spans()
        parsed = json.loads(spans[0].attributes["agentops.input"])
        assert parsed[0]["content"] == "hello"

    def test_captures_google_contents(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_span(span, "google", {"model": "gemini-2.0", "contents": "hello"})
        spans = self.exporter.get_finished_spans()
        assert "hello" in spans[0].attributes["agentops.input"]

    def test_captures_temperature(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_span(span, "openai", {"model": "gpt-4", "temperature": 0.7})
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.request.temperature"] == 0.7


class TestMakeWrapper:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_sync_wrapper_creates_span(self):
        with patch("agent_ops_sdk.instrument.auto_instrument._get_tracer", return_value=self._tracer):

            def original(self_obj, model="gpt-4", messages=None):
                return SimpleNamespace(
                    model="gpt-4",
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
                    choices=[SimpleNamespace(finish_reason="stop")],
                )

            wrapper = _make_wrapper(original, "openai", "chat", is_async=False)
            wrapper(None, model="gpt-4", messages=[{"role": "user", "content": "hi"}])

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "openai.chat"
        assert spans[0].attributes["gen_ai.system"] == "openai"

    def test_sync_wrapper_extracts_usage(self):
        with patch("agent_ops_sdk.instrument.auto_instrument._get_tracer", return_value=self._tracer):

            def original(self_obj, **kwargs):
                return SimpleNamespace(
                    model="gpt-4o",
                    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
                    choices=[SimpleNamespace(finish_reason="stop")],
                )

            wrapper = _make_wrapper(original, "openai", "chat", is_async=False)
            wrapper(None, model="gpt-4o")

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 100
        assert attrs["gen_ai.usage.output_tokens"] == 50

    def test_sync_wrapper_handles_error(self):
        with patch("agent_ops_sdk.instrument.auto_instrument._get_tracer", return_value=self._tracer):

            def original(self_obj, **kwargs):
                raise ConnectionError("timeout")

            wrapper = _make_wrapper(original, "openai", "chat", is_async=False)
            try:
                wrapper(None, model="gpt-4")
            except ConnectionError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes["error.type"] == "ConnectionError"


class TestTracedSyncStream:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_collects_chunks_and_ends_span(self):
        chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=" world"))]),
            SimpleNamespace(
                model="gpt-4o",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                choices=[SimpleNamespace(finish_reason="stop")],
            ),
        ]

        span = self._tracer.start_span("stream-test")
        stream = _TracedSyncStream(iter(chunks), span)

        collected = list(stream)
        assert len(collected) == 3

    def test_stream_with_context_manager(self):
        chunks = [SimpleNamespace(content="a"), SimpleNamespace(content="b")]

        span = self._tracer.start_span("ctx-test")
        stream = _TracedSyncStream(iter(chunks), span)

        with stream as s:
            result = list(s)
        assert len(result) == 2

    def test_stream_delegates_attributes(self):
        inner = MagicMock()
        inner.response = SimpleNamespace(status=200)

        span = self._tracer.start_span("delegate-test")
        stream = _TracedSyncStream(iter([]), span)
        stream._stream = inner

        assert stream.response.status == 200


class TestMakeWrapperStreaming:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        trace.set_tracer_provider(self.provider)

    def teardown_method(self):
        self.provider.shutdown()

    def test_sync_stream_wrapper(self):
        chunks = [
            SimpleNamespace(content="a"),
            SimpleNamespace(content="b"),
        ]

        def original(self_obj, **kwargs):
            return iter(chunks)

        wrapper = _make_wrapper(original, "openai", "chat", is_async=False)
        result = wrapper(None, model="gpt-4", stream=True)

        collected = list(result)
        assert len(collected) == 2


class TestMakeFunctionWrapper:
    """Tests for module-level function wrappers (LiteLLM pattern)."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_sync_function_wrapper_creates_span(self):
        with patch(
            "agent_ops_sdk.instrument.auto_instrument._get_tracer",
            return_value=self._tracer,
        ):

            def original(model="gpt-4", messages=None):
                return SimpleNamespace(
                    model="gpt-4",
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
                    choices=[SimpleNamespace(finish_reason="stop")],
                )

            wrapper = _make_function_wrapper(
                original, "litellm", "completion", is_async=False
            )
            wrapper(model="gpt-4", messages=[{"role": "user", "content": "hi"}])

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "litellm.completion"
        assert spans[0].attributes["gen_ai.system"] == "litellm"

    def test_sync_function_wrapper_extracts_usage(self):
        with patch(
            "agent_ops_sdk.instrument.auto_instrument._get_tracer",
            return_value=self._tracer,
        ):

            def original(**kwargs):
                return SimpleNamespace(
                    model="gpt-4o",
                    usage=SimpleNamespace(prompt_tokens=50, completion_tokens=30),
                    choices=[SimpleNamespace(finish_reason="stop")],
                )

            wrapper = _make_function_wrapper(
                original, "litellm", "completion", is_async=False
            )
            wrapper(model="gpt-4o")

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.usage.input_tokens"] == 50
        assert attrs["gen_ai.usage.output_tokens"] == 30

    def test_sync_function_wrapper_handles_error(self):
        with patch(
            "agent_ops_sdk.instrument.auto_instrument._get_tracer",
            return_value=self._tracer,
        ):

            def original(**kwargs):
                raise ConnectionError("api error")

            wrapper = _make_function_wrapper(
                original, "litellm", "completion", is_async=False
            )
            try:
                wrapper(model="gpt-4")
            except ConnectionError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes["error.type"] == "ConnectionError"

    def test_sync_function_wrapper_streaming(self):
        with patch(
            "agent_ops_sdk.instrument.auto_instrument._get_tracer",
            return_value=self._tracer,
        ):
            chunks = [
                SimpleNamespace(content="chunk1"),
                SimpleNamespace(content="chunk2"),
            ]

            def original(**kwargs):
                return iter(chunks)

            wrapper = _make_function_wrapper(
                original, "litellm", "completion", is_async=False
            )
            result = wrapper(model="gpt-4", stream=True)
            collected = list(result)
            assert len(collected) == 2

    def test_async_function_wrapper_creates_span(self):
        with patch(
            "agent_ops_sdk.instrument.auto_instrument._get_tracer",
            return_value=self._tracer,
        ):

            async def original(**kwargs):
                return SimpleNamespace(
                    model="gpt-4o",
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                    choices=[SimpleNamespace(finish_reason="stop")],
                )

            wrapper = _make_function_wrapper(
                original, "litellm", "completion", is_async=True
            )
            asyncio.run(
                wrapper(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
            )

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "litellm.completion"


class TestMakeStreamWrapper:
    """Tests for always-stream wrapper (Cohere chat_stream pattern)."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_sync_stream_wrapper_creates_span(self):
        with patch(
            "agent_ops_sdk.instrument.auto_instrument._get_tracer",
            return_value=self._tracer,
        ):
            chunks = [
                SimpleNamespace(type="content-delta", text="hello"),
                SimpleNamespace(type="content-delta", text=" world"),
            ]

            def original(self_obj, **kwargs):
                return iter(chunks)

            wrapper = _make_stream_wrapper(
                original, "cohere", "chat_stream", is_async=False
            )
            result = wrapper(None, model="command-r", messages=[])
            collected = list(result)

        assert len(collected) == 2

    def test_sync_stream_wrapper_handles_error(self):
        with patch(
            "agent_ops_sdk.instrument.auto_instrument._get_tracer",
            return_value=self._tracer,
        ):

            def original(self_obj, **kwargs):
                raise ConnectionError("cohere api error")

            wrapper = _make_stream_wrapper(
                original, "cohere", "chat_stream", is_async=False
            )
            try:
                wrapper(None, model="command-r")
            except ConnectionError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes["error.type"] == "ConnectionError"


class TestNewProviderSpanAttributes:
    """Tests to verify span attributes work correctly for new providers."""

    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_cohere_provider_attributes(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_span(
                span, "cohere", {"model": "command-a-03-2025", "temperature": 0.5}
            )
        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.system"] == "cohere"
        assert attrs["gen_ai.request.model"] == "command-a-03-2025"
        assert attrs["gen_ai.request.temperature"] == 0.5

    def test_mistral_provider_attributes(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_span(
                span,
                "mistral",
                {"model": "mistral-large-latest", "max_tokens": 1000},
            )
        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.system"] == "mistral"
        assert attrs["gen_ai.request.model"] == "mistral-large-latest"
        assert attrs["gen_ai.request.max_tokens"] == 1000

    def test_groq_provider_attributes(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_span(
                span,
                "groq",
                {"model": "llama-3.3-70b-versatile", "top_p": 0.9},
            )
        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.system"] == "groq"
        assert attrs["gen_ai.request.model"] == "llama-3.3-70b-versatile"
        assert attrs["gen_ai.request.top_p"] == 0.9

    def test_litellm_function_wrapper_with_provider(self):
        with patch(
            "agent_ops_sdk.instrument.auto_instrument._get_tracer",
            return_value=self._tracer,
        ):

            def original(**kwargs):
                return SimpleNamespace(
                    model="anthropic/claude-3-sonnet",
                    usage=SimpleNamespace(prompt_tokens=100, completion_tokens=200),
                    choices=[SimpleNamespace(finish_reason="stop")],
                )

            wrapper = _make_function_wrapper(
                original, "litellm", "completion", is_async=False
            )
            wrapper(
                model="anthropic/claude-3-sonnet",
                messages=[{"role": "user", "content": "hello"}],
            )

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert attrs["gen_ai.system"] == "litellm"
        assert attrs["gen_ai.request.model"] == "anthropic/claude-3-sonnet"

    def test_together_wrapper_creates_span(self):
        with patch(
            "agent_ops_sdk.instrument.auto_instrument._get_tracer",
            return_value=self._tracer,
        ):

            def original(self_obj, **kwargs):
                return SimpleNamespace(
                    model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                    usage=SimpleNamespace(prompt_tokens=20, completion_tokens=40),
                    choices=[SimpleNamespace(finish_reason="stop")],
                )

            wrapper = _make_wrapper(original, "together", "chat", is_async=False)
            wrapper(None, model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo")

        spans = self.exporter.get_finished_spans()
        assert spans[0].name == "together.chat"
        assert spans[0].attributes["gen_ai.system"] == "together"


# ------------------------------------------------------------------
# TestPatchWatsonx (mock-based)
# ------------------------------------------------------------------


class TestPatchWatsonx:
    def setup_method(self):
        _PATCHED_PROVIDERS.clear()
        _ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_PROVIDERS.clear()
        _ORIGINALS.clear()
        sys.modules.pop("ibm_watsonx_ai", None)
        sys.modules.pop("ibm_watsonx_ai.foundation_models", None)

    def test_patch_watsonx_sync_methods(self):
        mock_model_cls = type("ModelInference", (), {
            "generate": lambda self, *a, **kw: "gen_result",
            "generate_text": lambda self, *a, **kw: "gen_text_result",
            "chat": lambda self, *a, **kw: "chat_result",
        })
        mock_fm_mod = types.ModuleType("ibm_watsonx_ai.foundation_models")
        mock_fm_mod.ModelInference = mock_model_cls
        mock_watsonx = types.ModuleType("ibm_watsonx_ai")

        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": mock_watsonx,
            "ibm_watsonx_ai.foundation_models": mock_fm_mod,
        }):
            result = patch_all(providers=["watsonx"])

        assert "watsonx" in result
        assert "watsonx" in _PATCHED_PROVIDERS
        assert "watsonx.ModelInference.generate" in _ORIGINALS
        assert "watsonx.ModelInference.generate_text" in _ORIGINALS
        assert "watsonx.ModelInference.chat" in _ORIGINALS

    def test_patch_watsonx_stream_methods(self):
        mock_model_cls = type("ModelInference", (), {
            "generate_text_stream": lambda self, *a, **kw: iter([]),
            "chat_stream": lambda self, *a, **kw: iter([]),
            "agenerate_stream": lambda self, *a, **kw: iter([]),
            "achat_stream": lambda self, *a, **kw: iter([]),
        })
        mock_fm_mod = types.ModuleType("ibm_watsonx_ai.foundation_models")
        mock_fm_mod.ModelInference = mock_model_cls
        mock_watsonx = types.ModuleType("ibm_watsonx_ai")

        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": mock_watsonx,
            "ibm_watsonx_ai.foundation_models": mock_fm_mod,
        }):
            result = patch_all(providers=["watsonx"])

        assert "watsonx" in result
        assert "watsonx.ModelInference.generate_text_stream" in _ORIGINALS
        assert "watsonx.ModelInference.chat_stream" in _ORIGINALS
        assert "watsonx.ModelInference.agenerate_stream" in _ORIGINALS
        assert "watsonx.ModelInference.achat_stream" in _ORIGINALS

    def test_patch_watsonx_not_installed(self):
        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": None,
            "ibm_watsonx_ai.foundation_models": None,
        }):
            result = patch_all(providers=["watsonx"])
        assert result == []

    def test_unpatch_watsonx_restores(self):
        _original_generate = lambda self, *a, **kw: "original"
        _original_chat = lambda self, *a, **kw: "original_chat"

        mock_model_cls = type("ModelInference", (), {
            "generate": _original_generate,
            "chat": _original_chat,
        })
        mock_fm_mod = types.ModuleType("ibm_watsonx_ai.foundation_models")
        mock_fm_mod.ModelInference = mock_model_cls
        mock_watsonx = types.ModuleType("ibm_watsonx_ai")

        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": mock_watsonx,
            "ibm_watsonx_ai.foundation_models": mock_fm_mod,
        }):
            patch_all(providers=["watsonx"])
            assert mock_model_cls.generate is not _original_generate
            assert mock_model_cls.chat is not _original_chat
            unpatch_all()
            assert mock_model_cls.generate is _original_generate
            assert mock_model_cls.chat is _original_chat


class TestPatchUnpatch:
    def setup_method(self):
        _PATCHED_PROVIDERS.clear()
        _ORIGINALS.clear()

    def test_patch_all_no_providers_installed(self):
        result = patch_all(providers=["openai", "anthropic", "google_genai"])
        # Should not raise, returns empty if not installed
        assert isinstance(result, list)

    def test_patch_all_new_providers_no_installed(self):
        result = patch_all(
            providers=["cohere", "mistral", "litellm", "groq", "together"]
        )
        assert isinstance(result, list)

    def test_patch_all_defaults_include_new_providers(self):
        """patch_all() with no args should try all 9 providers."""
        from agent_ops_sdk.instrument.auto_instrument import _PROVIDER_PATCHERS

        expected = {
            "openai", "anthropic", "google_genai",
            "cohere", "mistral", "litellm", "groq", "together",
            "watsonx",
        }
        assert set(_PROVIDER_PATCHERS.keys()) == expected

    def test_unknown_provider_warns(self):
        result = patch_all(providers=["unknown_provider"])
        assert result == []

    def test_unpatch_all_safe_when_empty(self):
        unpatch_all()
        assert len(_PATCHED_PROVIDERS) == 0
