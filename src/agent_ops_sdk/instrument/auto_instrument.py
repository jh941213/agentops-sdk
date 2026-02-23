"""Auto-instrumentation for LLM providers.

Patches known LLM SDKs to automatically create tracing spans for API calls.
No user code changes required.

Supported providers:
    - OpenAI (v1+)
    - Anthropic
    - Google GenAI
    - Cohere (v2)
    - Mistral AI
    - LiteLLM
    - Groq
    - Together AI
    - IBM Watsonx

Usage:
    client = AgentOpsClient(db_url="...", auto_instrument=True)
    # All LLM calls are now automatically traced
"""

from __future__ import annotations

import builtins
import functools
import importlib.metadata
import logging
import re
import sys
from typing import Any

from opentelemetry.trace import StatusCode

from agent_ops_sdk.instrument._traced_streams import (
    _BaseTracedAsyncStream,
    _BaseTracedSyncStream,
)
from agent_ops_sdk.instrument.context import _apply_baggage_to_span
from agent_ops_sdk.instrument.decorator import (
    _apply_llm_attributes,
    _get_tracer,
    _safe_serialize,
)
from agent_ops_sdk.instrument.llm_extractors import extract_llm_usage

logger = logging.getLogger("agent_ops_sdk.instrument.auto_instrument")

# Store original methods for unpatch
_ORIGINALS: dict[str, Any] = {}
_PATCHED_PROVIDERS: set[str] = set()
_IMPORT_HOOK_ENABLED = False
_ORIGINAL_IMPORT = builtins.__import__
_AUTO_IMPORT_PROVIDERS: set[str] = set()
_PATCH_IN_PROGRESS: set[str] = set()

_PROVIDER_VERSION_GATES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    # provider: (distribution_name, min_version, module prefixes)
    "openai": ("openai", "1.0.0", ("openai",)),
    "anthropic": ("anthropic", "0.32.0", ("anthropic",)),
    "google_genai": ("google-genai", "0.1.0", ("google.genai",)),
    "cohere": ("cohere", "5.0.0", ("cohere",)),
    "mistral": ("mistralai", "1.0.0", ("mistralai",)),
    "litellm": ("litellm", "1.0.0", ("litellm",)),
    "groq": ("groq", "0.5.0", ("groq",)),
    "together": ("together", "1.0.0", ("together",)),
    "watsonx": ("ibm-watsonx-ai", "1.0.0", ("ibm_watsonx_ai",)),
}


def _version_tuple(version_text: str) -> tuple[int, ...]:
    """Convert loose version strings to comparable integer tuples."""
    parts = re.findall(r"\d+", version_text)
    return tuple(int(p) for p in parts[:4]) if parts else (0,)


def _is_version_supported(provider: str) -> bool:
    """Return whether installed package version satisfies the minimum gate."""
    gate = _PROVIDER_VERSION_GATES.get(provider)
    if gate is None:
        return True

    dist_name, min_version, _ = gate
    try:
        installed = importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return False
    except Exception:
        logger.debug("Could not resolve version for %s", dist_name, exc_info=True)
        return True

    supported = _version_tuple(installed) >= _version_tuple(min_version)
    if not supported:
        logger.info(
            "Skipping %s instrumentation: installed %s < required %s",
            provider,
            installed,
            min_version,
        )
    return supported


# ------------------------------------------------------------------
# Stream wrappers (LLM provider: extract model/tokens on finalize)
# ------------------------------------------------------------------


class _TracedSyncStream(_BaseTracedSyncStream):
    """Sync stream wrapper that extracts LLM attributes on finalize."""

    __slots__ = ()

    def _on_finalize(self) -> None:
        for chunk in reversed(self._chunks):
            info = extract_llm_usage(chunk)
            if info:
                _apply_llm_attributes(self._span, chunk)
                break


class _TracedAsyncStream(_BaseTracedAsyncStream):
    """Async stream wrapper that extracts LLM attributes on finalize."""

    __slots__ = ()

    def _on_finalize(self) -> None:
        for chunk in reversed(self._chunks):
            info = extract_llm_usage(chunk)
            if info:
                _apply_llm_attributes(self._span, chunk)
                break


# ------------------------------------------------------------------
# Span setup helper
# ------------------------------------------------------------------


def _operation_to_gen_ai_name(operation: str) -> str:
    """Map SDK method operations to GenAI semantic operation names."""
    lowered = operation.lower()
    if "embedding" in lowered:
        return "embeddings"
    if "image" in lowered:
        return "image_generation"
    return "chat"


def _setup_span(
    span: Any,
    provider: str,
    kwargs: dict[str, Any],
    *,
    operation: str = "chat",
) -> None:
    """Set common span attributes for auto-instrumented calls."""
    span.set_attribute("agentops.observation_type", "generation")
    span.set_attribute("gen_ai.operation.name", _operation_to_gen_ai_name(operation))
    span.set_attribute("gen_ai.system", provider)
    span.set_attribute("gen_ai.provider.name", provider)
    _apply_baggage_to_span(span)

    model = kwargs.get("model") or kwargs.get("model_id")
    if model:
        span.set_attribute("gen_ai.request.model", str(model))

    # Capture input (messages for OpenAI/Anthropic, contents for Google)
    payload = (
        kwargs.get("messages")
        or kwargs.get("contents")
        or kwargs.get("input")
        or kwargs.get("prompt")
        or kwargs.get("instructions")
    )
    if payload is not None:
        span.set_attribute("agentops.input", _safe_serialize(payload))

    # Capture optional generation parameters
    for key, attr in (
        ("temperature", "gen_ai.request.temperature"),
        ("max_tokens", "gen_ai.request.max_tokens"),
        ("max_output_tokens", "gen_ai.request.max_tokens"),
        ("top_p", "gen_ai.request.top_p"),
    ):
        val = kwargs.get(key)
        if val is not None:
            span.set_attribute(attr, val)


# ------------------------------------------------------------------
# Generic wrapper factories
# ------------------------------------------------------------------


def _make_wrapper(
    original: Any,
    provider: str,
    operation: str,
    *,
    is_async: bool = False,
) -> Any:
    """Create a traced wrapper for an LLM provider method."""
    span_name = f"{provider}.{operation}"

    if is_async:

        @functools.wraps(original)
        async def async_wrapper(self_obj: Any, *args: Any, **kwargs: Any) -> Any:
            is_stream = kwargs.get("stream", False)

            if is_stream:
                span = _get_tracer().start_span(span_name)
                _setup_span(span, provider, kwargs, operation=operation)
                try:
                    result = await original(self_obj, *args, **kwargs)
                    return _TracedAsyncStream(result, span)
                except Exception as exc:
                    span.set_status(StatusCode.ERROR, str(exc))
                    span.record_exception(exc)
                    span.set_attribute("error.type", type(exc).__name__)
                    span.end()
                    raise

            with _get_tracer().start_as_current_span(span_name) as span:
                _setup_span(span, provider, kwargs, operation=operation)
                try:
                    result = await original(self_obj, *args, **kwargs)
                    _apply_llm_attributes(span, result)
                    span.set_attribute(
                        "agentops.output", _safe_serialize(result)
                    )
                    return result
                except Exception as exc:
                    span.set_status(StatusCode.ERROR, str(exc))
                    span.record_exception(exc)
                    span.set_attribute("error.type", type(exc).__name__)
                    raise

        return async_wrapper

    @functools.wraps(original)
    def sync_wrapper(self_obj: Any, *args: Any, **kwargs: Any) -> Any:
        is_stream = kwargs.get("stream", False)

        if is_stream:
            span = _get_tracer().start_span(span_name)
            _setup_span(span, provider, kwargs, operation=operation)
            try:
                result = original(self_obj, *args, **kwargs)
                return _TracedSyncStream(result, span)
            except Exception as exc:
                span.set_status(StatusCode.ERROR, str(exc))
                span.record_exception(exc)
                span.set_attribute("error.type", type(exc).__name__)
                span.end()
                raise

        with _get_tracer().start_as_current_span(span_name) as span:
            _setup_span(span, provider, kwargs, operation=operation)
            try:
                result = original(self_obj, *args, **kwargs)
                _apply_llm_attributes(span, result)
                span.set_attribute("agentops.output", _safe_serialize(result))
                return result
            except Exception as exc:
                span.set_status(StatusCode.ERROR, str(exc))
                span.record_exception(exc)
                span.set_attribute("error.type", type(exc).__name__)
                raise

    return sync_wrapper


def _make_stream_wrapper(
    original: Any,
    provider: str,
    operation: str,
    *,
    is_async: bool = False,
) -> Any:
    """Create a traced wrapper for methods that always return a stream."""
    span_name = f"{provider}.{operation}"

    if is_async:

        @functools.wraps(original)
        async def async_wrapper(self_obj: Any, *args: Any, **kwargs: Any) -> Any:
            span = _get_tracer().start_span(span_name)
            _setup_span(span, provider, kwargs, operation=operation)
            try:
                result = await original(self_obj, *args, **kwargs)
                return _TracedAsyncStream(result, span)
            except Exception as exc:
                span.set_status(StatusCode.ERROR, str(exc))
                span.record_exception(exc)
                span.set_attribute("error.type", type(exc).__name__)
                span.end()
                raise

        return async_wrapper

    @functools.wraps(original)
    def sync_wrapper(self_obj: Any, *args: Any, **kwargs: Any) -> Any:
        span = _get_tracer().start_span(span_name)
        _setup_span(span, provider, kwargs, operation=operation)
        try:
            result = original(self_obj, *args, **kwargs)
            return _TracedSyncStream(result, span)
        except Exception as exc:
            span.set_status(StatusCode.ERROR, str(exc))
            span.record_exception(exc)
            span.set_attribute("error.type", type(exc).__name__)
            span.end()
            raise

    return sync_wrapper


def _make_function_wrapper(
    original: Any,
    provider: str,
    operation: str,
    *,
    is_async: bool = False,
) -> Any:
    """Create a traced wrapper for module-level functions (no self parameter)."""
    span_name = f"{provider}.{operation}"

    if is_async:

        @functools.wraps(original)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            is_stream = kwargs.get("stream", False)

            if is_stream:
                span = _get_tracer().start_span(span_name)
                _setup_span(span, provider, kwargs, operation=operation)
                try:
                    result = await original(*args, **kwargs)
                    return _TracedAsyncStream(result, span)
                except Exception as exc:
                    span.set_status(StatusCode.ERROR, str(exc))
                    span.record_exception(exc)
                    span.set_attribute("error.type", type(exc).__name__)
                    span.end()
                    raise

            with _get_tracer().start_as_current_span(span_name) as span:
                _setup_span(span, provider, kwargs, operation=operation)
                try:
                    result = await original(*args, **kwargs)
                    _apply_llm_attributes(span, result)
                    span.set_attribute(
                        "agentops.output", _safe_serialize(result)
                    )
                    return result
                except Exception as exc:
                    span.set_status(StatusCode.ERROR, str(exc))
                    span.record_exception(exc)
                    span.set_attribute("error.type", type(exc).__name__)
                    raise

        return async_wrapper

    @functools.wraps(original)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        is_stream = kwargs.get("stream", False)

        if is_stream:
            span = _get_tracer().start_span(span_name)
            _setup_span(span, provider, kwargs, operation=operation)
            try:
                result = original(*args, **kwargs)
                return _TracedSyncStream(result, span)
            except Exception as exc:
                span.set_status(StatusCode.ERROR, str(exc))
                span.record_exception(exc)
                span.set_attribute("error.type", type(exc).__name__)
                span.end()
                raise

        with _get_tracer().start_as_current_span(span_name) as span:
            _setup_span(span, provider, kwargs, operation=operation)
            try:
                result = original(*args, **kwargs)
                _apply_llm_attributes(span, result)
                span.set_attribute("agentops.output", _safe_serialize(result))
                return result
            except Exception as exc:
                span.set_status(StatusCode.ERROR, str(exc))
                span.record_exception(exc)
                span.set_attribute("error.type", type(exc).__name__)
                raise

    return sync_wrapper


# ------------------------------------------------------------------
# Provider-specific patchers
# ------------------------------------------------------------------


def _patch_openai_method(
    *,
    module: Any,
    class_name: str,
    method_name: str,
    key: str,
    operation: str,
    is_async: bool = False,
    stream_only: bool = False,
) -> bool:
    """Patch a single OpenAI class method and store original for restoration."""
    cls = getattr(module, class_name, None)
    if cls is None or not hasattr(cls, method_name):
        return False

    original = getattr(cls, method_name)
    _ORIGINALS[key] = original
    factory = _make_stream_wrapper if stream_only else _make_wrapper
    setattr(cls, method_name, factory(original, "openai", operation, is_async=is_async))
    return True


def _patch_openai() -> bool:
    """Patch OpenAI SDK with broad endpoint coverage."""
    if "openai" in _PATCHED_PROVIDERS:
        return True

    patched_any = False

    # Chat Completions
    try:
        import openai.resources.chat.completions as chat_mod

        patched_any |= _patch_openai_method(
            module=chat_mod,
            class_name="Completions",
            method_name="create",
            key="openai.Completions.create",
            operation="chat",
        )
        patched_any |= _patch_openai_method(
            module=chat_mod,
            class_name="AsyncCompletions",
            method_name="create",
            key="openai.AsyncCompletions.create",
            operation="chat",
            is_async=True,
        )
    except ImportError:
        pass

    # Text Completions
    try:
        import openai.resources.completions as completions_mod

        patched_any |= _patch_openai_method(
            module=completions_mod,
            class_name="Completions",
            method_name="create",
            key="openai.TextCompletions.create",
            operation="completion",
        )
        patched_any |= _patch_openai_method(
            module=completions_mod,
            class_name="AsyncCompletions",
            method_name="create",
            key="openai.TextAsyncCompletions.create",
            operation="completion",
            is_async=True,
        )
    except ImportError:
        pass

    # Embeddings
    try:
        import openai.resources.embeddings as embeddings_mod

        patched_any |= _patch_openai_method(
            module=embeddings_mod,
            class_name="Embeddings",
            method_name="create",
            key="openai.Embeddings.create",
            operation="embeddings",
        )
        patched_any |= _patch_openai_method(
            module=embeddings_mod,
            class_name="AsyncEmbeddings",
            method_name="create",
            key="openai.AsyncEmbeddings.create",
            operation="embeddings",
            is_async=True,
        )
    except ImportError:
        pass

    # Images
    try:
        import openai.resources.images as images_mod

        patched_any |= _patch_openai_method(
            module=images_mod,
            class_name="Images",
            method_name="generate",
            key="openai.Images.generate",
            operation="image_generate",
        )
        patched_any |= _patch_openai_method(
            module=images_mod,
            class_name="AsyncImages",
            method_name="generate",
            key="openai.AsyncImages.generate",
            operation="image_generate",
            is_async=True,
        )
    except ImportError:
        pass

    # Responses API
    try:
        import openai.resources.responses as responses_mod

        patched_any |= _patch_openai_method(
            module=responses_mod,
            class_name="Responses",
            method_name="create",
            key="openai.Responses.create",
            operation="responses",
        )
        patched_any |= _patch_openai_method(
            module=responses_mod,
            class_name="AsyncResponses",
            method_name="create",
            key="openai.AsyncResponses.create",
            operation="responses",
            is_async=True,
        )
    except ImportError:
        pass

    # Beta Assistants
    try:
        import openai.resources.beta.assistants as assistants_mod

        patched_any |= _patch_openai_method(
            module=assistants_mod,
            class_name="Assistants",
            method_name="create",
            key="openai.Assistants.create",
            operation="assistants_create",
        )
        patched_any |= _patch_openai_method(
            module=assistants_mod,
            class_name="AsyncAssistants",
            method_name="create",
            key="openai.AsyncAssistants.create",
            operation="assistants_create",
            is_async=True,
        )
    except ImportError:
        pass

    # Beta Runs
    try:
        import openai.resources.beta.threads.runs as runs_mod

        patched_any |= _patch_openai_method(
            module=runs_mod,
            class_name="Runs",
            method_name="create",
            key="openai.Runs.create",
            operation="runs_create",
        )
        patched_any |= _patch_openai_method(
            module=runs_mod,
            class_name="AsyncRuns",
            method_name="create",
            key="openai.AsyncRuns.create",
            operation="runs_create",
            is_async=True,
        )
        patched_any |= _patch_openai_method(
            module=runs_mod,
            class_name="Runs",
            method_name="create_and_stream",
            key="openai.Runs.create_and_stream",
            operation="runs_stream",
            stream_only=True,
        )
        patched_any |= _patch_openai_method(
            module=runs_mod,
            class_name="AsyncRuns",
            method_name="create_and_stream",
            key="openai.AsyncRuns.create_and_stream",
            operation="runs_stream",
            is_async=True,
            stream_only=True,
        )
    except ImportError:
        pass

    if not patched_any:
        return False

    _PATCHED_PROVIDERS.add("openai")
    logger.info("Auto-instrumented OpenAI")
    return True


def _patch_anthropic() -> bool:
    """Patch Anthropic SDK messages API."""
    if "anthropic" in _PATCHED_PROVIDERS:
        return True

    try:
        import anthropic.resources.messages as mod
    except ImportError:
        return False

    if hasattr(mod, "Messages"):
        orig = mod.Messages.create
        _ORIGINALS["anthropic.Messages.create"] = orig
        mod.Messages.create = _make_wrapper(
            orig, "anthropic", "messages", is_async=False,
        )

    if hasattr(mod, "AsyncMessages"):
        orig = mod.AsyncMessages.create
        _ORIGINALS["anthropic.AsyncMessages.create"] = orig
        mod.AsyncMessages.create = _make_wrapper(
            orig, "anthropic", "messages", is_async=True,
        )

    _PATCHED_PROVIDERS.add("anthropic")
    logger.info("Auto-instrumented Anthropic")
    return True


def _patch_google_genai() -> bool:
    """Patch Google GenAI SDK."""
    if "google_genai" in _PATCHED_PROVIDERS:
        return True

    try:
        from google.genai import models as mod
    except ImportError:
        return False

    if hasattr(mod, "Models") and hasattr(mod.Models, "generate_content"):
        orig = mod.Models.generate_content
        _ORIGINALS["google.Models.generate_content"] = orig
        mod.Models.generate_content = _make_wrapper(
            orig, "google", "generate_content", is_async=False,
        )

    if hasattr(mod, "AsyncModels") and hasattr(mod.AsyncModels, "generate_content"):
        orig = mod.AsyncModels.generate_content
        _ORIGINALS["google.AsyncModels.generate_content"] = orig
        mod.AsyncModels.generate_content = _make_wrapper(
            orig, "google", "generate_content", is_async=True,
        )

    _PATCHED_PROVIDERS.add("google_genai")
    logger.info("Auto-instrumented Google GenAI")
    return True


def _patch_cohere() -> bool:
    """Patch Cohere SDK (v2) chat API."""
    if "cohere" in _PATCHED_PROVIDERS:
        return True

    try:
        import cohere
    except ImportError:
        return False

    # Cohere v2: ClientV2.chat (non-streaming) and ClientV2.chat_stream
    if hasattr(cohere, "ClientV2"):
        cls = cohere.ClientV2
        if hasattr(cls, "chat"):
            orig = cls.chat
            _ORIGINALS["cohere.ClientV2.chat"] = orig
            cls.chat = _make_wrapper(
                orig, "cohere", "chat", is_async=False,
            )
        if hasattr(cls, "chat_stream"):
            orig = cls.chat_stream
            _ORIGINALS["cohere.ClientV2.chat_stream"] = orig
            cls.chat_stream = _make_stream_wrapper(
                orig, "cohere", "chat_stream", is_async=False,
            )

    # Cohere v1 fallback: Client.chat
    elif hasattr(cohere, "Client"):
        cls = cohere.Client
        if hasattr(cls, "chat"):
            orig = cls.chat
            _ORIGINALS["cohere.Client.chat"] = orig
            cls.chat = _make_wrapper(
                orig, "cohere", "chat", is_async=False,
            )

    _PATCHED_PROVIDERS.add("cohere")
    logger.info("Auto-instrumented Cohere")
    return True


def _patch_mistral() -> bool:
    """Patch Mistral AI SDK chat API."""
    if "mistral" in _PATCHED_PROVIDERS:
        return True

    try:
        import mistralai
    except ImportError:
        return False

    # Mistral SDK: client.chat is a Chat resource object
    # Methods: complete(), stream(), complete_async(), stream_async()
    chat_cls = None
    try:
        from mistralai.chat import Chat as chat_cls  # type: ignore[assignment]
    except ImportError:
        pass

    if chat_cls is None:
        # Try alternative module paths
        for attr_name in ("_chat", "chat"):
            mod = getattr(mistralai, attr_name, None)
            if mod and hasattr(mod, "Chat"):
                chat_cls = mod.Chat
                break

    if chat_cls is None:
        # Last resort: inspect a Mistral instance's chat attribute
        try:
            tmp = mistralai.Mistral.__new__(mistralai.Mistral)
            if hasattr(tmp, "chat") and tmp.chat is not None:
                chat_cls = type(tmp.chat)
        except Exception:
            pass

    if chat_cls is None:
        logger.debug("Could not find Mistral Chat class")
        return False

    if hasattr(chat_cls, "complete"):
        orig = chat_cls.complete
        _ORIGINALS["mistral.Chat.complete"] = orig
        chat_cls.complete = _make_wrapper(
            orig, "mistral", "chat", is_async=False,
        )

    if hasattr(chat_cls, "complete_async"):
        orig = chat_cls.complete_async
        _ORIGINALS["mistral.Chat.complete_async"] = orig
        chat_cls.complete_async = _make_wrapper(
            orig, "mistral", "chat", is_async=True,
        )

    if hasattr(chat_cls, "stream"):
        orig = chat_cls.stream
        _ORIGINALS["mistral.Chat.stream"] = orig
        chat_cls.stream = _make_stream_wrapper(
            orig, "mistral", "chat_stream", is_async=False,
        )

    if hasattr(chat_cls, "stream_async"):
        orig = chat_cls.stream_async
        _ORIGINALS["mistral.Chat.stream_async"] = orig
        chat_cls.stream_async = _make_stream_wrapper(
            orig, "mistral", "chat_stream", is_async=True,
        )

    _PATCHED_PROVIDERS.add("mistral")
    logger.info("Auto-instrumented Mistral AI")
    return True


def _patch_litellm() -> bool:
    """Patch LiteLLM module-level completion functions."""
    if "litellm" in _PATCHED_PROVIDERS:
        return True

    try:
        import litellm
    except ImportError:
        return False

    if hasattr(litellm, "completion"):
        orig = litellm.completion
        _ORIGINALS["litellm.completion"] = orig
        litellm.completion = _make_function_wrapper(
            orig, "litellm", "completion", is_async=False,
        )

    if hasattr(litellm, "acompletion"):
        orig = litellm.acompletion
        _ORIGINALS["litellm.acompletion"] = orig
        litellm.acompletion = _make_function_wrapper(
            orig, "litellm", "completion", is_async=True,
        )

    _PATCHED_PROVIDERS.add("litellm")
    logger.info("Auto-instrumented LiteLLM")
    return True


def _patch_groq() -> bool:
    """Patch Groq SDK (OpenAI-compatible) chat completions."""
    if "groq" in _PATCHED_PROVIDERS:
        return True

    try:
        import groq.resources.chat.completions as mod
    except ImportError:
        return False

    if hasattr(mod, "Completions"):
        orig = mod.Completions.create
        _ORIGINALS["groq.Completions.create"] = orig
        mod.Completions.create = _make_wrapper(
            orig, "groq", "chat", is_async=False,
        )

    if hasattr(mod, "AsyncCompletions"):
        orig = mod.AsyncCompletions.create
        _ORIGINALS["groq.AsyncCompletions.create"] = orig
        mod.AsyncCompletions.create = _make_wrapper(
            orig, "groq", "chat", is_async=True,
        )

    _PATCHED_PROVIDERS.add("groq")
    logger.info("Auto-instrumented Groq")
    return True


def _patch_watsonx() -> bool:
    """Patch IBM Watsonx AI SDK (ModelInference)."""
    if "watsonx" in _PATCHED_PROVIDERS:
        return True

    try:
        from ibm_watsonx_ai.foundation_models import ModelInference
    except ImportError:
        return False

    # Non-stream methods: (method_name, operation, is_async)
    _non_stream = [
        ("generate", "generate", False),
        ("generate_text", "generate", False),
        ("chat", "chat", False),
        ("agenerate", "generate", True),
        ("achat", "chat", True),
    ]
    for method_name, operation, is_async in _non_stream:
        if not hasattr(ModelInference, method_name):
            continue
        orig = getattr(ModelInference, method_name)
        key = f"watsonx.ModelInference.{method_name}"
        _ORIGINALS[key] = orig
        setattr(
            ModelInference,
            method_name,
            _make_wrapper(orig, "watsonx", operation, is_async=is_async),
        )

    # Stream methods: (method_name, operation, is_async)
    _stream = [
        ("generate_text_stream", "generate_stream", False),
        ("chat_stream", "chat_stream", False),
        ("agenerate_stream", "generate_stream", True),
        ("achat_stream", "chat_stream", True),
    ]
    for method_name, operation, is_async in _stream:
        if not hasattr(ModelInference, method_name):
            continue
        orig = getattr(ModelInference, method_name)
        key = f"watsonx.ModelInference.{method_name}"
        _ORIGINALS[key] = orig
        setattr(
            ModelInference,
            method_name,
            _make_stream_wrapper(orig, "watsonx", operation, is_async=is_async),
        )

    _PATCHED_PROVIDERS.add("watsonx")
    logger.info("Auto-instrumented IBM Watsonx")
    return True


def _patch_together() -> bool:
    """Patch Together AI SDK (OpenAI-compatible) chat completions."""
    if "together" in _PATCHED_PROVIDERS:
        return True

    try:
        import together.resources.chat.completions as mod
    except ImportError:
        return False

    if hasattr(mod, "Completions"):
        orig = mod.Completions.create
        _ORIGINALS["together.Completions.create"] = orig
        mod.Completions.create = _make_wrapper(
            orig, "together", "chat", is_async=False,
        )

    if hasattr(mod, "AsyncCompletions"):
        orig = mod.AsyncCompletions.create
        _ORIGINALS["together.AsyncCompletions.create"] = orig
        mod.AsyncCompletions.create = _make_wrapper(
            orig, "together", "chat", is_async=True,
        )

    _PATCHED_PROVIDERS.add("together")
    logger.info("Auto-instrumented Together AI")
    return True


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

_PROVIDER_PATCHERS: dict[str, Any] = {
    "openai": _patch_openai,
    "anthropic": _patch_anthropic,
    "google_genai": _patch_google_genai,
    "cohere": _patch_cohere,
    "mistral": _patch_mistral,
    "litellm": _patch_litellm,
    "groq": _patch_groq,
    "together": _patch_together,
    "watsonx": _patch_watsonx,
}


def patch_all(providers: list[str] | None = None) -> list[str]:
    """Patch LLM providers for automatic tracing.

    Tries to import and patch each provider. Providers that are not
    installed are silently skipped.

    Args:
        providers: List of provider names to patch. Defaults to all.
            Valid names: "openai", "anthropic", "google_genai",
            "cohere", "mistral", "litellm", "groq", "together",
            "watsonx".

    Returns:
        List of successfully patched provider names.
    """
    targets = providers or list(_PROVIDER_PATCHERS.keys())
    patched: list[str] = []

    for name in targets:
        patcher = _PROVIDER_PATCHERS.get(name)
        if patcher is None:
            logger.warning("Unknown provider: %s", name)
            continue
        if not _is_version_supported(name):
            continue
        try:
            if patcher():
                patched.append(name)
        except Exception:
            logger.debug("Failed to patch %s", name, exc_info=True)

    return patched


def unpatch_all() -> None:
    """Restore all patched methods to their originals."""
    # OpenAI
    try:
        import openai.resources.chat.completions as chat_mod

        if "openai.Completions.create" in _ORIGINALS:
            chat_mod.Completions.create = _ORIGINALS.pop("openai.Completions.create")
        if "openai.AsyncCompletions.create" in _ORIGINALS:
            chat_mod.AsyncCompletions.create = _ORIGINALS.pop("openai.AsyncCompletions.create")
    except ImportError:
        pass
    try:
        import openai.resources.completions as text_mod

        if "openai.TextCompletions.create" in _ORIGINALS:
            text_mod.Completions.create = _ORIGINALS.pop("openai.TextCompletions.create")
        if "openai.TextAsyncCompletions.create" in _ORIGINALS:
            text_mod.AsyncCompletions.create = _ORIGINALS.pop("openai.TextAsyncCompletions.create")
    except ImportError:
        pass
    try:
        import openai.resources.embeddings as emb_mod

        if "openai.Embeddings.create" in _ORIGINALS:
            emb_mod.Embeddings.create = _ORIGINALS.pop("openai.Embeddings.create")
        if "openai.AsyncEmbeddings.create" in _ORIGINALS:
            emb_mod.AsyncEmbeddings.create = _ORIGINALS.pop("openai.AsyncEmbeddings.create")
    except ImportError:
        pass
    try:
        import openai.resources.images as images_mod

        if "openai.Images.generate" in _ORIGINALS:
            images_mod.Images.generate = _ORIGINALS.pop("openai.Images.generate")
        if "openai.AsyncImages.generate" in _ORIGINALS:
            images_mod.AsyncImages.generate = _ORIGINALS.pop("openai.AsyncImages.generate")
    except ImportError:
        pass
    try:
        import openai.resources.responses as responses_mod

        if "openai.Responses.create" in _ORIGINALS:
            responses_mod.Responses.create = _ORIGINALS.pop("openai.Responses.create")
        if "openai.AsyncResponses.create" in _ORIGINALS:
            responses_mod.AsyncResponses.create = _ORIGINALS.pop("openai.AsyncResponses.create")
    except ImportError:
        pass
    try:
        import openai.resources.beta.assistants as assistants_mod

        if "openai.Assistants.create" in _ORIGINALS:
            assistants_mod.Assistants.create = _ORIGINALS.pop("openai.Assistants.create")
        if "openai.AsyncAssistants.create" in _ORIGINALS:
            assistants_mod.AsyncAssistants.create = _ORIGINALS.pop("openai.AsyncAssistants.create")
    except ImportError:
        pass
    try:
        import openai.resources.beta.threads.runs as runs_mod

        if "openai.Runs.create" in _ORIGINALS:
            runs_mod.Runs.create = _ORIGINALS.pop("openai.Runs.create")
        if "openai.AsyncRuns.create" in _ORIGINALS:
            runs_mod.AsyncRuns.create = _ORIGINALS.pop("openai.AsyncRuns.create")
        if "openai.Runs.create_and_stream" in _ORIGINALS:
            runs_mod.Runs.create_and_stream = _ORIGINALS.pop("openai.Runs.create_and_stream")
        if "openai.AsyncRuns.create_and_stream" in _ORIGINALS:
            runs_mod.AsyncRuns.create_and_stream = _ORIGINALS.pop("openai.AsyncRuns.create_and_stream")
    except ImportError:
        pass

    # Anthropic
    try:
        if "anthropic.Messages.create" in _ORIGINALS:
            import anthropic.resources.messages as mod

            mod.Messages.create = _ORIGINALS.pop("anthropic.Messages.create")
        if "anthropic.AsyncMessages.create" in _ORIGINALS:
            import anthropic.resources.messages as mod

            mod.AsyncMessages.create = _ORIGINALS.pop(
                "anthropic.AsyncMessages.create"
            )
    except ImportError:
        pass

    # Google GenAI
    try:
        if "google.Models.generate_content" in _ORIGINALS:
            from google.genai import models as mod

            mod.Models.generate_content = _ORIGINALS.pop(
                "google.Models.generate_content"
            )
        if "google.AsyncModels.generate_content" in _ORIGINALS:
            from google.genai import models as mod

            mod.AsyncModels.generate_content = _ORIGINALS.pop(
                "google.AsyncModels.generate_content"
            )
    except ImportError:
        pass

    # Cohere
    try:
        import cohere

        if "cohere.ClientV2.chat" in _ORIGINALS:
            cohere.ClientV2.chat = _ORIGINALS.pop("cohere.ClientV2.chat")
        if "cohere.ClientV2.chat_stream" in _ORIGINALS:
            cohere.ClientV2.chat_stream = _ORIGINALS.pop(
                "cohere.ClientV2.chat_stream"
            )
        if "cohere.Client.chat" in _ORIGINALS:
            cohere.Client.chat = _ORIGINALS.pop("cohere.Client.chat")
    except ImportError:
        pass

    # Mistral
    try:
        for key in list(_ORIGINALS):
            if key.startswith("mistral.Chat."):
                method_name = key.split(".")[-1]
                # Find the Chat class to restore
                try:
                    from mistralai.chat import Chat

                    setattr(Chat, method_name, _ORIGINALS.pop(key))
                except ImportError:
                    _ORIGINALS.pop(key, None)
    except Exception:
        pass

    # LiteLLM
    try:
        import litellm

        if "litellm.completion" in _ORIGINALS:
            litellm.completion = _ORIGINALS.pop("litellm.completion")
        if "litellm.acompletion" in _ORIGINALS:
            litellm.acompletion = _ORIGINALS.pop("litellm.acompletion")
    except ImportError:
        pass

    # Groq
    try:
        if "groq.Completions.create" in _ORIGINALS:
            import groq.resources.chat.completions as mod

            mod.Completions.create = _ORIGINALS.pop("groq.Completions.create")
        if "groq.AsyncCompletions.create" in _ORIGINALS:
            import groq.resources.chat.completions as mod

            mod.AsyncCompletions.create = _ORIGINALS.pop(
                "groq.AsyncCompletions.create"
            )
    except ImportError:
        pass

    # Together AI
    try:
        if "together.Completions.create" in _ORIGINALS:
            import together.resources.chat.completions as mod

            mod.Completions.create = _ORIGINALS.pop("together.Completions.create")
        if "together.AsyncCompletions.create" in _ORIGINALS:
            import together.resources.chat.completions as mod

            mod.AsyncCompletions.create = _ORIGINALS.pop(
                "together.AsyncCompletions.create"
            )
    except ImportError:
        pass

    # IBM Watsonx
    try:
        if any(k.startswith("watsonx.") for k in _ORIGINALS):
            from ibm_watsonx_ai.foundation_models import ModelInference

            for key in list(_ORIGINALS):
                if key.startswith("watsonx.ModelInference."):
                    method_name = key.split(".")[-1]
                    setattr(ModelInference, method_name, _ORIGINALS.pop(key))
    except ImportError:
        for key in list(_ORIGINALS):
            if key.startswith("watsonx."):
                _ORIGINALS.pop(key, None)

    # Also disable import-hook auto instrumentation, if enabled.
    uninstrument_on_import()

    _PATCHED_PROVIDERS.clear()
    _ORIGINALS.clear()
    logger.info("Unpatched all providers")


def _provider_for_module_name(module_name: str) -> str | None:
    """Resolve provider name from imported module path."""
    for provider, (_, _, prefixes) in _PROVIDER_VERSION_GATES.items():
        for prefix in prefixes:
            if module_name == prefix or module_name.startswith(prefix + "."):
                return provider
    return None


def _import_hook(
    name: str,
    globals_dict: dict[str, Any] | None = None,
    locals_dict: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] | list[str] = (),
    level: int = 0,
) -> Any:
    """Import hook that patches providers when their modules are imported."""
    result = _ORIGINAL_IMPORT(name, globals_dict, locals_dict, fromlist, level)

    try:
        if not _AUTO_IMPORT_PROVIDERS:
            return result

        candidates = [name]
        for item in fromlist or ():
            if isinstance(item, str) and item:
                candidates.append(f"{name}.{item}")

        for mod_name in candidates:
            provider = _provider_for_module_name(mod_name)
            if provider is None or provider not in _AUTO_IMPORT_PROVIDERS:
                continue
            if provider in _PATCHED_PROVIDERS or provider in _PATCH_IN_PROGRESS:
                continue
            if not _is_version_supported(provider):
                continue

            patcher = _PROVIDER_PATCHERS.get(provider)
            if patcher is None:
                continue

            _PATCH_IN_PROGRESS.add(provider)
            try:
                patcher()
            except Exception:
                logger.debug("Auto import-hook patch failed for %s", provider, exc_info=True)
            finally:
                _PATCH_IN_PROGRESS.discard(provider)
    except Exception:
        logger.debug("Import hook post-processing failed", exc_info=True)

    return result


def instrument_on_import(providers: list[str] | None = None) -> list[str]:
    """Enable import-hook auto instrumentation with version-gated patching."""
    targets = set(providers or list(_PROVIDER_PATCHERS.keys()))
    valid_targets = {name for name in targets if name in _PROVIDER_PATCHERS}

    global _AUTO_IMPORT_PROVIDERS
    _AUTO_IMPORT_PROVIDERS = valid_targets

    global _IMPORT_HOOK_ENABLED, _ORIGINAL_IMPORT
    if not _IMPORT_HOOK_ENABLED:
        _ORIGINAL_IMPORT = builtins.__import__
        builtins.__import__ = _import_hook  # type: ignore[assignment]
        _IMPORT_HOOK_ENABLED = True

    # Patch immediately for providers that are already imported.
    for mod_name in tuple(sys.modules.keys()):
        provider = _provider_for_module_name(mod_name)
        if provider is None or provider not in _AUTO_IMPORT_PROVIDERS:
            continue
        if provider in _PATCHED_PROVIDERS:
            continue
        patcher = _PROVIDER_PATCHERS.get(provider)
        if patcher is None or not _is_version_supported(provider):
            continue
        try:
            patcher()
        except Exception:
            logger.debug("Immediate patch on import enable failed for %s", provider, exc_info=True)

    return sorted(valid_targets)


def uninstrument_on_import() -> None:
    """Disable import-hook auto instrumentation."""
    global _IMPORT_HOOK_ENABLED, _AUTO_IMPORT_PROVIDERS
    if _IMPORT_HOOK_ENABLED:
        builtins.__import__ = _ORIGINAL_IMPORT  # type: ignore[assignment]
        _IMPORT_HOOK_ENABLED = False
    _AUTO_IMPORT_PROVIDERS.clear()
