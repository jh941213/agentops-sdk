"""Context propagation for user_id, session_id, trace_id, and observation_id.

Uses OpenTelemetry Baggage for trace-level attribute propagation.
Provides ``update_current_observation()`` for manual model/usage reporting.
"""

from __future__ import annotations

import contextlib
import json
import logging
from typing import Any, Generator

from opentelemetry import baggage, context, trace
from opentelemetry.trace import format_span_id, format_trace_id

logger = logging.getLogger("agent_ops_sdk.instrument.context")

_BAGGAGE_KEYS = (
    "agentops.user_id",
    "agentops.session_id",
    "agentops.tenant_id",
    "agentops.request_id",
    "agentops.workflow_id",
    "agentops.metadata",
    "agentops.tags",
)


def _apply_baggage_to_span(span: trace.Span) -> None:
    """Copy baggage values onto the current span as attributes."""
    for key in _BAGGAGE_KEYS:
        val = baggage.get_baggage(key)
        if val is not None:
            span.set_attribute(key, val)


@contextlib.contextmanager
def trace_context(
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    tenant_id: str | None = None,
    request_id: str | None = None,
    workflow_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> Generator[None, None, None]:
    """Set trace-level context for nested @instrument calls.

    Uses OTel Baggage to pass identifiers and metadata
    to all child observations created within this context.

    Args:
        user_id: User identifier.
        session_id: Session identifier.
        tenant_id: Tenant/organisation identifier.
        request_id: Request identifier (single invocation).
        workflow_id: Workflow/pipeline identifier.
        metadata: Additional metadata dict.
        tags: Optional tags list.
    """
    ctx = context.get_current()
    if user_id is not None:
        ctx = baggage.set_baggage("agentops.user_id", user_id, ctx)
    if session_id is not None:
        ctx = baggage.set_baggage("agentops.session_id", session_id, ctx)
    if tenant_id is not None:
        ctx = baggage.set_baggage("agentops.tenant_id", tenant_id, ctx)
    if request_id is not None:
        ctx = baggage.set_baggage("agentops.request_id", request_id, ctx)
    if workflow_id is not None:
        ctx = baggage.set_baggage("agentops.workflow_id", workflow_id, ctx)
    if metadata is not None:
        ctx = baggage.set_baggage("agentops.metadata", json.dumps(metadata), ctx)
    if tags is not None:
        ctx = baggage.set_baggage("agentops.tags", json.dumps(tags), ctx)

    token = context.attach(ctx)
    try:
        yield
    finally:
        context.detach(token)


def update_current_observation(
    *,
    model: str | None = None,
    usage_input_tokens: int | None = None,
    usage_output_tokens: int | None = None,
    usage_total_tokens: int | None = None,
    provider: str | None = None,
    finish_reason: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    top_p: float | None = None,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    response_id: str | None = None,
    response_model: str | None = None,
    conversation_id: str | None = None,
    prompt_template_id: str | None = None,
    prompt_hash: str | None = None,
    cache_hit: bool | None = None,
    cost: float | None = None,
) -> None:
    """Report model/token/prompt/cost info for the current observation.

    Call this inside an ``@instrument`` decorated function to record
    LLM details on the current span.

    Args:
        model: LLM model name (gen_ai.request.model).
        usage_input_tokens: Input/prompt tokens (gen_ai.usage.input_tokens).
        usage_output_tokens: Output/completion tokens (gen_ai.usage.output_tokens).
        usage_total_tokens: Total tokens (gen_ai.usage.total_tokens).
        provider: LLM provider (gen_ai.system) e.g. "openai", "anthropic".
        finish_reason: Stop reason (gen_ai.response.finish_reason).
        temperature: Sampling temperature (gen_ai.request.temperature).
        max_tokens: Max output tokens (gen_ai.request.max_tokens).
        top_p: Nucleus sampling parameter (gen_ai.request.top_p).
        frequency_penalty: Frequency penalty (gen_ai.request.frequency_penalty).
        presence_penalty: Presence penalty (gen_ai.request.presence_penalty).
        response_id: LLM response ID (gen_ai.response.id).
        response_model: Actual model used in response (gen_ai.response.model).
        conversation_id: Conversation/thread ID (gen_ai.conversation.id).
        prompt_template_id: Prompt template identifier.
        prompt_hash: Prompt content hash for versioning.
        cache_hit: Whether response was served from cache.
        cost: Estimated cost in USD.
    """
    try:
        span = trace.get_current_span()
        # --- GenAI standard (gen_ai.*) ---
        if model is not None:
            span.set_attribute("gen_ai.request.model", model)
        if usage_input_tokens is not None:
            span.set_attribute("gen_ai.usage.input_tokens", usage_input_tokens)
        if usage_output_tokens is not None:
            span.set_attribute("gen_ai.usage.output_tokens", usage_output_tokens)

        total = usage_total_tokens
        if total is None and usage_input_tokens is not None and usage_output_tokens is not None:
            total = usage_input_tokens + usage_output_tokens
        if total is not None:
            span.set_attribute("gen_ai.usage.total_tokens", total)

        if provider is not None:
            span.set_attribute("gen_ai.system", provider)
            span.set_attribute("gen_ai.provider.name", provider)
        if finish_reason is not None:
            span.set_attribute("gen_ai.response.finish_reason", finish_reason)
            span.set_attribute("gen_ai.response.finish_reasons", (finish_reason,))
        if temperature is not None:
            span.set_attribute("gen_ai.request.temperature", temperature)
        if max_tokens is not None:
            span.set_attribute("gen_ai.request.max_tokens", max_tokens)
        if top_p is not None:
            span.set_attribute("gen_ai.request.top_p", top_p)
        if frequency_penalty is not None:
            span.set_attribute("gen_ai.request.frequency_penalty", frequency_penalty)
        if presence_penalty is not None:
            span.set_attribute("gen_ai.request.presence_penalty", presence_penalty)
        if response_id is not None:
            span.set_attribute("gen_ai.response.id", response_id)
        if response_model is not None:
            span.set_attribute("gen_ai.response.model", response_model)
        if conversation_id is not None:
            span.set_attribute("gen_ai.conversation.id", conversation_id)

        # --- AgentOps custom (agentops.*) ---
        if prompt_template_id is not None:
            span.set_attribute("agentops.prompt_template_id", prompt_template_id)
        if prompt_hash is not None:
            span.set_attribute("agentops.prompt_hash", prompt_hash)
        if cache_hit is not None:
            span.set_attribute("agentops.cache_hit", cache_hit)
        if cost is not None:
            span.set_attribute("agentops.cost", cost)
    except Exception:
        logger.debug("Failed to update current observation", exc_info=True)


def get_current_trace_id() -> str | None:
    """Get the current trace_id from OTel context."""
    try:
        ctx = trace.get_current_span().get_span_context()
        if ctx.trace_id:
            return format_trace_id(ctx.trace_id)
        return None
    except Exception:
        return None


def set_observation_io(
    *,
    input_text: str | None = None,
    output_text: str | None = None,
    retrieved_docs: list[str] | None = None,
) -> None:
    """Set input/output/retrieved_docs on the current observation.

    When called inside an ``@instrument`` block, overwrites the
    auto-captured values.  Use *retrieved_docs* in RAG pipelines
    to enable context-relevancy evaluation.

    Args:
        input_text: Override agentops.input.
        output_text: Override agentops.output.
        retrieved_docs: List of retrieved document strings.
    """
    try:
        span = trace.get_current_span()
        if input_text is not None:
            span.set_attribute("agentops.input", input_text)
        if output_text is not None:
            span.set_attribute("agentops.output", output_text)
            span.set_attribute("agentops._manual_output", True)
        if retrieved_docs is not None:
            span.set_attribute("agentops.retrieved_docs", json.dumps(retrieved_docs))
    except Exception:
        logger.debug("Failed to set observation IO", exc_info=True)


def get_current_observation_id() -> str | None:
    """Get the current observation_id (span_id) from OTel context."""
    try:
        ctx = trace.get_current_span().get_span_context()
        if ctx.span_id:
            return format_span_id(ctx.span_id)
        return None
    except Exception:
        return None
