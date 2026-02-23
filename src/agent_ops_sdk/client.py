"""AgentOpsClient - main entry point for the SDK.

Usage:
    from agent_ops_sdk import AgentOpsClient

    client = AgentOpsClient(db_url="postgresql://user:pass@localhost/agentops")
    client.score("tcr", 0.95, trace_id="trace-123")
    client.shutdown()
"""

from __future__ import annotations

import json
import logging
from typing import Any

from opentelemetry import baggage, context, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from agent_ops_sdk.config import load_config
from agent_ops_sdk.eval.auto_metrics import (
    TraceStats,
    error_rate,
    retry_rate,
    tool_efficiency,
    turns_to_completion,
    workflow_execution,
)
from agent_ops_sdk.eval.scorer import Scorer
from agent_ops_sdk.transport.pg_exporter import PostgreSQLSpanExporter
from agent_ops_sdk.types import AgentOpsConfig, ScoreInput

logger = logging.getLogger("agent_ops_sdk.client")


class AgentOpsClient:
    """Main SDK client. Manages OTel TracerProvider and score submission.

    Args:
        db_url: PostgreSQL connection string (overrides env var).
        service_name: OTel service name (overrides env var).
        enabled: Enable/disable tracing (overrides env var).
        config: Pre-built AgentOpsConfig (ignores other kwargs if provided).
        auto_instrument: Auto-patch OpenAI/Anthropic/Gemini for tracing.
        instrument_providers: Specific providers to patch (default: all).
        instrument_frameworks: Auto-patch agent frameworks for tracing.
            Defaults to None (follows auto_instrument value).
        instrument_framework_list: Specific frameworks to patch (default: all).
        user_id: Default user ID propagated to all spans.
        session_id: Default session ID propagated to all spans.
        tenant_id: Default tenant/org ID propagated to all spans.
        request_id: Default request ID propagated to all spans.
        workflow_id: Default workflow ID propagated to all spans.
        metadata: Default metadata dict propagated to all spans.
        tags: Default tags list propagated to all spans.
    """

    def __init__(
        self,
        *,
        db_url: str | None = None,
        service_name: str | None = None,
        enabled: bool | None = None,
        config: AgentOpsConfig | None = None,
        auto_instrument: bool = False,
        instrument_providers: list[str] | None = None,
        instrument_frameworks: bool | None = None,
        instrument_framework_list: list[str] | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        tenant_id: str | None = None,
        request_id: str | None = None,
        workflow_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> None:
        self._config = config or load_config(
            db_url=db_url,
            service_name=service_name,
            enabled=enabled,
        )

        self._exporter: PostgreSQLSpanExporter | None = None
        self._processor: BatchSpanProcessor | None = None
        self._provider: TracerProvider | None = None

        if self._config.enabled and self._config.db_url:
            try:
                resource = Resource.create({
                    "service.name": self._config.service_name,
                })
                self._exporter = PostgreSQLSpanExporter(
                    self._config.db_url,
                    auto_create_tables=self._config.auto_create_tables,
                )
                self._processor = BatchSpanProcessor(
                    self._exporter,
                    max_queue_size=self._config.max_queue_size,
                    max_export_batch_size=self._config.max_export_batch_size,
                    schedule_delay_millis=self._config.schedule_delay_millis,
                )
                self._provider = TracerProvider(resource=resource)
                self._provider.add_span_processor(self._processor)
                trace.set_tracer_provider(self._provider)
                self._scorer = Scorer(self._exporter._pool)
            except Exception:
                logger.warning(
                    "Failed to initialize AgentOps SDK (DB unreachable?). "
                    "Tracing/scoring disabled. Your application will continue normally.",
                    exc_info=True,
                )
                self._exporter = None
                self._processor = None
                self._provider = None
                self._scorer = Scorer(None)
        else:
            self._scorer = Scorer(None)

        # Auto-instrumentation (LLM providers)
        self._auto_instrumented: list[str] = []
        self._import_hook_instrumented = False
        if auto_instrument:
            from agent_ops_sdk.instrument.auto_instrument import (
                instrument_on_import,
                patch_all,
            )

            self._auto_instrumented = patch_all(instrument_providers)
            instrument_on_import(instrument_providers)
            self._import_hook_instrumented = True

        # Auto-instrumentation (agent frameworks)
        # Defaults to auto_instrument value when not explicitly set
        _do_fw = instrument_frameworks if instrument_frameworks is not None else auto_instrument
        self._auto_fw_instrumented: list[str] = []
        if _do_fw:
            from agent_ops_sdk.instrument.auto_framework import patch_frameworks

            self._auto_fw_instrumented = patch_frameworks(instrument_framework_list)

        # Default baggage context (user_id, tenant_id, etc.)
        self._baggage_token: object | None = None
        self._setup_default_baggage(
            user_id=user_id,
            session_id=session_id,
            tenant_id=tenant_id,
            request_id=request_id,
            workflow_id=workflow_id,
            metadata=metadata,
            tags=tags,
        )

    def _setup_default_baggage(
        self,
        *,
        user_id: str | None,
        session_id: str | None,
        tenant_id: str | None,
        request_id: str | None,
        workflow_id: str | None,
        metadata: dict[str, Any] | None,
        tags: list[str] | None,
    ) -> None:
        """Attach default baggage to the global OTel context."""
        pairs: list[tuple[str, str]] = []
        if user_id is not None:
            pairs.append(("agentops.user_id", user_id))
        if session_id is not None:
            pairs.append(("agentops.session_id", session_id))
        if tenant_id is not None:
            pairs.append(("agentops.tenant_id", tenant_id))
        if request_id is not None:
            pairs.append(("agentops.request_id", request_id))
        if workflow_id is not None:
            pairs.append(("agentops.workflow_id", workflow_id))
        if metadata is not None:
            pairs.append(("agentops.metadata", json.dumps(metadata)))
        if tags is not None:
            pairs.append(("agentops.tags", json.dumps(tags)))

        if not pairs:
            return

        ctx = context.get_current()
        for key, value in pairs:
            ctx = baggage.set_baggage(key, value, ctx)
        self._baggage_token = context.attach(ctx)

    @property
    def config(self) -> AgentOpsConfig:
        """Return the current configuration."""
        return self._config

    # ------------------------------------------------------------------
    # Manual score submission
    # ------------------------------------------------------------------

    def score(
        self,
        name: str,
        value: float | str | bool,
        *,
        trace_id: str,
        observation_id: str | None = None,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Submit a score. Non-breaking.

        Args:
            name: Metric name (e.g. "tcr", "accuracy", or custom).
            value: Score value.
            trace_id: Trace ID.
            observation_id: Optional observation ID within the trace.
            comment: Optional comment.
            metadata: Optional metadata dict.
        """
        score_input = ScoreInput(
            name=name,
            value=value,
            trace_id=trace_id,
            observation_id=observation_id,
            comment=comment,
            metadata=metadata or {},
        )
        self._scorer.submit_score(score_input)

    def score_batch(
        self,
        scores: list[dict[str, Any]],
        *,
        trace_id: str,
    ) -> None:
        """Submit multiple scores at once. Non-breaking.

        Args:
            scores: List of dicts with "name" and "value" keys.
            trace_id: Trace ID.
        """
        for s in scores:
            self.score(
                name=s["name"],
                value=s["value"],
                trace_id=trace_id,
                observation_id=s.get("observation_id"),
                comment=s.get("comment"),
                metadata=s.get("metadata"),
            )

    # ------------------------------------------------------------------
    # Semi-auto metric helpers
    # ------------------------------------------------------------------

    def submit_tool_efficiency(
        self, stats: TraceStats, *, trace_id: str
    ) -> float:
        """Calculate and submit tool_efficiency score. Returns the value."""
        value = tool_efficiency(stats)
        self.score("tool_efficiency", value, trace_id=trace_id)
        return value

    def submit_retry_rate(
        self, stats: TraceStats, *, trace_id: str
    ) -> float:
        """Calculate and submit retry_rate score. Returns the value."""
        value = retry_rate(stats)
        self.score("retry_rate", value, trace_id=trace_id)
        return value

    def submit_error_rate(
        self, stats: TraceStats, *, trace_id: str
    ) -> float:
        """Calculate and submit error_rate score. Returns the value."""
        value = error_rate(stats)
        self.score("error_rate", value, trace_id=trace_id)
        return value

    def submit_turns_to_completion(
        self, stats: TraceStats, *, trace_id: str
    ) -> int:
        """Calculate and submit turns_to_completion score. Returns the value."""
        value = turns_to_completion(stats)
        self.score("turns_to_completion", float(value), trace_id=trace_id)
        return value

    def submit_workflow_execution(
        self, stats: TraceStats, *, trace_id: str
    ) -> str:
        """Calculate and submit workflow_execution score. Returns the value."""
        value = workflow_execution(stats)
        self.score("workflow_execution", value, trace_id=trace_id)
        return value

    def submit_all_auto_metrics(
        self, stats: TraceStats, *, trace_id: str
    ) -> dict[str, Any]:
        """Calculate and submit all semi-auto metrics. Returns a dict of values."""
        return {
            "tool_efficiency": self.submit_tool_efficiency(stats, trace_id=trace_id),
            "retry_rate": self.submit_retry_rate(stats, trace_id=trace_id),
            "error_rate": self.submit_error_rate(stats, trace_id=trace_id),
            "turns_to_completion": self.submit_turns_to_completion(stats, trace_id=trace_id),
            "workflow_execution": self.submit_workflow_execution(stats, trace_id=trace_id),
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def flush(self) -> None:
        """Flush pending data."""
        if self._processor is not None:
            self._processor.force_flush()

    def shutdown(self) -> None:
        """Flush and shut down the SDK."""
        if self._auto_instrumented:
            from agent_ops_sdk.instrument.auto_instrument import unpatch_all

            unpatch_all()
            self._auto_instrumented = []
            self._import_hook_instrumented = False
        elif self._import_hook_instrumented:
            from agent_ops_sdk.instrument.auto_instrument import uninstrument_on_import

            uninstrument_on_import()
            self._import_hook_instrumented = False
        if self._auto_fw_instrumented:
            from agent_ops_sdk.instrument.auto_framework import unpatch_frameworks

            unpatch_frameworks()
            self._auto_fw_instrumented = []
        if self._baggage_token is not None:
            context.detach(self._baggage_token)
            self._baggage_token = None
        if self._provider is not None:
            self._provider.shutdown()
        logger.info("AgentOps SDK shut down")

    def __enter__(self) -> AgentOpsClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.shutdown()
