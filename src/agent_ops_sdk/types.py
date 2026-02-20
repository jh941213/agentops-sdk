"""Core type definitions for AgentOps SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ObservationType(str, Enum):
    """Observation types for tracing."""

    AGENT = "agent"
    TOOL = "tool"
    GENERATION = "generation"
    SPAN = "span"
    RETRIEVER = "retriever"
    EMBEDDING = "embedding"
    EVALUATOR = "evaluator"
    GUARDRAIL = "guardrail"


class ScoreDataType(str, Enum):
    """Score data types."""

    NUMERIC = "NUMERIC"
    CATEGORICAL = "CATEGORICAL"
    BOOLEAN = "BOOLEAN"


class CollectionMode(str, Enum):
    """How a metric is collected."""

    AUTO = "AUTO"
    SEMI_AUTO = "SEMI_AUTO"
    MANUAL = "MANUAL"


class MetricCategory(str, Enum):
    """Metric categories from 평가지표관리.md + agent_365평가지표.md."""

    NATIVE = "native"
    AGENTIC = "agentic"
    DEEPEVAL = "deepeval"
    RAGAS = "ragas"
    USER_EFFECTIVENESS = "user_effectiveness"
    USER_EFFICIENCY = "user_efficiency"
    USER_SATISFACTION = "user_satisfaction"
    FOUNDRY_GENERAL = "foundry_general"
    FOUNDRY_TEXT_SIMILARITY = "foundry_text_similarity"
    FOUNDRY_RAG = "foundry_rag"
    FOUNDRY_RISK_SAFETY = "foundry_risk_safety"
    FOUNDRY_AGENT = "foundry_agent"


@dataclass(frozen=True)
class MetricDefinition:
    """Immutable definition of a metric.

    Attributes:
        name: Unique metric identifier (snake_case).
        display_name: Human-readable name.
        data_type: Score data type.
        category: Which evaluation category this belongs to.
        collection_mode: AUTO / SEMI_AUTO / MANUAL.
        min_value: Minimum value (for NUMERIC).
        max_value: Maximum value (for NUMERIC).
        threshold: Target threshold if any.
        description: Short description of the metric.
        categories: Allowed values for CATEGORICAL type.
    """

    name: str
    display_name: str
    data_type: ScoreDataType
    category: MetricCategory
    collection_mode: CollectionMode = CollectionMode.MANUAL
    min_value: float | None = None
    max_value: float | None = None
    threshold: float | None = None
    description: str = ""
    categories: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScoreInput:
    """Input for submitting a score.

    Attributes:
        name: Metric name (must match a MetricDefinition.name or custom).
        value: Score value (float for NUMERIC, str for CATEGORICAL, bool for BOOLEAN).
        trace_id: Trace ID to attach score to.
        observation_id: Optional observation ID within the trace.
        comment: Optional human-readable comment.
        metadata: Optional extra metadata.
    """

    name: str
    value: float | str | bool
    trace_id: str
    observation_id: str | None = None
    comment: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentOpsConfig:
    """SDK configuration (OpenTelemetry + PostgreSQL).

    Attributes:
        db_url: PostgreSQL connection string (AGENTOPS_DB_URL).
        service_name: OTel service name (OTEL_SERVICE_NAME).
        enabled: Whether tracing/scoring is enabled (AGENTOPS_ENABLED).
        debug: Enable debug logging (AGENTOPS_DEBUG).
        max_export_batch_size: OTel BSP max export batch size.
        max_queue_size: OTel BSP max queue size.
        schedule_delay_millis: OTel BSP schedule delay in ms.
        auto_create_tables: Whether to auto-create DB tables on startup.
    """

    db_url: str = ""
    service_name: str = "agent-ops-sdk"
    enabled: bool = True
    debug: bool = False
    max_export_batch_size: int = 512
    max_queue_size: int = 2048
    schedule_delay_millis: int = 5000
    auto_create_tables: bool = True
