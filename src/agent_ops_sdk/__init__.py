"""AgentOps SDK - Agent observability, tracing, and evaluation metrics.

Public API:
    AgentOpsClient      - Main entry point
    init/get_client     - Module-level compatibility initialization APIs
    start_trace/end_trace - Explicit root trace control helpers
    instrument          - Tracing decorator
    agent, tool, task, workflow, guardrail, generation, retriever
                        - Convenience decorators (shorthand for @instrument)
    trace_context       - Context propagation (user_id, session_id)
    update_current_observation - Manual model/token reporting
    set_observation_io  - Manual input/output/retrieved_docs setting
    get_current_trace_id - Get current OTel trace ID
    get_current_observation_id - Get current OTel span ID
    MetricDefinition    - Metric type definition
    TraceStats          - Input for semi-auto metric calculation
    get_metric          - Look up a metric by name
    all_metrics         - List all registered metrics
    metrics_by_category - Filter metrics by category
    register_custom_metric - Register a custom metric
    patch_all           - Auto-instrument LLM providers
    unpatch_all         - Restore original LLM provider methods
    patch_frameworks    - Auto-instrument agent frameworks
    unpatch_frameworks  - Restore original framework methods
    validate_trace_spans - Validate span structure integrity
    ValidationResult    - Validation result type
    ValidationIssue     - Single validation issue type
"""

from agent_ops_sdk.client import AgentOpsClient
from agent_ops_sdk.compat import (
    TraceContext,
    end_trace,
    get_client,
    init,
    start_trace,
)
from agent_ops_sdk.eval.auto_metrics import TraceStats
from agent_ops_sdk.eval.metrics import (
    all_metrics,
    get_metric,
    metrics_by_category,
    register_custom_metric,
)
from agent_ops_sdk.instrument.auto_framework import patch_frameworks, unpatch_frameworks
from agent_ops_sdk.instrument.auto_instrument import (
    instrument_on_import,
    patch_all,
    uninstrument_on_import,
    unpatch_all,
)
from agent_ops_sdk.instrument.context import (
    get_current_observation_id,
    get_current_trace_id,
    set_observation_io,
    trace_context,
    update_current_observation,
)
from agent_ops_sdk.instrument.decorator import instrument
from agent_ops_sdk.instrument.shortcuts import (
    agent,
    generation,
    guardrail,
    retriever,
    task,
    tool,
    workflow,
)
from agent_ops_sdk.integration.callbacks import (
    DSPyCallbackHandler,
    LangChainCallbackHandler,
)
from agent_ops_sdk.types import (
    AgentOpsConfig,
    CollectionMode,
    MetricCategory,
    MetricDefinition,
    ObservationType,
    ScoreDataType,
    ScoreInput,
)
from agent_ops_sdk.validation import (
    ValidationIssue,
    ValidationResult,
    validate_trace_spans,
)

__all__ = [
    # Core
    "AgentOpsClient",
    "init",
    "get_client",
    "start_trace",
    "end_trace",
    "TraceContext",
    "instrument",
    # Convenience decorators
    "agent",
    "tool",
    "task",
    "workflow",
    "guardrail",
    "generation",
    "retriever",
    # Callback integrations
    "LangChainCallbackHandler",
    "DSPyCallbackHandler",
    # Context
    "trace_context",
    "update_current_observation",
    "set_observation_io",
    "get_current_trace_id",
    "get_current_observation_id",
    # Auto-instrumentation (providers)
    "patch_all",
    "unpatch_all",
    "instrument_on_import",
    "uninstrument_on_import",
    # Auto-instrumentation (frameworks)
    "patch_frameworks",
    "unpatch_frameworks",
    # Validation
    "validate_trace_spans",
    "ValidationResult",
    "ValidationIssue",
    # Types
    "AgentOpsConfig",
    "CollectionMode",
    "MetricCategory",
    "MetricDefinition",
    "ObservationType",
    "ScoreDataType",
    "ScoreInput",
    # Metrics
    "TraceStats",
    "all_metrics",
    "get_metric",
    "metrics_by_category",
    "register_custom_metric",
]

__version__ = "0.5.1"
