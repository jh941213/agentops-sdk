"""Configuration loader for AgentOps SDK.

Priority: explicit kwargs > AGENTOPS_*/OTEL_* env vars > defaults.
"""

from __future__ import annotations

import logging
import os

from agent_ops_sdk.types import AgentOpsConfig

logger = logging.getLogger("agent_ops_sdk.config")


def _safe_int(env_key: str, default: int) -> int:
    """Parse integer from env var, returning default on invalid input."""
    raw = os.environ.get(env_key)
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        logger.warning(
            "Invalid value for %s='%s', using default %d", env_key, raw, default,
        )
        return default


def load_config(**overrides: object) -> AgentOpsConfig:
    """Build AgentOpsConfig from env vars + explicit overrides.

    Args:
        **overrides: Keyword arguments matching AgentOpsConfig fields.
            Explicit values take highest priority.

    Returns:
        Frozen AgentOpsConfig instance.
    """
    env_values: dict[str, object] = {
        "db_url": os.environ.get("AGENTOPS_DB_URL", ""),
        "service_name": os.environ.get("OTEL_SERVICE_NAME", "agent-ops-sdk"),
        "enabled": os.environ.get("AGENTOPS_ENABLED", "true").lower() == "true",
        "debug": os.environ.get("AGENTOPS_DEBUG", "false").lower() == "true",
        "max_export_batch_size": _safe_int("OTEL_BSP_MAX_EXPORT_BATCH_SIZE", 512),
        "max_queue_size": _safe_int("OTEL_BSP_MAX_QUEUE_SIZE", 2048),
        "schedule_delay_millis": _safe_int("OTEL_BSP_SCHEDULE_DELAY", 5000),
    }

    merged = {**env_values, **{k: v for k, v in overrides.items() if v is not None}}
    return AgentOpsConfig(**merged)
