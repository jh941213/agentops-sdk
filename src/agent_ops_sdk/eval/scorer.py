"""Score submission via PostgreSQL.

Handles score submission using psycopg3 INSERT.
All errors are caught and logged - never propagated to user code.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from uuid import uuid4

from agent_ops_sdk.eval.metrics import get_metric
from agent_ops_sdk.types import ScoreDataType, ScoreInput

logger = logging.getLogger("agent_ops_sdk.eval.scorer")

_INSERT_SCORE_SQL = """
INSERT INTO scores (id, trace_id, span_id, name, value, string_value, data_type, comment, metadata)
VALUES (%(id)s, %(trace_id)s, %(span_id)s, %(name)s, %(value)s, %(string_value)s, %(data_type)s, %(comment)s, %(metadata)s)
ON CONFLICT (id) DO NOTHING
"""


class Scorer:
    """Submits scores to PostgreSQL."""

    def __init__(self, db_pool: Any) -> None:
        """
        Args:
            db_pool: psycopg_pool.ConnectionPool instance or None.
        """
        self._pool = db_pool

    def submit_score(self, score_input: ScoreInput) -> None:
        """Submit a score to PostgreSQL. Non-breaking on any error.

        Args:
            score_input: The score to submit.
        """
        if self._pool is None:
            logger.debug("DB pool unavailable, skipping score '%s'", score_input.name)
            return

        try:
            metric = get_metric(score_input.name)
            data_type = metric.data_type.value if metric else "NUMERIC"

            value: float | None = None
            string_value: str | None = None

            if metric and metric.data_type == ScoreDataType.BOOLEAN:
                value = 1.0 if score_input.value else 0.0
            elif metric and metric.data_type == ScoreDataType.CATEGORICAL:
                string_value = str(score_input.value)
            else:
                # NUMERIC (or unknown metric) — try float, fallback to string
                try:
                    value = float(score_input.value) if score_input.value is not None else 0.0
                except (TypeError, ValueError):
                    string_value = str(score_input.value)
                    data_type = ScoreDataType.CATEGORICAL.value
                    logger.info(
                        "Score '%s' value '%s' is not numeric, stored as CATEGORICAL",
                        score_input.name,
                        score_input.value,
                    )

            with self._pool.connection() as conn:
                conn.execute(
                    _INSERT_SCORE_SQL,
                    {
                        "id": uuid4().hex,
                        "trace_id": score_input.trace_id,
                        "span_id": score_input.observation_id,
                        "name": score_input.name,
                        "value": value,
                        "string_value": string_value,
                        "data_type": data_type,
                        "comment": score_input.comment,
                        "metadata": json.dumps(score_input.metadata),
                    },
                )
                conn.commit()
            logger.debug("Submitted score '%s' = %s", score_input.name, value or string_value)

        except Exception:
            logger.warning(
                "Failed to submit score '%s'",
                score_input.name,
                exc_info=True,
            )
