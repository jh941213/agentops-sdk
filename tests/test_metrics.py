"""Tests for the metrics registry."""

import pytest

from agent_ops_sdk.eval.metrics import (
    all_metrics,
    get_metric,
    metrics_by_category,
    metrics_by_collection_mode,
    register_custom_metric,
)
from agent_ops_sdk.types import (
    CollectionMode,
    MetricCategory,
    MetricDefinition,
    ScoreDataType,
)


class TestMetricsRegistry:
    def test_total_metrics_count(self):
        metrics = all_metrics()
        assert len(metrics) >= 70, f"Expected 70+ metrics, got {len(metrics)}"

    def test_get_metric_found(self):
        m = get_metric("tcr")
        assert m is not None
        assert m.name == "tcr"
        assert m.data_type == ScoreDataType.NUMERIC
        assert m.threshold == 0.95

    def test_get_metric_not_found(self):
        assert get_metric("nonexistent_metric_xyz") is None

    def test_all_categories_have_metrics(self):
        for cat in MetricCategory:
            metrics = metrics_by_category(cat)
            assert len(metrics) > 0, f"Category {cat.value} has no metrics"

    def test_collection_modes(self):
        auto = metrics_by_collection_mode(CollectionMode.AUTO)
        semi = metrics_by_collection_mode(CollectionMode.SEMI_AUTO)
        manual = metrics_by_collection_mode(CollectionMode.MANUAL)

        assert len(auto) >= 2  # latency_ms, token_cost
        assert len(semi) >= 4  # tool_efficiency, retry_rate, error_rate, etc.
        assert len(manual) >= 50

    def test_native_metrics(self):
        native = metrics_by_category(MetricCategory.NATIVE)
        names = {m.name for m in native}
        assert "tcr" in names
        assert "accuracy" in names
        assert "latency_ms" in names
        assert "token_cost" in names
        assert "tool_efficiency" in names

    def test_deepeval_metrics(self):
        deepeval = metrics_by_category(MetricCategory.DEEPEVAL)
        names = {m.name for m in deepeval}
        assert "g_eval" in names
        assert "toxicity" in names
        assert "bias" in names

    def test_ragas_metrics(self):
        ragas = metrics_by_category(MetricCategory.RAGAS)
        names = {m.name for m in ragas}
        assert "ragas_faithfulness" in names
        assert "ragas_groundedness" in names
        assert "ragas_policy_compliance" in names

    def test_foundry_risk_safety_metrics(self):
        risk = metrics_by_category(MetricCategory.FOUNDRY_RISK_SAFETY)
        names = {m.name for m in risk}
        assert "hate_unfairness" in names
        assert "violence" in names
        assert "code_vulnerability" in names

    def test_foundry_agent_metrics(self):
        agent = metrics_by_category(MetricCategory.FOUNDRY_AGENT)
        names = {m.name for m in agent}
        assert "intent_resolution" in names
        assert "tool_call_accuracy" in names
        assert "task_adherence" in names

    def test_boolean_metrics_exist(self):
        booleans = [m for m in all_metrics() if m.data_type == ScoreDataType.BOOLEAN]
        assert len(booleans) >= 8
        names = {m.name for m in booleans}
        assert "ragas_policy_compliance" in names
        assert "positive_completion_signal" in names

    def test_categorical_metrics_exist(self):
        categoricals = [
            m for m in all_metrics() if m.data_type == ScoreDataType.CATEGORICAL
        ]
        assert len(categoricals) >= 1
        wf = get_metric("workflow_execution")
        assert wf is not None
        assert wf.categories == ("success", "partial", "fail")

    def test_user_satisfaction_metrics(self):
        sat = metrics_by_category(MetricCategory.USER_SATISFACTION)
        names = {m.name for m in sat}
        assert "csat" in names
        assert "nps" in names
        assert "sentiment_score" in names


class TestRegisterCustomMetric:
    def test_register_new_metric(self):
        custom = MetricDefinition(
            name="custom_test_metric",
            display_name="Custom Test",
            data_type=ScoreDataType.NUMERIC,
            category=MetricCategory.NATIVE,
            min_value=0.0,
            max_value=1.0,
        )
        register_custom_metric(custom)
        assert get_metric("custom_test_metric") is not None

    def test_register_duplicate_raises(self):
        with pytest.raises(ValueError, match="already registered"):
            register_custom_metric(
                MetricDefinition(
                    name="tcr",
                    display_name="Duplicate",
                    data_type=ScoreDataType.NUMERIC,
                    category=MetricCategory.NATIVE,
                )
            )
