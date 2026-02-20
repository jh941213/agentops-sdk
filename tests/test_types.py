"""Tests for types module."""

from agent_ops_sdk.types import (
    AgentOpsConfig,
    CollectionMode,
    MetricCategory,
    MetricDefinition,
    ObservationType,
    ScoreDataType,
    ScoreInput,
)


class TestEnums:
    def test_observation_type_values(self):
        assert ObservationType.AGENT.value == "agent"
        assert ObservationType.GENERATION.value == "generation"
        assert ObservationType.TOOL.value == "tool"
        assert ObservationType.SPAN.value == "span"

    def test_score_data_type_values(self):
        assert ScoreDataType.NUMERIC.value == "NUMERIC"
        assert ScoreDataType.CATEGORICAL.value == "CATEGORICAL"
        assert ScoreDataType.BOOLEAN.value == "BOOLEAN"

    def test_collection_mode_values(self):
        assert CollectionMode.AUTO.value == "AUTO"
        assert CollectionMode.SEMI_AUTO.value == "SEMI_AUTO"
        assert CollectionMode.MANUAL.value == "MANUAL"

    def test_metric_category_count(self):
        assert len(MetricCategory) == 12


class TestMetricDefinition:
    def test_frozen(self):
        m = MetricDefinition(
            name="test",
            display_name="Test",
            data_type=ScoreDataType.NUMERIC,
            category=MetricCategory.NATIVE,
        )
        try:
            m.name = "changed"  # type: ignore[misc]
            assert False, "Should raise FrozenInstanceError"
        except AttributeError:
            pass

    def test_defaults(self):
        m = MetricDefinition(
            name="test",
            display_name="Test",
            data_type=ScoreDataType.NUMERIC,
            category=MetricCategory.NATIVE,
        )
        assert m.collection_mode == CollectionMode.MANUAL
        assert m.min_value is None
        assert m.categories == ()


class TestScoreInput:
    def test_creation(self):
        s = ScoreInput(name="tcr", value=0.95, trace_id="trace-1")
        assert s.name == "tcr"
        assert s.value == 0.95
        assert s.trace_id == "trace-1"
        assert s.metadata == {}

    def test_with_metadata(self):
        s = ScoreInput(
            name="accuracy",
            value=0.88,
            trace_id="trace-2",
            metadata={"model": "gpt-4o"},
        )
        assert s.metadata["model"] == "gpt-4o"


class TestAgentOpsConfig:
    def test_defaults(self):
        c = AgentOpsConfig()
        assert c.db_url == ""
        assert c.service_name == "agent-ops-sdk"
        assert c.enabled is True
        assert c.debug is False
        assert c.max_export_batch_size == 512
        assert c.max_queue_size == 2048
        assert c.schedule_delay_millis == 5000
        assert c.auto_create_tables is True

    def test_custom_values(self):
        c = AgentOpsConfig(
            db_url="postgresql://localhost/test",
            service_name="my-service",
            enabled=False,
            max_export_batch_size=256,
        )
        assert c.db_url == "postgresql://localhost/test"
        assert c.service_name == "my-service"
        assert c.enabled is False
        assert c.max_export_batch_size == 256
