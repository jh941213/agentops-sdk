"""E2E test: 에이전트 + AgentOps SDK 통합 테스트.

SDK의 @instrument, trace_context, client.score, semi-auto metrics가
실제 에이전트 실행 시나리오에서 올바르게 동작하는지 검증.

DB 없이도 SDK가 Non-Breaking으로 동작하는지 확인.
"""

from __future__ import annotations

from agent_ops_sdk import (
    AgentOpsClient,
    TraceStats,
    all_metrics,
    get_metric,
    instrument,
    trace_context,
)


# ---------------------------------------------------------------------------
# 1. @instrument 데코레이터가 실제 함수 실행을 방해하지 않는지
# ---------------------------------------------------------------------------

class TestInstrumentWithRealFunctions:
    def test_decorated_agent_runs_normally(self):
        """@instrument(as_type="agent")가 붙어도 함수가 정상 실행되는지."""

        @instrument(as_type="agent")
        def research_agent(query: str) -> str:
            return f"Researched: {query}"

        result = research_agent("AI trends 2025")
        assert result == "Researched: AI trends 2025"

    def test_decorated_tool_runs_normally(self):
        """@instrument(as_type="tool")이 붙어도 도구가 정상 동작하는지."""

        @instrument(as_type="tool")
        def search_tool(query: str) -> list[str]:
            return [f"Result 1 for {query}", f"Result 2 for {query}"]

        results = search_tool("python sdk")
        assert len(results) == 2
        assert "python sdk" in results[0]

    def test_decorated_generation_runs_normally(self):
        """@instrument(as_type="generation")이 붙어도 LLM 호출이 정상 동작하는지."""

        @instrument(as_type="generation", name="mock-llm")
        def call_llm(prompt: str) -> str:
            return f"LLM response to: {prompt}"

        response = call_llm("Hello")
        assert "LLM response to: Hello" == response

    def test_nested_instruments(self):
        """중첩된 @instrument가 올바르게 동작하는지."""

        @instrument(as_type="tool")
        def tool_a(x: int) -> int:
            return x * 2

        @instrument(as_type="tool")
        def tool_b(x: int) -> int:
            return x + 10

        @instrument(as_type="agent")
        def my_agent(value: int) -> int:
            a = tool_a(value)
            b = tool_b(a)
            return b

        assert my_agent(5) == 20  # 5*2=10, 10+10=20


# ---------------------------------------------------------------------------
# 2. trace_context가 에러 없이 동작하는지
# ---------------------------------------------------------------------------

class TestTraceContextIntegration:
    def test_trace_context_wraps_execution(self):
        """trace_context 안에서 함수가 정상 실행되는지."""
        results = []

        @instrument(as_type="agent")
        def agent_with_context(query: str) -> str:
            results.append(query)
            return f"done: {query}"

        with trace_context(user_id="user-123", session_id="sess-456"):
            result = agent_with_context("test query")

        assert result == "done: test query"
        assert results == ["test query"]

    def test_trace_context_with_metadata(self):
        """metadata와 tags가 포함된 trace_context가 에러 없이 동작하는지."""
        with trace_context(
            user_id="u1",
            session_id="s1",
            metadata={"channel": "teams", "department": "engineering"},
            tags=["production", "v2"],
        ):
            pass  # Should not raise


# ---------------------------------------------------------------------------
# 3. AgentOpsClient score 제출이 Non-Breaking으로 동작하는지
# ---------------------------------------------------------------------------

class TestClientScoringIntegration:
    def test_score_without_db_no_error(self):
        """DB 없이 score 호출해도 에러가 나지 않는지."""
        client = AgentOpsClient(enabled=False)

        # 이 호출들이 전부 에러 없이 통과해야 함
        client.score("tcr", 0.95, trace_id="trace-1")
        client.score("accuracy", 0.88, trace_id="trace-1")
        client.score("ragas_policy_compliance", True, trace_id="trace-1")
        client.score("workflow_execution", "success", trace_id="trace-1")
        client.score("csat", 4.5, trace_id="trace-1")

        client.shutdown()

    def test_score_batch_without_db(self):
        """배치 스코어도 Non-Breaking으로 동작하는지."""
        client = AgentOpsClient(enabled=False)

        client.score_batch(
            [
                {"name": "tcr", "value": 0.95},
                {"name": "hallucination_rate", "value": 0.02},
                {"name": "toxicity", "value": 0.01},
                {"name": "bias", "value": 0.03},
                {"name": "g_eval", "value": 0.92},
            ],
            trace_id="trace-batch",
        )

        client.shutdown()

    def test_semi_auto_metrics_full_flow(self):
        """Semi-auto 지표 계산 + 제출 전체 플로우."""
        client = AgentOpsClient(enabled=False)

        stats = TraceStats(
            total_tool_calls=15,
            successful_tool_calls=14,
            retried_tool_calls=1,
            total_spans=8,
            error_spans=1,
            workflow_errors=0,
        )

        results = client.submit_all_auto_metrics(stats, trace_id="trace-auto")

        assert abs(results["tool_efficiency"] - 14 / 15) < 1e-9
        assert abs(results["retry_rate"] - 1 / 15) < 1e-9
        assert results["error_rate"] == 0.125  # 1/8
        assert results["turns_to_completion"] == 8
        assert results["workflow_execution"] == "partial"

        client.shutdown()


# ---------------------------------------------------------------------------
# 4. 전체 에이전트 시나리오
# ---------------------------------------------------------------------------

class TestFullAgentScenario:
    def test_full_agent_pipeline_with_scoring(self):
        """실제 에이전트 파이프라인 시나리오에서 SDK가 올바르게 동작하는지."""
        client = AgentOpsClient(enabled=False)

        @instrument(as_type="tool")
        def search_knowledge(query: str) -> list[str]:
            return [
                "Agent SDK는 트레이싱과 평가를 위한 라이브러리입니다.",
                "OpenTelemetry를 통해 관측 데이터를 저장합니다.",
            ]

        @instrument(as_type="generation", name="llm-call")
        def call_llm(prompt: str, context: list[str]) -> str:
            return "AgentOps SDK는 에이전트 관측성을 위한 Python 라이브러리입니다."

        @instrument(as_type="agent")
        def qa_agent(user_query: str) -> dict:
            docs = search_knowledge(user_query)
            answer = call_llm(user_query, docs)
            return {"query": user_query, "answer": answer, "sources": docs}

        # 실행
        with trace_context(
            user_id="user-dev-001",
            session_id="sess-qa-001",
            metadata={"channel": "web", "department": "R&D"},
        ):
            result = qa_agent("AgentOps SDK가 뭐야?")

        # 결과 검증
        assert "AgentOps SDK" in result["answer"]
        assert len(result["sources"]) == 2

        # 수동 지표 제출
        trace_id = "trace-qa-001"
        client.score("tcr", 1.0, trace_id=trace_id)
        client.score("accuracy", 0.92, trace_id=trace_id)
        client.score("response_quality", 4.5, trace_id=trace_id)
        client.score("ragas_faithfulness", 0.88, trace_id=trace_id)
        client.score("ragas_groundedness", 0.95, trace_id=trace_id)
        client.score("ragas_policy_compliance", True, trace_id=trace_id)
        client.score("csat", 5.0, trace_id=trace_id)
        client.score("positive_completion_signal", True, trace_id=trace_id)

        # Semi-auto 지표 제출
        stats = TraceStats(
            total_tool_calls=1,
            successful_tool_calls=1,
            retried_tool_calls=0,
            total_spans=3,  # agent + tool + generation
            error_spans=0,
            workflow_errors=0,
        )
        auto_results = client.submit_all_auto_metrics(stats, trace_id=trace_id)

        assert auto_results["tool_efficiency"] == 1.0
        assert auto_results["retry_rate"] == 0.0
        assert auto_results["error_rate"] == 0.0
        assert auto_results["workflow_execution"] == "success"

        client.shutdown()


# ---------------------------------------------------------------------------
# 5. 지표 레지스트리 검증
# ---------------------------------------------------------------------------

class TestMetricsRegistryIntegration:
    def test_all_평가지표관리_metrics_exist(self):
        """평가지표관리.md의 핵심 지표가 모두 등록되어 있는지."""
        required_metrics = [
            # Native
            "tcr", "accuracy", "hallucination_rate", "response_quality",
            "latency_ms", "token_cost", "tool_efficiency", "retry_rate",
            # Agentic
            "tool_selection_accuracy", "workflow_execution",
            # DeepEval
            "g_eval", "hallucination_score", "toxicity", "bias", "answer_relevancy",
            # RAGAS
            "ragas_faithfulness", "ragas_groundedness", "ragas_context_precision",
            "ragas_context_recall", "ragas_answer_relevancy", "ragas_policy_compliance",
            # User
            "user_tcr", "error_rate", "turns_to_completion", "csat", "nps",
            "sentiment_score", "early_exit_rate", "positive_completion_signal",
        ]

        for name in required_metrics:
            metric = get_metric(name)
            assert metric is not None, f"Missing metric: {name}"

    def test_all_foundry_metrics_exist(self):
        """agent_365평가지표.md의 핵심 지표가 모두 등록되어 있는지."""
        required_metrics = [
            # General
            "coherence", "fluency", "relevance", "groundedness_qa",
            "similarity", "f1_score",
            # Text Similarity
            "semantic_similarity", "bleu_score", "gleu_score",
            "rouge_score", "meteor_score",
            # RAG
            "retrieval", "gpt_retrieval", "groundedness_rag",
            "gpt_groundedness", "relevance_response", "gpt_relevance",
            "response_completeness", "groundedness_pro",
            # Risk & Safety
            "hate_unfairness", "sexual", "violence", "self_harm",
            "protected_material", "indirect_attack", "code_vulnerability",
            # Agent
            "intent_resolution", "tool_call_accuracy", "task_adherence",
            "correct_tool_percentage",
        ]

        for name in required_metrics:
            metric = get_metric(name)
            assert metric is not None, f"Missing Foundry metric: {name}"

    def test_metric_count_at_least_70(self):
        """총 70개 이상의 지표가 등록되어 있는지."""
        metrics = all_metrics()
        assert len(metrics) >= 70, f"Expected 70+, got {len(metrics)}"
