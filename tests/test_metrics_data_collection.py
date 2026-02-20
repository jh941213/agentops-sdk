"""평가지표관리.md 대비 데이터 수집 검증 테스트.

SDK가 각 평가 지표에 필요한 원천 데이터를 올바르게 수집하는지 확인.
수집 모드별(AUTO/SEMI_AUTO/MANUAL) 데이터 파이프라인 검증.

GEMINI_API_KEY, TAVILY_API_KEY 환경변수가 설정된 경우에만 실행.
"""

from __future__ import annotations

import json
import os
from unittest.mock import patch

import pytest
from dotenv import load_dotenv
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk import (
    AgentOpsClient,
    TraceStats,
    instrument,
    set_observation_io,
    trace_context,
    update_current_observation,
    get_current_trace_id,
    get_current_observation_id,
    get_metric,
    all_metrics,
)
from agent_ops_sdk.eval.auto_metrics import (
    tool_efficiency,
    retry_rate,
    error_rate,
    turns_to_completion,
    workflow_execution,
)
from agent_ops_sdk.types import CollectionMode
from agent_ops_sdk.transport.pg_exporter import PostgreSQLSpanExporter

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")


@pytest.fixture()
def span_capture():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("agent_ops_sdk")
    yield exporter, provider, tracer
    provider.shutdown()


def _get_rows(exporter: InMemorySpanExporter) -> list[dict]:
    return [PostgreSQLSpanExporter._span_to_row(s) for s in exporter.get_finished_spans()]


def _get_attrs(row: dict) -> dict:
    return json.loads(row["attributes"])


# ===========================================================================
# 1. AUTO 지표 데이터 수집 검증
# ===========================================================================

class TestAutoMetricsDataCollection:
    """AUTO 모드 지표에 필요한 원천 데이터가 span에 수집되는지 검증."""

    @pytest.mark.skipif(not GEMINI_API_KEY, reason="GEMINI_API_KEY not set")
    def test_latency_data_in_span(self, span_capture):
        """latency_ms: span의 start_time/end_time으로 지연시간 계산 가능한지."""
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="generation", name="latency-test")
            def call_llm(prompt: str) -> str:
                from google import genai
                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model="gemini-2.0-flash", contents=prompt,
                )
                return response.text

            call_llm("Say hello in Korean")

        rows = _get_rows(exporter)
        assert len(rows) == 1
        row = rows[0]

        # latency 원천 데이터 확인
        assert row["start_time_unix_nano"] > 0
        assert row["end_time_unix_nano"] > row["start_time_unix_nano"]

        latency_ns = row["end_time_unix_nano"] - row["start_time_unix_nano"]
        latency_ms = latency_ns / 1_000_000
        assert latency_ms > 0
        print(f"\n  latency_ms = {latency_ms:.1f}ms (from span duration)")

        # latency_ms 지표 정의 확인
        metric = get_metric("latency_ms")
        assert metric is not None
        assert metric.collection_mode == CollectionMode.AUTO
        print(f"  threshold = {metric.threshold}ms")
        print("  AUTO 수집 상태: span duration 캡처됨, 자동 score 제출은 미구현")

    @pytest.mark.skipif(not GEMINI_API_KEY, reason="GEMINI_API_KEY not set")
    def test_token_data_in_span(self, span_capture):
        """token_cost: gen_ai.usage.* 속성이 span에 수집되는지."""
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="generation", name="token-test")
            def call_llm(prompt: str) -> str:
                from google import genai
                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model="gemini-2.0-flash", contents=prompt,
                )
                meta = response.usage_metadata
                if meta:
                    update_current_observation(
                        model="gemini-2.0-flash",
                        usage_input_tokens=getattr(meta, "prompt_token_count", None),
                        usage_output_tokens=getattr(meta, "candidates_token_count", None),
                    )
                return response.text

            call_llm("Say 'token test OK' in Korean")

        rows = _get_rows(exporter)
        assert len(rows) == 1
        attrs = _get_attrs(rows[0])

        # token 원천 데이터 확인
        assert "gen_ai.request.model" in attrs
        assert attrs["gen_ai.request.model"] == "gemini-2.0-flash"
        assert isinstance(attrs["gen_ai.usage.input_tokens"], int)
        assert isinstance(attrs["gen_ai.usage.output_tokens"], int)
        assert isinstance(attrs["gen_ai.usage.total_tokens"], int)
        assert attrs["gen_ai.usage.input_tokens"] > 0
        assert attrs["gen_ai.usage.output_tokens"] > 0

        print(f"\n  model = {attrs['gen_ai.request.model']}")
        print(f"  input_tokens = {attrs['gen_ai.usage.input_tokens']}")
        print(f"  output_tokens = {attrs['gen_ai.usage.output_tokens']}")
        print(f"  total_tokens = {attrs['gen_ai.usage.total_tokens']}")

        # token_cost 지표 정의 확인
        metric = get_metric("token_cost")
        assert metric is not None
        assert metric.collection_mode == CollectionMode.AUTO
        print("  AUTO 수집 상태: token counts 캡처됨, 비용 계산 모듈은 미구현")


# ===========================================================================
# 2. SEMI_AUTO 지표 데이터 수집 검증
# ===========================================================================

class TestSemiAutoMetricsDataCollection:
    """SEMI_AUTO 모드 지표: span에서 TraceStats 구성 가능한 데이터가 수집되는지."""

    @pytest.mark.skipif(
        not GEMINI_API_KEY or not TAVILY_API_KEY,
        reason="GEMINI_API_KEY or TAVILY_API_KEY not set",
    )
    def test_tool_spans_for_efficiency_metrics(self, span_capture):
        """tool_efficiency, retry_rate: tool span의 성공/실패 상태 수집 검증."""
        exporter, provider, tracer = span_capture
        from tavily import TavilyClient

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="tool", name="tavily-search")
            def search(query: str) -> list:
                tc = TavilyClient(api_key=TAVILY_API_KEY)
                return tc.search(query, max_results=1).get("results", [])

            @instrument(as_type="tool", name="failing-tool")
            def failing_tool() -> str:
                raise ValueError("Simulated tool failure")

            @instrument(as_type="agent", name="tool-test-agent")
            def run_agent() -> str:
                # 성공하는 tool
                results = search("Python SDK")
                # 실패하는 tool
                try:
                    failing_tool()
                except ValueError:
                    pass
                return f"Got {len(results)} results"

            run_agent()

        rows = _get_rows(exporter)
        tool_rows = [r for r in rows if _get_attrs(r).get("agentops.observation_type") == "tool"]
        assert len(tool_rows) == 2

        # 성공 tool span
        success_tools = [r for r in tool_rows if r["status_code"] != "ERROR"]
        fail_tools = [r for r in tool_rows if r["status_code"] == "ERROR"]
        assert len(success_tools) >= 1
        assert len(fail_tools) >= 1

        print(f"\n  tool spans: {len(tool_rows)}")
        print(f"  success: {len(success_tools)}, fail: {len(fail_tools)}")

        # span 데이터로 TraceStats 구성 가능한지
        all_spans = rows
        error_spans = [r for r in all_spans if r["status_code"] == "ERROR"]

        stats = TraceStats(
            total_tool_calls=len(tool_rows),
            successful_tool_calls=len(success_tools),
            retried_tool_calls=0,
            total_spans=len(all_spans),
            error_spans=len(error_spans),
            workflow_errors=0,
        )

        # SEMI_AUTO 계산 함수 검증
        te = tool_efficiency(stats)
        rr = retry_rate(stats)
        er = error_rate(stats)
        tc = turns_to_completion(stats)
        we = workflow_execution(stats)

        assert te == 0.5  # 1 success / 2 total
        assert rr == 0.0
        assert er > 0  # 1 error span / total spans
        assert tc == len(all_spans)
        assert we == "partial"

        print(f"  tool_efficiency = {te}")
        print(f"  retry_rate = {rr}")
        print(f"  error_rate = {er:.3f}")
        print(f"  turns_to_completion = {tc}")
        print(f"  workflow_execution = {we}")

        # score 제출 확인 (Non-breaking, Scorer pool=None)
        client = AgentOpsClient(enabled=False)
        results = client.submit_all_auto_metrics(stats, trace_id="test-trace")
        assert results["tool_efficiency"] == 0.5
        assert results["workflow_execution"] == "partial"
        client.shutdown()
        print("  SEMI_AUTO 수집 상태: span 데이터에서 수동 TraceStats 구성 필요")

    def test_error_status_captured_in_span(self, span_capture):
        """error_rate: 에러 발생 시 span.status_code=ERROR 설정 검증."""
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="tool", name="error-tool")
            def error_tool():
                raise RuntimeError("Test error")

            try:
                error_tool()
            except RuntimeError:
                pass

        rows = _get_rows(exporter)
        assert len(rows) == 1
        assert rows[0]["status_code"] == "ERROR"
        assert "Test error" in rows[0]["status_message"]

        # events에 exception 기록 확인
        events = json.loads(rows[0]["events"])
        assert len(events) >= 1
        assert events[0]["name"] == "exception"
        assert "RuntimeError" in str(events[0]["attributes"])

        print("\n  Error span 검증:")
        print(f"  status_code = {rows[0]['status_code']}")
        print(f"  status_message = {rows[0]['status_message']}")
        print(f"  exception event = {events[0]['name']}")


# ===========================================================================
# 3. Context/Baggage 데이터 수집 검증
# ===========================================================================

class TestContextDataCollection:
    """trace_context로 전파되는 user_id, session_id, metadata, tags 검증."""

    def test_baggage_propagation_to_all_child_spans(self, span_capture):
        """모든 하위 span에 baggage 데이터가 전파되는지."""
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="tool", name="child-tool")
            def child_tool() -> str:
                return "done"

            @instrument(as_type="generation", name="child-gen")
            def child_gen() -> str:
                return "generated"

            @instrument(as_type="agent", name="parent-agent")
            def parent_agent() -> str:
                child_tool()
                child_gen()
                return "ok"

            with trace_context(
                user_id="user-001",
                session_id="session-001",
                metadata={"channel": "web", "department": "R&D"},
                tags=["production", "v2"],
            ):
                parent_agent()

        rows = _get_rows(exporter)
        assert len(rows) == 3

        for row in rows:
            attrs = _get_attrs(row)
            assert attrs.get("agentops.user_id") == "user-001", f"{row['name']} missing user_id"
            assert attrs.get("agentops.session_id") == "session-001", f"{row['name']} missing session_id"

            metadata = json.loads(attrs["agentops.metadata"])
            assert metadata["channel"] == "web"
            assert metadata["department"] == "R&D"

            tags = json.loads(attrs["agentops.tags"])
            assert "production" in tags
            assert "v2" in tags

        print("\n  Baggage 전파 검증 완료:")
        print("  user_id, session_id, metadata, tags 모두 3개 span에 전파됨")

    def test_set_observation_io_with_retrieved_docs(self, span_capture):
        """set_observation_io로 retrieved_docs를 수동 설정할 수 있는지."""
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="agent", name="rag-agent")
            def rag_agent(query: str) -> str:
                docs = ["Document 1 content", "Document 2 content"]
                set_observation_io(
                    input_text=query,
                    output_text="Generated answer",
                    retrieved_docs=docs,
                )
                return "Generated answer"

            rag_agent("What is RAG?")

        rows = _get_rows(exporter)
        assert len(rows) == 1
        attrs = _get_attrs(rows[0])

        # set_observation_io가 자동 캡처를 덮어씀
        assert attrs["agentops.input"] == "What is RAG?"
        assert attrs["agentops.output"] == "Generated answer"

        # retrieved_docs 설정 확인
        docs = json.loads(attrs["agentops.retrieved_docs"])
        assert len(docs) == 2
        assert docs[0] == "Document 1 content"

        print("\n  set_observation_io 검증:")
        print(f"  input: {attrs['agentops.input']}")
        print(f"  output: {attrs['agentops.output']}")
        print(f"  retrieved_docs: {len(docs)}개")

    def test_trace_id_and_observation_id_accessible(self, span_capture):
        """실행 중 get_current_trace_id/get_current_observation_id 접근 가능한지."""
        exporter, provider, tracer = span_capture
        captured_ids = {}

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="agent", name="id-test")
            def agent_fn():
                captured_ids["trace_id"] = get_current_trace_id()
                captured_ids["observation_id"] = get_current_observation_id()
                return "ok"

            agent_fn()

        assert captured_ids["trace_id"] is not None
        assert len(captured_ids["trace_id"]) == 32  # hex trace_id
        assert captured_ids["observation_id"] is not None
        assert len(captured_ids["observation_id"]) == 16  # hex span_id

        rows = _get_rows(exporter)
        assert rows[0]["trace_id"] == captured_ids["trace_id"]
        assert rows[0]["span_id"] == captured_ids["observation_id"]

        print(f"\n  trace_id = {captured_ids['trace_id']}")
        print(f"  observation_id = {captured_ids['observation_id']}")


# ===========================================================================
# 4. Observation Type별 데이터 수집 검증
# ===========================================================================

class TestObservationTypeDataCollection:
    """각 observation type(agent/tool/generation/span)별로 올바른 데이터 수집 검증."""

    @pytest.mark.skipif(not GEMINI_API_KEY, reason="GEMINI_API_KEY not set")
    def test_generation_span_captures_llm_data(self, span_capture):
        """generation type: model, tokens, latency 자동 수집 검증."""
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="generation", name="gen-data-test")
            def call_llm() -> str:
                from google import genai
                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model="gemini-2.0-flash", contents="Say OK",
                )
                meta = response.usage_metadata
                if meta:
                    update_current_observation(
                        model="gemini-2.0-flash",
                        usage_input_tokens=getattr(meta, "prompt_token_count", None),
                        usage_output_tokens=getattr(meta, "candidates_token_count", None),
                    )
                return response.text

            call_llm()

        rows = _get_rows(exporter)
        attrs = _get_attrs(rows[0])

        collected = {
            "observation_type": attrs.get("agentops.observation_type"),
            "model": attrs.get("gen_ai.request.model"),
            "input_tokens": attrs.get("gen_ai.usage.input_tokens"),
            "output_tokens": attrs.get("gen_ai.usage.output_tokens"),
            "total_tokens": attrs.get("gen_ai.usage.total_tokens"),
            "latency_ns": rows[0]["end_time_unix_nano"] - rows[0]["start_time_unix_nano"],
        }

        assert collected["observation_type"] == "generation"
        assert collected["model"] == "gemini-2.0-flash"
        assert collected["input_tokens"] > 0
        assert collected["output_tokens"] > 0
        assert collected["latency_ns"] > 0

        print("\n  generation span 수집 데이터:")
        for k, v in collected.items():
            print(f"    {k}: {v}")

    @pytest.mark.skipif(not TAVILY_API_KEY, reason="TAVILY_API_KEY not set")
    def test_tool_span_captures_execution_data(self, span_capture):
        """tool type: 실행 시간, 성공/실패 상태 수집 검증."""
        exporter, provider, tracer = span_capture
        from tavily import TavilyClient

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="tool", name="tavily-data-test")
            def search(query: str) -> list:
                tc = TavilyClient(api_key=TAVILY_API_KEY)
                return tc.search(query, max_results=1).get("results", [])

            search("Python test")

        rows = _get_rows(exporter)
        attrs = _get_attrs(rows[0])

        collected = {
            "observation_type": attrs.get("agentops.observation_type"),
            "name": rows[0]["name"],
            "status": rows[0]["status_code"],
            "latency_ns": rows[0]["end_time_unix_nano"] - rows[0]["start_time_unix_nano"],
        }

        assert collected["observation_type"] == "tool"
        assert collected["name"] == "tavily-data-test"
        assert collected["status"] != "ERROR"
        assert collected["latency_ns"] > 0

        print("\n  tool span 수집 데이터:")
        for k, v in collected.items():
            print(f"    {k}: {v}")

    def test_agent_span_captures_hierarchy(self, span_capture):
        """agent type: parent-child 관계, trace 단위 그룹핑 검증."""
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="tool", name="tool-a")
            def tool_a() -> str:
                return "a"

            @instrument(as_type="generation", name="gen-a")
            def gen_a() -> str:
                return "generated"

            @instrument(as_type="agent", name="agent-hierarchy-test")
            def agent_fn() -> str:
                tool_a()
                gen_a()
                return "done"

            with trace_context(user_id="u1", session_id="s1"):
                agent_fn()

        rows = _get_rows(exporter)
        assert len(rows) == 3

        # 모든 span이 같은 trace
        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1

        # agent가 root (parent_span_id=None)
        agent_row = [r for r in rows if r["name"] == "agent-hierarchy-test"][0]
        assert agent_row["parent_span_id"] is None

        # tool, generation이 agent의 자식
        children = [r for r in rows if r["parent_span_id"] == agent_row["span_id"]]
        assert len(children) == 2
        child_types = {_get_attrs(r)["agentops.observation_type"] for r in children}
        assert child_types == {"tool", "generation"}

        print("\n  agent hierarchy 검증:")
        print(f"  trace_id: {list(trace_ids)[0]}")
        print("  agent (root) -> tool + generation (children)")


# ===========================================================================
# 5. MANUAL 지표 score 제출 검증
# ===========================================================================

class TestManualScoreSubmission:
    """MANUAL 모드 지표의 score 제출 파이프라인 검증."""

    def test_all_data_types_submittable(self):
        """NUMERIC, BOOLEAN, CATEGORICAL 타입 모두 제출 가능한지."""
        client = AgentOpsClient(enabled=False)

        # NUMERIC
        client.score("tcr", 0.95, trace_id="t1")
        client.score("accuracy", 0.88, trace_id="t1")
        client.score("latency_ms", 1500.0, trace_id="t1")

        # BOOLEAN
        client.score("ragas_policy_compliance", True, trace_id="t1")
        client.score("positive_completion_signal", False, trace_id="t1")

        # CATEGORICAL
        client.score("workflow_execution", "success", trace_id="t1")

        client.shutdown()
        print("\n  NUMERIC, BOOLEAN, CATEGORICAL 제출 모두 Non-breaking 통과")

    def test_all_평가지표관리_metrics_submittable(self):
        """평가지표관리.md의 모든 MANUAL 지표에 score 제출 가능한지."""
        client = AgentOpsClient(enabled=False)

        manual_metrics = [
            m for m in all_metrics()
            if m.collection_mode == CollectionMode.MANUAL
        ]

        for m in manual_metrics:
            if m.data_type.value == "NUMERIC":
                value = m.min_value or 0.5
            elif m.data_type.value == "BOOLEAN":
                value = True
            else:
                value = m.categories[0] if m.categories else "test"
            client.score(m.name, value, trace_id="test-trace")

        client.shutdown()
        print(f"\n  {len(manual_metrics)}개 MANUAL 지표 제출 모두 Non-breaking 통과")

    def test_score_batch_submission(self):
        """배치 score 제출 검증."""
        client = AgentOpsClient(enabled=False)

        scores = [
            {"name": "tcr", "value": 0.95},
            {"name": "accuracy", "value": 0.88},
            {"name": "hallucination_rate", "value": 0.02},
            {"name": "ragas_faithfulness", "value": 0.92},
            {"name": "ragas_policy_compliance", "value": True},
            {"name": "csat", "value": 4.5},
            {"name": "nps", "value": 8.0},
            {"name": "g_eval", "value": 0.91},
        ]

        client.score_batch(scores, trace_id="batch-trace")
        client.shutdown()
        print(f"\n  {len(scores)}개 배치 제출 Non-breaking 통과")


# ===========================================================================
# 6. 평가지표관리.md 카테고리별 데이터 수집 Gap 분석
# ===========================================================================

class TestMetricsGapAnalysis:
    """각 카테고리별 데이터 수집 현황 분석 (정보성 테스트)."""

    def test_auto_metrics_gap(self):
        """AUTO 지표의 데이터 수집 현황."""
        auto_metrics = [
            m for m in all_metrics()
            if m.collection_mode == CollectionMode.AUTO
        ]

        print(f"\n{'='*70}")
        print(f"  AUTO 지표 수집 현황 ({len(auto_metrics)}개)")
        print(f"{'='*70}")

        for m in auto_metrics:
            status = "PARTIAL"
            note = ""
            if m.name == "latency_ms":
                note = "span duration 캡처됨, 자동 score 미제출"
            elif m.name == "token_cost":
                note = "token counts 캡처됨, 가격표/비용계산 미구현"
            print(f"  [{status}] {m.name}: {note}")

        assert len(auto_metrics) == 2  # latency_ms, token_cost

    def test_semi_auto_metrics_gap(self):
        """SEMI_AUTO 지표의 데이터 수집 현황."""
        semi_metrics = [
            m for m in all_metrics()
            if m.collection_mode == CollectionMode.SEMI_AUTO
        ]

        print(f"\n{'='*70}")
        print(f"  SEMI_AUTO 지표 수집 현황 ({len(semi_metrics)}개)")
        print(f"{'='*70}")

        for m in semi_metrics:
            has_calculator = m.name in {
                "tool_efficiency", "retry_rate", "error_rate",
                "turns_to_completion", "workflow_execution",
            }
            status = "OK" if has_calculator else "MISSING"
            note = "계산 함수 존재, TraceStats 수동 구성 필요" if has_calculator else "계산 함수 없음"
            print(f"  [{status}] {m.name}: {note}")

        assert len(semi_metrics) == 5

    def test_manual_metrics_completeness(self):
        """MANUAL 지표의 등록 현황."""
        manual_metrics = [
            m for m in all_metrics()
            if m.collection_mode == CollectionMode.MANUAL
        ]

        categories = {}
        for m in manual_metrics:
            cat = m.category.value
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(m.name)

        print(f"\n{'='*70}")
        print(f"  MANUAL 지표 등록 현황 ({len(manual_metrics)}개)")
        print(f"{'='*70}")

        for cat, names in sorted(categories.items()):
            print(f"\n  [{cat}] ({len(names)}개)")
            for n in names:
                print(f"    - {n}")

        assert len(manual_metrics) >= 60

    @pytest.mark.skipif(
        not GEMINI_API_KEY or not TAVILY_API_KEY,
        reason="GEMINI_API_KEY or TAVILY_API_KEY not set",
    )
    def test_full_data_collection_report(self, span_capture):
        """전체 파이프라인에서 수집되는 데이터 항목 종합 리포트."""
        exporter, provider, tracer = span_capture
        from tavily import TavilyClient

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            @instrument(as_type="tool", name="tavily-search")
            def search(query: str) -> list:
                tc = TavilyClient(api_key=TAVILY_API_KEY)
                return tc.search(query, max_results=1).get("results", [])

            @instrument(as_type="generation", name="gemini-call")
            def call_llm(prompt: str) -> str:
                from google import genai
                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model="gemini-2.0-flash", contents=prompt,
                )
                meta = response.usage_metadata
                if meta:
                    update_current_observation(
                        model="gemini-2.0-flash",
                        usage_input_tokens=getattr(meta, "prompt_token_count", None),
                        usage_output_tokens=getattr(meta, "candidates_token_count", None),
                    )
                return response.text

            @instrument(as_type="agent", name="full-pipeline-agent")
            def agent_fn(query: str) -> dict:
                results = search(query)
                context = results[0]["content"][:200] if results else ""
                answer = call_llm(f"Context: {context}\nQ: {query}\nA (Korean, 1 sentence):")
                return {"answer": answer, "sources": results}

            with trace_context(
                user_id="report-user",
                session_id="report-session",
                metadata={"channel": "test", "env": "ci"},
                tags=["integration", "report"],
            ):
                agent_fn("AgentOps SDK")

        rows = _get_rows(exporter)

        print(f"\n{'='*70}")
        print("  종합 데이터 수집 리포트")
        print(f"{'='*70}")

        collected_data = set()
        missing_data = set()

        for row in rows:
            attrs = _get_attrs(row)
            obs_type = attrs.get("agentops.observation_type")

            print(f"\n  --- {row['name']} ({obs_type}) ---")

            # 공통 데이터
            for field in ["trace_id", "span_id", "parent_span_id", "name",
                          "status_code", "start_time_unix_nano", "end_time_unix_nano"]:
                if row.get(field) is not None:
                    collected_data.add(field)

            # Baggage 데이터
            for key in ["agentops.user_id", "agentops.session_id",
                        "agentops.metadata", "agentops.tags"]:
                if key in attrs:
                    collected_data.add(key)

            # Generation 특화 데이터
            if obs_type == "generation":
                for key in ["gen_ai.request.model", "gen_ai.usage.input_tokens",
                            "gen_ai.usage.output_tokens", "gen_ai.usage.total_tokens"]:
                    if key in attrs:
                        collected_data.add(key)

        # input/output 데이터 수집 확인
        for row in rows:
            attrs = _get_attrs(row)
            obs_type = attrs.get("agentops.observation_type")
            if "agentops.input" in attrs:
                collected_data.add("agentops.input")
            if "agentops.output" in attrs:
                collected_data.add("agentops.output")
            if obs_type == "tool":
                if "agentops.tool_input" in attrs:
                    collected_data.add("agentops.tool_input")
                if "agentops.tool_output" in attrs:
                    collected_data.add("agentops.tool_output")

        # retrieved_docs는 수동 API로만 설정 가능
        required_for_eval = {
            "agentops.input",            # DeepEval/RAGAS에 필요
            "agentops.output",           # DeepEval/RAGAS에 필요
            "agentops.retrieved_docs",   # RAGAS에 필요 (수동 설정)
            "agentops.tool_input",       # Foundry Agent에 필요
            "agentops.tool_output",      # Foundry Agent에 필요
        }
        missing_data = required_for_eval - collected_data

        print(f"\n{'='*70}")
        print(f"  수집됨 ({len(collected_data)}개):")
        for d in sorted(collected_data):
            print(f"    [OK] {d}")

        print(f"\n  미수집 ({len(missing_data)}개) - 평가 시 필요:")
        for d in sorted(missing_data):
            print(f"    [MISSING] {d}")

        print(f"\n{'='*70}")
        print("  결론:")
        print("  - 트레이싱 기본 데이터 (trace/span/timing/hierarchy): 완벽")
        print("  - LLM 사용량 (model/tokens): 완벽")
        print("  - 컨텍스트 전파 (user_id/session_id/metadata/tags): 완벽")
        print("  - INPUT/OUTPUT 자동 캡처: 완벽")
        print("  - TOOL INPUT/OUTPUT 캡처: 완벽")
        print("  - SEMI_AUTO 계산기 (5개): 완벽 (TraceStats 수동 구성 필요)")
        print("  - MANUAL score 제출 (70+개): 완벽")
        print("  - retrieved_docs: set_observation_io()로 수동 설정 필요")
        print("  - 토큰 비용 계산: 미구현 (가격표 필요)")
        print("  - 자동 latency score 제출: 미구현")
        print("  - 자동 TraceStats 집계: 미구현")
        print(f"{'='*70}")

        # 기본 데이터는 모두 수집됨
        assert "trace_id" in collected_data
        assert "gen_ai.request.model" in collected_data
        assert "agentops.user_id" in collected_data
        # input/output은 이제 자동 수집됨
        assert "agentops.input" in collected_data
        assert "agentops.output" in collected_data
        assert "agentops.tool_input" in collected_data
        assert "agentops.tool_output" in collected_data
        # retrieved_docs만 미수집 (수동 설정 필요)
        assert missing_data == {"agentops.retrieved_docs"}
