"""복잡한 에이전트 워크플로우 시나리오 E2E 테스트.

LangGraph 스타일 루프, 멀티 에이전트 오케스트레이션, 깊은 중첩,
에러 복구, 병렬 실행 등 현실적인 워크플로우에서 SDK가 올바르게 동작하는지 검증.

InMemorySpanExporter로 span 캡처 → 구조 검증 (외부 API 불필요).
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk import (
    instrument,
    trace_context,
    update_current_observation,
    set_observation_io,
)
from agent_ops_sdk.transport.pg_exporter import PostgreSQLSpanExporter


# ---------------------------------------------------------------------------
# Fixture: InMemorySpanExporter로 span 캡처
# ---------------------------------------------------------------------------

@pytest.fixture()
def spans():
    """InMemorySpanExporter + patched tracer fixture."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("agent_ops_sdk")
    with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
        yield exporter
    provider.shutdown()


def _rows(exporter: InMemorySpanExporter) -> list[dict]:
    """캡처된 span을 DB row 형태로 변환."""
    return [PostgreSQLSpanExporter._span_to_row(s) for s in exporter.get_finished_spans()]


def _attrs(row: dict) -> dict:
    """row에서 attributes JSON 파싱."""
    return json.loads(row["attributes"])


def _find(rows: list[dict], name: str) -> list[dict]:
    """이름으로 row 필터."""
    return [r for r in rows if r["name"] == name]


def _by_type(rows: list[dict], obs_type: str) -> list[dict]:
    """observation_type으로 row 필터."""
    return [r for r in rows if _attrs(r).get("agentops.observation_type") == obs_type]


# ===========================================================================
# 1. LangGraph 스타일 루프 (조건부 반복)
# ===========================================================================

class TestLangGraphStyleLoop:
    """LangGraph의 conditional_edge + 루프를 시뮬레이션.

    흐름: classify → (난이도에 따라) → simple_answer 또는 research_loop
    research_loop: search → generate → evaluate → (품질 낮으면 다시 search)
    """

    def test_simple_path_no_loop(self, spans):
        """쉬운 질문 → classify → simple_answer (루프 없이 직행)."""

        @instrument(as_type="tool")
        def classify(query: str) -> str:
            if "안녕" in query or "hello" in query:
                return "simple"
            return "complex"

        @instrument(as_type="generation", name="simple-answer")
        def simple_answer(query: str) -> str:
            return f"안녕하세요! {query}에 대한 간단한 답변입니다."

        @instrument(as_type="agent", name="router-agent")
        def router_agent(query: str) -> str:
            difficulty = classify(query)
            if difficulty == "simple":
                return simple_answer(query)
            return "complex path"

        with trace_context(user_id="u1"):
            result = router_agent("안녕하세요")

        assert "간단한 답변" in result

        rows = _rows(spans)
        assert len(rows) == 3  # agent + classify(tool) + simple-answer(generation)

        agent_row = _find(rows, "router-agent")[0]
        children = [r for r in rows if r["parent_span_id"] == agent_row["span_id"]]
        assert len(children) == 2

    def test_complex_path_with_retry_loop(self, spans):
        """어려운 질문 → classify → research 루프 (최대 3회 반복)."""
        loop_count = 0

        @instrument(as_type="tool")
        def classify(query: str) -> str:
            return "complex"

        @instrument(as_type="tool", name="web-search")
        def search(query: str, attempt: int) -> list[str]:
            return [f"검색결과_{attempt}_1", f"검색결과_{attempt}_2"]

        @instrument(as_type="generation", name="generate-answer")
        def generate(query: str, docs: list[str]) -> str:
            return f"답변(attempt={len(docs)}): {query[:20]}"

        @instrument(as_type="evaluator", name="quality-check")
        def evaluate(answer: str, attempt: int) -> float:
            # 3번째 시도에서 품질 통과
            return 0.5 + (attempt * 0.2)

        @instrument(as_type="agent", name="research-loop-agent")
        def research_agent(query: str) -> dict:
            nonlocal loop_count
            difficulty = classify(query)
            assert difficulty == "complex"

            answer = ""
            quality = 0.0
            max_attempts = 3

            for attempt in range(1, max_attempts + 1):
                loop_count = attempt
                docs = search(query, attempt)
                answer = generate(query, docs)
                quality = evaluate(answer, attempt)
                if quality >= 0.8:
                    break

            return {"answer": answer, "quality": quality, "attempts": loop_count}

        with trace_context(user_id="u1", session_id="loop-test"):
            result = research_agent("양자 컴퓨팅의 현재 상용화 수준은?")

        assert result["attempts"] == 2  # 0.5+0.4=0.9 >= 0.8 → 2번째에서 통과
        assert result["quality"] >= 0.8

        rows = _rows(spans)
        # agent + classify + (search + generate + evaluate) * 2 = 1 + 1 + 6 = 8
        assert len(rows) == 8

        # 루프 내 span 이름 확인
        search_rows = _find(rows, "web-search")
        assert len(search_rows) == 2

        gen_rows = _find(rows, "generate-answer")
        assert len(gen_rows) == 2

        eval_rows = _find(rows, "quality-check")
        assert len(eval_rows) == 2

        # 모든 span이 같은 trace
        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1

    def test_max_retries_exhausted(self, spans):
        """품질이 계속 낮아서 max_retries에 도달하는 시나리오."""

        @instrument(as_type="tool", name="bad-search")
        def search(query: str) -> list[str]:
            return ["노이즈 데이터"]

        @instrument(as_type="generation", name="bad-generate")
        def generate(docs: list[str]) -> str:
            return "품질 낮은 답변"

        @instrument(as_type="evaluator", name="strict-eval")
        def evaluate(answer: str) -> float:
            return 0.3  # 항상 낮음

        @instrument(as_type="agent", name="exhausted-agent")
        def agent(query: str) -> dict:
            for attempt in range(1, 4):
                docs = search(query)
                answer = generate(docs)
                score = evaluate(answer)
                if score >= 0.8:
                    return {"answer": answer, "converged": True}
            return {"answer": answer, "converged": False}

        result = agent("어려운 질문")
        assert result["converged"] is False

        rows = _rows(spans)
        # agent + (search + generate + evaluate) * 3 = 1 + 9 = 10
        assert len(rows) == 10
        assert len(_find(rows, "bad-search")) == 3


# ===========================================================================
# 2. 멀티 에이전트 오케스트레이션 (Supervisor 패턴)
# ===========================================================================

class TestMultiAgentOrchestration:
    """Supervisor가 여러 전문 에이전트를 순차/병렬로 조율하는 패턴."""

    def test_supervisor_delegates_to_specialists(self, spans):
        """Supervisor → Researcher → Writer → Reviewer 순차 파이프라인."""

        @instrument(as_type="tool", name="arxiv-search")
        def arxiv_search(topic: str) -> list[str]:
            return [f"논문: {topic} 관련 연구 1", f"논문: {topic} 관련 연구 2"]

        @instrument(as_type="generation", name="summarize-llm")
        def summarize_papers(papers: list[str]) -> str:
            update_current_observation(
                model="gpt-4o", usage_input_tokens=500, usage_output_tokens=200,
            )
            return f"요약: {len(papers)}개 논문 분석 완료"

        @instrument(as_type="agent", name="researcher")
        def researcher(topic: str) -> dict:
            papers = arxiv_search(topic)
            summary = summarize_papers(papers)
            return {"papers": papers, "summary": summary}

        @instrument(as_type="generation", name="draft-llm")
        def draft_article(summary: str, style: str) -> str:
            update_current_observation(
                model="gpt-4o", usage_input_tokens=800, usage_output_tokens=1500,
                temperature=0.7,
            )
            return f"기사 초안: {summary} (스타일: {style})"

        @instrument(as_type="agent", name="writer")
        def writer(research: dict, style: str) -> str:
            return draft_article(research["summary"], style)

        @instrument(as_type="generation", name="review-llm")
        def review_content(article: str) -> dict:
            update_current_observation(model="gpt-4o", usage_input_tokens=300, usage_output_tokens=100)
            return {"score": 0.92, "feedback": "잘 작성됨", "approved": True}

        @instrument(as_type="agent", name="reviewer")
        def reviewer(article: str) -> dict:
            return review_content(article)

        @instrument(as_type="agent", name="supervisor")
        def supervisor(topic: str) -> dict:
            # Phase 1: Research
            research = researcher(topic)
            # Phase 2: Write
            article = writer(research, "formal")
            # Phase 3: Review
            review = reviewer(article)
            return {
                "topic": topic,
                "article": article,
                "review": review,
                "pipeline": ["researcher", "writer", "reviewer"],
            }

        with trace_context(
            user_id="editor-001",
            tenant_id="news-org",
            workflow_id="article-pipeline",
            metadata={"department": "tech"},
        ):
            result = supervisor("LLM 에이전트 아키텍처")

        assert result["review"]["approved"] is True
        assert len(result["pipeline"]) == 3

        rows = _rows(spans)
        # supervisor + researcher(agent) + arxiv(tool) + summarize(gen)
        # + writer(agent) + draft(gen) + reviewer(agent) + review(gen)
        assert len(rows) == 8

        # 계층 구조 검증
        sup_row = _find(rows, "supervisor")[0]
        sup_children = [r for r in rows if r["parent_span_id"] == sup_row["span_id"]]
        child_names = sorted([r["name"] for r in sup_children])
        assert child_names == ["researcher", "reviewer", "writer"]

        # researcher 하위 검증
        res_row = _find(rows, "researcher")[0]
        res_children = [r for r in rows if r["parent_span_id"] == res_row["span_id"]]
        assert len(res_children) == 2  # arxiv-search + summarize-llm

        # GenAI 속성 검증
        draft_row = _find(rows, "draft-llm")[0]
        draft_attrs = _attrs(draft_row)
        assert draft_attrs["gen_ai.request.model"] == "gpt-4o"
        assert draft_attrs["gen_ai.usage.input_tokens"] == 800
        assert draft_attrs["gen_ai.request.temperature"] == 0.7

        # Baggage 전파 검증 (모든 span에 tenant_id)
        for r in rows:
            a = _attrs(r)
            assert a.get("agentops.user_id") == "editor-001"
            assert a.get("agentops.tenant_id") == "news-org"

    def test_supervisor_with_conditional_routing(self, spans):
        """Supervisor가 질문 유형에 따라 다른 에이전트에 라우팅."""

        @instrument(as_type="tool", name="intent-classifier")
        def classify_intent(query: str) -> str:
            if "코드" in query or "구현" in query:
                return "coding"
            if "설명" in query or "뭐야" in query:
                return "explanation"
            return "general"

        @instrument(as_type="agent", name="coding-agent")
        def coding_agent(query: str) -> str:
            return f"```python\n# {query}\nprint('hello')\n```"

        @instrument(as_type="agent", name="explanation-agent")
        def explanation_agent(query: str) -> str:
            return f"{query}에 대한 설명: ..."

        @instrument(as_type="agent", name="general-agent")
        def general_agent(query: str) -> str:
            return f"일반 응답: {query}"

        @instrument(as_type="agent", name="routing-supervisor")
        def supervisor(query: str) -> dict:
            intent = classify_intent(query)
            agents = {
                "coding": coding_agent,
                "explanation": explanation_agent,
                "general": general_agent,
            }
            handler = agents[intent]
            answer = handler(query)
            return {"intent": intent, "answer": answer, "agent_used": handler.__name__}

        result = supervisor("파이썬으로 정렬 구현해줘")
        assert result["intent"] == "coding"
        assert "coding_agent" in result["agent_used"]

        rows = _rows(spans)
        # supervisor + classifier(tool) + coding-agent
        assert len(rows) == 3
        assert len(_find(rows, "coding-agent")) == 1
        assert len(_find(rows, "explanation-agent")) == 0


# ===========================================================================
# 3. RAG 파이프라인 (다단계 검색 + 재랭킹)
# ===========================================================================

class TestRAGPipeline:
    """Retriever → Reranker → Generator → Evaluator 다단계 RAG."""

    def test_full_rag_pipeline(self, spans):

        @instrument(as_type="retriever", name="vector-search")
        def vector_search(query: str) -> list[str]:
            set_observation_io(
                input_text=query,
                retrieved_docs=json.dumps(["doc1", "doc2", "doc3", "doc4", "doc5"]),
            )
            return ["doc1: AI 개요", "doc2: ML 기초", "doc3: 무관한 문서",
                    "doc4: DL 응용", "doc5: 무관한 문서2"]

        @instrument(as_type="tool", name="bm25-search")
        def bm25_search(query: str) -> list[str]:
            return ["doc6: 키워드 매칭 결과", "doc7: 관련 문서"]

        @instrument(as_type="tool", name="reranker")
        def rerank(docs: list[str], query: str) -> list[str]:
            # 무관한 문서 필터링 시뮬레이션
            return [d for d in docs if "무관" not in d][:3]

        @instrument(as_type="generation", name="rag-generator")
        def generate(query: str, context: list[str]) -> str:
            update_current_observation(
                model="gpt-4o",
                usage_input_tokens=len(" ".join(context)) * 2,
                usage_output_tokens=150,
                provider="openai",
            )
            return f"RAG 답변: {query} ({len(context)}개 문서 참조)"

        @instrument(as_type="evaluator", name="faithfulness-check")
        def check_faithfulness(answer: str, docs: list[str]) -> float:
            return 0.92

        @instrument(as_type="evaluator", name="relevance-check")
        def check_relevance(answer: str, query: str) -> float:
            return 0.88

        @instrument(as_type="agent", name="rag-agent")
        def rag_agent(query: str) -> dict:
            # Hybrid retrieval
            vec_docs = vector_search(query)
            bm25_docs = bm25_search(query)
            all_docs = vec_docs + bm25_docs

            # Reranking
            ranked_docs = rerank(all_docs, query)

            # Generation
            answer = generate(query, ranked_docs)

            # Evaluation
            faithfulness = check_faithfulness(answer, ranked_docs)
            relevance = check_relevance(answer, query)

            return {
                "answer": answer,
                "docs_retrieved": len(all_docs),
                "docs_after_rerank": len(ranked_docs),
                "faithfulness": faithfulness,
                "relevance": relevance,
            }

        with trace_context(user_id="rag-user", session_id="rag-sess"):
            result = rag_agent("딥러닝이란?")

        assert result["docs_retrieved"] == 7
        assert result["docs_after_rerank"] <= 3
        assert result["faithfulness"] > 0.8

        rows = _rows(spans)
        # agent + vector(retriever) + bm25(tool) + reranker(tool)
        # + generator(generation) + faithfulness(evaluator) + relevance(evaluator)
        assert len(rows) == 7

        # retriever 타입 검증
        vec_row = _find(rows, "vector-search")[0]
        vec_attrs = _attrs(vec_row)
        assert vec_attrs["agentops.observation_type"] == "retriever"
        assert "agentops.retrieved_docs" in vec_attrs

        # gen_ai 속성 검증
        gen_row = _find(rows, "rag-generator")[0]
        gen_attrs = _attrs(gen_row)
        assert gen_attrs["gen_ai.request.model"] == "gpt-4o"
        assert gen_attrs["gen_ai.system"] == "openai"
        assert gen_attrs["gen_ai.provider.name"] == "openai"

        # evaluator 타입 검증
        evals = _by_type(rows, "evaluator")
        assert len(evals) == 2


# ===========================================================================
# 4. 에러 복구 워크플로우
# ===========================================================================

class TestErrorRecoveryWorkflow:
    """에러 발생 → fallback → 재시도 패턴."""

    def test_fallback_on_primary_failure(self, spans):
        """Primary LLM 실패 → Fallback LLM으로 전환."""

        @instrument(as_type="generation", name="primary-llm")
        def call_primary(prompt: str) -> str:
            raise ConnectionError("Primary LLM 서버 다운")

        @instrument(as_type="generation", name="fallback-llm")
        def call_fallback(prompt: str) -> str:
            update_current_observation(model="gpt-3.5-turbo", usage_input_tokens=100, usage_output_tokens=50)
            return f"Fallback 응답: {prompt[:20]}"

        @instrument(as_type="agent", name="resilient-agent")
        def resilient_agent(query: str) -> dict:
            try:
                answer = call_primary(query)
                return {"answer": answer, "source": "primary"}
            except Exception:
                answer = call_fallback(query)
                return {"answer": answer, "source": "fallback"}

        result = resilient_agent("테스트 질문")
        assert result["source"] == "fallback"
        assert "Fallback 응답" in result["answer"]

        rows = _rows(spans)
        assert len(rows) == 3  # agent + primary(error) + fallback(ok)

        # Primary는 ERROR 상태
        primary_row = _find(rows, "primary-llm")[0]
        assert primary_row["status_code"] == "ERROR"
        primary_attrs = _attrs(primary_row)
        assert primary_attrs["error.type"] == "ConnectionError"

        # Fallback은 정상
        fallback_row = _find(rows, "fallback-llm")[0]
        assert fallback_row["status_code"] != "ERROR"

        # Agent는 정상 (에러를 잡았으므로)
        agent_row = _find(rows, "resilient-agent")[0]
        assert agent_row["status_code"] != "ERROR"

    def test_retry_with_backoff(self, spans):
        """일시적 에러 → 재시도 → 성공."""
        call_count = 0

        @instrument(as_type="generation", name="flaky-llm")
        def flaky_llm(prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise TimeoutError(f"Timeout (attempt {call_count})")
            update_current_observation(model="gpt-4o", usage_input_tokens=200, usage_output_tokens=100)
            return "성공적인 응답"

        @instrument(as_type="agent", name="retry-agent")
        def retry_agent(query: str) -> dict:
            last_error = None
            for attempt in range(1, 4):
                try:
                    answer = flaky_llm(query)
                    return {"answer": answer, "attempts": attempt}
                except TimeoutError as e:
                    last_error = e
            raise last_error  # type: ignore[misc]

        result = retry_agent("재시도 테스트")
        assert result["attempts"] == 3
        assert result["answer"] == "성공적인 응답"

        rows = _rows(spans)
        # agent + flaky-llm * 3 = 4
        assert len(rows) == 4

        flaky_rows = _find(rows, "flaky-llm")
        assert len(flaky_rows) == 3

        # 처음 2개는 ERROR
        error_rows = [r for r in flaky_rows if r["status_code"] == "ERROR"]
        assert len(error_rows) == 2
        for er in error_rows:
            assert _attrs(er)["error.type"] == "TimeoutError"

        # 마지막 1개는 성공
        ok_rows = [r for r in flaky_rows if r["status_code"] != "ERROR"]
        assert len(ok_rows) == 1


# ===========================================================================
# 5. 깊은 중첩 체인 (agent → agent → agent → tool → generation)
# ===========================================================================

class TestDeepNesting:
    """4단계 이상 깊은 중첩에서 parent-child 관계가 올바른지 검증."""

    def test_four_level_nesting(self, spans):

        @instrument(as_type="generation", name="leaf-llm")
        def leaf_llm(prompt: str) -> str:
            update_current_observation(model="gpt-4o-mini", usage_input_tokens=50, usage_output_tokens=30)
            return "leaf response"

        @instrument(as_type="tool", name="leaf-tool")
        def leaf_tool(x: int) -> int:
            return x * 2

        @instrument(as_type="agent", name="level-3")
        def level3(x: int) -> dict:
            val = leaf_tool(x)
            text = leaf_llm(f"compute {val}")
            return {"value": val, "text": text}

        @instrument(as_type="agent", name="level-2")
        def level2(x: int) -> dict:
            return level3(x + 1)

        @instrument(as_type="agent", name="level-1")
        def level1(x: int) -> dict:
            return level2(x + 1)

        @instrument(as_type="agent", name="level-0")
        def level0(x: int) -> dict:
            return level1(x)

        result = level0(1)
        assert result["value"] == 6  # (1+1+1)*2

        rows = _rows(spans)
        assert len(rows) == 6  # 4 agents + 1 tool + 1 generation

        # Parent-child 체인 검증
        l0 = _find(rows, "level-0")[0]
        l1 = _find(rows, "level-1")[0]
        l2 = _find(rows, "level-2")[0]
        l3 = _find(rows, "level-3")[0]
        tool = _find(rows, "leaf-tool")[0]
        llm = _find(rows, "leaf-llm")[0]

        assert l0["parent_span_id"] is None  # 최상위
        assert l1["parent_span_id"] == l0["span_id"]
        assert l2["parent_span_id"] == l1["span_id"]
        assert l3["parent_span_id"] == l2["span_id"]
        assert tool["parent_span_id"] == l3["span_id"]
        assert llm["parent_span_id"] == l3["span_id"]

        # 모든 span이 같은 trace
        assert len({r["trace_id"] for r in rows}) == 1


# ===========================================================================
# 6. Async 멀티 에이전트 (동시 실행)
# ===========================================================================

class TestAsyncWorkflows:
    """비동기 함수에서 SDK가 올바르게 동작하는지."""

    def test_async_agent_pipeline(self, spans):

        @instrument(as_type="tool")
        async def async_search(query: str) -> list[str]:
            return [f"async result for {query}"]

        @instrument(as_type="generation", name="async-llm")
        async def async_generate(prompt: str) -> str:
            update_current_observation(model="gpt-4o", usage_input_tokens=100, usage_output_tokens=50)
            return f"async response: {prompt[:20]}"

        @instrument(as_type="agent", name="async-agent")
        async def async_agent(query: str) -> dict:
            docs = await async_search(query)
            answer = await async_generate(f"Context: {docs}\nQ: {query}")
            return {"answer": answer, "docs": docs}

        result = asyncio.run(async_agent("비동기 테스트"))
        assert "async response" in result["answer"]

        rows = _rows(spans)
        assert len(rows) == 3  # agent + search + generation

        agent_row = _find(rows, "async-agent")[0]
        children = [r for r in rows if r["parent_span_id"] == agent_row["span_id"]]
        assert len(children) == 2

    def test_async_concurrent_tools(self, spans):
        """여러 async tool을 동시에 호출하는 에이전트."""

        @instrument(as_type="tool", name="tool-a")
        async def tool_a(x: int) -> int:
            return x * 2

        @instrument(as_type="tool", name="tool-b")
        async def tool_b(x: int) -> int:
            return x + 10

        @instrument(as_type="tool", name="tool-c")
        async def tool_c(x: int) -> int:
            return x ** 2

        @instrument(as_type="agent", name="parallel-agent")
        async def parallel_agent(x: int) -> dict:
            results = await asyncio.gather(tool_a(x), tool_b(x), tool_c(x))
            return {"a": results[0], "b": results[1], "c": results[2], "sum": sum(results)}

        result = asyncio.run(parallel_agent(5))
        assert result == {"a": 10, "b": 15, "c": 25, "sum": 50}

        rows = _rows(spans)
        assert len(rows) == 4  # agent + 3 tools

        agent_row = _find(rows, "parallel-agent")[0]
        tool_children = [r for r in rows if r["parent_span_id"] == agent_row["span_id"]]
        assert len(tool_children) == 3


# ===========================================================================
# 7. 복합 워크플로우 (LangGraph 루프 + 멀티에이전트 + 에러 복구)
# ===========================================================================

class TestComplexCombinedWorkflow:
    """현실적인 프로덕션 에이전트: 여러 패턴을 조합한 복합 시나리오."""

    def test_production_like_workflow(self, spans):
        """
        Supervisor가 RAG Agent와 Analysis Agent를 오케스트레이션.
        RAG Agent는 루프 기반 검색-생성-평가.
        Analysis Agent는 에러 복구 포함.
        최종 결과를 Writer Agent가 정리.
        """

        # --- RAG Sub-agent ---
        @instrument(as_type="retriever", name="rag-retriever")
        def rag_retrieve(query: str) -> list[str]:
            return ["문서1: AI 동향", "문서2: 시장 분석"]

        @instrument(as_type="generation", name="rag-generate")
        def rag_generate(query: str, docs: list[str]) -> str:
            update_current_observation(model="gpt-4o", usage_input_tokens=400, usage_output_tokens=200)
            return f"RAG 분석: {query} ({len(docs)}개 문서)"

        @instrument(as_type="evaluator", name="rag-eval")
        def rag_evaluate(answer: str, iteration: int) -> float:
            return 0.6 + (iteration * 0.15)  # 1번째: 0.75(실패), 2번째: 0.90(통과)

        @instrument(as_type="agent", name="rag-sub-agent")
        def rag_sub_agent(query: str) -> dict:
            for i in range(1, 4):
                docs = rag_retrieve(query)
                answer = rag_generate(query, docs)
                score = rag_evaluate(answer, i)
                if score >= 0.8:
                    return {"answer": answer, "iterations": i, "score": score}
            return {"answer": answer, "iterations": 3, "score": score}

        # --- Analysis Sub-agent (with error recovery) ---
        call_count = {"value": 0}

        @instrument(as_type="tool", name="data-fetch")
        def fetch_data(metric: str) -> dict:
            return {"metric": metric, "value": 42, "trend": "up"}

        @instrument(as_type="generation", name="analysis-llm")
        def analyze(data: dict) -> str:
            call_count["value"] += 1
            if call_count["value"] == 1:
                raise RuntimeError("API rate limit")
            update_current_observation(model="gpt-4o-mini", usage_input_tokens=200, usage_output_tokens=100)
            return f"분석: {data['metric']}={data['value']}, 추세={data['trend']}"

        @instrument(as_type="agent", name="analysis-sub-agent")
        def analysis_sub_agent(metrics: list[str]) -> dict:
            results = []
            for metric in metrics:
                data = fetch_data(metric)
                for attempt in range(1, 3):
                    try:
                        analysis = analyze(data)
                        results.append(analysis)
                        break
                    except RuntimeError:
                        continue
            return {"analyses": results}

        # --- Writer Sub-agent ---
        @instrument(as_type="generation", name="writer-llm")
        def write_report(rag_result: str, analysis_result: str) -> str:
            update_current_observation(
                model="gpt-4o", usage_input_tokens=1000, usage_output_tokens=2000,
                temperature=0.3, top_p=0.95,
            )
            return f"최종 보고서:\n- RAG: {rag_result}\n- 분석: {analysis_result}"

        @instrument(as_type="agent", name="writer-sub-agent")
        def writer_sub_agent(rag: dict, analysis: dict) -> str:
            return write_report(rag["answer"], str(analysis["analyses"]))

        # --- Supervisor ---
        @instrument(as_type="agent", name="main-supervisor")
        def supervisor(query: str) -> dict:
            rag_result = rag_sub_agent(query)
            analysis_result = analysis_sub_agent(["revenue", "users"])
            report = writer_sub_agent(rag_result, analysis_result)
            return {
                "report": report,
                "rag_iterations": rag_result["iterations"],
                "rag_score": rag_result["score"],
                "metrics_analyzed": len(analysis_result["analyses"]),
            }

        with trace_context(
            user_id="ceo-001",
            tenant_id="acme-corp",
            session_id="quarterly-review",
            workflow_id="q4-report",
            request_id="req-001",
            metadata={"quarter": "Q4", "year": "2025"},
            tags=["executive", "quarterly"],
        ):
            result = supervisor("2025년 Q4 AI 사업 분석")

        # 결과 검증
        assert result["rag_iterations"] == 2  # 2번째 루프에서 통과
        assert result["rag_score"] >= 0.8
        assert result["metrics_analyzed"] == 2
        assert "최종 보고서" in result["report"]

        rows = _rows(spans)

        # Span 수 검증
        # supervisor(1) + rag-sub(1) + rag 루프1(retrieve+gen+eval=3) + rag 루프2(3)
        # + analysis-sub(1) + revenue(fetch+analyze_fail+analyze_ok=3) + users(fetch+analyze_ok=2)
        # + writer-sub(1) + writer-llm(1)
        # = 1 + 1 + 6 + 1 + 5 + 1 + 1 = 16
        assert len(rows) == 16, f"Expected 16 spans, got {len(rows)}: {[r['name'] for r in rows]}"

        # 계층 구조 검증
        sup = _find(rows, "main-supervisor")[0]
        sup_children = [r for r in rows if r["parent_span_id"] == sup["span_id"]]
        child_names = sorted([r["name"] for r in sup_children])
        assert child_names == ["analysis-sub-agent", "rag-sub-agent", "writer-sub-agent"]

        # 에러 span 검증
        error_rows = [r for r in rows if r["status_code"] == "ERROR"]
        assert len(error_rows) == 1  # analysis-llm 첫 호출만 에러
        assert _attrs(error_rows[0])["error.type"] == "RuntimeError"

        # GenAI 속성 검증
        writer_llm = _find(rows, "writer-llm")[0]
        w_attrs = _attrs(writer_llm)
        assert w_attrs["gen_ai.request.model"] == "gpt-4o"
        assert w_attrs["gen_ai.request.temperature"] == 0.3
        assert w_attrs["gen_ai.request.top_p"] == 0.95
        assert w_attrs["gen_ai.usage.output_tokens"] == 2000

        # Baggage 전파 검증 (전체 span에 걸쳐)
        for r in rows:
            a = _attrs(r)
            assert a.get("agentops.user_id") == "ceo-001"
            assert a.get("agentops.tenant_id") == "acme-corp"
            assert a.get("agentops.workflow_id") == "q4-report"
            assert a.get("agentops.request_id") == "req-001"

        # trace_id 통일성
        assert len({r["trace_id"] for r in rows}) == 1

        # observation 타입 다양성
        obs_types = {_attrs(r).get("agentops.observation_type") for r in rows}
        assert obs_types == {"agent", "tool", "generation", "retriever", "evaluator"}


# ===========================================================================
# 8. GenAI 속성 전체 검증
# ===========================================================================

class TestGenAIAttributesCoverage:
    """update_current_observation의 18개 파라미터가 모두 올바르게 저장되는지."""

    def test_all_genai_attributes_stored(self, spans):

        @instrument(as_type="generation", name="full-attrs-llm")
        def full_attrs_call(prompt: str) -> str:
            update_current_observation(
                model="gpt-4o",
                usage_input_tokens=500,
                usage_output_tokens=200,
                usage_total_tokens=700,
                provider="openai",
                finish_reason="stop",
                temperature=0.7,
                max_tokens=1024,
                top_p=0.95,
                frequency_penalty=0.3,
                presence_penalty=0.1,
                response_id="chatcmpl-abc123",
                response_model="gpt-4o-2025-01-01",
                conversation_id="conv-xyz",
                cost=0.0035,
            )
            return "full attributes response"

        with trace_context(user_id="attr-test"):
            full_attrs_call("test prompt")

        rows = _rows(spans)
        assert len(rows) == 1

        a = _attrs(rows[0])

        # GenAI 표준 속성
        assert a["gen_ai.request.model"] == "gpt-4o"
        assert a["gen_ai.usage.input_tokens"] == 500
        assert a["gen_ai.usage.output_tokens"] == 200
        assert a["gen_ai.usage.total_tokens"] == 700
        assert a["gen_ai.system"] == "openai"
        assert a["gen_ai.provider.name"] == "openai"
        assert a["gen_ai.response.finish_reason"] == "stop"
        assert a["gen_ai.request.temperature"] == 0.7
        assert a["gen_ai.request.max_tokens"] == 1024
        assert a["gen_ai.request.top_p"] == 0.95
        assert a["gen_ai.request.frequency_penalty"] == 0.3
        assert a["gen_ai.request.presence_penalty"] == 0.1
        assert a["gen_ai.response.id"] == "chatcmpl-abc123"
        assert a["gen_ai.response.model"] == "gpt-4o-2025-01-01"
        assert a["gen_ai.conversation.id"] == "conv-xyz"

        # 커스텀 속성
        assert a["agentops.cost"] == 0.0035

        # Operation name (generation → chat)
        assert a["gen_ai.operation.name"] == "chat"

        # finish_reasons tuple
        assert "gen_ai.response.finish_reasons" in a
