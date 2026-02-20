"""E2E test: 실제 Gemini API 호출 + AgentOps SDK 통합 테스트.

GEMINI_API_KEY 환경변수가 설정된 경우에만 실행.
실제 API를 호출하므로 CI에서는 skip됨.
"""

from __future__ import annotations

import os

import pytest

from agent_ops_sdk import AgentOpsClient, TraceStats, instrument, trace_context

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

pytestmark = pytest.mark.skipif(
    not GEMINI_API_KEY,
    reason="GEMINI_API_KEY not set",
)


@instrument(as_type="generation", name="gemini-flash")
def call_gemini(prompt: str) -> str:
    """실제 Gemini API 호출."""
    from google import genai

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt,
    )
    return response.text


@instrument(as_type="tool")
def mock_search(query: str) -> list[str]:
    """Mock 검색 도구."""
    return [
        f"AgentOps SDK는 에이전트 관측성을 위한 Python 라이브러리입니다. 쿼리: {query}",
        "PostgreSQL을 백엔드로 사용하여 트레이싱, 평가, 스코어링을 지원합니다.",
    ]


@instrument(as_type="agent")
def research_agent(query: str) -> dict:
    """Research 에이전트: 검색 → LLM 생성."""
    docs = mock_search(query)
    context = "\n".join(docs)
    prompt = f"다음 컨텍스트를 바탕으로 질문에 답해주세요.\n\n컨텍스트:\n{context}\n\n질문: {query}\n\n답변:"
    answer = call_gemini(prompt)
    return {"query": query, "answer": answer, "sources": docs}


class TestGeminiAgentWithSDK:
    def test_agent_runs_and_returns_answer(self):
        """에이전트가 Gemini API로 답변을 생성하는지."""
        with trace_context(user_id="test-user", session_id="test-session"):
            result = research_agent("AgentOps SDK가 뭐야?")

        assert "query" in result
        assert "answer" in result
        assert len(result["answer"]) > 0
        print(f"\n[Gemini 응답]: {result['answer'][:200]}")

    def test_full_scoring_flow(self):
        """에이전트 실행 후 SDK로 지표를 제출하는 전체 플로우."""
        client = AgentOpsClient(enabled=False)

        with trace_context(user_id="test-user", session_id="scoring-test"):
            result = research_agent("평가 지표 수집은 어떻게 해?")

        trace_id = "trace-gemini-test"

        # 수동 지표 제출
        client.score("tcr", 1.0, trace_id=trace_id)
        client.score("accuracy", 0.9, trace_id=trace_id)
        client.score("response_quality", 4.0, trace_id=trace_id)
        client.score("ragas_faithfulness", 0.85, trace_id=trace_id)
        client.score("csat", 4.0, trace_id=trace_id)

        # Semi-auto 지표
        stats = TraceStats(
            total_tool_calls=1,
            successful_tool_calls=1,
            retried_tool_calls=0,
            total_spans=3,
            error_spans=0,
        )
        auto = client.submit_all_auto_metrics(stats, trace_id=trace_id)

        assert auto["tool_efficiency"] == 1.0
        assert auto["workflow_execution"] == "success"

        print(f"\n[Gemini 응답]: {result['answer'][:200]}")
        print(f"[Semi-auto 지표]: {auto}")

        client.shutdown()
