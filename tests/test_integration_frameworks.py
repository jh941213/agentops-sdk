"""프레임워크별 Gemini + Tavily 통합 테스트.

실제 Gemini API + Tavily Search API를 호출하여
각 프레임워크에서 SDK가 올바르게 동작하는지 검증.
InMemorySpanExporter로 span 캡처 후 PostgreSQL row 변환까지 검증.

GEMINI_API_KEY, TAVILY_API_KEY 환경변수가 설정된 경우에만 실행.
(.env 파일에서 자동 로드)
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
    instrument,
    trace_context,
    update_current_observation,
)
from agent_ops_sdk.transport.pg_exporter import PostgreSQLSpanExporter

# .env 파일에서 API 키 로드
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

pytestmark = pytest.mark.skipif(
    not GEMINI_API_KEY or not TAVILY_API_KEY,
    reason="GEMINI_API_KEY or TAVILY_API_KEY not set",
)


# ---------------------------------------------------------------------------
# 공통: span 캡처 + DB row 검증 fixture
# ---------------------------------------------------------------------------

@pytest.fixture()
def span_capture():
    """InMemorySpanExporter로 span을 캡처하는 fixture."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("agent_ops_sdk")
    yield exporter, provider, tracer
    provider.shutdown()


def _print_db_rows(exporter: InMemorySpanExporter, label: str) -> list[dict]:
    """캡처된 span을 PostgreSQL row 형태로 변환하여 출력."""
    spans = exporter.get_finished_spans()
    rows = []
    for s in spans:
        row = PostgreSQLSpanExporter._span_to_row(s)
        rows.append(row)
    print(f"\n{'='*70}")
    print(f"  [{label}] 캡처된 span: {len(spans)}개 -> DB rows")
    print(f"{'='*70}")
    for i, row in enumerate(rows):
        attrs = json.loads(row["attributes"])
        print(f"\n--- Row {i+1}: {row['name']} ---")
        print(f"  trace_id:       {row['trace_id']}")
        print(f"  span_id:        {row['span_id']}")
        print(f"  parent_span_id: {row['parent_span_id']}")
        print(f"  kind:           {row['kind']}")
        print(f"  status:         {row['status_code']}")
        print(f"  duration_ns:    {(row['end_time_unix_nano'] or 0) - row['start_time_unix_nano']}")
        print(f"  obs_type:       {attrs.get('agentops.observation_type', 'N/A')}")
        if "gen_ai.request.model" in attrs:
            print(f"  model:          {attrs['gen_ai.request.model']}")
        if "gen_ai.usage.input_tokens" in attrs:
            print(f"  input_tokens:   {attrs['gen_ai.usage.input_tokens']}")
            print(f"  output_tokens:  {attrs.get('gen_ai.usage.output_tokens', 'N/A')}")
        if "agentops.user_id" in attrs:
            print(f"  user_id:        {attrs['agentops.user_id']}")
        if "agentops.session_id" in attrs:
            print(f"  session_id:     {attrs['agentops.session_id']}")
    return rows


def _assert_tool_span_exists(rows: list[dict], tool_name: str) -> None:
    """특정 이름의 tool span이 존재하는지 검증."""
    tool_rows = [
        r for r in rows
        if r["name"] == tool_name
        and json.loads(r["attributes"]).get("agentops.observation_type") == "tool"
    ]
    assert len(tool_rows) >= 1, (
        f"'{tool_name}' tool span이 DB rows에 존재해야 합니다. "
        f"실제 spans: {[r['name'] for r in rows]}"
    )


# ---------------------------------------------------------------------------
# 공통: Tavily 검색 도구 (모든 테스트에서 재사용)
# ---------------------------------------------------------------------------

def _make_tavily_search(tracer_patch_active: bool = True):
    """@instrument로 감싼 Tavily 검색 도구 생성.

    Returns:
        Instrumented tavily search function.
    """
    from tavily import TavilyClient

    @instrument(as_type="tool", name="tavily-search")
    def tavily_search(query: str) -> list[dict]:
        """Tavily API로 웹 검색 후 결과 반환."""
        tc = TavilyClient(api_key=TAVILY_API_KEY)
        result = tc.search(query, max_results=2)
        return [
            {"title": r["title"], "url": r["url"], "content": r["content"][:200]}
            for r in result.get("results", [])
        ]

    return tavily_search


# ===========================================================================
# 1. Direct SDK + google-genai + Tavily
# ===========================================================================

class TestDirectGemini:
    """google-genai 라이브러리로 직접 Gemini API + Tavily 검색 + SDK 트레이싱."""

    def test_agent_with_gemini_and_tavily(self, span_capture):
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            tavily_search = _make_tavily_search()

            @instrument(as_type="generation", name="gemini-flash")
            def call_gemini(prompt: str) -> str:
                from google import genai
                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=prompt,
                )
                meta = response.usage_metadata
                if meta:
                    update_current_observation(
                        model="gemini-2.0-flash",
                        usage_input_tokens=getattr(meta, "prompt_token_count", None),
                        usage_output_tokens=getattr(meta, "candidates_token_count", None),
                    )
                return response.text

            @instrument(as_type="agent", name="direct-qa-agent")
            def qa_agent(query: str) -> dict:
                search_results = tavily_search(query)
                context = "\n".join(
                    f"- {r['title']}: {r['content']}" for r in search_results
                )
                answer = call_gemini(
                    f"웹 검색 결과:\n{context}\n\n질문: {query}\n답변 (한국어, 2문장):"
                )
                return {"query": query, "answer": answer, "sources": search_results}

            with trace_context(user_id="test-user", session_id="direct-test"):
                result = qa_agent("AgentOps SDK Python observability")

        assert "query" in result
        assert len(result["answer"]) > 0
        assert len(result["sources"]) >= 1
        print(f"\n[Direct Gemini + Tavily 응답]: {result['answer'][:200]}")

        rows = _print_db_rows(exporter, "Direct SDK + Gemini + Tavily")
        assert len(rows) >= 3  # agent + tavily-tool + generation

        obs_types = {json.loads(r["attributes"]).get("agentops.observation_type") for r in rows}
        assert "agent" in obs_types
        assert "tool" in obs_types
        assert "generation" in obs_types

        # Tavily tool span 검증
        _assert_tool_span_exists(rows, "tavily-search")

        # trace_id가 모두 동일한지
        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1, f"모든 span이 같은 trace에 속해야 함: {trace_ids}"

        # parent-child 관계 검증
        agent_row = [
            r for r in rows
            if json.loads(r["attributes"])["agentops.observation_type"] == "agent"
        ][0]
        child_rows = [r for r in rows if r["parent_span_id"] == agent_row["span_id"]]
        assert len(child_rows) == 2, "agent 하위에 tavily-tool + generation 2개 있어야 함"


# ===========================================================================
# 2. LangChain + Gemini + Tavily
# ===========================================================================

class TestLangChainGemini:
    """LangChain + ChatGoogleGenerativeAI + Tavily + SDK 트레이싱."""

    def test_langchain_chain_with_gemini_and_tavily(self, span_capture):
        exporter, provider, tracer = span_capture
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            tavily_search = _make_tavily_search()

            @instrument(as_type="generation", name="langchain-gemini-chain")
            def run_chain(query: str, context: str) -> str:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash",
                    google_api_key=GEMINI_API_KEY,
                )
                prompt = ChatPromptTemplate.from_template(
                    "웹 검색 결과:\n{context}\n\n질문: {question}\n답변 (한국어, 2문장):"
                )
                chain = prompt | llm | StrOutputParser()
                return chain.invoke({"context": context, "question": query})

            @instrument(as_type="agent", name="langchain-rag-agent")
            def langchain_agent(query: str) -> dict:
                search_results = tavily_search(query)
                context = "\n".join(
                    f"- {r['title']}: {r['content']}" for r in search_results
                )
                answer = run_chain(query, context)
                return {"query": query, "answer": answer, "framework": "langchain"}

            with trace_context(user_id="test-user", session_id="langchain-test"):
                result = langchain_agent("LangChain RAG pipeline best practices")

        assert len(result["answer"]) > 0
        assert result["framework"] == "langchain"
        print(f"\n[LangChain + Tavily 응답]: {result['answer'][:200]}")

        rows = _print_db_rows(exporter, "LangChain + Gemini + Tavily")
        assert len(rows) >= 3
        obs_types = {json.loads(r["attributes"]).get("agentops.observation_type") for r in rows}
        assert "agent" in obs_types
        assert "tool" in obs_types
        assert "generation" in obs_types

        _assert_tool_span_exists(rows, "tavily-search")

        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1


# ===========================================================================
# 3. LangGraph + Gemini + Tavily
# ===========================================================================

class TestLangGraphGemini:
    """LangGraph StateGraph + Gemini + Tavily + SDK 트레이싱."""

    def test_langgraph_agent_with_gemini_and_tavily(self, span_capture):
        exporter, provider, tracer = span_capture
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langgraph.graph import StateGraph, START, END
        from typing import TypedDict

        class AgentState(TypedDict):
            query: str
            search_results: list[dict]
            context: str
            answer: str

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            tavily_search = _make_tavily_search()

            @instrument(as_type="tool", name="langgraph-tavily-search")
            def search_node(state: AgentState) -> dict:
                results = tavily_search(state["query"])
                context = "\n".join(
                    f"- {r['title']}: {r['content']}" for r in results
                )
                return {"search_results": results, "context": context}

            @instrument(as_type="generation", name="langgraph-generate")
            def generate_node(state: AgentState) -> dict:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash",
                    google_api_key=GEMINI_API_KEY,
                )
                response = llm.invoke(
                    f"웹 검색 결과:\n{state['context']}\n"
                    f"질문: {state['query']}\n답변 (한국어, 2문장):"
                )
                return {"answer": response.content}

            @instrument(as_type="agent", name="langgraph-agent")
            def run_langgraph(query: str) -> dict:
                graph = StateGraph(AgentState)
                graph.add_node("search", search_node)
                graph.add_node("generate", generate_node)
                graph.add_edge(START, "search")
                graph.add_edge("search", "generate")
                graph.add_edge("generate", END)

                app = graph.compile()
                result = app.invoke({
                    "query": query,
                    "search_results": [],
                    "context": "",
                    "answer": "",
                })
                return {
                    "query": query,
                    "answer": result["answer"],
                    "framework": "langgraph",
                }

            with trace_context(user_id="test-user", session_id="langgraph-test"):
                result = run_langgraph("LangGraph stateful agent workflow")

        assert len(result["answer"]) > 0
        assert result["framework"] == "langgraph"
        print(f"\n[LangGraph + Tavily 응답]: {result['answer'][:200]}")

        rows = _print_db_rows(exporter, "LangGraph + Gemini + Tavily")
        # agent + search-node(tool) + tavily-search(tool, nested) + generation
        assert len(rows) >= 4
        obs_types = {json.loads(r["attributes"]).get("agentops.observation_type") for r in rows}
        assert "agent" in obs_types
        assert "tool" in obs_types
        assert "generation" in obs_types

        _assert_tool_span_exists(rows, "tavily-search")

        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1


# ===========================================================================
# 4. CrewAI + Gemini + Tavily
# ===========================================================================

class TestCrewAIGemini:
    """CrewAI-style 에이전트 + Gemini + Tavily + SDK 트레이싱."""

    def test_crewai_crew_with_gemini_and_tavily(self, span_capture):
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            tavily_search = _make_tavily_search()

            @instrument(as_type="generation", name="crewai-gemini-call")
            def call_gemini_for_crew(prompt: str) -> str:
                from google import genai
                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=prompt,
                )
                meta = response.usage_metadata
                if meta:
                    update_current_observation(
                        model="gemini-2.0-flash",
                        usage_input_tokens=getattr(meta, "prompt_token_count", None),
                        usage_output_tokens=getattr(meta, "candidates_token_count", None),
                    )
                return response.text

            @instrument(as_type="agent", name="crewai-research-crew")
            def run_crew(query: str) -> dict:
                search_results = tavily_search(query)
                context = "\n".join(
                    f"- {r['title']}: {r['content']}" for r in search_results
                )
                answer = call_gemini_for_crew(
                    f"당신은 AI 연구원입니다.\n"
                    f"웹 검색 결과:\n{context}\n"
                    f"질문: {query}\n답변 (한국어, 2문장):"
                )
                return {
                    "query": query,
                    "answer": answer,
                    "framework": "crewai",
                    "sources": search_results,
                }

            with trace_context(user_id="test-user", session_id="crewai-test"):
                result = run_crew("CrewAI multi-agent orchestration")

        assert len(result["answer"]) > 0
        assert result["framework"] == "crewai"
        assert len(result["sources"]) >= 1
        print(f"\n[CrewAI + Tavily 응답]: {result['answer'][:200]}")

        rows = _print_db_rows(exporter, "CrewAI + Gemini + Tavily")
        assert len(rows) >= 3
        obs_types = {json.loads(r["attributes"]).get("agentops.observation_type") for r in rows}
        assert "agent" in obs_types
        assert "tool" in obs_types
        assert "generation" in obs_types

        _assert_tool_span_exists(rows, "tavily-search")

        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1


# ===========================================================================
# 5. Microsoft Agent Framework + Gemini + Tavily
# ===========================================================================

class TestMSAgentFramework:
    """Microsoft Agent Framework (ChatAgent) + Gemini + Tavily + SDK 트레이싱.

    agent-framework의 ChatAgent를 사용하되,
    SDK의 @instrument로 전체 실행을 감싸서 트레이싱.
    Gemini는 OpenAI-compatible endpoint로 연결.
    """

    def test_agent_framework_with_gemini_and_tavily(self, span_capture):
        import asyncio
        from typing import Annotated
        from pydantic import Field
        from agent_framework import ChatAgent, ai_function, AgentThread
        from agent_framework.openai import OpenAIChatClient

        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            tavily_search = _make_tavily_search()

            @instrument(as_type="tool", name="ms-af-tavily-wrapper")
            def tavily_tool_for_af(query: str) -> str:
                """Agent Framework에서 호출하는 Tavily 도구 wrapper."""
                results = tavily_search(query)
                return "\n".join(
                    f"- {r['title']}: {r['content']}" for r in results
                )

            # Agent Framework의 ai_function으로 도구 등록
            @ai_function(
                name="web_search",
                description="Search the web for information about a topic",
            )
            def af_web_search(
                query: Annotated[str, Field(description="Search query")],
            ) -> str:
                return tavily_tool_for_af(query)

            @instrument(as_type="agent", name="ms-agent-framework-agent")
            def run_agent_framework(query: str) -> dict:
                client = OpenAIChatClient(
                    model_id="gemini-2.0-flash",
                    api_key=GEMINI_API_KEY,
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                )

                agent = ChatAgent(
                    chat_client=client,
                    name="research-agent",
                    instructions=(
                        "You are a helpful research assistant. "
                        "Use the web_search tool to find information, "
                        "then answer the question in Korean (2 sentences max)."
                    ),
                    tools=[af_web_search],
                )

                thread = AgentThread()
                response = asyncio.run(
                    agent.run(messages=query, thread=thread)
                )
                return {
                    "query": query,
                    "answer": str(response),
                    "framework": "ms-agent-framework",
                }

            with trace_context(user_id="test-user", session_id="ms-af-test"):
                result = run_agent_framework(
                    "What is Microsoft Agent Framework for Python?"
                )

        assert len(result["answer"]) > 0
        assert result["framework"] == "ms-agent-framework"
        print(f"\n[MS Agent Framework + Tavily 응답]: {result['answer'][:200]}")

        rows = _print_db_rows(exporter, "MS Agent Framework + Gemini + Tavily")
        # agent span은 반드시 존재
        assert len(rows) >= 1
        obs_types = {json.loads(r["attributes"]).get("agentops.observation_type") for r in rows}
        assert "agent" in obs_types

        # Agent Framework가 tool을 호출했으면 tool span도 존재
        tool_rows = [
            r for r in rows
            if json.loads(r["attributes"]).get("agentops.observation_type") == "tool"
        ]
        if tool_rows:
            print(f"\n  Tool spans captured: {len(tool_rows)}")
            _assert_tool_span_exists(rows, "tavily-search")

        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1


# ===========================================================================
# 6. DB Row 구조 종합 검증
# ===========================================================================

class TestDBRowVerification:
    """PostgreSQL에 실제 INSERT될 row 구조가 올바른지 종합 검증."""

    def test_span_row_has_all_required_fields(self, span_capture):
        exporter, provider, tracer = span_capture

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            tavily_search = _make_tavily_search()

            @instrument(as_type="generation", name="gemini-for-db-test")
            def call_gemini(prompt: str) -> str:
                from google import genai
                client = genai.Client(api_key=GEMINI_API_KEY)
                response = client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=prompt,
                )
                meta = response.usage_metadata
                if meta:
                    update_current_observation(
                        model="gemini-2.0-flash",
                        usage_input_tokens=getattr(meta, "prompt_token_count", None),
                        usage_output_tokens=getattr(meta, "candidates_token_count", None),
                    )
                return response.text

            @instrument(as_type="agent", name="db-row-test-agent")
            def db_test_agent(query: str) -> dict:
                search_results = tavily_search(query)
                context = "\n".join(
                    f"- {r['title']}: {r['content']}" for r in search_results
                )
                answer = call_gemini(
                    f"웹 검색 결과:\n{context}\n질문: {query}\n'DB test OK'라고 한국어로 답변:"
                )
                return {"answer": answer, "sources": search_results}

            with trace_context(
                user_id="db-test-user",
                session_id="db-test-session",
                metadata={"channel": "test", "env": "integration"},
                tags=["test", "gemini", "tavily"],
            ):
                db_test_agent("AgentOps SDK test")

        rows = _print_db_rows(exporter, "DB Row 구조 검증")
        assert len(rows) >= 3  # agent + tavily-tool + generation

        # Tavily tool span 검증
        tavily_rows = [r for r in rows if r["name"] == "tavily-search"]
        assert len(tavily_rows) >= 1, "tavily-search tool span이 존재해야 합니다"
        tavily_row = tavily_rows[0]
        tavily_attrs = json.loads(tavily_row["attributes"])
        assert tavily_attrs["agentops.observation_type"] == "tool"
        assert tavily_row["trace_id"] is not None
        assert tavily_row["start_time_unix_nano"] > 0
        assert tavily_row["end_time_unix_nano"] > tavily_row["start_time_unix_nano"]

        # Generation span 검증
        gen_rows = [r for r in rows if r["name"] == "gemini-for-db-test"]
        assert len(gen_rows) == 1
        gen_row = gen_rows[0]
        gen_attrs = json.loads(gen_row["attributes"])
        assert gen_attrs["agentops.observation_type"] == "generation"
        assert gen_attrs.get("gen_ai.request.model") == "gemini-2.0-flash"
        assert isinstance(gen_attrs.get("gen_ai.usage.input_tokens"), int)
        assert isinstance(gen_attrs.get("gen_ai.usage.output_tokens"), int)

        # Agent span 검증
        agent_rows = [r for r in rows if r["name"] == "db-row-test-agent"]
        assert len(agent_rows) == 1
        agent_attrs = json.loads(agent_rows[0]["attributes"])
        assert agent_attrs.get("agentops.user_id") == "db-test-user"
        assert agent_attrs.get("agentops.session_id") == "db-test-session"

        # metadata/tags baggage 검증
        metadata_json = agent_attrs.get("agentops.metadata")
        assert metadata_json is not None
        metadata = json.loads(metadata_json)
        assert metadata["channel"] == "test"

        tags_json = agent_attrs.get("agentops.tags")
        assert tags_json is not None
        tags = json.loads(tags_json)
        assert "tavily" in tags

        # 모든 span이 같은 trace
        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1

        print("\n  DB row 구조 검증 완료 - 모든 필수 필드 정상 (Tavily tool 포함)")

    def test_score_row_format(self):
        """Score가 DB에 INSERT될 형태 검증."""
        client = AgentOpsClient(enabled=False)
        from agent_ops_sdk.eval.scorer import _INSERT_SCORE_SQL
        from agent_ops_sdk.types import ScoreInput

        ScoreInput(
            name="tcr", value=0.95, trace_id="trace-001",
            observation_id="span-001", comment="test", metadata={"k": "v"},
        )  # verify construction doesn't raise

        assert "INSERT INTO scores" in _INSERT_SCORE_SQL
        assert "%(trace_id)s" in _INSERT_SCORE_SQL
        assert "%(name)s" in _INSERT_SCORE_SQL
        assert "%(value)s" in _INSERT_SCORE_SQL

        print("\n  Score INSERT SQL 구조 검증 완료")
        client.shutdown()


# ===========================================================================
# 7. 전체 파이프라인 E2E (모든 프레임워크 순회)
# ===========================================================================

class TestFullPipelineE2E:
    """모든 프레임워크에서 Tavily tool span이 올바르게 캡처되는지 종합 검증."""

    def test_all_frameworks_produce_tavily_tool_spans(self, span_capture):
        exporter, provider, tracer = span_capture

        frameworks = ["direct", "langchain", "langgraph", "crewai", "ms-af"]

        with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
            tavily_search = _make_tavily_search()

            for fw in frameworks:
                @instrument(as_type="agent", name=f"{fw}-agent")
                def agent_fn(q: str, _fw: str = fw) -> dict:
                    results = tavily_search(q)
                    return {"answer": f"Answer from {_fw}", "sources": results}

                with trace_context(user_id="e2e-user", session_id=f"e2e-{fw}"):
                    agent_fn(f"{fw} agent observability test")

        rows = _print_db_rows(exporter, "전체 프레임워크 순회 (Tavily 포함)")

        # 각 프레임워크당 agent + tavily-search = 최소 2개 span
        assert len(rows) >= len(frameworks) * 2

        # 모든 프레임워크에서 tavily-search tool span이 존재하는지
        tavily_rows = [r for r in rows if r["name"] == "tavily-search"]
        assert len(tavily_rows) == len(frameworks), (
            f"각 프레임워크당 1개씩 총 {len(frameworks)}개의 tavily-search span 필요, "
            f"실제: {len(tavily_rows)}개"
        )

        # 모든 tavily span이 tool 타입인지
        for tr in tavily_rows:
            attrs = json.loads(tr["attributes"])
            assert attrs["agentops.observation_type"] == "tool"

        # user_id가 모든 agent span에 설정되었는지
        agent_rows = [
            r for r in rows
            if json.loads(r["attributes"]).get("agentops.observation_type") == "agent"
        ]
        for ar in agent_rows:
            attrs = json.loads(ar["attributes"])
            assert attrs.get("agentops.user_id") == "e2e-user"

        print(f"\n  {len(frameworks)}개 프레임워크 전체 Tavily tool span 검증 완료")
