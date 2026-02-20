"""E2E test: 자동 계측(auto-instrument, auto-framework)이 실제로 span을 생성하고
DB hierarchy(parent_span_id)가 올바른지 검증.

검증 항목:
    1. auto-patch된 메서드가 호출 시 span을 생성하는지
    2. @instrument 데코레이터 안에서 auto-patched 메서드를 호출하면
       parent-child 관계가 올바르게 형성되는지
    3. trace_context baggage가 자동 계측 span에도 전파되는지
    4. PostgreSQL row 변환 후 parent_span_id가 정확한지
    5. 모든 span이 동일 trace_id를 공유하는지
    6. stream 메서드가 올바르게 span을 생성하는지
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk import instrument, trace_context
from agent_ops_sdk.instrument.auto_framework import (
    _FW_ORIGINALS,
    _PATCHED_FRAMEWORKS,
    patch_frameworks,
    unpatch_frameworks,
)
from agent_ops_sdk.instrument.auto_instrument import (
    _ORIGINALS,
    _PATCHED_PROVIDERS,
    patch_all,
    unpatch_all,
)
from agent_ops_sdk.transport.pg_exporter import PostgreSQLSpanExporter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rows(exporter: InMemorySpanExporter) -> list[dict]:
    """캡처된 span을 DB row 형태로 변환."""
    return [PostgreSQLSpanExporter._span_to_row(s) for s in exporter.get_finished_spans()]


def _attrs(row: dict) -> dict:
    return json.loads(row["attributes"])


def _find(rows: list[dict], name: str) -> list[dict]:
    return [r for r in rows if r["name"] == name]


def _by_type(rows: list[dict], obs_type: str) -> list[dict]:
    return [r for r in rows if _attrs(r).get("agentops.observation_type") == obs_type]


def _children_of(rows: list[dict], parent_row: dict) -> list[dict]:
    return [r for r in rows if r["parent_span_id"] == parent_row["span_id"]]


@pytest.fixture()
def spans():
    """InMemorySpanExporter + patched tracer fixture."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("agent_ops_sdk")
    with patch("agent_ops_sdk.instrument.decorator._get_tracer", return_value=tracer):
        with patch("agent_ops_sdk.instrument.auto_instrument._get_tracer", return_value=tracer):
            with patch("agent_ops_sdk.instrument.auto_framework._get_tracer", return_value=tracer):
                yield exporter
    provider.shutdown()


# ===========================================================================
# 1. Watsonx 자동 계측 → span 생성 + hierarchy 검증
# ===========================================================================


class TestWatsonxAutoInstrumentE2E:
    """IBM Watsonx auto-instrument가 span을 올바르게 생성하고
    @instrument agent 아래에서 parent-child 관계가 형성되는지 검증."""

    def setup_method(self):
        _PATCHED_PROVIDERS.clear()
        _ORIGINALS.clear()

    def teardown_method(self):
        unpatch_all()
        sys.modules.pop("ibm_watsonx_ai", None)
        sys.modules.pop("ibm_watsonx_ai.foundation_models", None)

    def test_watsonx_generate_creates_span_with_hierarchy(self, spans):
        """Watsonx generate() → @instrument agent 아래에서 generation span 생성."""
        mock_response = SimpleNamespace(
            model_id="ibm/granite-3-8b-instruct",
            results=[{
                "generated_text": "Watsonx 응답입니다.",
                "input_token_count": 50,
                "generated_token_count": 30,
                "stop_reason": "max_tokens",
            }],
        )

        mock_model_cls = type("ModelInference", (), {
            "generate": lambda self, *a, **kw: mock_response,
            "generate_text": lambda self, *a, **kw: "텍스트 응답",
            "chat": lambda self, *a, **kw: mock_response,
            "generate_text_stream": lambda self, *a, **kw: iter(["chunk1", "chunk2"]),
            "chat_stream": lambda self, *a, **kw: iter(["c1", "c2"]),
        })
        mock_fm_mod = types.ModuleType("ibm_watsonx_ai.foundation_models")
        mock_fm_mod.ModelInference = mock_model_cls
        mock_watsonx = types.ModuleType("ibm_watsonx_ai")

        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": mock_watsonx,
            "ibm_watsonx_ai.foundation_models": mock_fm_mod,
        }):
            patched = patch_all(providers=["watsonx"])
            assert "watsonx" in patched

            @instrument(as_type="agent", name="watsonx-qa-agent")
            def qa_agent(query: str) -> dict:
                model = mock_model_cls()
                result = model.generate(prompt=query, model="ibm/granite-3-8b-instruct")
                return {"answer": result, "provider": "watsonx"}

            with trace_context(user_id="watsonx-user", session_id="watsonx-sess"):
                result = qa_agent("IBM Watsonx란?")

        assert result["provider"] == "watsonx"

        rows = _rows(spans)
        assert len(rows) == 2  # agent + watsonx.generate

        # Observation type 검증
        agent_rows = _by_type(rows, "agent")
        gen_rows = _by_type(rows, "generation")
        assert len(agent_rows) == 1
        assert len(gen_rows) == 1

        # Parent-child 검증: generate는 agent의 자식
        agent_row = agent_rows[0]
        gen_row = gen_rows[0]
        assert gen_row["parent_span_id"] == agent_row["span_id"]

        # trace_id 동일
        assert agent_row["trace_id"] == gen_row["trace_id"]

        # gen_ai 속성 검증
        gen_attrs = _attrs(gen_row)
        assert gen_attrs["gen_ai.system"] == "watsonx"
        assert gen_attrs["gen_ai.operation.name"] == "chat"

        # Baggage 전파 검증
        agent_attrs = _attrs(agent_row)
        assert agent_attrs.get("agentops.user_id") == "watsonx-user"
        assert agent_attrs.get("agentops.session_id") == "watsonx-sess"

    def test_watsonx_stream_creates_span_with_hierarchy(self, spans):
        """Watsonx generate_text_stream() → stream span이 올바르게 생성."""
        mock_model_cls = type("ModelInference", (), {
            "generate_text_stream": lambda self, *a, **kw: iter(["chunk1", "chunk2", "chunk3"]),
        })
        mock_fm_mod = types.ModuleType("ibm_watsonx_ai.foundation_models")
        mock_fm_mod.ModelInference = mock_model_cls
        mock_watsonx = types.ModuleType("ibm_watsonx_ai")

        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": mock_watsonx,
            "ibm_watsonx_ai.foundation_models": mock_fm_mod,
        }):
            patch_all(providers=["watsonx"])

            @instrument(as_type="agent", name="watsonx-stream-agent")
            def stream_agent(query: str) -> list:
                model = mock_model_cls()
                stream = model.generate_text_stream(prompt=query)
                return list(stream)  # 소비해야 span 종료

            result = stream_agent("스트리밍 테스트")

        assert result == ["chunk1", "chunk2", "chunk3"]

        rows = _rows(spans)
        assert len(rows) == 2  # agent + stream span

        agent_row = _by_type(rows, "agent")[0]
        gen_row = _by_type(rows, "generation")[0]
        assert gen_row["parent_span_id"] == agent_row["span_id"]
        assert gen_row["name"] == "watsonx.generate_stream"


# ===========================================================================
# 2. LangChain 자동 계측 → span hierarchy 검증
# ===========================================================================


class TestLangChainAutoFrameworkE2E:
    """LangChain AgentExecutor auto-patch가 workflow span을 생성하고
    @instrument 데코레이터와 올바르게 중첩되는지 검증."""

    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        unpatch_frameworks()
        sys.modules.pop("langchain", None)
        sys.modules.pop("langchain.agents", None)

    def test_langchain_invoke_hierarchy(self, spans):
        """AgentExecutor.invoke() 호출 시 workflow span이 agent span 아래에 중첩."""
        mock_executor_cls = type("AgentExecutor", (), {
            "invoke": lambda self, input_dict, **kw: {
                "output": f"LangChain 응답: {input_dict.get('input', '')}",
            },
        })
        mock_agents_mod = types.ModuleType("langchain.agents")
        mock_agents_mod.AgentExecutor = mock_executor_cls
        mock_langchain = types.ModuleType("langchain")

        with patch.dict(sys.modules, {
            "langchain": mock_langchain,
            "langchain.agents": mock_agents_mod,
        }):
            patched = patch_frameworks(["langchain"])
            assert "langchain" in patched

            @instrument(as_type="tool", name="search-tool")
            def search(query: str) -> list[str]:
                return [f"검색결과: {query}"]

            @instrument(as_type="agent", name="orchestrator")
            def orchestrator(query: str) -> dict:
                docs = search(query)
                executor = mock_executor_cls()
                lc_result = executor.invoke({"input": query, "context": docs})
                return {"answer": lc_result["output"], "docs": docs}

            with trace_context(user_id="lc-user", tenant_id="lc-org"):
                result = orchestrator("LangChain RAG")

        assert "LangChain 응답" in result["answer"]

        rows = _rows(spans)
        assert len(rows) == 3  # orchestrator(agent) + search(tool) + langchain(workflow)

        orch_row = _find(rows, "orchestrator")[0]
        search_row = _find(rows, "search-tool")[0]
        lc_row = [r for r in rows if r["name"] == "langchain.agent.invoke"][0]

        # Hierarchy: orchestrator → search-tool, langchain.agent.invoke
        assert search_row["parent_span_id"] == orch_row["span_id"]
        assert lc_row["parent_span_id"] == orch_row["span_id"]

        # LangChain span attributes
        lc_attrs = _attrs(lc_row)
        assert lc_attrs["agentops.observation_type"] == "workflow"
        assert lc_attrs["gen_ai.system"] == "langchain"
        assert lc_attrs["gen_ai.operation.name"] == "execute_workflow"

        # trace_id 통일
        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1

        # Baggage 전파
        for r in rows:
            a = _attrs(r)
            assert a.get("agentops.user_id") == "lc-user"
            assert a.get("agentops.tenant_id") == "lc-org"

    def test_langchain_stream_hierarchy(self, spans):
        """AgentExecutor.stream() 호출 시 generator wrapper로 span 생성."""
        chunks = [
            {"output": "chunk1"},
            {"output": "chunk2"},
        ]
        mock_executor_cls = type("AgentExecutor", (), {
            "stream": lambda self, input_dict, **kw: iter(chunks),
        })
        mock_agents_mod = types.ModuleType("langchain.agents")
        mock_agents_mod.AgentExecutor = mock_executor_cls
        mock_langchain = types.ModuleType("langchain")

        with patch.dict(sys.modules, {
            "langchain": mock_langchain,
            "langchain.agents": mock_agents_mod,
        }):
            patch_frameworks(["langchain"])

            @instrument(as_type="agent", name="stream-orch")
            def stream_orchestrator(query: str) -> list:
                executor = mock_executor_cls()
                stream = executor.stream({"input": query})
                return list(stream)

            result = stream_orchestrator("스트리밍 질문")

        assert len(result) == 2

        rows = _rows(spans)
        assert len(rows) == 2  # agent + langchain stream

        agent_row = _find(rows, "stream-orch")[0]
        stream_row = [r for r in rows if "langchain" in r["name"]][0]
        assert stream_row["parent_span_id"] == agent_row["span_id"]


# ===========================================================================
# 3. LlamaIndex 자동 계측 → QueryEngine + ChatEngine hierarchy 검증
# ===========================================================================


class TestLlamaIndexAutoFrameworkE2E:

    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        unpatch_frameworks()
        for key in list(sys.modules):
            if key.startswith("llama_index"):
                sys.modules.pop(key, None)

    def test_llamaindex_query_and_chat_hierarchy(self, spans):
        """BaseQueryEngine.query + BaseChatEngine.chat → 각각 workflow span 생성."""
        mock_qe_cls = type("BaseQueryEngine", (), {
            "query": lambda self, query_str: SimpleNamespace(
                response=f"쿼리 엔진 응답: {query_str}",
                source_nodes=[{"doc": "doc1"}],
            ),
        })
        mock_ce_cls = type("BaseChatEngine", (), {
            "chat": lambda self, message: SimpleNamespace(
                response=f"채팅 엔진 응답: {message}",
            ),
        })

        mock_qe_mod = types.ModuleType("llama_index.core.base.query_engine")
        mock_qe_mod.BaseQueryEngine = mock_qe_cls
        mock_ce_mod = types.ModuleType("llama_index.core.chat_engine.types")
        mock_ce_mod.BaseChatEngine = mock_ce_cls

        modules = {
            "llama_index": types.ModuleType("llama_index"),
            "llama_index.core": types.ModuleType("llama_index.core"),
            "llama_index.core.base": types.ModuleType("llama_index.core.base"),
            "llama_index.core.base.query_engine": mock_qe_mod,
            "llama_index.core.chat_engine": types.ModuleType("llama_index.core.chat_engine"),
            "llama_index.core.chat_engine.types": mock_ce_mod,
        }

        with patch.dict(sys.modules, modules):
            patched = patch_frameworks(["llamaindex"])
            assert "llamaindex" in patched

            @instrument(as_type="agent", name="rag-pipeline")
            def rag_pipeline(query: str) -> dict:
                qe = mock_qe_cls()
                qe_result = qe.query(query)

                ce = mock_ce_cls()
                ce_result = ce.chat(f"Follow-up: {query}")

                return {
                    "query_response": qe_result.response,
                    "chat_response": ce_result.response,
                }

            with trace_context(user_id="llama-user"):
                result = rag_pipeline("LlamaIndex RAG")

        assert "쿼리 엔진 응답" in result["query_response"]
        assert "채팅 엔진 응답" in result["chat_response"]

        rows = _rows(spans)
        assert len(rows) == 3  # agent + query_engine.query + chat_engine.chat

        agent_row = _find(rows, "rag-pipeline")[0]
        qe_row = [r for r in rows if "query_engine" in r["name"]][0]
        ce_row = [r for r in rows if "chat_engine" in r["name"]][0]

        # Hierarchy: agent → query_engine, chat_engine
        assert qe_row["parent_span_id"] == agent_row["span_id"]
        assert ce_row["parent_span_id"] == agent_row["span_id"]

        # Observation type
        assert _attrs(qe_row)["agentops.observation_type"] == "workflow"
        assert _attrs(ce_row)["agentops.observation_type"] == "workflow"

        # trace_id 통일
        assert len({r["trace_id"] for r in rows}) == 1


# ===========================================================================
# 4. Haystack 자동 계측 → Pipeline.run hierarchy 검증
# ===========================================================================


class TestHaystackAutoFrameworkE2E:

    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        unpatch_frameworks()
        sys.modules.pop("haystack", None)

    def test_haystack_pipeline_run_hierarchy(self, spans):
        """Pipeline.run() → workflow span이 agent span 아래에 중첩."""
        mock_pipeline_cls = type("Pipeline", (), {
            "run": lambda self, data, **kw: {
                "llm": {"replies": [f"Haystack 응답: {data.get('query', '')}"]},
            },
        })
        mock_haystack = types.ModuleType("haystack")
        mock_haystack.Pipeline = mock_pipeline_cls

        with patch.dict(sys.modules, {"haystack": mock_haystack}):
            patched = patch_frameworks(["haystack"])
            assert "haystack" in patched

            @instrument(as_type="tool", name="doc-retriever")
            def retrieve(query: str) -> list[str]:
                return ["doc1: 내용", "doc2: 내용"]

            @instrument(as_type="agent", name="haystack-rag-agent")
            def haystack_agent(query: str) -> dict:
                docs = retrieve(query)
                pipeline = mock_pipeline_cls()
                result = pipeline.run(data={"query": query, "documents": docs})
                return {"answer": result["llm"]["replies"][0], "docs": docs}

            with trace_context(user_id="hay-user", session_id="hay-sess"):
                result = haystack_agent("Haystack 파이프라인 질문")

        assert "Haystack 응답" in result["answer"]

        rows = _rows(spans)
        assert len(rows) == 3  # agent + retriever(tool) + pipeline(workflow)

        agent_row = _find(rows, "haystack-rag-agent")[0]
        retriever_row = _find(rows, "doc-retriever")[0]
        pipeline_row = [r for r in rows if "haystack" in r["name"] and "pipeline" in r["name"]][0]

        # Hierarchy: agent → retriever, pipeline
        assert retriever_row["parent_span_id"] == agent_row["span_id"]
        assert pipeline_row["parent_span_id"] == agent_row["span_id"]

        # Pipeline span attributes
        p_attrs = _attrs(pipeline_row)
        assert p_attrs["agentops.observation_type"] == "workflow"
        assert p_attrs["gen_ai.system"] == "haystack"

        # Baggage 전파
        assert _attrs(agent_row).get("agentops.user_id") == "hay-user"
        assert _attrs(pipeline_row).get("agentops.user_id") == "hay-user"


# ===========================================================================
# 5. Agno 자동 계측 → Agent.run hierarchy 검증
# ===========================================================================


class TestAgnoAutoFrameworkE2E:

    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        unpatch_frameworks()
        sys.modules.pop("agno", None)
        sys.modules.pop("agno.agent", None)

    def test_agno_agent_run_hierarchy(self, spans):
        """Agno Agent.run() → agent span이 supervisor agent 아래에 중첩."""
        mock_agent_cls = type("Agent", (), {
            "run": lambda self, message, **kw: SimpleNamespace(
                content=f"Agno 응답: {message}",
                messages=[{"role": "assistant", "content": f"Agno: {message}"}],
            ),
        })
        mock_agent_mod = types.ModuleType("agno.agent")
        mock_agent_mod.Agent = mock_agent_cls
        mock_agno = types.ModuleType("agno")

        with patch.dict(sys.modules, {
            "agno": mock_agno,
            "agno.agent": mock_agent_mod,
        }):
            patched = patch_frameworks(["agno"])
            assert "agno" in patched

            @instrument(as_type="agent", name="multi-agent-supervisor")
            def supervisor(query: str) -> dict:
                agent = mock_agent_cls()
                result = agent.run(message=query)
                return {"answer": result.content}

            with trace_context(user_id="agno-user"):
                result = supervisor("Agno 에이전트 질문")

        assert "Agno 응답" in result["answer"]

        rows = _rows(spans)
        assert len(rows) == 2  # supervisor(agent) + agno.agent.run(agent)

        sup_row = _find(rows, "multi-agent-supervisor")[0]
        agno_row = [r for r in rows if "agno" in r["name"]][0]

        # Hierarchy
        assert agno_row["parent_span_id"] == sup_row["span_id"]

        # Agno span attributes
        agno_attrs = _attrs(agno_row)
        assert agno_attrs["agentops.observation_type"] == "agent"
        assert agno_attrs["gen_ai.system"] == "agno"
        assert agno_attrs["gen_ai.operation.name"] == "invoke_agent"

        # trace_id 통일
        assert sup_row["trace_id"] == agno_row["trace_id"]


# ===========================================================================
# 6. Smolagents 자동 계측 → MultiStepAgent.run hierarchy 검증
# ===========================================================================


class TestSmolagentsAutoFrameworkE2E:

    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        unpatch_frameworks()
        sys.modules.pop("smolagents", None)
        sys.modules.pop("smolagents.agents", None)

    def test_smolagents_run_hierarchy(self, spans):
        """MultiStepAgent.run() → agent span이 supervisor 아래에 중첩."""
        mock_agent_cls = type("MultiStepAgent", (), {
            "run": lambda self, task, **kw: f"Smolagents 결과: {task}",
        })
        mock_agents_mod = types.ModuleType("smolagents.agents")
        mock_agents_mod.MultiStepAgent = mock_agent_cls
        mock_smolagents = types.ModuleType("smolagents")

        with patch.dict(sys.modules, {
            "smolagents": mock_smolagents,
            "smolagents.agents": mock_agents_mod,
        }):
            patched = patch_frameworks(["smolagents"])
            assert "smolagents" in patched

            @instrument(as_type="agent", name="hf-supervisor")
            def supervisor(task: str) -> dict:
                agent = mock_agent_cls()
                result = agent.run(task=task)
                return {"result": result}

            with trace_context(user_id="smol-user"):
                result = supervisor("코드 생성 작업")

        assert "Smolagents 결과" in result["result"]

        rows = _rows(spans)
        assert len(rows) == 2

        sup_row = _find(rows, "hf-supervisor")[0]
        smol_row = [r for r in rows if "smolagents" in r["name"]][0]

        assert smol_row["parent_span_id"] == sup_row["span_id"]
        assert _attrs(smol_row)["agentops.observation_type"] == "agent"
        assert _attrs(smol_row)["gen_ai.system"] == "smolagents"


# ===========================================================================
# 7. 복합 시나리오: auto-instrument(Watsonx) + auto-framework(LangChain)
#    + @instrument 데코레이터 조합 → 전체 hierarchy 검증
# ===========================================================================


class TestCombinedAutoInstrumentAndFrameworkE2E:
    """auto-instrument(LLM) + auto-framework + @instrument 데코레이터가
    조합될 때 전체 span hierarchy가 올바른지 종합 검증."""

    def setup_method(self):
        _PATCHED_PROVIDERS.clear()
        _ORIGINALS.clear()
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        unpatch_all()
        unpatch_frameworks()
        sys.modules.pop("ibm_watsonx_ai", None)
        sys.modules.pop("ibm_watsonx_ai.foundation_models", None)
        sys.modules.pop("haystack", None)

    def test_full_pipeline_with_auto_instrument_and_framework(self, spans):
        """
        구조:
            supervisor (agent, @instrument)
            ├── search-tool (tool, @instrument)
            ├── haystack.pipeline.run (workflow, auto-framework)
            └── watsonx.chat (generation, auto-instrument)

        검증:
            - 4개 span이 모두 동일 trace_id
            - parent-child 관계 올바름
            - observation_type: agent, tool, workflow, generation
            - baggage 전파
            - DB row의 parent_span_id 정확
        """
        # Watsonx mock
        mock_watsonx_response = SimpleNamespace(
            model_id="ibm/granite-3-8b-instruct",
            results=[{"generated_text": "최종 답변입니다."}],
        )
        mock_model_cls = type("ModelInference", (), {
            "chat": lambda self, *a, **kw: mock_watsonx_response,
        })
        mock_fm_mod = types.ModuleType("ibm_watsonx_ai.foundation_models")
        mock_fm_mod.ModelInference = mock_model_cls
        mock_watsonx_mod = types.ModuleType("ibm_watsonx_ai")

        # Haystack mock
        mock_pipeline_cls = type("Pipeline", (), {
            "run": lambda self, data, **kw: {
                "retriever": {"documents": ["doc_a", "doc_b"]},
            },
        })
        mock_haystack = types.ModuleType("haystack")
        mock_haystack.Pipeline = mock_pipeline_cls

        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": mock_watsonx_mod,
            "ibm_watsonx_ai.foundation_models": mock_fm_mod,
            "haystack": mock_haystack,
        }):
            patch_all(providers=["watsonx"])
            patch_frameworks(["haystack"])

            @instrument(as_type="tool", name="search-tool")
            def search(query: str) -> list[str]:
                return [f"결과1: {query}", f"결과2: {query}"]

            @instrument(as_type="agent", name="full-supervisor")
            def supervisor(query: str) -> dict:
                # 1. Manual tool
                docs = search(query)

                # 2. Auto-framework: Haystack Pipeline
                pipeline = mock_pipeline_cls()
                hay_result = pipeline.run(data={"query": query})

                # 3. Auto-instrument: Watsonx LLM
                model = mock_model_cls()
                llm_result = model.chat(
                    messages=[{"role": "user", "content": query}],
                    model="ibm/granite-3-8b-instruct",
                )

                return {
                    "docs": docs,
                    "pipeline_result": hay_result,
                    "llm_result": llm_result,
                }

            with trace_context(
                user_id="combo-user",
                tenant_id="combo-org",
                session_id="combo-sess",
                metadata={"env": "test"},
                tags=["e2e", "combined"],
            ):
                result = supervisor("복합 시나리오 질문")

        assert len(result["docs"]) == 2

        rows = _rows(spans)
        assert len(rows) == 4  # supervisor + search + haystack + watsonx

        # Find each span
        sup_row = _find(rows, "full-supervisor")[0]
        search_row = _find(rows, "search-tool")[0]
        hay_rows = [r for r in rows if "haystack" in r["name"]]
        watsonx_rows = [r for r in rows if "watsonx" in r["name"]]

        assert len(hay_rows) == 1
        assert len(watsonx_rows) == 1

        hay_row = hay_rows[0]
        watsonx_row = watsonx_rows[0]

        # === Hierarchy 검증 ===
        # supervisor → search, haystack, watsonx
        assert search_row["parent_span_id"] == sup_row["span_id"]
        assert hay_row["parent_span_id"] == sup_row["span_id"]
        assert watsonx_row["parent_span_id"] == sup_row["span_id"]

        # supervisor는 root (parent_span_id == None)
        assert sup_row["parent_span_id"] is None

        # === trace_id 통일 ===
        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1, f"모든 span 동일 trace_id 필요: {trace_ids}"

        # === Observation type 다양성 ===
        obs_types = {_attrs(r).get("agentops.observation_type") for r in rows}
        assert obs_types == {"agent", "tool", "workflow", "generation"}

        # === gen_ai.system 검증 ===
        assert _attrs(hay_row)["gen_ai.system"] == "haystack"
        assert _attrs(watsonx_row)["gen_ai.system"] == "watsonx"

        # === Baggage 전파 검증 (모든 span) ===
        for r in rows:
            a = _attrs(r)
            assert a.get("agentops.user_id") == "combo-user", f"Missing user_id in {r['name']}"
            assert a.get("agentops.tenant_id") == "combo-org", f"Missing tenant_id in {r['name']}"
            assert a.get("agentops.session_id") == "combo-sess", f"Missing session_id in {r['name']}"

        # === DB Row 필수 필드 검증 ===
        for r in rows:
            assert r["trace_id"] is not None
            assert r["span_id"] is not None
            assert r["name"] is not None
            assert r["start_time_unix_nano"] > 0
            assert r["end_time_unix_nano"] >= r["start_time_unix_nano"]
            assert r["status_code"] in ("UNSET", "OK", "ERROR")

            # attributes는 유효한 JSON
            attrs = json.loads(r["attributes"])
            assert isinstance(attrs, dict)

    def test_deep_nesting_auto_instrument_inside_manual(self, spans):
        """
        깊은 중첩 구조:
            level-0 (agent, @instrument)
            └── level-1 (agent, @instrument)
                └── watsonx.generate (generation, auto-instrument)

        모든 parent-child가 정확한지 검증.
        """
        mock_response = SimpleNamespace(
            results=[{"generated_text": "깊은 응답"}],
        )
        mock_model_cls = type("ModelInference", (), {
            "generate": lambda self, *a, **kw: mock_response,
        })
        mock_fm_mod = types.ModuleType("ibm_watsonx_ai.foundation_models")
        mock_fm_mod.ModelInference = mock_model_cls
        mock_watsonx_mod = types.ModuleType("ibm_watsonx_ai")

        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": mock_watsonx_mod,
            "ibm_watsonx_ai.foundation_models": mock_fm_mod,
        }):
            patch_all(providers=["watsonx"])

            @instrument(as_type="agent", name="level-1")
            def level1(query: str) -> dict:
                model = mock_model_cls()
                result = model.generate(prompt=query)
                return {"result": result}

            @instrument(as_type="agent", name="level-0")
            def level0(query: str) -> dict:
                return level1(query)

            level0("깊은 중첩 테스트")

        rows = _rows(spans)
        assert len(rows) == 3  # level-0 + level-1 + watsonx

        l0 = _find(rows, "level-0")[0]
        l1 = _find(rows, "level-1")[0]
        wx = [r for r in rows if "watsonx" in r["name"]][0]

        # level-0 → level-1 → watsonx
        assert l0["parent_span_id"] is None
        assert l1["parent_span_id"] == l0["span_id"]
        assert wx["parent_span_id"] == l1["span_id"]

        # trace_id 통일
        assert len({r["trace_id"] for r in rows}) == 1


# ===========================================================================
# 8. DB Row 구조 종합 검증 (auto-instrument 포함)
# ===========================================================================


class TestDBRowStructureWithAutoInstrumentation:
    """자동 계측된 span이 PostgreSQL INSERT될 형태가 올바른지 종합 검증."""

    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        unpatch_frameworks()
        sys.modules.pop("agno", None)
        sys.modules.pop("agno.agent", None)

    def test_auto_framework_span_db_row_complete(self, spans):
        """auto-framework span의 DB row가 모든 필수 필드를 포함하는지."""
        mock_agent_cls = type("Agent", (), {
            "run": lambda self, message, **kw: SimpleNamespace(
                content="완전한 응답",
            ),
        })
        mock_agent_mod = types.ModuleType("agno.agent")
        mock_agent_mod.Agent = mock_agent_cls
        mock_agno = types.ModuleType("agno")

        with patch.dict(sys.modules, {
            "agno": mock_agno,
            "agno.agent": mock_agent_mod,
        }):
            patch_frameworks(["agno"])

            @instrument(as_type="agent", name="db-test-agent")
            def db_test(query: str) -> dict:
                agent = mock_agent_cls()
                result = agent.run(message=query)
                return {"result": result.content}

            with trace_context(
                user_id="db-user",
                session_id="db-sess",
                tenant_id="db-org",
                workflow_id="db-wf",
                request_id="db-req",
                metadata={"env": "test", "version": "0.5.0"},
                tags=["e2e", "db-test"],
            ):
                db_test("DB 구조 검증 질문")

        rows = _rows(spans)
        assert len(rows) == 2

        for row in rows:
            # 필수 필드 존재
            assert row["trace_id"] is not None and len(row["trace_id"]) > 0
            assert row["span_id"] is not None and len(row["span_id"]) > 0
            assert row["name"] is not None
            assert row["kind"] in ("INTERNAL", "SERVER", "CLIENT", "PRODUCER", "CONSUMER")
            assert row["status_code"] in ("UNSET", "OK", "ERROR")
            assert row["start_time_unix_nano"] > 0
            assert row["end_time_unix_nano"] >= row["start_time_unix_nano"]

            # attributes는 유효한 JSON dict
            attrs = json.loads(row["attributes"])
            assert isinstance(attrs, dict)
            assert "agentops.observation_type" in attrs

            # resource, events, links는 유효한 JSON
            json.loads(row["resource"])
            json.loads(row["events"])
            json.loads(row["links"])

        # Auto-framework span specific
        agno_row = [r for r in rows if "agno" in r["name"]][0]
        agno_attrs = _attrs(agno_row)

        # Baggage 전파 검증
        assert agno_attrs.get("agentops.user_id") == "db-user"
        assert agno_attrs.get("agentops.session_id") == "db-sess"
        assert agno_attrs.get("agentops.tenant_id") == "db-org"
        assert agno_attrs.get("agentops.workflow_id") == "db-wf"
        assert agno_attrs.get("agentops.request_id") == "db-req"

        # metadata/tags
        metadata_json = agno_attrs.get("agentops.metadata")
        if metadata_json:
            metadata = json.loads(metadata_json)
            assert metadata["env"] == "test"

        tags_json = agno_attrs.get("agentops.tags")
        if tags_json:
            tags = json.loads(tags_json)
            assert "e2e" in tags

    def test_hierarchy_as_sql_query(self, spans):
        """DB에 저장된 후 SQL로 hierarchy를 조회하는 시나리오 시뮬레이션.

        SELECT trace_id, span_id, parent_span_id, name,
               attributes->>'agentops.observation_type' as type
        FROM spans WHERE trace_id = ?
        ORDER BY start_time_unix_nano;
        """
        mock_agent_cls = type("Agent", (), {
            "run": lambda self, message, **kw: "result",
        })
        mock_agent_mod = types.ModuleType("agno.agent")
        mock_agent_mod.Agent = mock_agent_cls
        mock_agno = types.ModuleType("agno")

        with patch.dict(sys.modules, {
            "agno": mock_agno,
            "agno.agent": mock_agent_mod,
        }):
            patch_frameworks(["agno"])

            @instrument(as_type="tool", name="tool-a")
            def tool_a() -> str:
                return "a"

            @instrument(as_type="tool", name="tool-b")
            def tool_b() -> str:
                return "b"

            @instrument(as_type="agent", name="sub-agent")
            def sub_agent() -> dict:
                agent = mock_agent_cls()
                agent.run(message="sub query")
                return {"a": tool_a(), "b": tool_b()}

            @instrument(as_type="agent", name="main-agent")
            def main_agent() -> dict:
                return sub_agent()

            main_agent()

        rows = _rows(spans)
        # main-agent → sub-agent → agno.agent.run, tool-a, tool-b
        assert len(rows) == 5

        # Sort by start_time (simulating ORDER BY start_time_unix_nano)
        rows_sorted = sorted(rows, key=lambda r: r["start_time_unix_nano"])

        # Build parent-child tree from DB rows
        span_map = {r["span_id"]: r for r in rows_sorted}
        root_rows = [r for r in rows_sorted if r["parent_span_id"] is None]
        assert len(root_rows) == 1
        assert root_rows[0]["name"] == "main-agent"

        main_row = root_rows[0]
        main_children = _children_of(rows_sorted, main_row)
        assert len(main_children) == 1
        assert main_children[0]["name"] == "sub-agent"

        sub_row = main_children[0]
        sub_children = _children_of(rows_sorted, sub_row)
        child_names = sorted([r["name"] for r in sub_children])
        assert len(sub_children) == 3  # agno.agent.run, tool-a, tool-b
        assert "tool-a" in child_names
        assert "tool-b" in child_names

        # agno span도 sub-agent의 자식
        agno_children = [r for r in sub_children if "agno" in r["name"]]
        assert len(agno_children) == 1
        assert _attrs(agno_children[0])["agentops.observation_type"] == "agent"


# ===========================================================================
# 9. "순수 auto" 검증: @instrument 없이 auto-patched 메서드만 호출
# ===========================================================================


class TestPureAutoWithoutInstrumentDecorator:
    """@instrument 데코레이터 없이 auto-patch된 메서드만 호출해도
    span이 생성되는지 검증. 이것이 진짜 'auto'의 핵심."""

    def setup_method(self):
        _PATCHED_PROVIDERS.clear()
        _ORIGINALS.clear()
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        unpatch_all()
        unpatch_frameworks()
        sys.modules.pop("ibm_watsonx_ai", None)
        sys.modules.pop("ibm_watsonx_ai.foundation_models", None)
        sys.modules.pop("haystack", None)
        sys.modules.pop("agno", None)
        sys.modules.pop("agno.agent", None)
        sys.modules.pop("agent_framework", None)

    def test_auto_instrument_only_no_decorator(self, spans):
        """Watsonx auto-instrument: @instrument 없이 그냥 호출 → span 생성."""
        mock_response = SimpleNamespace(
            model_id="ibm/granite-3-8b-instruct",
            results=[{"generated_text": "auto 응답"}],
        )
        mock_model_cls = type("ModelInference", (), {
            "generate": lambda self, *a, **kw: mock_response,
            "chat": lambda self, *a, **kw: mock_response,
        })
        mock_fm_mod = types.ModuleType("ibm_watsonx_ai.foundation_models")
        mock_fm_mod.ModelInference = mock_model_cls
        mock_watsonx_mod = types.ModuleType("ibm_watsonx_ai")

        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": mock_watsonx_mod,
            "ibm_watsonx_ai.foundation_models": mock_fm_mod,
        }):
            patch_all(providers=["watsonx"])

            # @instrument 없는 일반 함수에서 호출
            def my_plain_function(query: str) -> dict:
                model = mock_model_cls()
                gen_result = model.generate(prompt=query, model="ibm/granite-3-8b-instruct")
                chat_result = model.chat(
                    messages=[{"role": "user", "content": query}],
                    model="ibm/granite-3-8b-instruct",
                )
                return {"gen": gen_result, "chat": chat_result}

            result = my_plain_function("auto 테스트")

        rows = _rows(spans)
        # @instrument 없어도 auto-patched 메서드가 span을 2개 생성해야 함
        assert len(rows) == 2, f"auto span 2개 필요, 실제: {len(rows)} - {[r['name'] for r in rows]}"

        gen_row = [r for r in rows if "generate" in r["name"]][0]
        chat_row = [r for r in rows if "chat" in r["name"]][0]

        # observation_type = generation (auto-instrument는 항상 generation)
        assert _attrs(gen_row)["agentops.observation_type"] == "generation"
        assert _attrs(chat_row)["agentops.observation_type"] == "generation"

        # gen_ai.system = watsonx
        assert _attrs(gen_row)["gen_ai.system"] == "watsonx"
        assert _attrs(chat_row)["gen_ai.system"] == "watsonx"

        # 부모 없음 (단독 호출이므로 root span)
        # auto-instrument의 _make_wrapper는 start_as_current_span 사용하므로
        # parent가 없으면 root가 됨
        # (parent_span_id가 None이거나 0000... trace parent)

    def test_auto_framework_only_no_decorator(self, spans):
        """Haystack Pipeline auto-framework: @instrument 없이 호출 → span 생성."""
        mock_pipeline_cls = type("Pipeline", (), {
            "run": lambda self, data, **kw: {"result": "pipeline output"},
        })
        mock_haystack = types.ModuleType("haystack")
        mock_haystack.Pipeline = mock_pipeline_cls

        with patch.dict(sys.modules, {"haystack": mock_haystack}):
            patch_frameworks(["haystack"])

            # @instrument 없는 일반 함수
            def plain_pipeline_call():
                pipeline = mock_pipeline_cls()
                return pipeline.run(data={"query": "test"})

            result = plain_pipeline_call()

        assert result["result"] == "pipeline output"

        rows = _rows(spans)
        assert len(rows) == 1, f"auto-framework span 1개 필요, 실제: {len(rows)}"

        row = rows[0]
        assert row["name"] == "haystack.pipeline.run"
        assert _attrs(row)["agentops.observation_type"] == "workflow"
        assert _attrs(row)["gen_ai.system"] == "haystack"

    def test_mixed_auto_and_manual_hierarchy(self, spans):
        """@instrument agent 아래에서 auto-patched 메서드 2개 (서로 다른 종류) 호출.
        모두 같은 parent를 가져야 함."""
        mock_model_cls = type("ModelInference", (), {
            "chat": lambda self, *a, **kw: SimpleNamespace(results=[{"generated_text": "wx"}]),
        })
        mock_fm_mod = types.ModuleType("ibm_watsonx_ai.foundation_models")
        mock_fm_mod.ModelInference = mock_model_cls
        mock_watsonx_mod = types.ModuleType("ibm_watsonx_ai")

        mock_pipeline_cls = type("Pipeline", (), {
            "run": lambda self, data, **kw: {"out": "hay"},
        })
        mock_haystack = types.ModuleType("haystack")
        mock_haystack.Pipeline = mock_pipeline_cls

        with patch.dict(sys.modules, {
            "ibm_watsonx_ai": mock_watsonx_mod,
            "ibm_watsonx_ai.foundation_models": mock_fm_mod,
            "haystack": mock_haystack,
        }):
            patch_all(providers=["watsonx"])
            patch_frameworks(["haystack"])

            @instrument(as_type="agent", name="mix-agent")
            def mix_agent(query: str) -> dict:
                # Auto-framework
                pipeline = mock_pipeline_cls()
                hay = pipeline.run(data={"q": query})

                # Auto-instrument
                model = mock_model_cls()
                wx = model.chat(messages=[{"role": "user", "content": query}])

                return {"hay": hay, "wx": wx}

            with trace_context(user_id="mix-user"):
                mix_agent("mixed test")

        rows = _rows(spans)
        assert len(rows) == 3  # agent + haystack + watsonx

        agent_row = _find(rows, "mix-agent")[0]
        hay_row = [r for r in rows if "haystack" in r["name"]][0]
        wx_row = [r for r in rows if "watsonx" in r["name"]][0]

        # 둘 다 agent의 자식
        assert hay_row["parent_span_id"] == agent_row["span_id"]
        assert wx_row["parent_span_id"] == agent_row["span_id"]

        # 서로 다른 observation_type
        assert _attrs(hay_row)["agentops.observation_type"] == "workflow"
        assert _attrs(wx_row)["agentops.observation_type"] == "generation"

        # trace_id 통일
        assert len({r["trace_id"] for r in rows}) == 1

        # baggage 전파 (auto span에도!)
        assert _attrs(hay_row).get("agentops.user_id") == "mix-user"
        assert _attrs(wx_row).get("agentops.user_id") == "mix-user"


# ===========================================================================
# 10. MS Agent Framework E2E: async auto-patch + hierarchy + stream
# ===========================================================================


class TestMSAgentFrameworkAutoE2E:
    """Microsoft Agent Framework의 ChatAgent.run (async) + run_stream (async gen)이
    auto-patch 후 올바르게 span을 생성하고 hierarchy가 정확한지 검증.

    MS Agent Framework는 async-first API이므로 asyncio.run으로 검증."""

    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        unpatch_frameworks()
        sys.modules.pop("agent_framework", None)

    def _make_mock_modules(self):
        """MS Agent Framework mock 생성."""
        async def _mock_run(self_obj, *args, **kwargs):
            return SimpleNamespace(
                content="MS Agent 응답",
                messages=[{"role": "assistant", "content": "MS AF 결과"}],
                status="completed",
            )

        async def _mock_run_stream(self_obj, *args, **kwargs):
            async def gen():
                yield SimpleNamespace(content="chunk1", type="delta")
                yield SimpleNamespace(content="chunk2", type="delta")
                yield SimpleNamespace(content="chunk3", type="done")
            return gen()

        mock_chat_agent_cls = type("ChatAgent", (), {
            "run": _mock_run,
            "run_stream": _mock_run_stream,
        })
        mock_af = types.ModuleType("agent_framework")
        mock_af.ChatAgent = mock_chat_agent_cls
        return mock_af, mock_chat_agent_cls

    def test_ms_af_auto_run_creates_span(self, spans):
        """ChatAgent.run() auto-patch → agent span 생성, @instrument 없이."""
        mock_af, mock_chat_agent_cls = self._make_mock_modules()

        with patch.dict(sys.modules, {"agent_framework": mock_af}):
            patched = patch_frameworks(["ms_agent_framework"])
            assert "ms_agent_framework" in patched

            # @instrument 없이 직접 호출
            async def call_ms_agent():
                agent = mock_chat_agent_cls()
                return await agent.run(messages="순수 auto 테스트")

            result = asyncio.run(call_ms_agent())

        assert result.content == "MS Agent 응답"

        rows = _rows(spans)
        assert len(rows) == 1, f"auto span 1개 필요, 실제: {len(rows)}"

        row = rows[0]
        assert row["name"] == "ms_agent_framework.agent.run"
        attrs = _attrs(row)
        assert attrs["agentops.observation_type"] == "agent"
        assert attrs["gen_ai.system"] == "ms_agent_framework"
        assert attrs["gen_ai.operation.name"] == "invoke_agent"

    def test_ms_af_auto_run_with_hierarchy(self, spans):
        """
        구조:
            supervisor (agent, @instrument)
            ├── search-tool (tool, @instrument)
            └── ms_agent_framework.agent.run (agent, auto-patch)

        hierarchy + trace_id + baggage 전파 검증.
        """
        mock_af, mock_chat_agent_cls = self._make_mock_modules()

        with patch.dict(sys.modules, {"agent_framework": mock_af}):
            patch_frameworks(["ms_agent_framework"])

            @instrument(as_type="tool", name="web-search")
            def web_search(query: str) -> list[str]:
                return [f"result: {query}"]

            @instrument(as_type="agent", name="ms-supervisor")
            def supervisor(query: str) -> dict:
                docs = web_search(query)

                async def call_agent():
                    agent = mock_chat_agent_cls()
                    return await agent.run(messages=query)

                response = asyncio.run(call_agent())
                return {
                    "docs": docs,
                    "answer": response.content,
                    "framework": "ms-agent-framework",
                }

            with trace_context(
                user_id="ms-user",
                tenant_id="ms-corp",
                session_id="ms-sess",
                metadata={"env": "production"},
            ):
                result = supervisor("MS Agent Framework 질문")

        assert result["answer"] == "MS Agent 응답"
        assert result["framework"] == "ms-agent-framework"

        rows = _rows(spans)
        assert len(rows) == 3  # supervisor + web-search + ms_af.agent.run

        sup_row = _find(rows, "ms-supervisor")[0]
        search_row = _find(rows, "web-search")[0]
        ms_row = [r for r in rows if "ms_agent_framework" in r["name"]][0]

        # === Hierarchy ===
        assert sup_row["parent_span_id"] is None  # root
        assert search_row["parent_span_id"] == sup_row["span_id"]
        assert ms_row["parent_span_id"] == sup_row["span_id"]

        # === trace_id 통일 ===
        trace_ids = {r["trace_id"] for r in rows}
        assert len(trace_ids) == 1

        # === observation_type ===
        assert _attrs(sup_row)["agentops.observation_type"] == "agent"
        assert _attrs(search_row)["agentops.observation_type"] == "tool"
        assert _attrs(ms_row)["agentops.observation_type"] == "agent"

        # === MS AF span 속성 상세 ===
        ms_attrs = _attrs(ms_row)
        assert ms_attrs["gen_ai.system"] == "ms_agent_framework"
        assert ms_attrs["gen_ai.operation.name"] == "invoke_agent"

        # === Baggage 전파 (모든 span에!) ===
        for r in rows:
            a = _attrs(r)
            assert a.get("agentops.user_id") == "ms-user", f"Missing user_id: {r['name']}"
            assert a.get("agentops.tenant_id") == "ms-corp", f"Missing tenant_id: {r['name']}"
            assert a.get("agentops.session_id") == "ms-sess", f"Missing session_id: {r['name']}"

        # === DB Row 구조 ===
        for r in rows:
            assert r["start_time_unix_nano"] > 0
            assert r["end_time_unix_nano"] >= r["start_time_unix_nano"]
            assert r["status_code"] in ("UNSET", "OK")
            parsed = json.loads(r["attributes"])
            assert isinstance(parsed, dict)

    def test_ms_af_auto_run_stream_creates_span(self, spans):
        """ChatAgent.run_stream() auto-patch → async generator span 생성."""
        mock_af, mock_chat_agent_cls = self._make_mock_modules()

        with patch.dict(sys.modules, {"agent_framework": mock_af}):
            patch_frameworks(["ms_agent_framework"])

            @instrument(as_type="agent", name="stream-supervisor")
            def stream_supervisor(query: str) -> list:
                async def call_stream():
                    agent = mock_chat_agent_cls()
                    stream = await agent.run_stream(messages=query)
                    chunks = []
                    async for chunk in stream:
                        chunks.append(chunk.content)
                    return chunks

                return asyncio.run(call_stream())

            result = stream_supervisor("스트리밍 MS AF 테스트")

        assert result == ["chunk1", "chunk2", "chunk3"]

        rows = _rows(spans)
        assert len(rows) == 2  # supervisor + ms_af stream

        sup_row = _find(rows, "stream-supervisor")[0]
        stream_row = [r for r in rows if "ms_agent_framework" in r["name"]][0]

        # Hierarchy: supervisor → ms_af stream
        assert stream_row["parent_span_id"] == sup_row["span_id"]
        assert stream_row["name"] == "ms_agent_framework.agent.run_stream"
        assert _attrs(stream_row)["agentops.observation_type"] == "agent"

    def test_ms_af_error_recovery_hierarchy(self, spans):
        """MS Agent Framework에서 에러 발생 → fallback → span 상태 검증."""
        call_count = {"v": 0}

        async def _flaky_run(self_obj, *args, **kwargs):
            call_count["v"] += 1
            if call_count["v"] == 1:
                raise ConnectionError("MS AF API timeout")
            return SimpleNamespace(content="복구된 응답", status="ok")

        mock_chat_agent_cls = type("ChatAgent", (), {
            "run": _flaky_run,
        })
        mock_af = types.ModuleType("agent_framework")
        mock_af.ChatAgent = mock_chat_agent_cls

        with patch.dict(sys.modules, {"agent_framework": mock_af}):
            patch_frameworks(["ms_agent_framework"])

            @instrument(as_type="agent", name="resilient-ms-agent")
            def resilient_agent(query: str) -> dict:
                async def try_agent():
                    agent = mock_chat_agent_cls()
                    for attempt in range(1, 3):
                        try:
                            return await agent.run(messages=query)
                        except ConnectionError:
                            if attempt == 2:
                                raise
                            continue
                    raise RuntimeError("unreachable")

                result = asyncio.run(try_agent())
                return {"answer": result.content, "status": result.status}

            result = resilient_agent("에러 복구 테스트")

        assert result["answer"] == "복구된 응답"

        rows = _rows(spans)
        # agent + ms_af.run(ERROR) + ms_af.run(OK) = 3
        assert len(rows) == 3

        agent_row = _find(rows, "resilient-ms-agent")[0]
        ms_rows = [r for r in rows if "ms_agent_framework" in r["name"]]
        assert len(ms_rows) == 2

        # 첫 번째 호출은 ERROR
        error_rows = [r for r in ms_rows if r["status_code"] == "ERROR"]
        assert len(error_rows) == 1
        assert _attrs(error_rows[0])["error.type"] == "ConnectionError"

        # 두 번째 호출은 정상
        ok_rows = [r for r in ms_rows if r["status_code"] != "ERROR"]
        assert len(ok_rows) == 1

        # 둘 다 agent의 자식
        for ms_row in ms_rows:
            assert ms_row["parent_span_id"] == agent_row["span_id"]

        # agent 자체는 정상 (에러를 잡았으므로)
        assert agent_row["status_code"] != "ERROR"

        # 모든 span 같은 trace
        assert len({r["trace_id"] for r in rows}) == 1

    def test_ms_af_full_production_scenario(self, spans):
        """
        프로덕션 시나리오: MS Agent Framework가 tool을 호출하고,
        tool 결과를 LLM에 전달하는 전체 파이프라인.

        구조:
            main-workflow (agent, @instrument)
            ├── pre-search (tool, @instrument)
            ├── ms_agent_framework.agent.run (agent, auto-patch)
            └── post-process (tool, @instrument)

        DB hierarchy 시뮬레이션:
            SELECT * FROM spans WHERE trace_id = ?
            → parent_span_id로 트리 구축 가능한지 검증
        """
        async def _prod_run(self_obj, *args, **kwargs):
            return SimpleNamespace(
                content="MS AF가 tool 결과를 기반으로 생성한 답변",
                messages=[
                    {"role": "user", "content": kwargs.get("messages", "")},
                    {"role": "assistant", "content": "생성된 답변"},
                ],
                usage={"input_tokens": 500, "output_tokens": 200},
                model="gpt-4o",
            )

        mock_chat_agent_cls = type("ChatAgent", (), {"run": _prod_run})
        mock_af = types.ModuleType("agent_framework")
        mock_af.ChatAgent = mock_chat_agent_cls

        with patch.dict(sys.modules, {"agent_framework": mock_af}):
            patch_frameworks(["ms_agent_framework"])

            @instrument(as_type="tool", name="pre-search")
            def pre_search(query: str) -> list[str]:
                return [f"검색 결과 1: {query}", f"검색 결과 2: {query}"]

            @instrument(as_type="tool", name="post-process")
            def post_process(answer: str) -> str:
                return f"정제된 답변: {answer[:50]}"

            @instrument(as_type="agent", name="main-workflow")
            def main_workflow(query: str) -> dict:
                # Phase 1: 검색
                docs = pre_search(query)
                context = "\n".join(docs)

                # Phase 2: MS Agent Framework로 생성
                async def gen():
                    agent = mock_chat_agent_cls()
                    return await agent.run(messages=f"{context}\n\n{query}")

                response = asyncio.run(gen())

                # Phase 3: 후처리
                final = post_process(response.content)

                return {
                    "query": query,
                    "raw_answer": response.content,
                    "final_answer": final,
                    "docs_count": len(docs),
                }

            with trace_context(
                user_id="prod-user",
                tenant_id="enterprise",
                session_id="prod-sess",
                workflow_id="customer-support",
                request_id="req-12345",
                metadata={"channel": "teams", "priority": "high"},
                tags=["production", "ms-af", "customer-support"],
            ):
                result = main_workflow("고객 문의: 환불 절차가 어떻게 되나요?")

        assert "정제된 답변" in result["final_answer"]
        assert result["docs_count"] == 2

        rows = _rows(spans)
        assert len(rows) == 4  # workflow + pre-search + ms_af.run + post-process

        # === DB Hierarchy Tree 구축 (SQL 쿼리 시뮬레이션) ===
        rows_sorted = sorted(rows, key=lambda r: r["start_time_unix_nano"])

        # Root 찾기
        roots = [r for r in rows_sorted if r["parent_span_id"] is None]
        assert len(roots) == 1
        root = roots[0]
        assert root["name"] == "main-workflow"

        # Root의 자식들
        children = _children_of(rows_sorted, root)
        child_names = sorted([r["name"] for r in children])
        assert len(children) == 3
        assert child_names == [
            "ms_agent_framework.agent.run",
            "post-process",
            "pre-search",
        ]

        # === 시간 순서 검증 (start_time 기반) ===
        pre_row = _find(rows, "pre-search")[0]
        ms_row = [r for r in rows if "ms_agent_framework" in r["name"]][0]
        post_row = _find(rows, "post-process")[0]

        assert pre_row["start_time_unix_nano"] <= ms_row["start_time_unix_nano"]
        assert ms_row["start_time_unix_nano"] <= post_row["start_time_unix_nano"]

        # === 전체 Baggage 전파 (auto-patch span 포함!) ===
        for r in rows:
            a = _attrs(r)
            assert a.get("agentops.user_id") == "prod-user"
            assert a.get("agentops.tenant_id") == "enterprise"
            assert a.get("agentops.session_id") == "prod-sess"
            assert a.get("agentops.workflow_id") == "customer-support"
            assert a.get("agentops.request_id") == "req-12345"

        # === MS AF span 상세 속성 ===
        ms_attrs = _attrs(ms_row)
        assert ms_attrs["agentops.observation_type"] == "agent"
        assert ms_attrs["gen_ai.system"] == "ms_agent_framework"
        assert ms_attrs["gen_ai.operation.name"] == "invoke_agent"
        # output이 캡처되었는지
        assert "agentops.output" in ms_attrs

        # === DB Row 완전성 (모든 row) ===
        for r in rows:
            assert r["trace_id"] and len(r["trace_id"]) == 32
            assert r["span_id"] and len(r["span_id"]) == 16
            assert r["kind"] == "INTERNAL"
            assert r["status_code"] in ("UNSET", "OK")
            assert r["start_time_unix_nano"] > 0
            assert r["end_time_unix_nano"] > r["start_time_unix_nano"]

            # JSON 필드 파싱 가능
            for field in ("attributes", "resource", "events", "links"):
                parsed = json.loads(r[field])
                assert isinstance(parsed, (dict, list))
