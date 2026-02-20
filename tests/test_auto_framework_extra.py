"""Tests for extra framework auto-instrumentation (LangChain, LlamaIndex, Haystack, Agno, Smolagents)."""

from __future__ import annotations

import sys
import types
from unittest.mock import patch

from agent_ops_sdk.instrument.auto_framework import (
    _FW_ORIGINALS,
    _PATCHED_FRAMEWORKS,
    patch_frameworks,
    unpatch_frameworks,
)


# ------------------------------------------------------------------
# TestPatchLangChain
# ------------------------------------------------------------------


class TestPatchLangChain:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("langchain", None)
        sys.modules.pop("langchain.agents", None)

    def test_patch_langchain(self):
        mock_executor_cls = type("AgentExecutor", (), {
            "invoke": lambda self, *a, **kw: "result",
            "ainvoke": lambda self, *a, **kw: "async_result",
            "stream": lambda self, *a, **kw: iter([]),
            "astream": lambda self, *a, **kw: iter([]),
        })
        mock_agents_mod = types.ModuleType("langchain.agents")
        mock_agents_mod.AgentExecutor = mock_executor_cls
        mock_langchain = types.ModuleType("langchain")

        with patch.dict(sys.modules, {
            "langchain": mock_langchain,
            "langchain.agents": mock_agents_mod,
        }):
            result = patch_frameworks(["langchain"])

        assert "langchain" in result
        assert "langchain" in _PATCHED_FRAMEWORKS
        assert "langchain.AgentExecutor.invoke" in _FW_ORIGINALS
        assert "langchain.AgentExecutor.ainvoke" in _FW_ORIGINALS
        assert "langchain.AgentExecutor.stream" in _FW_ORIGINALS
        assert "langchain.AgentExecutor.astream" in _FW_ORIGINALS

    def test_patch_langchain_not_installed(self):
        with patch.dict(sys.modules, {
            "langchain": None,
            "langchain.agents": None,
        }):
            result = patch_frameworks(["langchain"])
        assert result == []

    def test_unpatch_langchain_restores(self):
        _original_invoke = lambda self, *a, **kw: "original"

        mock_executor_cls = type("AgentExecutor", (), {
            "invoke": _original_invoke,
        })
        mock_agents_mod = types.ModuleType("langchain.agents")
        mock_agents_mod.AgentExecutor = mock_executor_cls
        mock_langchain = types.ModuleType("langchain")

        with patch.dict(sys.modules, {
            "langchain": mock_langchain,
            "langchain.agents": mock_agents_mod,
        }):
            patch_frameworks(["langchain"])
            assert mock_executor_cls.invoke is not _original_invoke
            unpatch_frameworks()
            assert mock_executor_cls.invoke is _original_invoke


# ------------------------------------------------------------------
# TestPatchLlamaIndex
# ------------------------------------------------------------------


class TestPatchLlamaIndex:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        for key in list(sys.modules):
            if key.startswith("llama_index"):
                sys.modules.pop(key, None)

    def _create_mock_modules(self):
        mock_qe_cls = type("BaseQueryEngine", (), {
            "query": lambda self, *a, **kw: "query_result",
            "aquery": lambda self, *a, **kw: "async_query_result",
        })
        mock_ce_cls = type("BaseChatEngine", (), {
            "chat": lambda self, *a, **kw: "chat_result",
            "achat": lambda self, *a, **kw: "async_chat_result",
            "stream_chat": lambda self, *a, **kw: iter([]),
            "astream_chat": lambda self, *a, **kw: iter([]),
        })

        mock_qe_mod = types.ModuleType("llama_index.core.base.query_engine")
        mock_qe_mod.BaseQueryEngine = mock_qe_cls
        mock_ce_mod = types.ModuleType("llama_index.core.chat_engine.types")
        mock_ce_mod.BaseChatEngine = mock_ce_cls
        mock_base = types.ModuleType("llama_index.core.base")
        mock_chat_engine = types.ModuleType("llama_index.core.chat_engine")
        mock_core = types.ModuleType("llama_index.core")
        mock_root = types.ModuleType("llama_index")

        return {
            "llama_index": mock_root,
            "llama_index.core": mock_core,
            "llama_index.core.base": mock_base,
            "llama_index.core.base.query_engine": mock_qe_mod,
            "llama_index.core.chat_engine": mock_chat_engine,
            "llama_index.core.chat_engine.types": mock_ce_mod,
        }, mock_qe_cls, mock_ce_cls

    def test_patch_llamaindex_query_engine(self):
        modules, mock_qe_cls, _ = self._create_mock_modules()
        with patch.dict(sys.modules, modules):
            result = patch_frameworks(["llamaindex"])

        assert "llamaindex" in result
        assert "llamaindex.BaseQueryEngine.query" in _FW_ORIGINALS
        assert "llamaindex.BaseQueryEngine.aquery" in _FW_ORIGINALS

    def test_patch_llamaindex_chat_engine(self):
        modules, _, mock_ce_cls = self._create_mock_modules()
        with patch.dict(sys.modules, modules):
            patch_frameworks(["llamaindex"])

        assert "llamaindex.BaseChatEngine.chat" in _FW_ORIGINALS
        assert "llamaindex.BaseChatEngine.achat" in _FW_ORIGINALS
        assert "llamaindex.BaseChatEngine.stream_chat" in _FW_ORIGINALS
        assert "llamaindex.BaseChatEngine.astream_chat" in _FW_ORIGINALS

    def test_patch_llamaindex_not_installed(self):
        with patch.dict(sys.modules, {
            "llama_index": None,
            "llama_index.core": None,
            "llama_index.core.base": None,
            "llama_index.core.base.query_engine": None,
            "llama_index.core.query_engine": None,
            "llama_index.core.chat_engine": None,
            "llama_index.core.chat_engine.types": None,
        }):
            result = patch_frameworks(["llamaindex"])
        assert result == []

    def test_unpatch_llamaindex_restores_query_engine(self):
        modules, mock_qe_cls, _ = self._create_mock_modules()
        original_query = mock_qe_cls.query

        with patch.dict(sys.modules, modules):
            patch_frameworks(["llamaindex"])
            assert mock_qe_cls.query is not original_query
            unpatch_frameworks()
            assert mock_qe_cls.query is original_query

    def test_unpatch_llamaindex_restores_chat_engine(self):
        modules, _, mock_ce_cls = self._create_mock_modules()
        original_chat = mock_ce_cls.chat

        with patch.dict(sys.modules, modules):
            patch_frameworks(["llamaindex"])
            assert mock_ce_cls.chat is not original_chat
            unpatch_frameworks()
            assert mock_ce_cls.chat is original_chat


# ------------------------------------------------------------------
# TestPatchHaystack
# ------------------------------------------------------------------


class TestPatchHaystack:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("haystack", None)

    def test_patch_haystack(self):
        mock_pipeline_cls = type("Pipeline", (), {
            "run": lambda self, *a, **kw: {"result": "ok"},
            "run_async": lambda self, *a, **kw: {"result": "async_ok"},
        })
        mock_haystack = types.ModuleType("haystack")
        mock_haystack.Pipeline = mock_pipeline_cls

        with patch.dict(sys.modules, {"haystack": mock_haystack}):
            result = patch_frameworks(["haystack"])

        assert "haystack" in result
        assert "haystack.Pipeline.run" in _FW_ORIGINALS
        assert "haystack.Pipeline.run_async" in _FW_ORIGINALS

    def test_patch_haystack_not_installed(self):
        with patch.dict(sys.modules, {"haystack": None}):
            result = patch_frameworks(["haystack"])
        assert result == []

    def test_unpatch_haystack_restores(self):
        _original_run = lambda self, *a, **kw: "original"

        mock_pipeline_cls = type("Pipeline", (), {
            "run": _original_run,
        })
        mock_haystack = types.ModuleType("haystack")
        mock_haystack.Pipeline = mock_pipeline_cls

        with patch.dict(sys.modules, {"haystack": mock_haystack}):
            patch_frameworks(["haystack"])
            assert mock_pipeline_cls.run is not _original_run
            unpatch_frameworks()
            assert mock_pipeline_cls.run is _original_run


# ------------------------------------------------------------------
# TestPatchAgno
# ------------------------------------------------------------------


class TestPatchAgno:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("agno", None)
        sys.modules.pop("agno.agent", None)

    def test_patch_agno(self):
        mock_agent_cls = type("Agent", (), {
            "run": lambda self, *a, **kw: "result",
            "arun": lambda self, *a, **kw: "async_result",
        })
        mock_agent_mod = types.ModuleType("agno.agent")
        mock_agent_mod.Agent = mock_agent_cls
        mock_agno = types.ModuleType("agno")

        with patch.dict(sys.modules, {
            "agno": mock_agno,
            "agno.agent": mock_agent_mod,
        }):
            result = patch_frameworks(["agno"])

        assert "agno" in result
        assert "agno.Agent.run" in _FW_ORIGINALS
        assert "agno.Agent.arun" in _FW_ORIGINALS

    def test_patch_agno_not_installed(self):
        with patch.dict(sys.modules, {
            "agno": None,
            "agno.agent": None,
        }):
            result = patch_frameworks(["agno"])
        assert result == []

    def test_unpatch_agno_restores(self):
        _original_run = lambda self, *a, **kw: "original"

        mock_agent_cls = type("Agent", (), {
            "run": _original_run,
        })
        mock_agent_mod = types.ModuleType("agno.agent")
        mock_agent_mod.Agent = mock_agent_cls
        mock_agno = types.ModuleType("agno")

        with patch.dict(sys.modules, {
            "agno": mock_agno,
            "agno.agent": mock_agent_mod,
        }):
            patch_frameworks(["agno"])
            assert mock_agent_cls.run is not _original_run
            unpatch_frameworks()
            assert mock_agent_cls.run is _original_run


# ------------------------------------------------------------------
# TestPatchSmolagents
# ------------------------------------------------------------------


class TestPatchSmolagents:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("smolagents", None)
        sys.modules.pop("smolagents.agents", None)

    def test_patch_smolagents(self):
        mock_agent_cls = type("MultiStepAgent", (), {
            "run": lambda self, *a, **kw: "result",
        })
        mock_agents_mod = types.ModuleType("smolagents.agents")
        mock_agents_mod.MultiStepAgent = mock_agent_cls
        mock_smolagents = types.ModuleType("smolagents")

        with patch.dict(sys.modules, {
            "smolagents": mock_smolagents,
            "smolagents.agents": mock_agents_mod,
        }):
            result = patch_frameworks(["smolagents"])

        assert "smolagents" in result
        assert "smolagents.MultiStepAgent.run" in _FW_ORIGINALS

    def test_patch_smolagents_not_installed(self):
        with patch.dict(sys.modules, {
            "smolagents": None,
            "smolagents.agents": None,
        }):
            result = patch_frameworks(["smolagents"])
        assert result == []

    def test_unpatch_smolagents_restores(self):
        _original_run = lambda self, *a, **kw: "original"

        mock_agent_cls = type("MultiStepAgent", (), {
            "run": _original_run,
        })
        mock_agents_mod = types.ModuleType("smolagents.agents")
        mock_agents_mod.MultiStepAgent = mock_agent_cls
        mock_smolagents = types.ModuleType("smolagents")

        with patch.dict(sys.modules, {
            "smolagents": mock_smolagents,
            "smolagents.agents": mock_agents_mod,
        }):
            patch_frameworks(["smolagents"])
            assert mock_agent_cls.run is not _original_run
            unpatch_frameworks()
            assert mock_agent_cls.run is _original_run
