"""Tests for auto-framework instrumentation."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_ops_sdk.instrument.auto_framework import (
    _FW_ORIGINALS,
    _FwTracedAsyncStream,
    _FwTracedSyncStream,
    _PATCHED_FRAMEWORKS,
    _make_fw_generator_wrapper,
    _make_fw_wrapper,
    _setup_framework_span,
    patch_frameworks,
    unpatch_frameworks,
)


# ------------------------------------------------------------------
# TestSetupFrameworkSpan
# ------------------------------------------------------------------


class TestSetupFrameworkSpan:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_sets_observation_type(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_framework_span(span, "crewai", "workflow", {})
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["agentops.observation_type"] == "workflow"

    def test_sets_gen_ai_system(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_framework_span(span, "langgraph", "agent", {})
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.system"] == "langgraph"

    def test_sets_operation_name_for_workflow(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_framework_span(span, "crewai", "workflow", {})
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.operation.name"] == "execute_workflow"

    def test_sets_operation_name_for_agent(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_framework_span(span, "crewai", "agent", {})
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.operation.name"] == "invoke_agent"

    def test_sets_operation_name_for_task(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_framework_span(span, "crewai", "task", {})
        spans = self.exporter.get_finished_spans()
        assert spans[0].attributes["gen_ai.operation.name"] == "execute_task"

    def test_captures_input_kwargs(self):
        with self._tracer.start_as_current_span("test") as span:
            _setup_framework_span(span, "crewai", "workflow", {"query": "hello"})
        spans = self.exporter.get_finished_spans()
        parsed = json.loads(spans[0].attributes["agentops.input"])
        assert parsed["query"] == "hello"


# ------------------------------------------------------------------
# TestFwWrapperFactory
# ------------------------------------------------------------------


class TestFwWrapperFactory:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_sync_wrapper_creates_span(self):
        with patch(
            "agent_ops_sdk.instrument.auto_framework._get_tracer",
            return_value=self._tracer,
        ):
            def original(self_obj, **kwargs):
                return {"result": "ok"}

            wrapper = _make_fw_wrapper(
                original, "crewai", "crew.kickoff", "workflow",
            )
            result = wrapper(None, agents=["a1"])

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "crewai.crew.kickoff"
        assert spans[0].attributes["agentops.observation_type"] == "workflow"
        assert result == {"result": "ok"}

    def test_async_wrapper_creates_span(self):
        with patch(
            "agent_ops_sdk.instrument.auto_framework._get_tracer",
            return_value=self._tracer,
        ):
            async def original(self_obj, **kwargs):
                return {"result": "async_ok"}

            wrapper = _make_fw_wrapper(
                original, "crewai", "crew.kickoff", "workflow", is_async=True,
            )
            result = asyncio.run(wrapper(None, agents=["a1"]))

        spans = self.exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "crewai.crew.kickoff"
        assert result == {"result": "async_ok"}

    def test_sync_wrapper_error_sets_status(self):
        with patch(
            "agent_ops_sdk.instrument.auto_framework._get_tracer",
            return_value=self._tracer,
        ):
            def original(self_obj, **kwargs):
                raise RuntimeError("framework error")

            wrapper = _make_fw_wrapper(
                original, "crewai", "crew.kickoff", "workflow",
            )
            try:
                wrapper(None)
            except RuntimeError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes["error.type"] == "RuntimeError"

    def test_async_wrapper_error_sets_status(self):
        with patch(
            "agent_ops_sdk.instrument.auto_framework._get_tracer",
            return_value=self._tracer,
        ):
            async def original(self_obj, **kwargs):
                raise ValueError("async framework error")

            wrapper = _make_fw_wrapper(
                original, "crewai", "crew.kickoff", "workflow", is_async=True,
            )
            try:
                asyncio.run(wrapper(None))
            except ValueError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes["error.type"] == "ValueError"

    def test_wrapper_captures_input_output(self):
        with patch(
            "agent_ops_sdk.instrument.auto_framework._get_tracer",
            return_value=self._tracer,
        ):
            def original(self_obj, **kwargs):
                return "completed"

            wrapper = _make_fw_wrapper(
                original, "crewai", "agent.execute", "agent",
            )
            wrapper(None, task="summarize")

        spans = self.exporter.get_finished_spans()
        attrs = spans[0].attributes
        assert "task" in attrs["agentops.input"]
        assert "completed" in attrs["agentops.output"]

    def test_wrapper_has_agentops_patched_marker(self):
        def original(self_obj, **kwargs):
            return "ok"

        sync_wrapper = _make_fw_wrapper(
            original, "crewai", "crew.kickoff", "workflow",
        )
        async_wrapper = _make_fw_wrapper(
            original, "crewai", "crew.kickoff", "workflow", is_async=True,
        )
        assert getattr(sync_wrapper, "_agentops_patched", False) is True
        assert getattr(async_wrapper, "_agentops_patched", False) is True

    def test_generator_wrapper_has_agentops_patched_marker(self):
        def original(self_obj, **kwargs):
            return iter([])

        sync_wrapper = _make_fw_generator_wrapper(
            original, "langgraph", "graph.stream", "workflow",
        )
        async_wrapper = _make_fw_generator_wrapper(
            original, "langgraph", "graph.stream", "workflow", is_async=True,
        )
        assert getattr(sync_wrapper, "_agentops_patched", False) is True
        assert getattr(async_wrapper, "_agentops_patched", False) is True


# ------------------------------------------------------------------
# TestFwGeneratorWrapper
# ------------------------------------------------------------------


class TestFwGeneratorWrapper:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_sync_generator_wrapper(self):
        with patch(
            "agent_ops_sdk.instrument.auto_framework._get_tracer",
            return_value=self._tracer,
        ):
            chunks = [{"event": "node_a"}, {"event": "node_b"}]

            def original(self_obj, **kwargs):
                return iter(chunks)

            wrapper = _make_fw_generator_wrapper(
                original, "langgraph", "graph.stream", "workflow",
            )
            result = wrapper(None, input={"query": "hello"})
            collected = list(result)

        assert len(collected) == 2
        assert collected[0] == {"event": "node_a"}

    def test_async_generator_wrapper(self):
        with patch(
            "agent_ops_sdk.instrument.auto_framework._get_tracer",
            return_value=self._tracer,
        ):
            chunks = [{"event": "a"}, {"event": "b"}]

            async def original(self_obj, **kwargs):
                async def gen():
                    for c in chunks:
                        yield c
                return gen()

            wrapper = _make_fw_generator_wrapper(
                original, "langgraph", "graph.stream", "workflow", is_async=True,
            )

            async def run():
                stream = await wrapper(None, input={"q": "hi"})
                result = []
                async for chunk in stream:
                    result.append(chunk)
                return result

            collected = asyncio.run(run())

        assert len(collected) == 2

    def test_sync_generator_error(self):
        with patch(
            "agent_ops_sdk.instrument.auto_framework._get_tracer",
            return_value=self._tracer,
        ):
            def original(self_obj, **kwargs):
                raise ConnectionError("stream failed")

            wrapper = _make_fw_generator_wrapper(
                original, "langgraph", "graph.stream", "workflow",
            )
            try:
                wrapper(None)
            except ConnectionError:
                pass

        spans = self.exporter.get_finished_spans()
        assert spans[0].status.status_code.name == "ERROR"
        assert spans[0].attributes["error.type"] == "ConnectionError"


# ------------------------------------------------------------------
# TestFwTracedSyncStream
# ------------------------------------------------------------------


class TestFwTracedSyncStream:
    def setup_method(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def teardown_method(self):
        self.provider.shutdown()

    def test_collects_and_ends_span(self):
        chunks = [{"step": 1}, {"step": 2}]
        span = self._tracer.start_span("fw-stream")
        stream = _FwTracedSyncStream(iter(chunks), span)
        collected = list(stream)
        assert len(collected) == 2

    def test_context_manager(self):
        chunks = [{"a": 1}]
        span = self._tracer.start_span("fw-ctx")
        stream = _FwTracedSyncStream(iter(chunks), span)
        with stream as s:
            result = list(s)
        assert len(result) == 1


# ------------------------------------------------------------------
# TestPatchLangGraph (mock-based)
# ------------------------------------------------------------------


class TestPatchLangGraph:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("langgraph", None)
        sys.modules.pop("langgraph.pregel", None)

    def test_patch_langgraph_invoke(self):
        # Create mock module
        mock_pregel_cls = type("Pregel", (), {
            "invoke": lambda self, *a, **kw: "result",
            "ainvoke": lambda self, *a, **kw: "async_result",
            "stream": lambda self, *a, **kw: iter([]),
            "astream": lambda self, *a, **kw: iter([]),
        })
        mock_pregel_mod = types.ModuleType("langgraph.pregel")
        mock_pregel_mod.Pregel = mock_pregel_cls
        mock_langgraph = types.ModuleType("langgraph")

        with patch.dict(sys.modules, {
            "langgraph": mock_langgraph,
            "langgraph.pregel": mock_pregel_mod,
        }):
            result = patch_frameworks(["langgraph"])

        assert "langgraph" in result
        assert "langgraph" in _PATCHED_FRAMEWORKS
        assert "langgraph.Pregel.invoke" in _FW_ORIGINALS

    def test_patch_langgraph_not_installed(self):
        with patch.dict(sys.modules, {"langgraph": None, "langgraph.pregel": None}):
            result = patch_frameworks(["langgraph"])
        assert result == []

    def test_unpatch_langgraph_restores(self):
        mock_pregel_cls = type("Pregel", (), {
            "invoke": lambda self, *a, **kw: "original",
        })
        original_invoke = mock_pregel_cls.invoke

        mock_pregel_mod = types.ModuleType("langgraph.pregel")
        mock_pregel_mod.Pregel = mock_pregel_cls
        mock_langgraph = types.ModuleType("langgraph")

        with patch.dict(sys.modules, {
            "langgraph": mock_langgraph,
            "langgraph.pregel": mock_pregel_mod,
        }):
            patch_frameworks(["langgraph"])
            assert mock_pregel_cls.invoke is not original_invoke
            unpatch_frameworks()
            assert mock_pregel_cls.invoke is original_invoke


# ------------------------------------------------------------------
# TestPatchCrewAI (mock-based)
# ------------------------------------------------------------------


class TestPatchCrewAI:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("crewai", None)

    def test_patch_crewai_kickoff(self):
        mock_crew_cls = type("Crew", (), {
            "kickoff": lambda self, *a, **kw: "done",
            "kickoff_async": lambda self, *a, **kw: "async_done",
        })
        mock_agent_cls = type("Agent", (), {
            "execute_task": lambda self, *a, **kw: "executed",
        })
        mock_task_cls = type("Task", (), {
            "execute_sync": lambda self, *a, **kw: "task_done",
        })
        mock_crewai = types.ModuleType("crewai")
        mock_crewai.Crew = mock_crew_cls
        mock_crewai.Agent = mock_agent_cls
        mock_crewai.Task = mock_task_cls

        with patch.dict(sys.modules, {"crewai": mock_crewai}):
            result = patch_frameworks(["crewai"])

        assert "crewai" in result
        assert "crewai.Crew.kickoff" in _FW_ORIGINALS

    def test_patch_crewai_agent_execute(self):
        mock_crew_cls = type("Crew", (), {
            "kickoff": lambda self: "done",
        })
        mock_agent_cls = type("Agent", (), {
            "execute_task": lambda self: "executed",
        })
        mock_crewai = types.ModuleType("crewai")
        mock_crewai.Crew = mock_crew_cls
        mock_crewai.Agent = mock_agent_cls

        with patch.dict(sys.modules, {"crewai": mock_crewai}):
            patch_frameworks(["crewai"])

        assert "crewai.Agent.execute_task" in _FW_ORIGINALS

    def test_patch_crewai_task_execute(self):
        mock_crew_cls = type("Crew", (), {
            "kickoff": lambda self: "done",
        })
        mock_task_cls = type("Task", (), {
            "execute_sync": lambda self: "task_done",
        })
        mock_crewai = types.ModuleType("crewai")
        mock_crewai.Crew = mock_crew_cls
        mock_crewai.Task = mock_task_cls

        with patch.dict(sys.modules, {"crewai": mock_crewai}):
            patch_frameworks(["crewai"])

        assert "crewai.Task.execute_sync" in _FW_ORIGINALS
        assert "crewai.Task._execute_core" not in _FW_ORIGINALS

    def test_patch_crewai_not_installed(self):
        with patch.dict(sys.modules, {"crewai": None}):
            result = patch_frameworks(["crewai"])
        assert result == []

    def test_unpatch_crewai_restores(self):
        mock_crew_cls = type("Crew", (), {
            "kickoff": lambda self: "original",
        })
        original_kickoff = mock_crew_cls.kickoff

        mock_crewai = types.ModuleType("crewai")
        mock_crewai.Crew = mock_crew_cls

        with patch.dict(sys.modules, {"crewai": mock_crewai}):
            patch_frameworks(["crewai"])
            assert mock_crew_cls.kickoff is not original_kickoff
            unpatch_frameworks()
            assert mock_crew_cls.kickoff is original_kickoff


# ------------------------------------------------------------------
# TestPatchAutoGen (mock-based)
# ------------------------------------------------------------------


class TestPatchAutoGen:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("autogen_agentchat", None)
        sys.modules.pop("autogen_agentchat.agents", None)

    def test_patch_autogen_run(self):
        mock_agent_cls = type("BaseChatAgent", (), {
            "run": lambda self, *a, **kw: "result",
            "run_stream": lambda self, *a, **kw: iter([]),
            "on_messages": lambda self, *a, **kw: "msg_result",
            "on_messages_stream": lambda self, *a, **kw: iter([]),
        })
        mock_agents_mod = types.ModuleType("autogen_agentchat.agents")
        mock_agents_mod.BaseChatAgent = mock_agent_cls
        mock_autogen = types.ModuleType("autogen_agentchat")

        with patch.dict(sys.modules, {
            "autogen_agentchat": mock_autogen,
            "autogen_agentchat.agents": mock_agents_mod,
        }):
            result = patch_frameworks(["autogen"])

        assert "autogen" in result
        assert "autogen.BaseChatAgent.run" in _FW_ORIGINALS

    def test_patch_autogen_on_messages(self):
        mock_agent_cls = type("BaseChatAgent", (), {
            "run": lambda self, *a, **kw: "r",
            "on_messages": lambda self, *a, **kw: "msg",
        })
        mock_agents_mod = types.ModuleType("autogen_agentchat.agents")
        mock_agents_mod.BaseChatAgent = mock_agent_cls
        mock_autogen = types.ModuleType("autogen_agentchat")

        with patch.dict(sys.modules, {
            "autogen_agentchat": mock_autogen,
            "autogen_agentchat.agents": mock_agents_mod,
        }):
            patch_frameworks(["autogen"])

        assert "autogen.BaseChatAgent.on_messages" in _FW_ORIGINALS

    def test_patch_autogen_run_stream(self):
        mock_agent_cls = type("BaseChatAgent", (), {
            "run": lambda self: "r",
            "run_stream": lambda self: iter([]),
        })
        mock_agents_mod = types.ModuleType("autogen_agentchat.agents")
        mock_agents_mod.BaseChatAgent = mock_agent_cls
        mock_autogen = types.ModuleType("autogen_agentchat")

        with patch.dict(sys.modules, {
            "autogen_agentchat": mock_autogen,
            "autogen_agentchat.agents": mock_agents_mod,
        }):
            patch_frameworks(["autogen"])

        assert "autogen.BaseChatAgent.run_stream" in _FW_ORIGINALS

    def test_patch_autogen_not_installed(self):
        with patch.dict(sys.modules, {
            "autogen_agentchat": None,
            "autogen_agentchat.agents": None,
        }):
            result = patch_frameworks(["autogen"])
        assert result == []

    def test_unpatch_autogen_restores(self):
        mock_agent_cls = type("BaseChatAgent", (), {
            "run": lambda self: "original",
        })
        original_run = mock_agent_cls.run

        mock_agents_mod = types.ModuleType("autogen_agentchat.agents")
        mock_agents_mod.BaseChatAgent = mock_agent_cls
        mock_autogen = types.ModuleType("autogen_agentchat")

        with patch.dict(sys.modules, {
            "autogen_agentchat": mock_autogen,
            "autogen_agentchat.agents": mock_agents_mod,
        }):
            patch_frameworks(["autogen"])
            assert mock_agent_cls.run is not original_run
            unpatch_frameworks()
            assert mock_agent_cls.run is original_run


# ------------------------------------------------------------------
# TestPatchOpenAIAgents (mock-based)
# ------------------------------------------------------------------


class TestPatchOpenAIAgents:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("agents", None)

    def test_patch_openai_agents_run(self):
        def _run(self_obj, *a, **kw):
            return "result"

        def _run_sync(self_obj, *a, **kw):
            return "sync_result"

        def _run_streamed(self_obj, *a, **kw):
            return iter([])

        mock_runner_cls = type("Runner", (), {
            "run": _run,
            "run_sync": _run_sync,
            "run_streamed": _run_streamed,
        })
        mock_agents = types.ModuleType("agents")
        mock_agents.Runner = mock_runner_cls

        with patch.dict(sys.modules, {"agents": mock_agents}):
            result = patch_frameworks(["openai_agents"])

        assert "openai_agents" in result
        assert "openai_agents.Runner.run" in _FW_ORIGINALS

    def test_patch_openai_agents_run_sync(self):
        mock_runner_cls = type("Runner", (), {
            "run": lambda self_obj: "r",
            "run_sync": lambda self_obj: "sync_r",
        })
        mock_agents = types.ModuleType("agents")
        mock_agents.Runner = mock_runner_cls

        with patch.dict(sys.modules, {"agents": mock_agents}):
            patch_frameworks(["openai_agents"])

        assert "openai_agents.Runner.run_sync" in _FW_ORIGINALS

    def test_patch_openai_agents_run_streamed(self):
        mock_runner_cls = type("Runner", (), {
            "run": lambda self_obj: "r",
            "run_streamed": lambda self_obj: iter([]),
        })
        mock_agents = types.ModuleType("agents")
        mock_agents.Runner = mock_runner_cls

        with patch.dict(sys.modules, {"agents": mock_agents}):
            patch_frameworks(["openai_agents"])

        assert "openai_agents.Runner.run_streamed" in _FW_ORIGINALS

    def test_patch_openai_agents_not_installed(self):
        with patch.dict(sys.modules, {"agents": None}):
            result = patch_frameworks(["openai_agents"])
        assert result == []

    def test_unpatch_openai_agents_restores(self):
        _original_run = lambda self_obj: "original"

        mock_runner_cls = type("Runner", (), {
            "run": _original_run,
        })
        mock_agents = types.ModuleType("agents")
        mock_agents.Runner = mock_runner_cls

        with patch.dict(sys.modules, {"agents": mock_agents}):
            patch_frameworks(["openai_agents"])
            assert mock_runner_cls.run is not _original_run
            unpatch_frameworks()
            assert mock_runner_cls.run is _original_run


# ------------------------------------------------------------------
# TestPatchFrameworksPublicAPI
# ------------------------------------------------------------------


class TestPatchFrameworksPublicAPI:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def test_patch_frameworks_default_all(self):
        """patch_frameworks() with no args should try all 11 frameworks."""
        from agent_ops_sdk.instrument.auto_framework import _FRAMEWORK_PATCHERS

        expected = {
            "langgraph", "crewai", "autogen", "openai_agents",
            "google_adk", "ms_agent_framework",
            "langchain", "llamaindex", "haystack", "agno", "smolagents",
        }
        assert set(_FRAMEWORK_PATCHERS.keys()) == expected

    def test_patch_frameworks_specific(self):
        result = patch_frameworks(["langgraph", "crewai"])
        # Not installed, so empty result - but no error
        assert isinstance(result, list)

    def test_patch_frameworks_none_installed(self):
        result = patch_frameworks()
        assert isinstance(result, list)

    def test_unknown_framework_warns(self):
        result = patch_frameworks(["unknown_framework"])
        assert result == []

    def test_unpatch_frameworks_safe_when_empty(self):
        unpatch_frameworks()
        assert len(_PATCHED_FRAMEWORKS) == 0

    def test_client_instrument_frameworks_flag(self):
        """AgentOpsClient with instrument_frameworks should call patch_frameworks."""
        with patch(
            "agent_ops_sdk.instrument.auto_framework.patch_frameworks",
            return_value=["crewai"],
        ) as mock_patch:
            from agent_ops_sdk.client import AgentOpsClient

            client = AgentOpsClient(
                enabled=False,
                instrument_frameworks=True,
                instrument_framework_list=["crewai"],
            )
            mock_patch.assert_called_once_with(["crewai"])
            assert client._auto_fw_instrumented == ["crewai"]

    def test_client_instrument_frameworks_follows_auto_instrument(self):
        """instrument_frameworks defaults to auto_instrument value."""
        with patch(
            "agent_ops_sdk.instrument.auto_framework.patch_frameworks",
            return_value=[],
        ) as mock_patch:
            from agent_ops_sdk.client import AgentOpsClient

            # auto_instrument=False (default) → no framework patching
            AgentOpsClient(enabled=False)
            mock_patch.assert_not_called()

        with patch(
            "agent_ops_sdk.instrument.auto_framework.patch_frameworks",
            return_value=["crewai"],
        ) as mock_patch:
            from agent_ops_sdk.client import AgentOpsClient

            # auto_instrument=True → framework patching enabled
            AgentOpsClient(enabled=False, auto_instrument=True)
            mock_patch.assert_called_once_with(None)

    def test_client_shutdown_unpatches_frameworks(self):
        """AgentOpsClient.shutdown() should call unpatch_frameworks."""
        with patch(
            "agent_ops_sdk.instrument.auto_framework.patch_frameworks",
            return_value=["langgraph"],
        ):
            with patch(
                "agent_ops_sdk.instrument.auto_framework.unpatch_frameworks",
            ) as mock_unpatch:
                from agent_ops_sdk.client import AgentOpsClient

                client = AgentOpsClient(
                    enabled=False,
                    instrument_frameworks=True,
                )
                client.shutdown()
                mock_unpatch.assert_called_once()
                assert client._auto_fw_instrumented == []


# ------------------------------------------------------------------
# TestPatchGoogleADK (mock-based)
# ------------------------------------------------------------------


class TestPatchGoogleADK:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("google.adk", None)
        sys.modules.pop("google.adk.runners", None)

    def test_patch_google_adk_run(self):
        mock_runner_cls = type("Runner", (), {
            "run": lambda self, *a, **kw: iter([]),
            "run_async": lambda self, *a, **kw: iter([]),
            "run_live": lambda self, *a, **kw: iter([]),
        })
        mock_runners_mod = types.ModuleType("google.adk.runners")
        mock_runners_mod.Runner = mock_runner_cls
        mock_adk = types.ModuleType("google.adk")

        with patch.dict(sys.modules, {
            "google.adk": mock_adk,
            "google.adk.runners": mock_runners_mod,
        }):
            result = patch_frameworks(["google_adk"])

        assert "google_adk" in result
        assert "google_adk.Runner.run" in _FW_ORIGINALS

    def test_patch_google_adk_run_async(self):
        mock_runner_cls = type("Runner", (), {
            "run": lambda self: iter([]),
            "run_async": lambda self: iter([]),
        })
        mock_runners_mod = types.ModuleType("google.adk.runners")
        mock_runners_mod.Runner = mock_runner_cls
        mock_adk = types.ModuleType("google.adk")

        with patch.dict(sys.modules, {
            "google.adk": mock_adk,
            "google.adk.runners": mock_runners_mod,
        }):
            patch_frameworks(["google_adk"])

        assert "google_adk.Runner.run_async" in _FW_ORIGINALS

    def test_patch_google_adk_run_live(self):
        mock_runner_cls = type("Runner", (), {
            "run": lambda self: iter([]),
            "run_live": lambda self: iter([]),
        })
        mock_runners_mod = types.ModuleType("google.adk.runners")
        mock_runners_mod.Runner = mock_runner_cls
        mock_adk = types.ModuleType("google.adk")

        with patch.dict(sys.modules, {
            "google.adk": mock_adk,
            "google.adk.runners": mock_runners_mod,
        }):
            patch_frameworks(["google_adk"])

        assert "google_adk.Runner.run_live" in _FW_ORIGINALS

    def test_patch_google_adk_not_installed(self):
        with patch.dict(sys.modules, {
            "google.adk": None,
            "google.adk.runners": None,
        }):
            result = patch_frameworks(["google_adk"])
        assert result == []

    def test_unpatch_google_adk_restores(self):
        _original_run = lambda self: iter(["original"])

        mock_runner_cls = type("Runner", (), {
            "run": _original_run,
        })
        mock_runners_mod = types.ModuleType("google.adk.runners")
        mock_runners_mod.Runner = mock_runner_cls
        mock_adk = types.ModuleType("google.adk")

        with patch.dict(sys.modules, {
            "google.adk": mock_adk,
            "google.adk.runners": mock_runners_mod,
        }):
            patch_frameworks(["google_adk"])
            assert mock_runner_cls.run is not _original_run
            unpatch_frameworks()
            assert mock_runner_cls.run is _original_run


# ------------------------------------------------------------------
# TestPatchMSAgentFramework (mock-based)
# ------------------------------------------------------------------


class TestPatchMSAgentFramework:
    def setup_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()

    def teardown_method(self):
        _PATCHED_FRAMEWORKS.clear()
        _FW_ORIGINALS.clear()
        sys.modules.pop("agent_framework", None)

    def test_patch_ms_agent_framework_run(self):
        mock_chat_agent_cls = type("ChatAgent", (), {
            "run": lambda self, *a, **kw: "result",
            "run_stream": lambda self, *a, **kw: iter([]),
        })
        mock_af = types.ModuleType("agent_framework")
        mock_af.ChatAgent = mock_chat_agent_cls

        with patch.dict(sys.modules, {"agent_framework": mock_af}):
            result = patch_frameworks(["ms_agent_framework"])

        assert "ms_agent_framework" in result
        assert "ms_agent_framework.ChatAgent.run" in _FW_ORIGINALS

    def test_patch_ms_agent_framework_run_stream(self):
        mock_chat_agent_cls = type("ChatAgent", (), {
            "run": lambda self: "result",
            "run_stream": lambda self: iter([]),
        })
        mock_af = types.ModuleType("agent_framework")
        mock_af.ChatAgent = mock_chat_agent_cls

        with patch.dict(sys.modules, {"agent_framework": mock_af}):
            patch_frameworks(["ms_agent_framework"])

        assert "ms_agent_framework.ChatAgent.run_stream" in _FW_ORIGINALS

    def test_patch_ms_agent_framework_not_installed(self):
        with patch.dict(sys.modules, {"agent_framework": None}):
            result = patch_frameworks(["ms_agent_framework"])
        assert result == []

    def test_unpatch_ms_agent_framework_restores(self):
        _original_run = lambda self: "original"

        mock_chat_agent_cls = type("ChatAgent", (), {
            "run": _original_run,
        })
        mock_af = types.ModuleType("agent_framework")
        mock_af.ChatAgent = mock_chat_agent_cls

        with patch.dict(sys.modules, {"agent_framework": mock_af}):
            patch_frameworks(["ms_agent_framework"])
            assert mock_chat_agent_cls.run is not _original_run
            unpatch_frameworks()
            assert mock_chat_agent_cls.run is _original_run
