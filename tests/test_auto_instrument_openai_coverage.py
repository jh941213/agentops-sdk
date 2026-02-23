"""OpenAI coverage tests for auto instrumentation."""

from __future__ import annotations

import sys
import types
from unittest.mock import patch

from agent_ops_sdk.instrument.auto_instrument import (
    _ORIGINALS,
    _PATCHED_PROVIDERS,
    patch_all,
    unpatch_all,
)


def _register_module(name: str, module: types.ModuleType) -> None:
    """Register module and connect parent/child attributes in sys.modules."""
    sys.modules[name] = module
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent_name = ".".join(parts[:i])
        child_name = parts[i]
        child_full_name = ".".join(parts[: i + 1])
        parent = sys.modules.setdefault(parent_name, types.ModuleType(parent_name))
        child = sys.modules.setdefault(child_full_name, types.ModuleType(child_full_name))
        setattr(parent, child_name, child)


def _build_openai_stub_tree() -> None:
    class Completions:
        def create(self, *args, **kwargs):
            return {"ok": True}

    class AsyncCompletions:
        async def create(self, *args, **kwargs):
            return {"ok": True}

    class Embeddings:
        def create(self, *args, **kwargs):
            return {"ok": True}

    class AsyncEmbeddings:
        async def create(self, *args, **kwargs):
            return {"ok": True}

    class Images:
        def generate(self, *args, **kwargs):
            return {"ok": True}

    class AsyncImages:
        async def generate(self, *args, **kwargs):
            return {"ok": True}

    class Responses:
        def create(self, *args, **kwargs):
            return {"ok": True}

    class AsyncResponses:
        async def create(self, *args, **kwargs):
            return {"ok": True}

    class Assistants:
        def create(self, *args, **kwargs):
            return {"ok": True}

    class AsyncAssistants:
        async def create(self, *args, **kwargs):
            return {"ok": True}

    class Runs:
        def create(self, *args, **kwargs):
            return {"ok": True}

        def create_and_stream(self, *args, **kwargs):
            return iter(())

    class AsyncRuns:
        async def create(self, *args, **kwargs):
            return {"ok": True}

        async def create_and_stream(self, *args, **kwargs):
            class _Dummy:
                def __aiter__(self):
                    return self

                async def __anext__(self):
                    raise StopAsyncIteration

            return _Dummy()

    chat_mod = types.ModuleType("openai.resources.chat.completions")
    chat_mod.Completions = Completions
    chat_mod.AsyncCompletions = AsyncCompletions
    _register_module("openai.resources.chat.completions", chat_mod)

    text_mod = types.ModuleType("openai.resources.completions")
    text_mod.Completions = Completions
    text_mod.AsyncCompletions = AsyncCompletions
    _register_module("openai.resources.completions", text_mod)

    embeddings_mod = types.ModuleType("openai.resources.embeddings")
    embeddings_mod.Embeddings = Embeddings
    embeddings_mod.AsyncEmbeddings = AsyncEmbeddings
    _register_module("openai.resources.embeddings", embeddings_mod)

    images_mod = types.ModuleType("openai.resources.images")
    images_mod.Images = Images
    images_mod.AsyncImages = AsyncImages
    _register_module("openai.resources.images", images_mod)

    responses_mod = types.ModuleType("openai.resources.responses")
    responses_mod.Responses = Responses
    responses_mod.AsyncResponses = AsyncResponses
    _register_module("openai.resources.responses", responses_mod)

    assistants_mod = types.ModuleType("openai.resources.beta.assistants")
    assistants_mod.Assistants = Assistants
    assistants_mod.AsyncAssistants = AsyncAssistants
    _register_module("openai.resources.beta.assistants", assistants_mod)

    runs_mod = types.ModuleType("openai.resources.beta.threads.runs")
    runs_mod.Runs = Runs
    runs_mod.AsyncRuns = AsyncRuns
    _register_module("openai.resources.beta.threads.runs", runs_mod)


class TestOpenAIPatchCoverage:
    def setup_method(self):
        _PATCHED_PROVIDERS.clear()
        _ORIGINALS.clear()
        _build_openai_stub_tree()

    def teardown_method(self):
        unpatch_all()

    def test_patch_openai_covers_extended_endpoints(self):
        with patch("agent_ops_sdk.instrument.auto_instrument._is_version_supported", return_value=True):
            patched = patch_all(providers=["openai"])

        assert "openai" in patched
        assert "openai.Completions.create" in _ORIGINALS
        assert "openai.TextCompletions.create" in _ORIGINALS
        assert "openai.Embeddings.create" in _ORIGINALS
        assert "openai.Images.generate" in _ORIGINALS
        assert "openai.Responses.create" in _ORIGINALS
        assert "openai.Assistants.create" in _ORIGINALS
        assert "openai.Runs.create" in _ORIGINALS
