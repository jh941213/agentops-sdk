"""Tests for import-hook based auto instrumentation."""

from __future__ import annotations

import builtins
import sys
import types
from unittest.mock import MagicMock, patch

from agent_ops_sdk.instrument import auto_instrument


class TestImportHook:
    def teardown_method(self):
        auto_instrument.uninstrument_on_import()

    def test_instrument_on_import_patches_when_module_is_imported(self):
        dummy_patcher = MagicMock(return_value=True)

        with patch.dict(
            auto_instrument._PROVIDER_VERSION_GATES,
            {"dummy": ("dummy", "0.0.1", ("dummy",))},
            clear=False,
        ), patch.dict(
            auto_instrument._PROVIDER_PATCHERS,
            {"dummy": dummy_patcher},
            clear=False,
        ), patch(
            "agent_ops_sdk.instrument.auto_instrument._is_version_supported",
            return_value=True,
        ):
            auto_instrument.instrument_on_import(["dummy"])

            # Register a simple importable module.
            sys.modules.pop("dummy", None)
            dummy_mod = types.ModuleType("dummy")
            sys.modules["dummy"] = dummy_mod

            builtins.__import__("dummy")

        assert dummy_patcher.called

    def test_uninstrument_on_import_restores_builtin_import(self):
        original_import = builtins.__import__
        auto_instrument.instrument_on_import(["openai"])
        auto_instrument.uninstrument_on_import()
        assert builtins.__import__ is original_import
