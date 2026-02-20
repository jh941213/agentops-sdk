"""Tests for config module."""

from __future__ import annotations

import os
from unittest.mock import patch

from agent_ops_sdk.config import load_config


class TestLoadConfig:
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            config = load_config()
        assert config.db_url == ""
        assert config.service_name == "agent-ops-sdk"
        assert config.enabled is True
        assert config.debug is False
        assert config.max_export_batch_size == 512
        assert config.max_queue_size == 2048
        assert config.schedule_delay_millis == 5000

    def test_db_url_env_var(self):
        env = {
            "AGENTOPS_DB_URL": "postgresql://user:pass@localhost:5432/agentops",
            "AGENTOPS_ENABLED": "true",
        }
        with patch.dict(os.environ, env, clear=True):
            config = load_config()
        assert config.db_url == "postgresql://user:pass@localhost:5432/agentops"
        assert config.enabled is True

    def test_otel_env_vars(self):
        env = {
            "OTEL_SERVICE_NAME": "my-agent-service",
            "OTEL_BSP_MAX_EXPORT_BATCH_SIZE": "256",
            "OTEL_BSP_MAX_QUEUE_SIZE": "1024",
            "OTEL_BSP_SCHEDULE_DELAY": "3000",
        }
        with patch.dict(os.environ, env, clear=True):
            config = load_config()
        assert config.service_name == "my-agent-service"
        assert config.max_export_batch_size == 256
        assert config.max_queue_size == 1024
        assert config.schedule_delay_millis == 3000

    def test_explicit_overrides(self):
        config = load_config(
            db_url="postgresql://localhost/test",
            service_name="override-svc",
            enabled=False,
        )
        assert config.db_url == "postgresql://localhost/test"
        assert config.service_name == "override-svc"
        assert config.enabled is False

    def test_none_overrides_ignored(self):
        with patch.dict(
            os.environ, {"AGENTOPS_DB_URL": "postgresql://env-db"}, clear=True
        ):
            config = load_config(db_url=None)
        assert config.db_url == "postgresql://env-db"

    def test_disabled_via_env(self):
        with patch.dict(os.environ, {"AGENTOPS_ENABLED": "false"}, clear=True):
            config = load_config()
        assert config.enabled is False

    def test_debug_env(self):
        with patch.dict(os.environ, {"AGENTOPS_DEBUG": "true"}, clear=True):
            config = load_config()
        assert config.debug is True

    def test_default_service_name(self):
        with patch.dict(os.environ, {}, clear=True):
            config = load_config()
        assert config.service_name == "agent-ops-sdk"

    def test_invalid_batch_size_env_fallback(self):
        """Invalid OTEL_BSP_MAX_EXPORT_BATCH_SIZE → uses default 512."""
        env = {"OTEL_BSP_MAX_EXPORT_BATCH_SIZE": "not_a_number"}
        with patch.dict(os.environ, env, clear=True):
            config = load_config()
        assert config.max_export_batch_size == 512

    def test_invalid_queue_size_env_fallback(self):
        """Invalid OTEL_BSP_MAX_QUEUE_SIZE → uses default 2048."""
        env = {"OTEL_BSP_MAX_QUEUE_SIZE": "abc"}
        with patch.dict(os.environ, env, clear=True):
            config = load_config()
        assert config.max_queue_size == 2048

    def test_invalid_delay_env_fallback(self):
        """Invalid OTEL_BSP_SCHEDULE_DELAY → uses default 5000."""
        env = {"OTEL_BSP_SCHEDULE_DELAY": ""}
        with patch.dict(os.environ, env, clear=True):
            config = load_config()
        assert config.schedule_delay_millis == 5000
