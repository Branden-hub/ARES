"""Tests for the ARES configuration management system."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import pytest
import yaml

from ares import configuration as config_module
from ares.cache import resolve_cache_config
from ares.configuration import ConfigManager
from ares.core import SolverEngine


def _write_yaml(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


@pytest.fixture()
def config_paths(tmp_path: Path) -> Dict[str, Path]:
    defaults = {
        "version": 1,
        "defaults": {"plugin": "arithmetic_resonance", "debug": False},
        "ui": {"theme": "plotly", "layout": "wide", "color_palette": ["#111", "#222"]},
        "logging": {"level": "INFO", "path": str(tmp_path / "logs/ares.log")},
        "cache": {"backend": "memory", "ttl": 1200},
        "plugins": {"arithmetic_resonance": {"enabled": True}},
        "presets": {
            "research": {"logging": {"level": "INFO"}},
            "teaching": {"logging": {"level": "WARNING"}, "defaults": {"debug": True}},
        },
        "security": {"sensitive_keys": ["token"], "mask": "***"},
    }
    default_path = tmp_path / "defaults.yaml"
    _write_yaml(default_path, defaults)
    user_path = tmp_path / "user.yaml"
    env_path = tmp_path / "env.yaml"
    return {"default": default_path, "user": user_path, "env": env_path}


def test_config_manager_merges_sources(monkeypatch: pytest.MonkeyPatch, config_paths: Dict[str, Path]) -> None:
    _write_yaml(
        config_paths["user"],
        {
            "logging": {"level": "DEBUG"},
            "plugins": {"arithmetic_resonance": {"enabled": False}},
        },
    )
    _write_yaml(config_paths["env"], {"logging": {"level": "WARNING"}})
    monkeypatch.setenv("ARES_CONFIG_PATH", str(config_paths["env"]))
    monkeypatch.setenv("ARES_LOG_LEVEL", "ERROR")

    manager = ConfigManager(default_path=config_paths["default"], user_path=config_paths["user"])

    assert manager.config.logging.level == "ERROR"
    assert not manager.config.plugins["arithmetic_resonance"].enabled


def test_runtime_update_does_not_persist(config_paths: Dict[str, Path]) -> None:
    manager = ConfigManager(default_path=config_paths["default"], user_path=config_paths["user"])
    runtime_path = config_paths["user"]
    assert not runtime_path.exists()

    manager.update(["ui", "theme"], "seaborn", persist=False)
    assert manager.config.ui.theme == "seaborn"
    assert not runtime_path.exists()


def test_apply_preset_updates_defaults(monkeypatch: pytest.MonkeyPatch, config_paths: Dict[str, Path]) -> None:
    manager = ConfigManager(default_path=config_paths["default"], user_path=config_paths["user"])
    manager.apply_preset("teaching", persist=False)
    assert manager.config.defaults.preset == "teaching"
    assert manager.config.logging.level == "WARNING"
    assert manager.config.defaults.debug is True


def test_resolve_cache_config_uses_configuration(
    monkeypatch: pytest.MonkeyPatch, config_paths: Dict[str, Path]
) -> None:
    manager = ConfigManager(default_path=config_paths["default"], user_path=config_paths["user"])
    monkeypatch.setattr(config_module, "_global_manager", manager, raising=False)
    config_module.get_config_manager()  # ensure singleton returns patched manager

    config = resolve_cache_config("arithmetic_resonance", {"backend": "memory", "ttl": 10})
    # Default cache backend is memory but TTL should reflect configuration (1200)
    assert config["ttl"] == 1200
    assert config["backend"] == "memory"


def test_solver_engine_reloads_on_plugin_disable(
    monkeypatch: pytest.MonkeyPatch, config_paths: Dict[str, Path]
) -> None:
    manager = ConfigManager(default_path=config_paths["default"], user_path=config_paths["user"])
    monkeypatch.setattr(config_module, "_global_manager", manager, raising=False)
    engine = SolverEngine()
    assert "arithmetic_resonance" in engine.registry

    manager.update(["plugins", "arithmetic_resonance", "enabled"], False, persist=False)
    assert "arithmetic_resonance" not in engine.registry


def test_secure_settings_redacted(monkeypatch: pytest.MonkeyPatch, config_paths: Dict[str, Path]) -> None:
    secure_config = {
        "logging": {"level": "INFO"},
        "plugins": {
            "arithmetic_resonance": {
                "secure": {
                    "token": {"value": "super-secret"},
                }
            }
        },
    }
    _write_yaml(config_paths["user"], secure_config)
    manager = ConfigManager(default_path=config_paths["default"], user_path=config_paths["user"])
    redacted = manager.resolved_secure_settings("arithmetic_resonance", redact=True)
    assert redacted["token"] == manager.config.security.mask
