"""Tests covering automatic plugin discovery and registry behavior."""

import importlib
import sys
from pathlib import Path

import pytest

from ares.plugin_system import discover_plugins, plugin_registry


def _purge_modules(prefix: str) -> None:
    """Remove modules beginning with ``prefix`` from ``sys.modules``."""

    for name in list(sys.modules):
        if name.startswith(prefix):
            sys.modules.pop(name, None)


@pytest.mark.serial
def test_discovery_lists_builtin_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure discovery imports all bundled plugins when enabled."""

    monkeypatch.delenv("ARES_DISABLE_PLUGINS", raising=False)
    registry = discover_plugins()
    keys = set(registry.active_plugins().keys())
    assert {"arithmetic_resonance", "physics_bridge", "symbolic_math", "custom_skill"}.issubset(keys)
    meta = registry.available_metadata()["arithmetic_resonance"]
    assert meta["domain"]
    assert meta["purposes"]


@pytest.mark.serial
def test_discovery_recovers_after_plugin_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Moving a plugin out of the package removes it until the file returns."""

    monkeypatch.delenv("ARES_DISABLE_PLUGINS", raising=False)
    registry = discover_plugins()
    assert "symbolic_math" in registry.active_plugins()

    plugins_pkg = importlib.import_module("ares.plugins")
    plugins_path = Path(list(plugins_pkg.__path__)[0])
    target = plugins_path / "symbolic_math.py"
    backup = tmp_path / "symbolic_math.py"
    if backup.exists():
        backup.unlink()
    target.rename(backup)
    try:
        plugin_registry.clear(include_classes=True)
        _purge_modules("ares.plugins.arith_resonance")
        _purge_modules("ares.plugins.physics_bridge")
        _purge_modules("ares.plugins.symbolic_math")
        _purge_modules("ares.plugins.custom_skill")
        importlib.invalidate_caches()
        registry = discover_plugins()
        assert "symbolic_math" not in registry.active_plugins()
    finally:
        backup.rename(target)
        plugin_registry.clear(include_classes=True)
        _purge_modules("ares.plugins.arith_resonance")
        _purge_modules("ares.plugins.physics_bridge")
        _purge_modules("ares.plugins.symbolic_math")
        _purge_modules("ares.plugins.custom_skill")
        importlib.invalidate_caches()
        registry = discover_plugins()
        assert "symbolic_math" in registry.active_plugins()


def test_discovery_respects_disable_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variable should disable selected plugins."""

    monkeypatch.setenv("ARES_DISABLE_PLUGINS", "custom_skill,physics_bridge")
    registry = discover_plugins()
    active = registry.active_plugins()
    assert "custom_skill" not in active
    assert "physics_bridge" not in active
