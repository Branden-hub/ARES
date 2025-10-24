"""Advanced coverage for cache management primitives."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from ares.cache import CacheManager, resolve_cache_config


def test_file_backend_persistence(tmp_path: Path) -> None:
    """File-backed caches should persist across manager instances."""

    cache_dir = tmp_path / "cache"
    manager = CacheManager("test", backend="file", backend_options={"path": cache_dir})
    key = manager.generate_key("plugin", {"x": 1})
    manager.set(key, {"value": 42})
    assert manager.get(key) == {"value": 42}

    # Instantiate a new manager to ensure entries are rehydrated from disk.
    manager2 = CacheManager("test", backend="file", backend_options={"path": cache_dir})
    assert manager2.get(key) == {"value": 42}
    manager2.invalidate(key)
    assert manager2.get(key) is None


def test_cache_ttl_and_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    """TTL should expire entries and enforce max entry eviction."""

    manager = CacheManager("ttl", backend="memory", ttl=0.5, max_entries=1)
    key1 = manager.generate_key("ttl", {"a": 1})
    key2 = manager.generate_key("ttl", {"a": 2})
    manager.set(key1, 10)

    # Advance time beyond the TTL window.
    base = time.time()
    monkeypatch.setattr(time, "time", lambda: base + 1.0)
    assert manager.get(key1) is None

    manager.set(key1, 20)
    manager.set(key2, 30)
    stats = manager.stats()
    assert stats["entries"] == 1
    assert stats["evictions"] >= 1


def test_cache_warm_and_decorator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Warmers and decorators should reuse cached computations."""

    manager = CacheManager("warm", backend="memory")
    calls: list[Any] = []

    @manager.decorator("warm", param_extractor=lambda value: {"value": value})
    def compute(value: int) -> int:
        calls.append(value)
        return value * 2

    assert compute(3) == 6
    assert compute(3) == 6
    assert calls == [3]

    warmed = manager.warm("warm", [{"value": 4}], lambda params: params["value"] * 2)
    assert warmed == 1


def test_resolve_cache_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables should override default cache configuration."""

    monkeypatch.setenv("ARES_CACHE_BACKEND", "file")
    monkeypatch.setenv("ARES_CACHE_TTL", "5")
    monkeypatch.setenv("ARES_CACHE_MAX_ENTRIES", "10")
    monkeypatch.setenv("ARES_CACHE_PATH", "/tmp/ares-cache")
    config = resolve_cache_config("demo", {"backend": "memory", "ttl": None})
    assert config["backend"] == "file"
    assert config["ttl"] == 5.0
    assert config["max_entries"] == 10
    assert config["backend_options"]["path"] == "/tmp/ares-cache"
