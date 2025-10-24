"""Tests covering the caching infrastructure and plugin integration."""

from __future__ import annotations

from typing import Dict

import numpy as np

from ares.core import SolverEngine
from ares.plugins.arith_resonance import ArithmeticResonancePlugin


def _make_memory() -> Dict[str, object]:
    return {"history": [], "runs": []}


def test_arithmetic_resonance_uses_cache() -> None:
    """Repeated runs should hit the Arithmetic Resonance cache."""

    plugin = ArithmeticResonancePlugin()
    params = {"N": 101, "Pmax": 29, "steps": 12, "sigma": 0.45, "t": 6.0}
    first = plugin.run("cache-check", params, _make_memory())
    second = plugin.run("cache-check", params, _make_memory())
    assert first is not second
    assert np.allclose(first.data["probs"], second.data["probs"])  # type: ignore[index]
    stats = plugin.cache.stats()
    assert stats["hits"] >= 1
    assert stats["entries"] >= 1
    plugin.cache.clear()


def test_engine_cache_introspection_and_clear(monkeypatch) -> None:
    """SolverEngine should surface cache stats and allow clearing them."""

    engine = SolverEngine()
    stats_before = engine.cache_stats()
    assert "arithmetic_resonance" in stats_before
    walk_stats = stats_before["arithmetic_resonance"]["walk"]
    assert walk_stats["entries"] >= 1  # warmed during plugin initialisation
    engine.clear_cache("arithmetic_resonance")
    stats_after = engine.cache_stats()["arithmetic_resonance"]["walk"]
    assert stats_after["entries"] == 0
    plugin = engine.registry["arithmetic_resonance"]
    plugin.cache.warm(plugin.plugin_key, plugin._warm_parameter_sets(), plugin._compute_result)  # type: ignore[attr-defined]
