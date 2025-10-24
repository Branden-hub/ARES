"""Tests for the arithmetic resonance plugin."""

import asyncio
from typing import Any, Dict

import numpy as np
import pytest

from ares.exceptions import ComputationError
from ares.plugins.arith_resonance import (
    ArithmeticResonanceParams,
    ArithmeticResonancePlugin,
)


def test_run_produces_normalized_spectrum_and_probabilities() -> None:
    """Ensure the plugin emits normalized spectral data and probabilities."""

    plugin = ArithmeticResonancePlugin()
    params = {"N": 11, "Pmax": 29, "steps": 12, "sigma": 0.4, "t": 3.0}

    result = plugin.run("", params, memory={})

    probs = np.array(result.data["probs"], dtype=float)
    spectral = np.array(result.data["spectral"], dtype=float)

    assert result.text.startswith("Arithmetic Resonance walk complete.")
    assert len(probs) == params["steps"]
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.isclose(spectral.sum(), 1.0, atol=1e-9)
    assert np.all(spectral >= 0.0)


def test_ui_builder_emits_expected_fields(mock_streamlit) -> None:
    """The Streamlit UI helper should populate all parameter fields."""

    plugin = ArithmeticResonancePlugin()
    fields = plugin.ui_params(mock_streamlit)

    assert set(fields.keys()) == {"N", "Pmax", "steps", "sigma", "t"}


def test_chunked_accelerated_walk_matches_python() -> None:
    """Numba-accelerated walk should match the Python baseline implementation."""

    plugin = ArithmeticResonancePlugin()
    model = ArithmeticResonanceParams.model_validate(
        {"N": 29, "Pmax": 23, "steps": 40, "sigma": 0.45, "t": 1.2}
    )
    primes = plugin._primes_for_walk(model.Pmax, model.N)
    coins, mul_idx, inv_idx = plugin._prepare_walk_assets(model, primes)
    start_index = 1 % model.N

    amps_py, probs_py = plugin._walk_python(coins, mul_idx, inv_idx, model.steps, start_index, None)
    amps_acc, probs_acc = plugin._walk_accelerated(
        coins, mul_idx, inv_idx, model.steps, start_index, None
    )

    assert np.allclose(amps_py, amps_acc)
    assert np.allclose(probs_py, probs_acc)
    assert plugin._chunk_size(8) == 8
    assert plugin._chunk_size(64) == 32


def test_adaptive_precision_adjusts_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adaptive precision feedback should shrink the requested step count."""

    plugin = ArithmeticResonancePlugin()
    model = ArithmeticResonanceParams.model_validate(
        {"N": 101, "Pmax": 43, "steps": 30, "sigma": 0.5, "t": 4.0}
    )

    class DummyMonitor:
        def adaptive_precision(self, plugin_key: str, requested: int) -> int:  # noqa: D401
            return max(1, requested // 3)

    original_monitor = plugin.performance_monitor
    plugin.performance_monitor = DummyMonitor()  # type: ignore[assignment]
    adapted, requested = plugin._adapt_model(model)
    plugin.performance_monitor = original_monitor

    assert requested == 30
    assert adapted.steps == 10


def test_profile_optimizations_recorded_once() -> None:
    """Profiling should store a comparison and avoid re-running on subsequent calls."""

    plugin = ArithmeticResonancePlugin()
    monitor = plugin.performance_monitor
    comparison = monitor.comparison_for(plugin.plugin_key)
    assert comparison is not None

    plugin._profile_optimizations()
    assert monitor.comparison_for(plugin.plugin_key) == comparison


def test_cached_execution_and_clone_integrity(arithmetic_params: Dict[str, int]) -> None:
    """Repeated runs should return cloned results without shared state."""

    plugin = ArithmeticResonancePlugin()
    first = plugin.run("cache", arithmetic_params, {})
    first.data["probs"][0] = 999  # mutate clone
    second = plugin.run("cache", arithmetic_params, {})
    assert second.data["probs"][0] != 999


def test_run_async_matches_sync_output(arithmetic_params: Dict[str, int]) -> None:
    """The async execution helper should mirror synchronous results."""

    plugin = ArithmeticResonancePlugin()
    sync = plugin.run("", arithmetic_params, {})
    async_result = asyncio.run(plugin.run_async("", arithmetic_params, {}))
    assert async_result.data == sync.data


def test_parse_params_returns_existing_model() -> None:
    """Providing a validated parameter model should bypass re-validation."""

    plugin = ArithmeticResonancePlugin()
    model = ArithmeticResonanceParams()
    parsed = plugin._parse_params(model)
    assert parsed is model


def test_execute_with_cache_updates_reporter() -> None:
    """Cache hits should notify the reporter with a completion message."""

    plugin = ArithmeticResonancePlugin()
    model = ArithmeticResonanceParams.model_validate({"N": 11, "Pmax": 29, "steps": 4, "sigma": 0.4, "t": 1.0})
    plugin.cache.clear()
    plugin.cache.set(plugin._cache_key(model), plugin.run("seed", model.model_dump(), {}))

    updates: list[tuple[float, str]] = []

    class Reporter:
        def update(self, percent: float, *, message: str, eta_seconds: float | None = None) -> None:
            updates.append((percent, message))

        def raise_if_cancelled(self) -> None:  # pragma: no cover - no cancellation in test
            return

        def stream(self, _payload: Dict[str, Any]) -> None:  # pragma: no cover - not needed
            return

    plugin._execute_with_cache(model, reporter=Reporter())
    assert any(msg == "Loaded cached result" for _, msg in updates)


def test_primes_for_walk_raises_when_empty() -> None:
    """An empty prime set should raise a computation error."""

    plugin = ArithmeticResonancePlugin()
    with pytest.raises(ComputationError):
        plugin._primes_for_walk(2, 2)


def test_run_reports_adaptive_precision() -> None:
    """When adaptive precision reduces steps the result text should mention it."""

    plugin = ArithmeticResonancePlugin()

    class DummyMonitor:
        def adaptive_precision(self, _key: str, requested: int) -> int:
            return max(1, requested // 2)

    plugin.performance_monitor = DummyMonitor()  # type: ignore[assignment]
    params = {"steps": 8, "N": 11, "Pmax": 29, "sigma": 0.5, "t": 3.0}
    result = plugin.run("", params, {})
    assert "Adaptive precision reduced steps" in result.text
