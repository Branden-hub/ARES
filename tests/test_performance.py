"""Performance benchmarks guarding against regressions in compute-heavy plugins."""

from __future__ import annotations

import pytest


@pytest.mark.performance
def test_arithmetic_resonance_benchmark(benchmark, arithmetic_plugin, arithmetic_params) -> None:
    """Benchmark the arithmetic resonance run loop to detect regressions."""

    def _run() -> object:
        return arithmetic_plugin.run("benchmark", arithmetic_params, {})

    result = benchmark(_run)
    assert result.data["probs"]


@pytest.mark.performance
def test_physics_bridge_benchmark(
    benchmark, physics_plugin, arithmetic_plugin, physics_params
) -> None:
    """Benchmark the physics bridge solver using arithmetic output as input."""

    warm = arithmetic_plugin.run("perf-target", physics_params | {"Pmax": 43, "sigma": 0.5, "t": 4.0}, {})
    params = dict(physics_params)
    params["pasted"] = warm.data["probs"]

    def _run() -> object:
        return physics_plugin.run("benchmark", params, {})

    result = benchmark(_run)
    assert result.data["series"]


def test_performance_monitor_comparison() -> None:
    """Performance monitor should track snapshots and expose comparisons."""

    from ares.performance import PerformanceLimits, PerformanceMonitor

    monitor = PerformanceMonitor(PerformanceLimits(history=4))
    with monitor.track("demo", {"mode": "baseline"}, label="baseline") as tracker:
        pass
    baseline = tracker.snapshot
    with monitor.track("demo", {"mode": "optimised"}, label="optimised") as tracker_opt:
        pass
    optimised = tracker_opt.snapshot
    assert baseline is not None and optimised is not None
    monitor.record_comparison("demo", baseline, optimised)
    summary = monitor.summary()
    assert summary["runs"] >= 2
    comparison = monitor.comparison_for("demo")
    assert comparison is not None
    assert "baseline_duration" in comparison
