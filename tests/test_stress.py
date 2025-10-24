"""Stress tests exercising high-load scenarios for ARES components."""

from __future__ import annotations

import pytest


@pytest.mark.stress
def test_arithmetic_resonance_large_steps(arithmetic_plugin) -> None:
    """Large parameter sweeps should complete without exhausting memory."""

    params = {"steps": 120, "N": 197, "Pmax": 97, "sigma": 0.65, "t": 10.0}
    result = arithmetic_plugin.run("stress", params, {})
    assert len(result.data["probs"]) == 120


@pytest.mark.stress
def test_task_queue_handles_concurrent_load(solver_engine, arithmetic_params) -> None:
    """Submitting multiple tasks concurrently should not deadlock."""

    if "arithmetic_resonance" not in solver_engine.registry:
        pytest.skip("arithmetic_resonance plugin not available in this configuration")
    handles = [
        solver_engine.submit(
            "arithmetic_resonance",
            f"stress-{index}",
            dict(arithmetic_params, steps=24 + index * 2, sigma=0.45 + index * 0.05),
        )
        for index in range(3)
    ]
    for handle in handles:
        assert handle is not None
        result = handle.result(timeout=20.0)
        assert not result.error

    stats = solver_engine.task_stats()
    assert stats.get("running", 0) == 0
