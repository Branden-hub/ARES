"""Integration tests executing complete plugin pipelines through the engine."""

from __future__ import annotations

import numpy as np
import pytest

from ares.core import Result


@pytest.mark.integration
def test_arithmetic_to_physics_pipeline(
    solver_engine, arithmetic_params, physics_params
) -> None:
    """Arithmetic resonance output should seamlessly feed into Physics Bridge."""

    ar_result = solver_engine.route("arithmetic_resonance", "integration", arithmetic_params)
    assert isinstance(ar_result, Result)
    assert not ar_result.error
    assert "probs" in ar_result.data and "spectral" in ar_result.data

    bridge_params = dict(physics_params)
    bridge_params["pasted"] = ar_result.data["probs"]
    bridge_result = solver_engine.route("physics_bridge", "integration", bridge_params)

    assert isinstance(bridge_result, Result)
    assert not bridge_result.error
    assert bridge_result.data["series"]
    assert len(bridge_result.data["series"]) == physics_params["steps"]
    assert np.isfinite(float(bridge_result.data["distance"]))


@pytest.mark.integration
def test_symbolic_pipeline_roundtrip(symbolic_plugin, solver_engine, symbolic_expression) -> None:
    """Symbolic plugin derivatives should resolve consistently across the engine."""

    result = solver_engine.route(
        "symbolic_math",
        "Differentiate expression",
        {"expression": symbolic_expression, "variable": "x", "order": 2},
    )
    assert isinstance(result, Result)
    assert not result.error
    assert "latex" in result.data
    assert result.data["latex"] == "0"
