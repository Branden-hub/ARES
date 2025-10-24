"""API contract tests verifying interoperability between plugins."""

from __future__ import annotations

import pytest

from ares.core import Result


@pytest.mark.contract
def test_arithmetic_result_contract(arithmetic_plugin, arithmetic_params) -> None:
    """Arithmetic Resonance should emit probability and spectral arrays."""

    result = arithmetic_plugin.run("contract", arithmetic_params, {})
    assert isinstance(result, Result)
    assert sorted(result.data.keys()) == ["probs", "spectral"]
    assert isinstance(result.data["probs"], list)
    assert isinstance(result.data["spectral"], list)


@pytest.mark.contract
def test_physics_accepts_arithmetic_output(arithmetic_plugin, physics_plugin, physics_params) -> None:
    """Physics Bridge must accept arithmetic probabilities without additional transforms."""

    ar_result = arithmetic_plugin.run("physics-contract", physics_params | {"Pmax": 43, "sigma": 0.55, "t": 5.0}, {})
    params = dict(physics_params)
    params["pasted"] = ar_result.data["probs"]
    bridge = physics_plugin.run("contract", params, {})

    assert isinstance(bridge, Result)
    assert {"best_tau", "distance", "series", "spectral"} <= bridge.data.keys()
    assert len(bridge.data["series"]) == physics_params["steps"]


@pytest.mark.contract
def test_solver_reports_plugin_metadata(solver_engine) -> None:
    """The plugin registry metadata should expose domains and purposes."""

    available = solver_engine.available()
    assert "arithmetic_resonance" in available
    domain, purposes = available["arithmetic_resonance"]
    assert domain
    assert purposes
