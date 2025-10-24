"""Additional coverage for solver engine and persistence helpers."""

from __future__ import annotations

import pytest

from ares.core import load_memory, load_skills, save_memory


def test_engine_route_unknown_plugin(solver_engine) -> None:
    """Routing an unknown plugin should yield a friendly error."""

    result = solver_engine.route("missing_plugin", "text", {})
    assert result.error
    assert "Unknown plugin" in result.text


def test_engine_validation_error_path(solver_engine) -> None:
    """Invalid arithmetic parameters should trigger validation handling."""

    result = solver_engine.route(
        "arithmetic_resonance",
        "invalid",
        {"N": 12, "Pmax": 5, "steps": 8, "sigma": 0.5, "t": 2.0},
    )
    assert result.error
    assert "prime" in (result.text + (result.suggestion or "")).lower()


def test_engine_unexpected_exception(monkeypatch: pytest.MonkeyPatch, solver_engine, arithmetic_params) -> None:
    """Unhandled plugin exceptions should be converted into structured results."""

    plugin = solver_engine.registry["arithmetic_resonance"]

    async def failing_run_async(user_text, params, memory, reporter):
        raise RuntimeError("boom")

    monkeypatch.setattr(plugin, "run_async", failing_run_async)
    result = solver_engine.route("arithmetic_resonance", "boom", arithmetic_params)
    assert result.error
    assert "Unexpected" in result.text
    assert "error_id" in result.data


def test_teach_skill_and_health_reporting(solver_engine) -> None:
    """Teaching a new skill should persist and reflect in health checks."""

    response = solver_engine.teach_skill("demo_skill", {"steps": []})
    assert response["saved"]
    skills = load_skills()
    assert "demo_skill" in skills["skills"]
    health = solver_engine.registry["custom_skill"].health_check()
    assert health["skill_count"] >= 1


def test_memory_round_trip() -> None:
    """Memory persistence helpers should round-trip arbitrary payloads."""

    payload = {"history": ["a"], "runs": [1]}
    save_memory(payload)
    assert load_memory() == payload
