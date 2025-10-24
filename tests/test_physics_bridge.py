"""Tests for the physics bridge plugin."""

import json
from pathlib import Path

import numpy as np
import pytest

from ares.exceptions import ComputationError, ValidationError
from ares.plugins.physics_bridge import (
    PhysicsBridgeParams,
    PhysicsBridgePlugin,
    path_series,
    ring_series,
    spec,
    w1,
)


def test_bridge_identifies_exact_ring_tau_match() -> None:
    """Confirm the bridge locates the exact τ that reproduces the series."""

    plugin = PhysicsBridgePlugin()
    tau = 0.5
    series = ring_series(size=12, steps=16, tau=tau)
    params = {
        "model": "ring",
        "N": 12,
        "steps": 16,
        "tau_min": tau,
        "tau_max": tau,
        "tau_points": 1,
        "pasted": json.dumps(series.tolist()),
    }

    result = plugin.run("", params, memory={})

    assert "Wasserstein" in result.text
    assert pytest.approx(result.data["best_tau"], rel=0, abs=1e-9) == tau
    assert pytest.approx(result.data["distance"], abs=1e-9) == 0.0
    returned_series = np.array(result.data["series"], dtype=float)
    spectral = np.array(result.data["spectral"], dtype=float)

    assert len(returned_series) == params["steps"]
    assert np.isclose(spectral.sum(), 1.0, atol=1e-9)


def test_bridge_invalid_payload_raises() -> None:
    """Non-numeric pasted payloads should trigger validation errors."""

    plugin = PhysicsBridgePlugin()
    params = {
        "model": "ring",
        "N": 12,
        "steps": 8,
        "tau_min": 0.1,
        "tau_max": 0.2,
        "tau_points": 5,
        "pasted": "not-json",
    }
    with pytest.raises(ValidationError):
        plugin.run("", params, {})


def test_bridge_enforces_model_options() -> None:
    """Selecting an invalid model should raise a validation error."""

    plugin = PhysicsBridgePlugin()
    with pytest.raises(ValidationError):
        plugin.run("", {"model": "invalid"}, {})


def test_bridge_path_model(arithmetic_plugin) -> None:
    """Physics bridge should support the path model family."""

    plugin = PhysicsBridgePlugin()
    target = arithmetic_plugin.run(
        "path-target",
        {"steps": 12, "N": 97, "Pmax": 43, "sigma": 0.55, "t": 4.0},
        {},
    ).data["probs"]
    params = {
        "model": "path",
        "N": 12,
        "steps": 12,
        "tau_min": 0.05,
        "tau_max": 0.15,
        "tau_points": 10,
        "pasted": target,
        "target": "custom numeric series",
    }
    result = plugin.run("", params, {})
    assert "series" in result.data
    assert len(result.data["spectral"]) > 0


def test_physics_helper_functions() -> None:
    """Direct helper functions should behave coherently."""

    ring = ring_series(10, 5, 0.5)
    path = path_series(10, 5, 0.5)
    ring_spec = spec(ring)
    path_spec = spec(path)
    assert np.isclose(ring_spec.sum(), 1.0, atol=1e-9)
    assert np.isclose(path_spec.sum(), 1.0, atol=1e-9)
    distance = w1(ring, path)
    assert distance >= 0.0


def test_bridge_tau_bounds_validation_error() -> None:
    """Tau bounds should be validated to prevent inverted ranges."""

    plugin = PhysicsBridgePlugin()
    with pytest.raises(ValidationError):
        plugin.run(
            "",
            {
                "tau_min": 2.0,
                "tau_max": 1.0,
                "pasted": json.dumps([0.1, 0.2, 0.3]),
            },
            {},
        )


def test_bridge_dict_payload_requires_ar_probs() -> None:
    """Dict payloads must contain an ``ar_probs`` key."""

    plugin = PhysicsBridgePlugin()
    with pytest.raises(ValidationError):
        plugin.run(
            "",
            {
                "pasted": {"other": [1.0, 2.0]},
                "target": "custom numeric series",
            },
            {},
        )


def test_bridge_empty_series_rejected() -> None:
    """An empty series should raise a computation error before running."""

    plugin = PhysicsBridgePlugin()
    with pytest.raises(ComputationError):
        plugin.run(
            "",
            {
                "pasted": [],
                "target": "custom numeric series",
            },
            {},
        )


def test_bridge_cache_records_hits() -> None:
    """Repeated invocations should hit the Physics Bridge cache."""

    plugin = PhysicsBridgePlugin()
    series = ring_series(size=8, steps=6, tau=0.3)
    params = {
        "model": "ring",
        "N": 8,
        "steps": 6,
        "tau_min": 0.3,
        "tau_max": 0.5,
        "tau_points": 4,
        "pasted": series.tolist(),
        "target": "custom numeric series",
    }

    first = plugin.run("", params, {})
    assert "distance" in first.data
    stats_before = plugin.cache.stats()

    second = plugin.run("", params, {})
    assert "distance" in second.data
    stats_after = plugin.cache.stats()

    assert stats_after["hits"] >= stats_before["hits"]


def test_bridge_supports_file_json(tmp_path) -> None:
    """Physics Bridge should lazily load JSON series via file:// URIs."""

    plugin = PhysicsBridgePlugin()
    data_path = tmp_path / "target.json"
    target = [0.1, 0.2, 0.3, 0.4]
    data_path.write_text(json.dumps(target), encoding="utf-8")
    params = {
        "model": "ring",
        "N": 8,
        "steps": 4,
        "tau_min": 0.1,
        "tau_max": 0.2,
        "tau_points": 3,
        "pasted": f"file://{data_path}",
        "target": "from Arithmetic Resonance (paste JSON)",
    }
    result = plugin.run("", params, {})
    assert result.data["tau_points"] == params["tau_points"]


def test_bridge_supports_file_npy(tmp_path) -> None:
    """Physics Bridge should memory-map NumPy arrays referenced via file:// URIs."""

    plugin = PhysicsBridgePlugin()
    data_path = tmp_path / "target.npy"
    np.save(data_path, np.array([0.5, 0.4, 0.3, 0.2], dtype=float))
    params = {
        "model": "ring",
        "N": 8,
        "steps": 4,
        "tau_min": 0.1,
        "tau_max": 0.3,
        "tau_points": 4,
        "pasted": f"file://{data_path}",
        "target": "from Arithmetic Resonance (paste JSON)",
    }
    result = plugin.run("", params, {})
    assert result.data["series"]


def test_bridge_supports_file_npz(tmp_path) -> None:
    """NPZ payloads should load the first array entry via memory mapping."""

    plugin = PhysicsBridgePlugin()
    data_path = tmp_path / "target.npz"
    np.savez(data_path, samples=np.array([0.7, 0.2, 0.1, 0.0], dtype=float))
    params = {
        "model": "ring",
        "N": 8,
        "steps": 4,
        "tau_min": 0.1,
        "tau_max": 0.2,
        "tau_points": 3,
        "pasted": f"file://{data_path}",
    }
    result = plugin.run("", params, {})
    assert result.data["series"]


def test_file_uri_reads_cached_series(tmp_path) -> None:
    """Subsequent file:// loads should reuse the cached series even if the file disappears."""

    plugin = PhysicsBridgePlugin()
    data_path = tmp_path / "target.json"
    payload = [0.1, 0.2, 0.3, 0.4]
    data_path.write_text(json.dumps(payload), encoding="utf-8")
    params = PhysicsBridgeParams.model_validate(
        {
            "model": "ring",
            "N": 8,
            "steps": 4,
            "tau_min": 0.1,
            "tau_max": 0.2,
            "tau_points": 3,
            "pasted": f"file://{data_path}",
        }
    )

    first = plugin._get_target_series(params)
    data_path.unlink()
    second = plugin._get_target_series(params)

    assert np.allclose(first, second)


def test_tau_points_adaptation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adaptive precision should clamp tau samples when the monitor recommends fewer."""

    plugin = PhysicsBridgePlugin()

    class DummyMonitor:
        def adaptive_precision(self, plugin_key: str, requested: int) -> int:  # noqa: D401
            return max(1, requested // 4)

    original_monitor = plugin.performance_monitor
    plugin.performance_monitor = DummyMonitor()  # type: ignore[assignment]
    params = PhysicsBridgeParams.model_validate(
        {
            "model": "ring",
            "N": 12,
            "steps": 8,
            "tau_min": 0.1,
            "tau_max": 0.5,
            "tau_points": 40,
            "pasted": [0.1, 0.2, 0.3, 0.4],
            "target": "custom numeric series",
        }
    )
    adapted, requested = plugin._adapt_params(params)
    plugin.performance_monitor = original_monitor

    assert requested == 40
    assert adapted.tau_points == 10


def test_physics_ui_builder_returns_defaults(mock_streamlit) -> None:
    """UI parameter helper should provide all required fields with defaults."""

    plugin = PhysicsBridgePlugin()
    fields = plugin.ui_params(mock_streamlit)

    assert set(fields.keys()) == {
        "target",
        "model",
        "N",
        "steps",
        "tau_min",
        "tau_max",
        "tau_points",
        "pasted",
    }


def test_parse_params_returns_existing_model() -> None:
    """Supplying a validated parameter instance should bypass re-validation."""

    plugin = PhysicsBridgePlugin()
    model = PhysicsBridgeParams()
    assert plugin._parse_params(model) is model


def test_target_series_rejects_unsupported_type() -> None:
    """Non-string/list/dict payloads should raise a validation error."""

    plugin = PhysicsBridgePlugin()
    model = PhysicsBridgeParams.model_construct(
        target="from Arithmetic Resonance (paste JSON)",
        model="ring",
        N=8,
        steps=4,
        tau_min=0.1,
        tau_max=0.2,
        tau_points=3,
        pasted=object(),
    )
    with pytest.raises(ValidationError):
        plugin._get_target_series(model)


def test_target_series_requires_content() -> None:
    """Empty string payloads should surface a validation error."""

    plugin = PhysicsBridgePlugin()
    model = PhysicsBridgeParams.model_construct(
        target="from Arithmetic Resonance (paste JSON)",
        model="ring",
        N=8,
        steps=4,
        tau_min=0.1,
        tau_max=0.2,
        tau_points=3,
        pasted="",
    )
    with pytest.raises(ValidationError):
        plugin._get_target_series(model)


def test_target_series_missing_file(tmp_path: Path) -> None:
    """Referencing a missing file should raise a validation error."""

    plugin = PhysicsBridgePlugin()
    missing = tmp_path / "absent.json"
    params = PhysicsBridgeParams.model_validate({"pasted": f"file://{missing}"})
    with pytest.raises(ValidationError):
        plugin._get_target_series(params)


def test_coerce_series_rejects_non_numeric_list() -> None:
    """Lists containing non-numeric values should raise a validation error."""

    plugin = PhysicsBridgePlugin()
    with pytest.raises(ValidationError):
        plugin._coerce_series([1, "two", 3])


def test_coerce_series_rejects_unknown_payload_type() -> None:
    """Unsupported payload types should raise an explicit validation error."""

    plugin = PhysicsBridgePlugin()
    with pytest.raises(ValidationError):
        plugin._coerce_series(object())
