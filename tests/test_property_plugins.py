"""Property-based tests for numerical plugin stability."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, strategies as st

PRIME_RING_VALUES = [
    53,
    59,
    61,
    67,
    71,
    73,
    79,
    83,
    89,
    97,
    101,
    103,
    107,
]


@pytest.mark.property
@given(
    steps=st.integers(min_value=8, max_value=48),
    sigma=st.floats(
        min_value=0.1,
        max_value=0.9,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ),
    t=st.floats(
        min_value=0.1,
        max_value=20.0,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ),
    ring=st.sampled_from(PRIME_RING_VALUES),
    prime_cap=st.sampled_from([13, 17, 19, 23, 29, 31, 37, 41, 43]),
)
def test_arithmetic_resonance_distribution_properties(
    arithmetic_plugin, steps: int, sigma: float, t: float, ring: int, prime_cap: int
) -> None:
    """The arithmetic resonance walk should emit normalized, finite distributions."""

    params = {"steps": steps, "sigma": sigma, "t": t, "N": ring, "Pmax": min(prime_cap, ring - 2)}
    result = arithmetic_plugin.run("property", params, {})
    probs = np.asarray(result.data["probs"], dtype=float)
    spectral = np.asarray(result.data["spectral"], dtype=float)

    assert probs.shape == (steps,)
    assert np.isfinite(probs).all()
    total_prob = probs.sum()
    assert total_prob > 0.0
    assert (probs >= 0).all()

    assert spectral.ndim == 1
    assert np.isfinite(spectral).all()
    total_spec = spectral.sum()
    assert total_spec > 0.0


@pytest.mark.property
@given(
    tau_min=st.floats(
        min_value=0.05,
        max_value=0.5,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ),
    tau_span=st.floats(
        min_value=0.1,
        max_value=1.0,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
    ),
    steps=st.integers(min_value=8, max_value=32),
    tau_points=st.integers(min_value=8, max_value=64),
)
def test_physics_bridge_wasserstein_bounds(
    arithmetic_plugin,
    physics_plugin,
    tau_min: float,
    tau_span: float,
    steps: int,
    tau_points: int,
) -> None:
    """The bridge search should maintain non-negative Wasserstein distance within range."""

    tau_max = tau_min + tau_span
    target = arithmetic_plugin.run(
        "bridge-target",
        {"steps": steps, "N": 97, "Pmax": 43, "sigma": 0.5, "t": 6.0},
        {},
    ).data["probs"]
    params = {
        "target": "custom numeric series",
        "model": "ring",
        "N": 97,
        "steps": steps,
        "tau_min": tau_min,
        "tau_max": tau_max,
        "tau_points": tau_points,
        "pasted": target,
    }
    result = physics_plugin.run("bridge", params, {})

    assert result.data["distance"] >= 0.0
    assert tau_min - 1e-9 <= result.data["best_tau"] <= tau_max + 1e-9
    assert len(result.data["series"]) == steps
