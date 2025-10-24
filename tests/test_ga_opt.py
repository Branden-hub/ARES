"""Tests covering the evolutionary optimisation helper."""

from __future__ import annotations

import numpy as np

from ares.ga_opt import evolve_params


def test_evolve_params_converges_to_optimum() -> None:
    """The optimizer should approach the maximum of a simple parabola."""

    def score(vec: np.ndarray) -> float:
        return -np.sum((vec - 2.0) ** 2)

    best, score_val = evolve_params(score, init_vec=[0.0, 0.0], bounds=[(-5, 5), (-5, 5)], steps=10, pop=8, elite=2)
    assert np.allclose(best, [2.0, 2.0], atol=0.5)
    assert score_val > -1.0
