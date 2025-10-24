
"""Simple evolution strategy utility used by some plugins."""

from typing import Callable, Optional, Sequence, Tuple

import numpy as np


def evolve_params(
    score_fn: Callable[[np.ndarray], float],
    init_vec: Sequence[float],
    bounds: Sequence[Optional[Tuple[float, float]]],
    steps: int = 50,
    pop: int = 16,
    elite: int = 4,
    sigma: float = 0.2,
    seed: int = 123,
) -> Tuple[np.ndarray, float]:
    """Run a minimal evolution strategy on a real-valued parameter vector."""

    rng = np.random.default_rng(seed)
    dim = len(init_vec)
    best_vec = np.array(init_vec, dtype=float)
    best_score = score_fn(best_vec)
    mean = best_vec.copy()

    for _ in range(steps):
        cand = []
        for _ in range(pop):
            z = rng.normal(size=dim)
            v = mean + sigma * z
            # Clip to parameter bounds when provided to keep search feasible.
            for i, bound in enumerate(bounds):
                if bound is None:
                    continue
                lo, hi = bound
                v[i] = max(lo, min(hi, v[i]))
            score = score_fn(v)
            cand.append((score, v))
        cand.sort(key=lambda x: -x[0])
        elites = np.array([vec for score, vec in cand[:elite]])
        mean = elites.mean(axis=0)
        if cand[0][0] > best_score:
            best_score, best_vec = cand[0][0], cand[0][1].copy()
    return best_vec, best_score
