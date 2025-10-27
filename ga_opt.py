
import numpy as np

def evolve_params(score_fn, init_vec, bounds, steps=50, pop=16, elite=4, sigma=0.2, seed=123):
    """
    Minimal evolution strategy on a real vector.
    - score_fn(vec) -> higher is better
    - bounds: list of (lo, hi) or None for each dim
    """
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
            # clip to bounds
            for i, b in enumerate(bounds):
                if b is None: continue
                lo, hi = b
                v[i] = max(lo, min(hi, v[i]))
            s = score_fn(v)
            cand.append((s, v))
        cand.sort(key=lambda x: -x[0])
        elites = np.array([v for s, v in cand[:elite]])
        mean = elites.mean(axis=0)
        if cand[0][0] > best_score:
            best_score, best_vec = cand[0][0], cand[0][1].copy()
    return best_vec, best_score
