
"""Arithmetic resonance quantum walk plugin implementation."""

import asyncio
import copy
import json
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from numba import njit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..cache import CacheManager, resolve_cache_config
from ..core import Result
from ..exceptions import ComputationError, ValidationError as ParamValidationError
from ..performance import get_performance_monitor
from ..plugin_system import Plugin, register_plugin
from ..task_manager import ProgressReporter

# Matplotlib use is deferred to Streamlit plot stage; figures created on demand


@njit(cache=True)
def _sieve_mask(limit: int) -> np.ndarray:  # pragma: no cover - executed in nopython mode
    """Return a boolean mask whose ``True`` entries correspond to primes."""

    if limit < 1:
        return np.zeros(limit + 1, dtype=np.uint8)
    sieve = np.ones(limit + 1, dtype=np.uint8)
    sieve[0] = 0
    if limit >= 1:
        sieve[1] = 0
    max_root = int(np.sqrt(limit))
    for prime in range(2, max_root + 1):
        if sieve[prime] == 1:
            start = prime * prime
            for composite in range(start, limit + 1, prime):
                sieve[composite] = 0
    return sieve


def sieve_primes(n: int) -> List[int]:
    """Return all prime numbers up to and including ``n`` using the JIT sieve."""

    if n < 2:
        return []
    mask = _sieve_mask(int(n))
    indices = np.nonzero(mask)[0]
    return [int(index) for index in indices]


def modular_inverse(a: int, mod: int) -> int:
    """Return the modular inverse of ``a`` modulo ``mod``."""

    return pow(a % mod, -1, mod)


def spectral_density(series: np.ndarray) -> np.ndarray:
    """Compute a normalized spectral density for the provided ``series``."""

    yf = np.fft.rfft(series.astype(np.float64))
    mag = np.abs(yf)
    mag = mag / max(1e-16, mag.sum())
    return mag


@njit(cache=True)
def _is_prime_numba(value: int) -> bool:  # pragma: no cover - executed in nopython mode
    """Return ``True`` when ``value`` is a prime number (Numba accelerated)."""

    if value < 2:
        return False
    if value == 2 or value == 3:
        return True
    if value % 2 == 0:
        return False
    limit = int(np.sqrt(value)) + 1
    for candidate in range(3, limit, 2):
        if value % candidate == 0:
            return False
    return True


def is_prime(value: int) -> bool:
    """Return ``True`` when ``value`` is a prime number."""

    return bool(_is_prime_numba(int(value)))


def _build_coins(primes: np.ndarray, sigma: float, t: float) -> np.ndarray:
    """Return the quantum coin matrices for ``primes``."""

    primes_float = primes.astype(np.float64)
    beta = 1.0 / (1.0 + np.power(primes_float, 2.0 * sigma))
    root = np.sqrt(np.clip(1.0 - beta, 0.0, 1.0))
    phases = t * np.log(primes_float)
    cos = np.cos(phases)
    sin = np.sin(phases)
    sqrt_beta = np.sqrt(beta)
    coins = np.empty((primes.shape[0], 2, 2), dtype=np.complex128)
    coins[:, 0, 0] = root
    coins[:, 1, 1] = root
    coins[:, 0, 1] = (cos + 1j * sin) * sqrt_beta
    coins[:, 1, 0] = -(cos - 1j * sin) * sqrt_beta
    return coins


@njit(cache=True)
def _walk_kernel_chunk(  # pragma: no cover - executed in nopython mode
    pos0: np.ndarray,
    pos1: np.ndarray,
    coins: np.ndarray,
    mul_idx: np.ndarray,
    inv_idx: np.ndarray,
    chunk_steps: int,
    start_index: int,
    scratch0: np.ndarray,
    scratch1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run ``chunk_steps`` iterations of the walk updating ``pos0`` and ``pos1`` in-place."""

    num_primes = coins.shape[0]
    size = pos0.shape[0]
    amplitudes = np.empty(chunk_steps, dtype=np.complex128)
    probabilities = np.empty(chunk_steps, dtype=np.float64)
    for step in range(chunk_steps):
        for prime_index in range(num_primes):
            coin = coins[prime_index]
            for idx in range(size):
                scratch0[idx] = coin[0, 0] * pos0[idx] + coin[0, 1] * pos1[idx]
                scratch1[idx] = coin[1, 0] * pos0[idx] + coin[1, 1] * pos1[idx]
            for idx in range(size):
                pos0[idx] = scratch0[mul_idx[prime_index, idx]]
                pos1[idx] = scratch1[inv_idx[prime_index, idx]]
        amp = pos0[start_index]
        amplitudes[step] = amp
        probabilities[step] = amp.real * amp.real + amp.imag * amp.imag
    return amplitudes, probabilities


class ArithmeticResonanceParams(BaseModel):
    """Parameter model for :class:`ArithmeticResonancePlugin`."""

    model_config = ConfigDict(extra="ignore")

    N: int = Field(default=1009, ge=2, description="Ring size for the quantum walk")
    Pmax: int = Field(default=97, ge=5, description="Maximum prime to include in the walk")
    steps: int = Field(default=48, ge=1, description="Number of macro steps to execute")
    sigma: float = Field(default=0.5, gt=0.0, lt=1.0, description="Real part of the walk parameter")
    t: float = Field(default=12.0, ge=0.0, description="Imaginary part of the walk parameter")

    @field_validator("N")
    @classmethod
    def _ensure_prime_ring(cls, value: int) -> int:
        """Validate that ``N`` is prime to maintain walk invertibility."""

        if not is_prime(value):
            raise ValueError("N must be a prime number to ensure modular inverses exist.")
        return value

    @field_validator("Pmax")
    @classmethod
    def _ensure_reasonable_prime_cap(cls, value: int) -> int:
        """Validate the upper bound for enumerated primes."""

        if value < 5:
            raise ValueError("Pmax must be at least 5 to include multiple primes.")
        return value

@register_plugin()
class ArithmeticResonancePlugin(Plugin):
    name = "Arithmetic Resonance"
    domain = "Mathematics"
    purposes = ["Spectral confinement", "Prime-propagation walk"]
    plugin_key = "arithmetic_resonance"

    def __init__(self) -> None:
        """Initialise cache management and pre-warm common walks."""

        super().__init__()
        self.performance_monitor = get_performance_monitor()
        self._profiled = False
        config = resolve_cache_config(
            self.plugin_key,
            {
                "backend": "memory",
                "ttl": 3600.0,
                "max_entries": 32,
                "retention_policy": "lru",
            },
        )
        self.cache = CacheManager(
            name=self.plugin_key,
            backend=config.get("backend", "memory"),
            ttl=config.get("ttl"),
            max_entries=config.get("max_entries"),
            retention_policy=config.get("retention_policy", "lru"),
            backend_options=config.get("backend_options"),
        )
        warm_params = list(self._warm_parameter_sets())
        if warm_params:
            self.cache.warm(
                self.plugin_key,
                warm_params,
                lambda model: self._compute_result(model, reporter=None),
            )
        try:
            self._profile_optimizations()
        except Exception:  # pragma: no cover - defensive guard during optional profiling
            self.logger.warning("performance_profile_initialisation_failed", exc_info=True)

    def ui_params(self, st: Any) -> Dict[str, Any]:
        """Render Streamlit controls for configuring the walk parameters."""

        st.subheader("Arithmetic Resonance Parameters")
        N = st.number_input("Ring size N (prime)", min_value=11, max_value=20011, value=1009, step=2)
        Pmax = st.number_input("Include primes ≤ Pmax", min_value=5, max_value=10007, value=97, step=2)
        steps = st.slider("Macro-steps", 8, 256, 48, 1)
        sigma = st.slider("Re(s) = σ", 0.10, 0.90, 0.50, 0.01)
        t_imag = st.slider("Im(s) = t", 0.0, 40.0, 12.0, 0.1)
        return {
            "N": int(N),
            "Pmax": int(Pmax),
            "steps": int(steps),
            "sigma": float(sigma),
            "t": float(t_imag),
        }

    def _parse_params(
        self, params: Union[ArithmeticResonanceParams, Dict[str, Any], None]
    ) -> ArithmeticResonanceParams:
        """Normalize ``params`` into a validated :class:`ArithmeticResonanceParams`."""

        if isinstance(params, ArithmeticResonanceParams):
            return params
        params_dict = params or {}
        try:
            return ArithmeticResonanceParams.model_validate(params_dict)
        except ValidationError as exc:
            raise ParamValidationError(
                str(exc),
                suggestion="Review the arithmetic resonance parameters or reset to defaults.",
                context={"params": params_dict},
            ) from exc

    def _adapt_model(
        self, model: ArithmeticResonanceParams
    ) -> Tuple[ArithmeticResonanceParams, int]:
        """Return a potentially adapted model and the originally requested steps."""

        requested = model.steps
        adapted_steps = self.performance_monitor.adaptive_precision(self.plugin_key, requested)
        if adapted_steps != requested:
            self.logger.info(
                "adaptive_precision_applied",
                requested=requested,
                adapted=adapted_steps,
            )
            adapted = model.model_copy(update={"steps": adapted_steps})
            return adapted, requested
        return model, requested

    def _cache_key(self, model: ArithmeticResonanceParams) -> str:
        """Return the cache key for ``model`` parameters."""

        return self.cache.generate_key(self.plugin_key, model)

    def _fetch_cached(self, model: ArithmeticResonanceParams) -> Optional[Result]:
        """Return a cached result for ``model`` when available."""

        key = self._cache_key(model)
        cached = self.cache.get(key)
        if cached is None:
            return None
        return self._clone_result(cached)

    def _store_cached(self, model: ArithmeticResonanceParams, result: Result) -> None:
        """Persist ``result`` in the cache for ``model`` parameters."""

        key = self._cache_key(model)
        self.cache.set(key, self._clone_result(result))

    def _execute_with_cache(
        self,
        model: ArithmeticResonanceParams,
        reporter: Optional[ProgressReporter] = None,
        requested_steps: Optional[int] = None,
    ) -> Result:
        """Return cached result or compute using ``model`` parameters."""

        cached = self._fetch_cached(model)
        if cached is not None:
            if reporter is not None:
                reporter.update(100.0, message="Loaded cached result", eta_seconds=0.0)
            return cached
        if reporter is not None:
            reporter.update(1.0, message="Running arithmetic resonance walk")
        result = self._compute_result(model, reporter=reporter, requested_steps=requested_steps)
        self._store_cached(model, result)
        if reporter is not None:
            reporter.update(100.0, message="Computation complete", eta_seconds=0.0)
        return self._clone_result(result)

    def _primes_for_walk(self, Pmax: int, N: int) -> np.ndarray:
        """Return primes below ``Pmax`` that remain coprime with ``N``."""

        primes = [p for p in sieve_primes(Pmax) if p % N != 0]
        if not primes:
            raise ComputationError(
                "No usable primes available under Pmax that are coprime to N.",
                suggestion="Increase Pmax or choose a different prime N.",
                context={"N": N, "Pmax": Pmax},
            )
        return np.array(primes, dtype=np.int64)

    def _prepare_walk_assets(
        self,
        model: ArithmeticResonanceParams,
        primes: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return coin matrices and permutation indices for the walk."""

        base = np.arange(model.N, dtype=np.int64)
        mul_idx = (primes[:, None] * base[None, :]) % model.N
        inv_primes = np.array([pow(int(p), -1, model.N) for p in primes], dtype=np.int64)
        inv_idx = (inv_primes[:, None] * base[None, :]) % model.N
        coins = _build_coins(primes, model.sigma, model.t)
        return coins, mul_idx.astype(np.int64), inv_idx.astype(np.int64)

    def _walk_python(
        self,
        coins: np.ndarray,
        mul_idx: np.ndarray,
        inv_idx: np.ndarray,
        steps: int,
        start_index: int,
        reporter: Optional[ProgressReporter],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Execute the walk using NumPy primitives (baseline path)."""

        size = mul_idx.shape[1]
        pos0 = np.zeros(size, dtype=np.complex128)
        pos1 = np.zeros(size, dtype=np.complex128)
        pos0[start_index] = 1.0 + 0.0j
        amplitudes = np.empty(steps, dtype=np.complex128)
        probabilities = np.empty(steps, dtype=np.float64)
        start_time = time.perf_counter()
        for step in range(steps):
            if reporter is not None:
                reporter.raise_if_cancelled()
            for prime_index in range(coins.shape[0]):
                coin = coins[prime_index]
                new0 = coin[0, 0] * pos0 + coin[0, 1] * pos1
                new1 = coin[1, 0] * pos0 + coin[1, 1] * pos1
                pos0 = new0[mul_idx[prime_index]]
                pos1 = new1[inv_idx[prime_index]]
            amp = pos0[start_index]
            amplitudes[step] = amp
            probabilities[step] = amp.real * amp.real + amp.imag * amp.imag
            if reporter is not None:
                percent = min(99.0, ((step + 1) / max(steps, 1)) * 100.0)
                elapsed = time.perf_counter() - start_time
                remaining = max(0, steps - (step + 1))
                eta = (elapsed / max(1, step + 1)) * remaining if step + 1 else None
                reporter.update(
                    percent,
                    message=f"Step {step + 1} of {steps}",
                    eta_seconds=eta,
                )
                reporter.stream(
                    {
                        "type": "probability",
                        "step": step + 1,
                        "value": float(probabilities[step]),
                    }
                )
        return amplitudes, probabilities

    def _chunk_size(self, steps: int) -> int:
        """Return the chunk size to use for accelerated iterations."""

        if steps <= 16:
            return steps
        return min(steps, 32)

    def _walk_accelerated(
        self,
        coins: np.ndarray,
        mul_idx: np.ndarray,
        inv_idx: np.ndarray,
        steps: int,
        start_index: int,
        reporter: Optional[ProgressReporter],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Execute the walk using the Numba-accelerated kernel."""

        size = mul_idx.shape[1]
        pos0 = np.zeros(size, dtype=np.complex128)
        pos1 = np.zeros(size, dtype=np.complex128)
        pos0[start_index] = 1.0 + 0.0j
        scratch0 = np.empty_like(pos0)
        scratch1 = np.empty_like(pos1)
        amplitudes: List[np.ndarray] = []
        probabilities: List[np.ndarray] = []
        chunk = max(1, self._chunk_size(steps))
        completed = 0
        start_time = time.perf_counter()
        while completed < steps:
            block = min(chunk, steps - completed)
            if reporter is not None:
                reporter.raise_if_cancelled()
            block_amps, block_probs = _walk_kernel_chunk(
                pos0,
                pos1,
                coins,
                mul_idx,
                inv_idx,
                block,
                start_index,
                scratch0,
                scratch1,
            )
            amplitudes.append(block_amps)
            probabilities.append(block_probs)
            previous = completed
            completed += block
            if reporter is not None:
                percent = min(99.0, (completed / max(steps, 1)) * 100.0)
                elapsed = time.perf_counter() - start_time
                remaining = max(0, steps - completed)
                eta = (elapsed / max(1, completed)) * remaining if completed else None
                reporter.update(
                    percent,
                    message=f"Step {completed} of {steps}",
                    eta_seconds=eta,
                )
                for local_idx, value in enumerate(block_probs, start=1):
                    reporter.stream(
                        {
                            "type": "probability",
                            "step": previous + local_idx,
                            "value": float(value),
                        }
                    )
        amps = np.concatenate(amplitudes) if amplitudes else np.empty(0, dtype=np.complex128)
        probs = np.concatenate(probabilities) if probabilities else np.empty(0, dtype=np.float64)
        return amps, probs

    def _run_walk(
        self,
        model: ArithmeticResonanceParams,
        *,
        reporter: Optional[ProgressReporter] = None,
        mode: str = "auto",
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Execute the resonant walk returning amplitudes, probabilities, and prime count."""

        primes = self._primes_for_walk(model.Pmax, model.N)
        coins, mul_idx, inv_idx = self._prepare_walk_assets(model, primes)
        start_index = 1 % model.N
        if mode == "python" or model.steps <= 8:
            amplitudes, probabilities = self._walk_python(
                coins, mul_idx, inv_idx, model.steps, start_index, reporter
            )
        else:
            amplitudes, probabilities = self._walk_accelerated(
                coins, mul_idx, inv_idx, model.steps, start_index, reporter
            )
        return amplitudes, probabilities, int(primes.size)

    def _compute_result(
        self,
        model: ArithmeticResonanceParams,
        reporter: Optional[ProgressReporter] = None,
        requested_steps: Optional[int] = None,
        *,
        mode: str = "auto",
    ) -> Result:
        """Compute the walk output for ``model`` without cache handling."""

        _amps, probs, prime_count = self._run_walk(model, reporter=reporter, mode=mode)
        spec = spectral_density(probs)
        requested = requested_steps if requested_steps is not None else model.steps
        peak = float(np.max(probs)) if probs.size else 0.0
        mean_prob = float(np.mean(probs)) if probs.size else 0.0
        text_lines = [
            "Arithmetic Resonance walk complete.",
            f"N={model.N}, Pmax={model.Pmax}, steps={model.steps}, s={model.sigma}+i{model.t}",
            f"Mean return prob={mean_prob:.6f}; peak={peak:.6f}.",
            f"Primes utilised: {prime_count}.",
        ]
        if requested != model.steps:
            text_lines.append(
                f"Adaptive precision reduced steps from {requested} to {model.steps}."
            )
        data = {
            "probs": probs.tolist(),
            "spectral": spec.tolist(),
        }
        return Result(text="\n".join(text_lines), data=data)

    def _profile_optimizations(self) -> None:
        """Record before/after comparisons for the performance dashboard."""

        if self._profiled:
            return
        monitor = self.performance_monitor
        sample = ArithmeticResonanceParams.model_validate(
            {"N": 101, "Pmax": 43, "steps": 24, "sigma": 0.5, "t": 12.0}
        )
        baseline_tracker = monitor.track(
            self.plugin_key,
            {**sample.model_dump(), "profile": "baseline"},
            label="baseline",
        )
        optimized_tracker = monitor.track(
            self.plugin_key,
            {**sample.model_dump(), "profile": "optimized"},
            label="optimized",
        )
        try:
            with baseline_tracker:
                self._run_walk(sample, mode="python")
            with optimized_tracker:
                self._run_walk(sample, mode="auto")
        except Exception:  # pragma: no cover - profiling should never break runtime
            self.logger.warning("performance_profile_failed", exc_info=True)
            return
        if baseline_tracker.snapshot and optimized_tracker.snapshot:
            monitor.record_comparison(
                self.plugin_key, baseline_tracker.snapshot, optimized_tracker.snapshot
            )
        self._profiled = True

    def _warm_parameter_sets(self) -> Iterable[ArithmeticResonanceParams]:
        """Return representative parameter sets for cache pre-warming."""

        default = ArithmeticResonanceParams()
        focused = ArithmeticResonanceParams.model_validate(
            {"N": default.N, "Pmax": default.Pmax, "steps": default.steps // 2 or 1, "sigma": 0.45, "t": 9.0}
        )
        wide = ArithmeticResonanceParams.model_validate(
            {"N": default.N, "Pmax": min(default.Pmax * 2, 997), "steps": min(default.steps * 2, 128), "sigma": 0.55, "t": 18.0}
        )
        return (default, focused, wide)

    def cache_managers(self) -> Dict[str, CacheManager]:
        """Expose cache managers for external inspection and management."""

        return {"walk": self.cache}

    def health_check(self) -> Dict[str, object]:
        """Return cache-oriented health information."""

        stats = self.cache.stats()
        return {
            "status": "ok",
            "cache_backend": stats.get("backend"),
            "cache_entries": stats.get("entries"),
        }

    @staticmethod
    def _clone_result(result: Result) -> Result:
        """Return a defensive copy of ``result`` for downstream consumers."""

        return Result(
            text=result.text,
            data=copy.deepcopy(result.data),
            figures=list(result.figures),
            skill_update=copy.deepcopy(result.skill_update),
            error=result.error,
            suggestion=result.suggestion,
            debug_info=result.debug_info,
            error_id=result.error_id,
        )

    def run(
        self,
        user_text: str,
        params: Union[ArithmeticResonanceParams, Dict[str, Any], None],
        memory: Dict[str, Any],
    ) -> Result:
        """Execute the plugin using ``params`` collected from the UI or CLI."""

        start = time.perf_counter()
        memory_bytes = len(json.dumps(memory, default=str).encode("utf-8"))
        model, requested_steps = self._adapt_model(self._parse_params(params))
        bound_logger = self.logger.bind(operation="run")
        bound_logger.info(
            "plugin_run_invoked",
            params=model.model_dump(),
            memory_bytes=memory_bytes,
            user_text_provided=bool(user_text.strip()),
            requested_steps=requested_steps,
        )
        cached = self._execute_with_cache(model, requested_steps=requested_steps)
        elapsed = time.perf_counter() - start
        bound_logger.info(
            "plugin_run_completed",
            elapsed=elapsed,
            cache_backend=self.cache.backend,
            result_keys=list(cached.data.keys()),
        )
        return cached

    async def run_async(
        self,
        user_text: str,
        params: Union[ArithmeticResonanceParams, Dict[str, Any], None],
        memory: Dict[str, Any],
        reporter: Optional[ProgressReporter] = None,
    ) -> Result:
        """Asynchronous execution entry point with progress reporting."""

        start = time.perf_counter()
        memory_bytes = len(json.dumps(memory, default=str).encode("utf-8"))
        model, requested_steps = self._adapt_model(self._parse_params(params))
        bound_logger = self.logger.bind(operation="run_async")
        bound_logger.info(
            "plugin_run_async_invoked",
            params=model.model_dump(),
            memory_bytes=memory_bytes,
            user_text_provided=bool(user_text.strip()),
            requested_steps=requested_steps,
        )
        if reporter is not None:
            reporter.update(0.0, message="Queued arithmetic resonance computation")

        def _compute() -> Result:
            return self._execute_with_cache(
                model, reporter=reporter, requested_steps=requested_steps
            )

        result = await asyncio.to_thread(_compute)
        elapsed = time.perf_counter() - start
        bound_logger.info(
            "plugin_run_async_completed",
            elapsed=elapsed,
            cache_backend=self.cache.backend,
            result_keys=list(result.data.keys()),
        )
        return result
