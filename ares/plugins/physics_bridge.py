
"""Tools and plugin implementation for matching physics-inspired spectra."""

import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
from numba import njit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..cache import CacheManager, resolve_cache_config
from ..core import Result
from ..exceptions import ComputationError, ValidationError as ParamValidationError
from ..performance import get_performance_monitor
from ..plugin_system import Plugin, register_plugin


def ring_eigs(size: int) -> np.ndarray:
    """Return eigenvalues of the discrete Laplacian on a ring of ``size``."""

    k = np.arange(size, dtype=float)
    return 2.0 - 2.0 * np.cos(2.0 * np.pi * k / float(size))


def ring_series(size: int, steps: int, tau: float) -> np.ndarray:
    """Compute the probability series for a ring walk sampled over ``steps``."""

    lam = ring_eigs(size)
    m = np.arange(1, steps + 1, dtype=float)[:, None]
    amps = np.exp(-1j * m * tau * lam[None, :]).mean(axis=1)
    return (amps.conjugate() * amps).real


def path_eigs_weights(size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return eigenvalues and weights for a path graph of length ``size``."""

    k = np.arange(1, size + 1, dtype=float)
    lam = 2.0 - 2.0 * np.cos(np.pi * k / float(size + 1))
    w = 2.0 / (size + 1.0) * (np.sin(np.pi * k / float(size + 1)) ** 2)
    return lam, w


def path_series(size: int, steps: int, tau: float) -> np.ndarray:
    """Compute the probability series for the path graph dynamics."""

    lam, w = path_eigs_weights(size)
    m = np.arange(1, steps + 1, dtype=float)[:, None]
    phases = np.exp(-1j * m * tau * lam[None, :])
    amps = np.dot(phases, w.reshape(-1, 1)).ravel()
    return (amps.conjugate() * amps).real


def spec(series: np.ndarray) -> np.ndarray:
    """Return a normalized spectral density for a time-domain ``series``."""

    y = np.fft.rfft(series.astype(float))
    mag = np.abs(y)
    mag = mag / max(1e-16, mag.sum())
    return mag


@njit(cache=True)
def w1(a: np.ndarray, b: np.ndarray) -> float:  # pragma: no cover - executed in nopython mode
    """Compute the Wasserstein-1 distance between two discrete distributions."""

    pa = a / max(1e-16, a.sum())
    pb = b / max(1e-16, b.sum())
    return float(np.sum(np.abs(np.cumsum(pa) - np.cumsum(pb))) / len(pa))


TargetPayload = Union[str, List[float], Dict[str, Any], None]


class PhysicsBridgeParams(BaseModel):
    """Validated parameter set for :class:`PhysicsBridgePlugin`."""

    model_config = ConfigDict(extra="ignore")

    target: str = Field(
        default="from Arithmetic Resonance (paste JSON)",
        description="Input provenance for the target series",
    )
    model: str = Field(default="ring", description="Candidate model family")
    N: int = Field(default=1009, ge=2, description="Lattice size for the physics model")
    steps: int = Field(default=48, ge=1, description="Number of steps in the simulated walk")
    tau_min: float = Field(default=0.01, ge=0.0, description="Minimum tau value to evaluate")
    tau_max: float = Field(default=3.0, gt=0.0, description="Maximum tau value to evaluate")
    tau_points: int = Field(default=200, ge=1, description="Number of tau samples to evaluate")
    pasted: TargetPayload = Field(
        default="",
        description="Target series payload from prior skills or manual input",
    )

    @field_validator("target")
    @classmethod
    def _check_target(cls, value: str) -> str:
        allowed = {
            "from Arithmetic Resonance (paste JSON)",
            "custom numeric series",
        }
        if value not in allowed:
            raise ValueError(f"target must be one of {sorted(allowed)}")
        return value

    @field_validator("model")
    @classmethod
    def _check_model(cls, value: str) -> str:
        allowed = {"ring", "path"}
        if value not in allowed:
            raise ValueError("model must be 'ring' or 'path'.")
        return value

    @model_validator(mode="after")
    def _check_tau_bounds(self) -> "PhysicsBridgeParams":
        if self.tau_min > self.tau_max:
            raise ValueError("tau_max must be greater than or equal to tau_min.")
        return self

@register_plugin()
class PhysicsBridgePlugin(Plugin):
    name = "Physics Bridge"
    domain = "Physics"
    purposes = ["Bridge finder", "Spectral matching"]
    plugin_key = "physics_bridge"

    def __init__(self) -> None:
        """Initialise cache manager for expensive bridge searches."""

        super().__init__()
        self.performance_monitor = get_performance_monitor()
        self._series_cache: Dict[str, np.ndarray] = {}
        config = resolve_cache_config(
            self.plugin_key,
            {
                "backend": "memory",
                "ttl": 1800.0,
                "max_entries": 24,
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
        self._cached_compute = self.cache.decorator(
            self.plugin_key,
            param_extractor=lambda model, series: self._cache_payload(model, series),
        )(self._compute_result)

    def ui_params(self, st: Any) -> Dict[str, Any]:
        """Render Streamlit form elements for bridge configuration."""

        st.subheader("Physics Bridge Parameters")
        target = st.selectbox("Target series source", ["from Arithmetic Resonance (paste JSON)", "custom numeric series"])
        model = st.selectbox("Model", ["ring", "path"])
        N = st.number_input("N (lattice size)", min_value=8, max_value=16384, value=1009, step=1)
        steps = st.slider("Steps", 8, 256, 48, 1)
        tau_min = st.number_input("tau min", value=0.01, step=0.01, format="%.2f")
        tau_max = st.number_input("tau max", value=3.00, step=0.01, format="%.2f")
        tau_points = st.number_input("tau points", min_value=10, max_value=1000, value=200, step=10)
        pasted = st.text_area("Paste series (JSON list) or full AR_RESULTS.json", height=120)
        return {
            "target": target,
            "model": model,
            "N": int(N),
            "steps": int(steps),
            "tau_min": float(tau_min),
            "tau_max": float(tau_max),
            "tau_points": int(tau_points),
            "pasted": pasted,
        }

    def _parse_params(
        self, params: Union[PhysicsBridgeParams, Dict[str, Any], None]
    ) -> PhysicsBridgeParams:
        """Convert ``params`` into a validated :class:`PhysicsBridgeParams`."""

        if isinstance(params, PhysicsBridgeParams):
            return params
        params_dict = params or {}
        try:
            return PhysicsBridgeParams.model_validate(params_dict)
        except ValidationError as exc:
            raise ParamValidationError(
                str(exc),
                suggestion="Check the Physics Bridge configuration fields for invalid values.",
                context={"params": params_dict},
            ) from exc

    def _adapt_params(
        self, params: PhysicsBridgeParams
    ) -> Tuple[PhysicsBridgeParams, int]:
        """Adapt ``tau_points`` based on available resources."""

        requested = params.tau_points
        adapted = self.performance_monitor.adaptive_precision(self.plugin_key, requested)
        if adapted != requested:
            self.logger.info(
                "tau_points_adapted",
                requested=requested,
                adapted=adapted,
            )
            params = params.model_copy(update={"tau_points": adapted})
        return params, requested

    def _get_target_series(self, params: PhysicsBridgeParams) -> np.ndarray:
        """Decode the pasted payload into a numeric target series."""

        pasted = params.pasted
        if isinstance(pasted, (list, tuple, dict)):
            return self._coerce_series(pasted)
        if not isinstance(pasted, str):
            raise ParamValidationError(
                "Unsupported target payload type.",
                suggestion="Provide a JSON string, list of numbers, or mapping with 'ar_probs'.",
                context={"type": type(pasted).__name__},
            )
        ptxt = pasted.strip()
        if not ptxt:
            raise ParamValidationError(
                "No target series pasted.",
                suggestion="Paste Arithmetic Resonance output or a JSON array of floats.",
            )
        if ptxt.startswith("file://"):
            path = Path(ptxt[len("file://") :]).expanduser()
            key = str(path)
            cached = self._series_cache.get(key)
            if cached is not None:
                return cached
            if not path.exists():
                raise ParamValidationError(
                    f"Referenced file '{path}' was not found.",
                    suggestion="Verify the file path or paste JSON data directly.",
                )
            if path.suffix in {".npy", ".npz"}:
                try:
                    array = np.load(path, mmap_mode="r")
                except Exception as exc:
                    raise ComputationError(
                        f"Failed to memory-map numeric data: {exc}",
                        suggestion="Ensure the file is a valid NumPy array exported from ARES.",
                        context={"path": str(path)},
                    ) from exc
                if hasattr(array, "files"):
                    first_key = array.files[0]
                    data = np.asarray(array[first_key], dtype=float)
                else:
                    data = np.asarray(array, dtype=float)
            else:
                try:
                    with path.open("r", encoding="utf-8") as file:
                        payload = json.load(file)
                except json.JSONDecodeError as exc:
                    raise ParamValidationError(
                        f"JSON parse error: {exc}",
                        suggestion="Ensure the referenced file contains valid JSON.",
                        context={"path": str(path)},
                    ) from exc
                data = self._coerce_series(payload)
            self._series_cache[key] = data
            return data
        try:
            maybe = json.loads(ptxt)
        except json.JSONDecodeError as exc:
            raise ParamValidationError(
                f"JSON parse error: {exc}",
                suggestion="Ensure the target payload is valid JSON.",
                context={"snippet": ptxt[:120]},
            ) from exc
        return self._coerce_series(maybe)

    def _coerce_series(self, payload: Any) -> np.ndarray:
        """Normalise diverse payload structures into a numeric array."""

        if isinstance(payload, dict):
            if "ar_probs" not in payload:
                raise ParamValidationError(
                    "JSON object must include 'ar_probs'.",
                    suggestion="Provide the 'ar_probs' array from Arithmetic Resonance output.",
                    context={"keys": list(payload.keys())},
                )
            try:
                return np.array(payload["ar_probs"], dtype=float)
            except (TypeError, ValueError) as exc:
                raise ParamValidationError(
                    "'ar_probs' must contain numeric values.",
                    suggestion="Ensure the pasted JSON contains only numeric samples.",
                    context={"ar_probs": payload.get("ar_probs")},
                ) from exc
        if isinstance(payload, (list, tuple)):
            try:
                return np.array(list(payload), dtype=float)
            except (TypeError, ValueError) as exc:
                raise ParamValidationError(
                    "Target series must contain numeric values.",
                    suggestion="Provide a JSON list of numeric samples.",
                    context={"payload": payload},
                ) from exc
        raise ParamValidationError(
            "JSON did not contain 'ar_probs' or a list of numbers.",
            suggestion="Paste Arithmetic Resonance output or a numeric JSON list.",
            context={"payload_type": type(payload).__name__},
        )

    def _cache_payload(self, model: PhysicsBridgeParams, series: np.ndarray) -> Dict[str, Any]:
        """Return a cache payload with canonicalised target series representation."""

        payload = model.model_dump(mode="json")
        payload["pasted"] = series.tolist()
        return payload

    def _compute_result(self, model: PhysicsBridgeParams, target_series: np.ndarray) -> Result:
        """Perform the expensive bridge search for ``target_series``."""

        tau_grid = np.linspace(model.tau_min, model.tau_max, int(model.tau_points))
        family = model.model
        targ_spec = spec(target_series)
        best = (1e18, None, None, None)
        for tau in tau_grid:
            series = ring_series(model.N, model.steps, tau) if family == "ring" else path_series(model.N, model.steps, tau)
            candidate_spec = spec(series)
            distance = w1(targ_spec, candidate_spec)
            if distance < best[0]:
                best = (distance, tau, series, candidate_spec)
        text = f"Best {family} τ={best[1]:.4f} with Wasserstein={best[0]:.6f}."
        return Result(
            text=text,
            data={
                "best_tau": float(best[1]),
                "distance": float(best[0]),
                "series": best[2].tolist(),
                "spectral": best[3].tolist(),
                "tau_points": int(model.tau_points),
            },
        )

    @staticmethod
    def _clone_result(result: Result) -> Result:
        """Provide a defensive copy for downstream use."""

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

    def cache_managers(self) -> Dict[str, CacheManager]:
        """Expose cache manager for Streamlit UI and diagnostics."""

        return {"bridge": self.cache}

    def health_check(self) -> Dict[str, object]:
        """Provide cache and dependency health for diagnostics."""

        stats = self.cache.stats()
        return {
            "status": "ok",
            "cache_backend": stats.get("backend"),
            "cache_entries": stats.get("entries"),
        }

    def run(
        self,
        user_text: str,
        params: Union[PhysicsBridgeParams, Dict[str, Any], None],
        memory: Dict[str, Any],
    ) -> Result:
        """Search for the model parameters that best match the target series."""

        start = time.perf_counter()
        memory_bytes = len(json.dumps(memory, default=str).encode("utf-8"))
        model, requested_tau_points = self._adapt_params(self._parse_params(params))
        bound_logger = self.logger.bind(operation="run")
        target_series = self._get_target_series(model)
        bound_logger.info(
            "plugin_run_invoked",
            params=model.model_dump(),
            memory_bytes=memory_bytes,
            target_len=int(target_series.size),
            user_text_provided=bool(user_text.strip()),
            requested_tau_points=requested_tau_points,
        )
        if target_series.size == 0:
            raise ComputationError(
                "Target series cannot be empty.",
                suggestion="Paste a non-empty time series before running the Physics Bridge.",
        )
        cached = self._cached_compute(model, target_series)
        elapsed = time.perf_counter() - start
        bound_logger.info(
            "plugin_run_completed",
            elapsed=elapsed,
            cache_backend=self.cache.backend,
            result_keys=list(cached.data.keys()),
        )
        return self._clone_result(cached)
