
"""Symbolic mathematics plugin powered by SymPy."""

import copy
import json
import time
from typing import Any, Dict, Literal, Union

import sympy as sp

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..cache import CacheManager, resolve_cache_config
from ..core import Result
from ..exceptions import ComputationError, ValidationError as ParamValidationError
from ..plugin_system import Plugin, register_plugin


class SymbolicMathParams(BaseModel):
    """Validated parameters for :class:`SymbolicMathPlugin`."""

    model_config = ConfigDict(extra="ignore")

    mode: Literal["simplify", "solve", "differentiate", "integrate", "series"] = Field(
        default="simplify",
        description="Symbolic operation to perform",
    )
    expr: str = Field(default="0", description="Expression in SymPy syntax")
    var: str = Field(default="x", description="Variable symbol name")

    @field_validator("expr")
    @classmethod
    def _ensure_expression(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Expression must not be empty.")
        return value

    @field_validator("var")
    @classmethod
    def _ensure_variable(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Variable must not be empty.")
        return value


@register_plugin()
class SymbolicMathPlugin(Plugin):
    """Expose a handful of SymPy operations via the solver interface."""

    name = "Symbolic Math"
    domain = "Mathematics"
    purposes = ["Simplify", "Solve", "Derive"]
    plugin_key = "symbolic_math"

    def __init__(self) -> None:
        """Configure cache for repeated symbolic operations."""

        super().__init__()
        config = resolve_cache_config(
            self.plugin_key,
            {
                "backend": "memory",
                "ttl": 7200.0,
                "max_entries": 64,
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
            param_extractor=lambda model: model,
        )(self._compute_result)

    def ui_params(self, st: Any) -> Dict[str, Any]:
        """Render Streamlit controls for symbolic manipulation mode selection."""

        st.subheader("Symbolic Math Parameters")
        mode = st.selectbox("Mode", ["simplify", "solve", "differentiate", "integrate", "series"])
        expr = st.text_area("Expression (SymPy syntax)", "sin(x)**2 + cos(x)**2")
        var = st.text_input("Variable", "x")
        return {"mode": mode, "expr": expr, "var": var}

    def _parse_params(
        self, params: Union[SymbolicMathParams, Dict[str, Any], None]
    ) -> SymbolicMathParams:
        """Validate ``params`` into a :class:`SymbolicMathParams` instance."""

        if isinstance(params, SymbolicMathParams):
            return params
        params_dict = params or {}
        try:
            return SymbolicMathParams.model_validate(params_dict)
        except ValidationError as exc:
            raise ParamValidationError(
                str(exc),
                suggestion="Ensure the symbolic expression and variable are provided.",
                context={"params": params_dict},
            ) from exc

    def _compute_result(self, model: SymbolicMathParams) -> Result:
        """Execute the requested symbolic manipulation using SymPy."""

        try:
            var = sp.symbols(model.var)
        except Exception as exc:  # pragma: no cover - SymPy handles most user inputs
            raise ParamValidationError(
                f"Invalid variable: {exc}",
                suggestion="Ensure the variable name is a valid SymPy symbol.",
                context={"var": model.var},
            ) from exc
        try:
            expr = sp.sympify(model.expr)
        except (sp.SympifyError, TypeError) as exc:
            raise ParamValidationError(
                f"Invalid expression: {exc}",
                suggestion="Review the expression for typos or unsupported syntax.",
                context={"expr": model.expr},
            ) from exc

        if model.mode == "simplify":
            out = sp.simplify(expr)
            return Result(text=f"Simplified: {sp.srepr(out)}", data={"latex": sp.latex(out)})
        if model.mode == "solve":
            try:
                sol = sp.solve(sp.Eq(expr, 0), var, dict=True)
            except Exception as exc:  # pragma: no cover - exercise dependent on SymPy internals
                raise ComputationError(
                    f"Failed to solve equation: {exc}",
                    suggestion="Try a simpler expression or provide additional constraints.",
                    context={"expr": model.expr, "var": model.var},
                ) from exc
            return Result(text=f"Solutions: {sol}", data={"solutions": str(sol)})
        if model.mode == "differentiate":
            out = sp.diff(expr, var)
            return Result(text=f"d/d{var}: {sp.srepr(out)}", data={"latex": sp.latex(out)})
        if model.mode == "integrate":
            out = sp.integrate(expr, var)
            return Result(text=f"∫ {expr} d{var}: {sp.srepr(out)}", data={"latex": sp.latex(out)})
        if model.mode == "series":
            out = sp.series(expr, var, 0, 6)
            return Result(text=f"Series: {out}", data={"latex": sp.latex(out)})
        return Result(text="Unknown mode.")

    def cache_managers(self) -> Dict[str, CacheManager]:
        """Expose the symbolic cache to diagnostics and UI."""

        return {"symbolic": self.cache}

    def health_check(self) -> Dict[str, object]:
        """Report cache health for the symbolic engine."""

        stats = self.cache.stats()
        return {
            "status": "ok",
            "cache_backend": stats.get("backend"),
            "cache_entries": stats.get("entries"),
        }

    @staticmethod
    def _clone_result(result: Result) -> Result:
        """Return a defensive copy to avoid shared state."""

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
        params: Union[SymbolicMathParams, Dict[str, Any], None],
        memory: Dict[str, Any],
    ) -> Result:
        """Execute the requested symbolic manipulation using SymPy."""

        start = time.perf_counter()
        memory_bytes = len(json.dumps(memory, default=str).encode("utf-8"))
        model = self._parse_params(params)
        bound_logger = self.logger.bind(operation="run")
        bound_logger.info(
            "plugin_run_invoked",
            params=model.model_dump(),
            memory_bytes=memory_bytes,
            user_text_provided=bool(user_text.strip()),
        )
        cached = self._cached_compute(model)
        elapsed = time.perf_counter() - start
        bound_logger.info(
            "plugin_run_completed",
            elapsed=elapsed,
            cache_backend=self.cache.backend,
            result_keys=list(cached.data.keys()),
        )
        return self._clone_result(cached)
