"""Tests for the symbolic math plugin."""

import pytest
import sympy as sp

from ares.exceptions import ComputationError, ValidationError
from ares.plugins.symbolic_math import SymbolicMathParams, SymbolicMathPlugin


def test_differentiate_mode_returns_expected_latex_and_text() -> None:
    """Validate that differentiation mode renders expected SymPy output."""

    plugin = SymbolicMathPlugin()
    expr = "x**3 + 2*x"
    params = {"mode": "differentiate", "expr": expr, "var": "x"}

    result = plugin.run("", params, memory={})

    expected_expr = sp.sympify(expr)
    expected_derivative = sp.diff(expected_expr, sp.symbols("x"))

    assert result.text.startswith("d/dx:")
    assert result.data["latex"] == sp.latex(expected_derivative)


def test_symbolic_integrate_and_series() -> None:
    """Integration and series modes should produce latex strings."""

    plugin = SymbolicMathPlugin()
    integrate = plugin.run("", {"mode": "integrate", "expr": "x", "var": "x"}, {})
    assert "∫" in integrate.text
    assert integrate.data["latex"] == sp.latex(sp.integrate(sp.Symbol("x"), sp.Symbol("x")))

    series = plugin.run("", {"mode": "series", "expr": "sin(x)", "var": "x"}, {})
    assert "Series" in series.text
    assert "x" in series.data["latex"]


def test_symbolic_invalid_expression_raises() -> None:
    """Malformed expressions should raise validation errors."""

    plugin = SymbolicMathPlugin()
    with pytest.raises(ValidationError):
        plugin.run("", {"mode": "simplify", "expr": "", "var": "x"}, {})


def test_symbolic_solve_and_cache() -> None:
    """Solve mode should return solutions and exercise cache reuse."""

    plugin = SymbolicMathPlugin()
    solve_result = plugin.run("", {"mode": "solve", "expr": "x**2 - 1", "var": "x"}, {})
    assert "Solutions" in solve_result.text
    simplify_params = {"mode": "simplify", "expr": "sin(x)**2 + cos(x)**2", "var": "x"}
    first = plugin.run("", simplify_params, {})
    stats_before = plugin.cache.stats()
    first.data["latex"] = "mutated"
    second = plugin.run("", simplify_params, {})
    stats_after = plugin.cache.stats()
    assert second.data["latex"] == sp.latex(1)
    assert stats_after["hits"] >= stats_before["hits"]


def test_symbolic_solve_failure_surfaced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Errors from ``sympy.solve`` should be wrapped as computation errors."""

    plugin = SymbolicMathPlugin()

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(sp, "solve", boom)

    with pytest.raises(ComputationError):
        plugin.run("", {"mode": "solve", "expr": "x**2 - 1", "var": "x"}, {})


def test_symbolic_invalid_sympify_input_raises() -> None:
    """Malformed expressions that pass initial validation should raise a validation error."""

    plugin = SymbolicMathPlugin()
    with pytest.raises(ValidationError):
        plugin.run("", {"mode": "simplify", "expr": "sin(", "var": "x"}, {})


def test_symbolic_ui_builder(mock_streamlit) -> None:
    """UI helper should return all expected parameter fields."""

    plugin = SymbolicMathPlugin()
    fields = plugin.ui_params(mock_streamlit)

    assert set(fields.keys()) == {"mode", "expr", "var"}


def test_symbolic_unknown_mode_falls_back() -> None:
    """An unexpected mode should return a placeholder result."""

    plugin = SymbolicMathPlugin()
    model = SymbolicMathParams.model_construct(mode="unknown", expr="x", var="x")
    result = plugin._compute_result(model)
    assert result.text == "Unknown mode."


def test_symbolic_variable_validator_rejects_blank() -> None:
    """Variable validator should reject empty strings."""

    plugin = SymbolicMathPlugin()
    with pytest.raises(ValidationError):
        plugin._parse_params({"mode": "simplify", "expr": "x", "var": "   "})


def test_symbolic_parse_params_returns_model() -> None:
    """Supplying a parameter model should bypass validation."""

    plugin = SymbolicMathPlugin()
    model = SymbolicMathParams(mode="simplify", expr="x", var="x")
    assert plugin._parse_params(model) is model
