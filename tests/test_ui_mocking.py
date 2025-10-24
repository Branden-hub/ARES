"""Tests exercising plugin UI builders using mocked Streamlit components."""

from __future__ import annotations


def test_arithmetic_ui_defaults(mock_streamlit, arithmetic_plugin) -> None:
    """UI builder should return default parameter values without real Streamlit."""

    params = arithmetic_plugin.ui_params(mock_streamlit)
    assert params["N"] == 1009
    assert params["steps"] == 48
    assert any(call[0] == "subheader" for call in mock_streamlit.calls)


def test_physics_ui_defaults(mock_streamlit, physics_plugin) -> None:
    """Physics Bridge UI should offer both ring and path models and default values."""

    params = physics_plugin.ui_params(mock_streamlit)
    assert params["model"] == "ring"
    assert params["tau_points"] == 200
    select_calls = [call for call in mock_streamlit.calls if call[0] == "selectbox"]
    assert select_calls, "expected selectbox to be invoked"
