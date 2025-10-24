"""Visual regression tests ensuring Plotly figures remain stable."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ares.plotting import PlotManager


BASELINE_DIR = Path("tests/data/plot_baselines")


def _load_baseline(name: str) -> dict:
    return json.loads((BASELINE_DIR / f"{name}.json").read_text())


def _figure_payload(fig) -> dict:
    payload = json.loads(fig.to_json())
    payload.pop("config", None)
    return payload


@pytest.mark.visual
def test_probability_plot_matches_baseline(arithmetic_plugin, arithmetic_params) -> None:
    """Probability plot JSON should remain unchanged to catch regressions."""

    manager = PlotManager(max_history=2)
    run = manager.record_run("arithmetic_resonance", arithmetic_params, arithmetic_plugin.run("viz", arithmetic_params, {}).data)
    generated = _figure_payload(
        manager.build_probability_figure(
            [run],
            ["#4c78a8"],
            {"x": "step", "y": "probability", "legend": "Runs"},
            "plotly",
            False,
        )
    )
    assert generated == _load_baseline("probability")


@pytest.mark.visual
def test_spectral_plot_matches_baseline(arithmetic_plugin, arithmetic_params) -> None:
    """Spectral plot JSON should remain unchanged to catch regressions."""

    manager = PlotManager(max_history=2)
    run = manager.record_run("arithmetic_resonance", arithmetic_params, arithmetic_plugin.run("viz", arithmetic_params, {}).data)
    generated = _figure_payload(
        manager.build_spectral_figure(
            [run],
            ["#4c78a8"],
            {"x": "frequency index", "y": "normalized magnitude", "legend": "Runs"},
            "plotly",
        )
    )
    assert generated == _load_baseline("spectral")
