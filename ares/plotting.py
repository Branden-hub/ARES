"""Utilities for building interactive Plotly visualisations in ARES."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence
from uuid import uuid4

import numpy as np
import plotly.graph_objects as go


@dataclass
class PlotRun:
    """Container describing a single plugin execution result for plotting."""

    run_id: str
    label: str
    params: Dict[str, Any]
    probabilities: Optional[np.ndarray] = None
    spectral: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class PlotManager:
    """Manage history and construction of interactive Plotly figures."""

    def __init__(self, max_history: int = 12) -> None:
        """Initialise the manager with an optional ``max_history`` size per plugin."""

        self._history: Dict[str, List[PlotRun]] = {}
        self._max_history = max_history

    def record_run(
        self,
        plugin_key: str,
        params: Mapping[str, Any],
        data: Mapping[str, Any],
        label: Optional[str] = None,
    ) -> PlotRun:
        """Persist a run result so it can be plotted or compared later."""

        run_id = uuid4().hex
        probs = self._to_array(data.get("probs"))
        spectral = self._to_array(data.get("spectral"))
        label_value = label or self._default_label(plugin_key, params)
        run = PlotRun(
            run_id=run_id,
            label=label_value,
            params=dict(params),
            probabilities=probs,
            spectral=spectral,
            metadata={"size": {"probabilities": len(probs) if probs is not None else 0,
                                 "spectral": len(spectral) if spectral is not None else 0}},
        )
        history = self._history.setdefault(plugin_key, [])
        history.append(run)
        if len(history) > self._max_history:
            del history[0 : len(history) - self._max_history]
        return run

    def list_runs(self, plugin_key: str) -> List[PlotRun]:
        """Return the known runs for ``plugin_key`` ordered by recency."""

        return list(reversed(self._history.get(plugin_key, [])))

    def get_run(self, plugin_key: str, run_id: str) -> Optional[PlotRun]:
        """Fetch a stored run by identifier for ``plugin_key``."""

        for run in self._history.get(plugin_key, []):
            if run.run_id == run_id:
                return run
        return None

    @staticmethod
    def _to_array(value: Any) -> Optional[np.ndarray]:
        """Convert ``value`` to a NumPy array when possible."""

        if value is None:
            return None
        array = np.asarray(value, dtype=float)
        if array.size == 0:
            return None
        return array

    @staticmethod
    def _default_label(plugin_key: str, params: Mapping[str, Any]) -> str:
        """Return a compact label for a run given ``plugin_key`` and ``params``."""

        display_params = ", ".join(
            f"{key}={value}" for key, value in sorted(params.items()) if isinstance(value, (int, float, str))
        )
        return f"{plugin_key} ({display_params})"

    def build_probability_figure(
        self,
        runs: Sequence[PlotRun],
        colors: Sequence[str],
        axis_labels: Mapping[str, str],
        theme: str,
        animate: bool,
    ) -> go.Figure:
        """Construct an interactive probability figure for ``runs``."""

        figure = go.Figure()
        colors_cycle = list(colors) or ["#4c78a8", "#f58518", "#e45756", "#72b7b2"]
        active_runs = [run for run in runs if run.probabilities is not None]
        for index, run in enumerate(active_runs):
            probs = run.probabilities
            if probs is None:
                continue
            x_axis = np.arange(1, probs.size + 1)
            figure.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=probs,
                    mode="lines+markers",
                    name=run.label,
                    line=dict(color=colors_cycle[index % len(colors_cycle)], width=2),
                    hovertemplate=
                    f"Step %{{x}}<br>Probability %{{y:.4f}}<extra>{run.label}</extra>",
                )
            )
        figure.update_layout(
            template=theme,
            hovermode="x unified",
            xaxis_title=axis_labels.get("x", "step"),
            yaxis_title=axis_labels.get("y", "probability"),
            legend_title_text=axis_labels.get("legend", "Runs"),
            margin=dict(l=40, r=20, t=50, b=40),
        )
        if animate and len(active_runs) == 1:
            run = active_runs[0]
            frames = []
            x_axis = np.arange(1, run.probabilities.size + 1)
            for stop in range(1, run.probabilities.size + 1):
                frames.append(
                    go.Frame(
                        data=[
                            go.Scatter(
                                x=x_axis[:stop],
                                y=run.probabilities[:stop],
                                mode="lines+markers",
                                name=run.label,
                            )
                        ],
                        name=f"frame-{stop}",
                    )
                )
            figure.frames = frames
            figure.update_layout(
                updatemenus=[
                    {
                        "type": "buttons",
                        "showactive": False,
                        "buttons": [
                            {
                                "label": "Play",
                                "method": "animate",
                                "args": [None, {"frame": {"duration": 150, "redraw": False}, "fromcurrent": True}],
                            },
                            {
                                "label": "Pause",
                                "method": "animate",
                                "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                            },
                        ],
                    }
                ],
            )
        return figure

    def build_spectral_figure(
        self,
        runs: Sequence[PlotRun],
        colors: Sequence[str],
        axis_labels: Mapping[str, str],
        theme: str,
    ) -> go.Figure:
        """Construct a spectral density figure for ``runs``."""

        figure = go.Figure()
        colors_cycle = list(colors) or ["#4c78a8", "#f58518", "#e45756", "#72b7b2"]
        active_runs = [run for run in runs if run.spectral is not None]
        for index, run in enumerate(active_runs):
            spectral = run.spectral
            if spectral is None:
                continue
            x_axis = np.arange(spectral.size)
            figure.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=spectral,
                    mode="lines",
                    name=run.label,
                    line=dict(color=colors_cycle[index % len(colors_cycle)], width=2),
                    hovertemplate=
                    f"Frequency %{{x}}<br>Magnitude %{{y:.4f}}<extra>{run.label}</extra>",
                )
            )
        figure.update_layout(
            template=theme,
            hovermode="x",
            xaxis_title=axis_labels.get("x", "frequency index"),
            yaxis_title=axis_labels.get("y", "normalized magnitude"),
            legend_title_text=axis_labels.get("legend", "Runs"),
            margin=dict(l=40, r=20, t=50, b=40),
        )
        return figure

    def build_spectral_3d_figure(
        self,
        runs: Sequence[PlotRun],
        theme: str,
    ) -> go.Figure:
        """Construct a 3D view of spectral density across runs."""

        figure = go.Figure()
        for index, run in enumerate(runs):
            spectral = run.spectral
            if spectral is None:
                continue
            x_axis = np.arange(spectral.size)
            y_axis = np.full_like(x_axis, index, dtype=float)
            figure.add_trace(
                go.Scatter3d(
                    x=x_axis,
                    y=y_axis,
                    z=spectral,
                    mode="lines",
                    name=run.label,
                    line=dict(width=4),
                )
            )
        figure.update_layout(
            template=theme,
            scene=dict(
                xaxis_title="frequency index",
                yaxis_title="run",
                zaxis_title="normalized magnitude",
            ),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        return figure

    def export_figure(self, figure: go.Figure, fmt: str) -> bytes:
        """Serialise ``figure`` into ``fmt`` bytes for download."""

        fmt_lower = fmt.lower()
        if fmt_lower == "html":
            html = figure.to_html(full_html=False, include_plotlyjs="cdn")
            return html.encode("utf-8")
        if fmt_lower in {"png", "svg", "pdf"}:
            return figure.to_image(format=fmt_lower)
        raise ValueError(f"Unsupported export format: {fmt}")

    @staticmethod
    def available_export_formats() -> Iterable[str]:
        """Return the available export formats."""

        return ("png", "svg", "pdf", "html")
