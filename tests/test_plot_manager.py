"""Tests for the PlotManager interactive visualisation helper."""

from ares.plotting import PlotManager


def test_plot_manager_records_and_builds_figures(monkeypatch) -> None:
    """PlotManager should store runs and create probability/spectral figures."""

    manager = PlotManager(max_history=5)
    manager.record_run(
        "demo",
        {"alpha": 1},
        {"probs": [0.1, 0.2, 0.3], "spectral": [0.2, 0.5, 0.3]},
        label="first",
    )
    manager.record_run(
        "demo",
        {"alpha": 2},
        {"probs": [0.3, 0.2, 0.1], "spectral": [0.4, 0.4, 0.2]},
        label="second",
    )
    runs = manager.list_runs("demo")
    assert len(runs) == 2

    probability_fig = manager.build_probability_figure(
        runs,
        colors=["#123456", "#654321"],
        axis_labels={"x": "step", "y": "probability", "legend": "Runs"},
        theme="plotly",
        animate=False,
    )
    assert probability_fig.data, "Expected probability traces to be created"

    spectral_fig = manager.build_spectral_figure(
        runs,
        colors=["#123456", "#654321"],
        axis_labels={"x": "frequency", "y": "magnitude", "legend": "Runs"},
        theme="plotly",
    )
    assert spectral_fig.data, "Expected spectral traces to be created"

    spectral_3d = manager.build_spectral_3d_figure(runs, "plotly")
    assert spectral_3d.data, "Expected 3D traces to be created"

    html_payload = manager.export_figure(probability_fig, "html")
    assert html_payload.startswith(b"<div"), "HTML export should produce markup output"
    def fake_to_image(self, format="png"):
        return b"image-bytes"

    monkeypatch.setattr(type(probability_fig), "to_image", fake_to_image)
    png_payload = manager.export_figure(probability_fig, "png")
    assert png_payload == b"image-bytes"
    assert "html" in tuple(PlotManager.available_export_formats())
