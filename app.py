
"""Streamlit application entry point for the ARES visual interface."""

from __future__ import annotations

import copy
import streamlit as st

from ares.configuration import get_config_manager
from ares.core import SolverEngine
from ares.plotting import PlotManager
from ares.task_manager import TaskStatus


def _format_eta(seconds: float | None) -> str:
    """Return a human-readable ETA string."""

    if seconds is None:
        return "Calculating…"
    seconds = max(0, int(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    parts.append(f"{sec}s")
    return " ".join(parts)

config_manager = get_config_manager()
app_config = config_manager.config

st.set_page_config(
    page_title="ARES — Adaptive Resonant Solver",
    layout=app_config.ui.layout,
)

st.title("ARES — Adaptive Resonant Solver")
st.caption("Generalized, self-adapting, chat-driven algorithmic program with pluggable domains.")

if "engine" not in st.session_state:
    st.session_state.engine = SolverEngine()
engine = st.session_state.engine

if "plot_manager" not in st.session_state:
    st.session_state.plot_manager = PlotManager()
plot_manager: PlotManager = st.session_state.plot_manager

st.session_state.setdefault("chat", [])
st.session_state.setdefault("tasks", {})
st.session_state.setdefault("stream_history", {})

with st.sidebar:
    st.header("Controls")
    opts = engine.available()
    plugin_keys = list(opts.keys())
    if not plugin_keys:
        st.error("No plugins are currently enabled. Enable a plugin in the configuration panel.")
        st.stop()
    default_plugin = app_config.defaults.plugin
    default_index = plugin_keys.index(default_plugin) if default_plugin in plugin_keys else 0
    plugin_key = st.selectbox(
        "Domain / Plugin",
        plugin_keys,
        index=default_index,
        format_func=lambda k: f"{k} — {opts[k][0]}",
    )
    st.write("**Purposes**:", ", ".join(opts[plugin_key][1]))
    debug_mode = st.checkbox(
        "Debug mode",
        value=engine.debug,
        help="Toggle verbose error reporting.",
    )
    if debug_mode != engine.debug:
        engine.debug = debug_mode
        config_manager.update(
            ["defaults", "debug"],
            debug_mode,
            persist=app_config.ui.autosave_runtime_updates,
        )
    st.divider()
    params = engine.registry[plugin_key].ui_params(st)
    st.divider()
    teach = st.checkbox("Teach new skill (Custom Skill plugin)", value=False)
    if teach:
        st.info("Go to 'Custom Skill' plugin and define a new skill JSON; it will be saved locally.")
    health = engine.health().get(plugin_key, {"status": "unknown"})
    st.subheader("Plugin health")
    st.write(f"Status: {health.get('status', 'unknown')}")
    for key, value in health.items():
        if key == "status":
            continue
        st.write(f"{key}: {value}")
    cache_snapshot = engine.cache_stats().get(plugin_key, {})
    if cache_snapshot:
        st.subheader("Cache management")
        for name, meta in cache_snapshot.items():
            st.write(f"**{name}** — backend: {meta['backend']} (requested: {meta.get('backend_requested', meta['backend'])})")
            st.write(
                f"Hits: {meta['hits']} | Misses: {meta['misses']} | Hit rate: {meta['hit_rate']:.2%}"
            )
            st.write(
                f"Entries: {meta['entries']} | Warmed: {meta['warmed_keys']} | Memory: {meta['size_bytes']} B"
            )
        if st.button("Clear plugin cache", key=f"clear-cache-{plugin_key}"):
            engine.clear_cache(plugin_key)
            st.success("Cache cleared for selected plugin.")

    queue_stats = engine.task_stats()
    if any(queue_stats.values()):
        st.subheader("Task queue")
        for state, count in queue_stats.items():
            st.caption(f"{state.title()}: {count}")

    perf_summary = engine.performance_monitor.summary()
    st.subheader("Performance overview")
    st.write(
        f"Profiled runs: {perf_summary.get('runs', 0)} | Alerts: {perf_summary.get('alerts', 0)}"
    )
    st.write(
        f"Avg duration: {perf_summary.get('avg_duration', 0.0):.3f}s | Avg memory: {perf_summary.get('avg_memory_mb', 0.0):.1f} MB"
    )
    comparison = engine.performance_monitor.comparison_for(plugin_key)
    if comparison:
        st.caption("Baseline vs optimised metrics")
        st.write(
            f"Duration: {comparison['baseline_duration']:.3f}s → {comparison['optimized_duration']:.3f}s"
        )
        st.write(
            f"Memory: {comparison['baseline_memory_mb']:.1f} MB → {comparison['optimized_memory_mb']:.1f} MB"
        )

    st.divider()
    st.header("Visualisation")
    available_runs = plot_manager.list_runs(plugin_key)
    run_ids = [run.run_id for run in available_runs]
    run_label_lookup = {run.run_id: run.label for run in available_runs}

    available_templates = ["plotly", "plotly_dark", "ggplot2", "seaborn", "simple_white"]
    current_template = app_config.ui.theme
    template = st.selectbox(
        "Plot theme",
        options=available_templates,
        index=available_templates.index(current_template)
        if current_template in available_templates
        else 0,
        key=f"template-{plugin_key}",
    )
    color_defaults = st.text_input(
        "Line colours (comma separated)",
        value=",".join(app_config.ui.color_palette),
        key=f"colors-{plugin_key}",
        help="Override the colour cycle used for overlayed runs.",
    )
    color_palette = [colour.strip() for colour in color_defaults.split(",") if colour.strip()]
    animate_series = st.checkbox(
        "Animate probability series", value=False, key=f"animate-{plugin_key}"
    )
    show_3d = st.checkbox(
        "Show 3D spectral view", value=False, key=f"spectral-3d-{plugin_key}"
    )
    overlay_selection = st.multiselect(
        "Overlay runs",
        options=run_ids,
        default=run_ids[: min(3, len(run_ids))],
        format_func=lambda run_id: run_label_lookup.get(run_id, run_id),
        key=f"overlay-{plugin_key}",
        help="Select historical runs to plot together for comparison.",
    )
    compare_left = compare_right = None
    if run_ids:
        compare_left = st.selectbox(
            "Comparison left",
            options=run_ids,
            format_func=lambda run_id: run_label_lookup.get(run_id, run_id),
            index=0,
            key=f"compare-left-{plugin_key}",
        )
        compare_right = st.selectbox(
            "Comparison right",
            options=run_ids,
            format_func=lambda run_id: run_label_lookup.get(run_id, run_id),
            index=1 if len(run_ids) > 1 else 0,
            key=f"compare-right-{plugin_key}",
        )
    st.caption("Historical runs are cached for this session to enable visual comparison.")
    st.subheader("Axis labels")
    prob_x = st.text_input("Probability X axis", value="step", key=f"prob-x-{plugin_key}")
    prob_y = st.text_input("Probability Y axis", value="probability", key=f"prob-y-{plugin_key}")
    prob_legend = st.text_input(
        "Probability legend title", value="Runs", key=f"prob-leg-{plugin_key}"
    )
    spec_x = st.text_input(
        "Spectral X axis", value="frequency index", key=f"spec-x-{plugin_key}"
    )
    spec_y = st.text_input(
        "Spectral Y axis", value="normalized magnitude", key=f"spec-y-{plugin_key}"
    )
    spec_legend = st.text_input(
        "Spectral legend title", value="Runs", key=f"spec-leg-{plugin_key}"
    )

    if app_config.ui.enable_configuration_editor:
        with st.expander("Configuration", expanded=False):
            preset_names = list(app_config.presets.keys())
            with st.form("configuration-form"):
                preset_selection = st.selectbox(
                    "Preset",
                    options=preset_names or ["<none>"],
                    index=
                    (preset_names.index(app_config.defaults.preset)
                     if app_config.defaults.preset in preset_names
                     else 0),
                    disabled=not preset_names,
                )
                log_level_options = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
                log_level = st.selectbox(
                    "Log level",
                    options=log_level_options,
                    index=log_level_options.index(app_config.logging.level)
                    if app_config.logging.level in log_level_options
                    else 1,
                )
                layout_choice = st.selectbox(
                    "Layout",
                    options=["wide", "centered"],
                    index=["wide", "centered"].index(app_config.ui.layout)
                    if app_config.ui.layout in {"wide", "centered"}
                    else 0,
                )
                plugin_toggles = {}
                toggle_keys = sorted(set(app_config.plugins.keys()) | set(opts.keys()))
                for key in toggle_keys:
                    plugin_settings = app_config.plugins.get(key)
                    enabled_default = True if plugin_settings is None else plugin_settings.enabled
                    plugin_toggles[key] = st.checkbox(
                        f"Enable {key}",
                        value=enabled_default,
                    )
                submitted = st.form_submit_button("Save configuration")
            if submitted:
                persist = app_config.ui.autosave_runtime_updates
                updates_applied = False
                if preset_names and preset_selection != app_config.defaults.preset:
                    config_manager.apply_preset(preset_selection, persist=persist)
                    updates_applied = True
                else:
                    if log_level != app_config.logging.level:
                        config_manager.update(["logging", "level"], log_level, persist=persist)
                        updates_applied = True
                    if layout_choice != app_config.ui.layout:
                        config_manager.update(["ui", "layout"], layout_choice, persist=persist)
                        updates_applied = True
                    palette_list = [colour.strip() for colour in color_defaults.split(",") if colour.strip()]
                    if palette_list != app_config.ui.color_palette:
                        config_manager.update(["ui", "color_palette"], palette_list, persist=persist)
                        updates_applied = True
                    if template != app_config.ui.theme:
                        config_manager.update(["ui", "theme"], template, persist=persist)
                        updates_applied = True
                    for key, enabled in plugin_toggles.items():
                        existing = app_config.plugins.get(key)
                        existing_value = True if existing is None else existing.enabled
                        if enabled != existing_value:
                            config_manager.update(["plugins", key, "enabled"], enabled, persist=persist)
                            updates_applied = True
                if updates_applied:
                    st.success("Configuration updated.")
                    st.experimental_rerun()
                else:
                    st.info("No configuration changes detected.")

st.subheader("Chat")
for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_text = st.chat_input("Describe your objective, constraints, or ask a question.")
if user_text:
    st.session_state.chat.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.write(user_text)
    handle = engine.submit(plugin_key, user_text, params)
    if handle is None:
        with st.chat_message("assistant"):
            st.error(f"Unknown plugin '{plugin_key}'.")
            st.info("Use the selector to choose an available plugin.")
    else:
        st.session_state.tasks[handle.task_id] = {
            "plugin_key": plugin_key,
            "user_text": user_text,
            "params": copy.deepcopy(params),
        }
        st.session_state.stream_history[handle.task_id] = []
        st.experimental_rerun()

for task_id, metadata in engine.active_tasks().items():
    st.session_state.tasks.setdefault(
        task_id,
        {
            "plugin_key": metadata.get("plugin_key", plugin_key),
            "user_text": metadata.get("user_text", ""),
            "params": copy.deepcopy(metadata.get("params", {})),
        },
    )
    st.session_state.stream_history.setdefault(task_id, [])

tasks_to_remove: list[str] = []
for task_id, task_info in list(st.session_state.tasks.items()):
    handle = engine.get_task_handle(task_id)
    if handle is None:
        continue
    new_items = handle.consume_stream()
    if new_items:
        st.session_state.stream_history.setdefault(task_id, []).extend(new_items)
    status = handle.status()
    progress = handle.progress()
    if status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
        result = handle.result()
        with st.chat_message("assistant"):
            if result.error:
                st.error(result.text)
                if result.suggestion:
                    st.info(result.suggestion)
                data_payload = result.data if isinstance(result.data, dict) else {}
                error_id = data_payload.get("error_id")
                if error_id:
                    st.caption(f"Error reference: {error_id}")
                if result.debug_info and debug_mode:
                    st.code(result.debug_info, language="text")
            else:
                st.write(result.text)
                performance_payload = (
                    result.data.get("performance") if isinstance(result.data, dict) else None
                )
                if isinstance(performance_payload, dict):
                    st.markdown("#### Performance metrics")
                    metrics_cols = st.columns(3)
                    metrics_cols[0].metric(
                        "Duration", f"{performance_payload.get('duration_seconds', 0.0):.3f}s"
                    )
                    metrics_cols[1].metric(
                        "CPU", f"{performance_payload.get('cpu_seconds', 0.0):.3f}s"
                    )
                    metrics_cols[2].metric(
                        "Memory", f"{performance_payload.get('memory_mb', 0.0):.1f} MB"
                    )
                    baseline = performance_payload.get("baseline")
                    if isinstance(baseline, dict):
                        st.caption(
                            "Baseline: "
                            f"{baseline.get('duration_seconds', 0.0):.3f}s, "
                            f"{baseline.get('memory_mb', 0.0):.1f} MB"
                        )
                    if performance_payload.get("alerts"):
                        for alert in performance_payload["alerts"]:
                            st.warning(alert)
                    recommendation = performance_payload.get("recommendation")
                    if recommendation:
                        st.info(recommendation)
                recorded_run = plot_manager.record_run(
                    task_info["plugin_key"], task_info["params"], result.data
                )
                refreshed_runs = plot_manager.list_runs(task_info["plugin_key"])
                if overlay_selection:
                    selected_runs = [
                        run for run in refreshed_runs if run.run_id in overlay_selection
                    ] or [recorded_run]
                else:
                    selected_runs = [recorded_run]

                probability_labels = {"x": prob_x, "y": prob_y, "legend": prob_legend}
                spectral_labels = {"x": spec_x, "y": spec_y, "legend": spec_legend}

                probability_fig = plot_manager.build_probability_figure(
                    selected_runs, color_palette, probability_labels, template, animate_series
                )
                if probability_fig.data:
                    st.plotly_chart(
                        probability_fig,
                        use_container_width=True,
                        config={
                            "displaylogo": False,
                            "responsive": True,
                            "toImageButtonOptions": {
                                "format": "png",
                                "filename": f"{task_info['plugin_key']}_probabilities",
                                "scale": 2,
                            },
                        },
                    )
                    with st.expander("Export probability plot"):
                        for export_format in PlotManager.available_export_formats():
                            try:
                                payload = plot_manager.export_figure(
                                    probability_fig, export_format
                                )
                            except Exception as exc:  # pragma: no cover - depends on optional deps
                                st.warning(
                                    f"Unable to export as {export_format.upper()}: {exc}",
                                    icon="⚠️",
                                )
                                continue
                            mime = {
                                "png": "image/png",
                                "svg": "image/svg+xml",
                                "pdf": "application/pdf",
                                "html": "text/html",
                            }[export_format]
                            st.download_button(
                                label=f"Download {export_format.upper()}",
                                data=payload,
                                file_name=f"{task_info['plugin_key']}_probabilities.{export_format}",
                                mime=mime,
                            )

                spectral_fig = plot_manager.build_spectral_figure(
                    selected_runs, color_palette, spectral_labels, template
                )
                if spectral_fig.data:
                    st.plotly_chart(
                        spectral_fig,
                        use_container_width=True,
                        config={
                            "displaylogo": False,
                            "responsive": True,
                            "toImageButtonOptions": {
                                "format": "png",
                                "filename": f"{task_info['plugin_key']}_spectral",
                                "scale": 2,
                            },
                        },
                    )
                    with st.expander("Export spectral plot"):
                        for export_format in PlotManager.available_export_formats():
                            try:
                                payload = plot_manager.export_figure(
                                    spectral_fig, export_format
                                )
                            except Exception as exc:  # pragma: no cover - depends on optional deps
                                st.warning(
                                    f"Unable to export as {export_format.upper()}: {exc}",
                                    icon="⚠️",
                                )
                                continue
                            mime = {
                                "png": "image/png",
                                "svg": "image/svg+xml",
                                "pdf": "application/pdf",
                                "html": "text/html",
                            }[export_format]
                            st.download_button(
                                label=f"Download {export_format.upper()}",
                                data=payload,
                                file_name=f"{task_info['plugin_key']}_spectral.{export_format}",
                                mime=mime,
                            )
        st.session_state.chat.append({"role": "assistant", "content": result.text})
        tasks_to_remove.append(task_id)
    else:
        with st.chat_message("assistant"):
            st.write(f"Processing {task_info['plugin_key']} request…")
            st.progress(progress.percent / 100.0)
            if progress.message:
                st.caption(progress.message)
            if progress.queue_position and progress.queue_position > 1:
                st.caption(f"Queue position: {progress.queue_position}")
            st.caption(f"Estimated time remaining: {_format_eta(progress.eta_seconds)}")
            stream_entries = st.session_state.stream_history.get(task_id, [])
            if stream_entries:
                st.markdown("**Live updates**")
                for item in stream_entries:
                    if isinstance(item, dict) and item.get("type") == "probability":
                        st.write(f"Step {item['step']}: {item['value']:.4f}")
                    else:
                        st.write(item)
            if st.button("Cancel computation", key=f"cancel-{task_id}"):
                engine.cancel_task(task_id)
                st.warning("Cancellation requested. The task will stop shortly.")

for task_id in tasks_to_remove:
    st.session_state.tasks.pop(task_id, None)
    st.session_state.stream_history.pop(task_id, None)

            if show_3d and spectral_fig.data:
                spectral_3d_fig = plot_manager.build_spectral_3d_figure(
                    selected_runs, template
                )
                if spectral_3d_fig.data:
                    st.plotly_chart(
                        spectral_3d_fig,
                        use_container_width=True,
                        config={"displaylogo": False, "responsive": True},
                    )

            if compare_left and compare_right and refreshed_runs:
                comparison_runs = [
                    run
                    for run in refreshed_runs
                    if run.run_id in {compare_left, compare_right}
                ]
                if len(comparison_runs) == 2:
                    left_run = next(run for run in comparison_runs if run.run_id == compare_left)
                    right_run = next(
                        run for run in comparison_runs if run.run_id == compare_right
                    )
                    col_left, col_right = st.columns(2)
                    left_fig = plot_manager.build_probability_figure(
                        [left_run], color_palette, probability_labels, template, False
                    )
                    right_fig = plot_manager.build_probability_figure(
                        [right_run], color_palette, probability_labels, template, False
                    )
                    with col_left:
                        st.subheader(f"{left_run.label}")
                        st.plotly_chart(
                            left_fig,
                            use_container_width=True,
                            config={"displaylogo": False, "responsive": True},
                        )
                    with col_right:
                        st.subheader(f"{right_run.label}")
                        st.plotly_chart(
                            right_fig,
                            use_container_width=True,
                            config={"displaylogo": False, "responsive": True},
                        )

st.divider()
st.write("**Installed plugins**")
for k, (dom, purp) in engine.available().items():
    st.write(f"- `{k}` — domain: {dom}; purposes: {', '.join(purp)}")
