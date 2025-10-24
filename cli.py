#!/usr/bin/env python3
"""Click-based command-line interface entry point for the ARES solver."""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import click
import h5py
import yaml
from click.shell_completion import BashComplete, FishComplete, ZshComplete
from pydantic import BaseModel

from ares.cli_plugins import CLIPluginRegistry, discover_cli_plugins
from ares.configuration import get_config_manager
from ares.core import Result, SolverEngine
from ares.task_manager import TaskHandle

SUPPORTED_OUTPUT_FORMATS = ("json", "csv", "hdf5", "pickle")
CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"], "auto_envvar_prefix": "ARES"}


def _json_default(value: Any) -> Any:
    """Fallback serializer used when emitting JSON payloads."""

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="python")  # type: ignore[attr-defined]
    if isinstance(value, (set, tuple)):
        return list(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def _load_cli_config(path: Optional[Union[str, Path]]) -> Dict[str, Any]:
    """Load a JSON or YAML configuration mapping for CLI operations."""

    if path is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        raise click.FileError(str(file_path))
    text = file_path.read_text(encoding="utf-8")
    loader = yaml.safe_load if file_path.suffix.lower() in {".yaml", ".yml"} else None
    try:
        if loader is None:
            loaded = json.loads(text)
        else:
            loaded = loader(text)
    except json.JSONDecodeError as exc:
        # Fallback to YAML when the suffix is not explicit.
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as yaml_exc:  # pragma: no cover - re-raising combined failure
            raise click.ClickException(f"Failed to parse configuration file: {yaml_exc}") from yaml_exc
        if not isinstance(loaded, dict):
            raise click.ClickException("Configuration files must contain a mapping at the root.")
        return loaded
    except yaml.YAMLError as exc:
        raise click.ClickException(f"Failed to parse configuration file: {exc}") from exc
    if not isinstance(loaded, dict):
        raise click.ClickException("Configuration files must contain a mapping at the root.")
    return loaded


def _merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep merge of ``base`` with ``override``."""

    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_dicts(result[key], value)
        else:
            result[key] = value
    return result


def _result_payload(
    plugin: str,
    user_text: str,
    params: Dict[str, Any],
    result: Result,
    *,
    duration: Optional[float] = None,
) -> Dict[str, Any]:
    """Convert ``result`` into a serialisable mapping."""

    payload: Dict[str, Any] = {
        "plugin": plugin,
        "input_text": user_text,
        "params": params,
        "text": result.text,
        "data": result.data,
        "figures": result.figures,
        "skill_update": result.skill_update,
        "error": result.error,
        "suggestion": result.suggestion,
        "debug": result.debug_info,
        "error_id": result.error_id,
    }
    if duration is not None:
        payload["duration_seconds"] = duration
    return payload


def _write_csv(rows: Iterable[Dict[str, Any]], path: Optional[Path]) -> None:
    """Write ``rows`` to ``path`` or stdout as CSV."""

    import csv

    fieldnames = sorted({key for row in rows for key in row.keys()})
    if path is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, default=_json_default) if isinstance(value, (dict, list)) else value for key, value in row.items()})
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, default=_json_default) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def _write_hdf5(payload: Dict[str, Any], path: Path) -> None:
    """Persist ``payload`` to ``path`` in HDF5 format."""

    string_type = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as h5file:
        summary = payload.get("summary")
        if summary:
            summary_group = h5file.create_group("summary")
            for key, value in summary.items():
                summary_group.attrs[key] = json.dumps(value, default=_json_default)
        results_group = h5file.create_group("results")
        for item in payload.get("results", []):
            job_group = results_group.create_group(str(item.get("index")))
            for key, value in item.items():
                if key == "index":
                    job_group.attrs[key] = int(value)
                elif isinstance(value, (dict, list)):
                    job_group.create_dataset(key, data=json.dumps(value, default=_json_default), dtype=string_type)
                else:
                    job_group.create_dataset(key, data=str(value), dtype=string_type)


def _write_payload(
    payload: Dict[str, Any],
    *,
    output_format: str,
    output_path: Optional[Path],
) -> None:
    """Write ``payload`` using the requested ``output_format``."""

    output_format = output_format.lower()
    if output_format == "json":
        text = json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default)
        if output_path is None:
            click.echo(text)
        else:
            output_path.write_text(text, encoding="utf-8")
        return
    if output_format == "csv":
        rows = payload.get("results") or [payload]
        _write_csv(rows, output_path)
        return
    if output_format == "pickle":
        if output_path is None:
            raise click.BadParameter("Pickle output requires --output to be specified.")
        with output_path.open("wb") as handle:
            pickle.dump(payload, handle)
        return
    if output_format == "hdf5":
        if output_path is None:
            raise click.BadParameter("HDF5 output requires --output to be specified.")
        _write_hdf5(payload, output_path)
        return
    raise click.BadParameter(f"Unsupported output format: {output_format}")


def _guess_parameter_defaults(plugin: Any) -> Dict[str, Any]:
    """Return default parameter values for ``plugin`` when discoverable."""

    model = getattr(plugin, "parameter_model", None)
    if isinstance(model, type) and issubclass(model, BaseModel):
        return {name: field.get_default() for name, field in model.model_fields.items()}
    module = __import__(plugin.__class__.__module__, fromlist=["*"])
    for attribute in dir(module):
        obj = getattr(module, attribute)
        if isinstance(obj, type) and issubclass(obj, BaseModel) and attribute.lower().endswith("params"):
            return {name: field.get_default() for name, field in obj.model_fields.items()}
    return {}


@dataclass
class CLIContext:
    """Runtime context shared across CLI commands."""

    app_config_path: Optional[Path] = None
    verbose: bool = False
    quiet: bool = False
    registry: Optional[CLIPluginRegistry] = None
    engine: Optional[SolverEngine] = field(default=None, init=False)
    environment_configured: bool = field(default=False, init=False)

    def configure_environment(self) -> None:
        """Apply environment overrides before lazy engine creation."""

        if self.environment_configured:
            return
        manager = get_config_manager()
        if self.app_config_path:
            os.environ["ARES_CONFIG_PATH"] = str(self.app_config_path)
        if self.verbose and not self.quiet:
            os.environ.setdefault("ARES_LOG_LEVEL", "DEBUG")
            manager.update(["logging", "console"], True, persist=False)
        else:
            # Default and quiet modes should suppress console logging so structured
            # payloads remain the only stdout output.
            os.environ.setdefault("ARES_LOG_LEVEL", "ERROR" if self.quiet else "WARNING")
            manager.update(["logging", "console"], False, persist=False)
        self.environment_configured = True

    def ensure_engine(self) -> SolverEngine:
        """Return a cached :class:`SolverEngine`, creating it on demand."""

        self.configure_environment()
        if self.engine is None:
            get_config_manager().reload()
            self.engine = SolverEngine()
        return self.engine


@click.group(context_settings=CONTEXT_SETTINGS)
@click.option(
    "--app-config",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Override the application configuration file used by ARES.",
)
@click.option("-v", "--verbose", count=True, help="Increase logging detail for CLI operations.")
@click.option("-q", "--quiet", is_flag=True, help="Reduce output to machine-readable payloads only.")
@click.pass_context
def cli(ctx: click.Context, app_config: Optional[Path], verbose: int, quiet: bool) -> None:
    """Run ARES plugins and batch jobs from the command line."""

    if verbose and quiet:
        raise click.BadOptionUsage("--quiet", "Verbose and quiet modes cannot be combined.")
    context = CLIContext(
        app_config_path=app_config,
        verbose=bool(verbose),
        quiet=quiet,
        registry=_CLI_PLUGIN_REGISTRY,
    )
    ctx.obj = context


@cli.command("list", help="List discoverable plugins and their metadata.")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), help="Optional file to store the listing.")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["json", "table"], case_sensitive=False),
    default="json",
    help="Select JSON or table output for plugin listings.",
)
@click.pass_context
def list_plugins(ctx: click.Context, output: Optional[Path], output_format: str) -> None:
    """Emit plugin metadata as JSON or table depending on quiet mode."""

    context: CLIContext = ctx.obj
    engine = context.ensure_engine()
    available = engine.available()
    payload = {
        "plugins": {
            key: {"domain": meta[0], "purposes": list(meta[1])} for key, meta in available.items()
        },
        "discovery_errors": engine.discovery_errors,
        "plugin_errors": engine.plugin_errors,
    }
    if context.quiet or output is not None or output_format.lower() == "json":
        destination = output
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        if destination is None:
            click.echo(text)
        else:
            destination.write_text(text, encoding="utf-8")
        return
    header = f"{'Plugin':20} {'Domain':20} Purposes"
    click.echo(header)
    click.echo("-" * len(header))
    for key, meta in available.items():
        purposes = ", ".join(meta[1])
        click.echo(f"{key:20} {meta[0]:20} {purposes}")
    if engine.discovery_errors or engine.plugin_errors:
        click.echo("\nWarnings:", err=True)
        for module, error in engine.discovery_errors.items():
            click.echo(f"  discovery error in {module}: {error}", err=True)
        for plugin, error in engine.plugin_errors.items():
            click.echo(f"  plugin error for {plugin}: {error}", err=True)


def _resolve_run_inputs(
    plugin: Optional[str],
    params: Optional[str],
    params_file: Optional[Path],
    text: Optional[str],
    config_path: Optional[Path],
) -> Tuple[str, str, Dict[str, Any], Dict[str, Any]]:
    """Resolve run command inputs from CLI and optional config files."""

    config = _load_cli_config(config_path)
    resolved_plugin = plugin or config.get("plugin")
    if not resolved_plugin:
        raise click.UsageError("A plugin must be specified via --plugin or configuration file.")
    resolved_text = text if text is not None else config.get("text", "")
    merged_params = dict(config.get("params", {}))
    if params_file is not None:
        file_params = _load_cli_config(params_file)
        merged_params = _merge_dicts(merged_params, file_params)
    if params:
        try:
            inline = json.loads(params)
        except json.JSONDecodeError as exc:
            raise click.BadParameter(f"--params must be valid JSON: {exc}") from exc
        if not isinstance(inline, dict):
            raise click.BadParameter("--params must decode to a JSON object.")
        merged_params = _merge_dicts(merged_params, inline)
    output_options = config.get("output", {}) if isinstance(config.get("output"), dict) else {}
    return resolved_plugin, resolved_text, merged_params, output_options


@cli.command("run", help="Execute a single plugin invocation and emit structured results.")
@click.option("--plugin", "plugin_key", help="Plugin key to execute.")
@click.option("--text", default="", help="User text or objective passed to the plugin.")
@click.option("--params", help="JSON mapping of plugin parameters.")
@click.option("--params-file", type=click.Path(dir_okay=False, path_type=Path), help="Path to JSON/YAML parameters.")
@click.option("--config", type=click.Path(dir_okay=False, path_type=Path), help="Job configuration file merging parameters and output options.")
@click.option(
    "--output-format",
    type=click.Choice(SUPPORTED_OUTPUT_FORMATS, case_sensitive=False),
    default="json",
    help="Format used when writing the result payload.",
)
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), help="Optional file to store the result.")
@click.option("--dry-run", is_flag=True, help="Validate inputs without executing the plugin.")
@click.pass_context
def run_command(
    ctx: click.Context,
    plugin_key: Optional[str],
    text: str,
    params: Optional[str],
    params_file: Optional[Path],
    config: Optional[Path],
    output_format: str,
    output: Optional[Path],
    dry_run: bool,
) -> None:
    """Execute the requested plugin and format the resulting payload."""

    resolved_plugin, resolved_text, merged_params, config_output = _resolve_run_inputs(
        plugin_key, params, params_file, text, config
    )
    if "format" in config_output and output_format == "json":
        output_format = config_output["format"]
    if output is None and isinstance(config_output.get("path"), str):
        output = Path(config_output["path"])
    context: CLIContext = ctx.obj
    engine = context.ensure_engine()
    if dry_run:
        payload = {
            "plugin": resolved_plugin,
            "text": resolved_text,
            "params": merged_params,
            "output_format": output_format,
            "output_path": str(output) if output else None,
        }
        click.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    start = time.perf_counter()
    result = engine.route(resolved_plugin, resolved_text, merged_params)
    duration = time.perf_counter() - start
    payload = _result_payload(resolved_plugin, resolved_text, merged_params, result, duration=duration)
    _write_payload(payload, output_format=output_format, output_path=output)
    if result.error:
        raise SystemExit(1)


@dataclass
class BatchJob:
    """Structure capturing metadata for a queued batch job."""

    index: int
    params: Dict[str, Any]
    text: str
    handle: Optional[TaskHandle] = None
    started_at: float = 0.0
    result: Optional[Result] = None
    duration: Optional[float] = None
    error: Optional[str] = None


def _load_parameter_sets(
    inline_params: Sequence[str],
    files: Sequence[Path],
    config_payload: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Assemble batch parameter sets from inline values, files, and config."""

    sets: List[Dict[str, Any]] = []
    config_sets = config_payload.get("parameter_sets") or config_payload.get("batch", {}).get("parameter_sets")
    if isinstance(config_sets, list):
        for entry in config_sets:
            if isinstance(entry, dict):
                sets.append(dict(entry))
    for path in files:
        payload = _load_cli_config(path)
        if isinstance(payload.get("parameter_sets"), list):
            sets.extend([dict(item) for item in payload["parameter_sets"] if isinstance(item, dict)])
        elif isinstance(payload, list):
            sets.extend([dict(item) for item in payload if isinstance(item, dict)])
        elif isinstance(payload, dict):
            sets.append(payload)
    for blob in inline_params:
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError as exc:
            raise click.BadParameter(f"Invalid JSON parameter set: {exc}") from exc
        if isinstance(parsed, dict):
            sets.append(parsed)
        elif isinstance(parsed, list):
            sets.extend([dict(item) for item in parsed if isinstance(item, dict)])
        else:
            raise click.BadParameter("--params entries must decode to a mapping or list of mappings.")
    return sets


def _resolve_batch_inputs(
    plugin: Optional[str],
    text: Optional[str],
    inline_params: Sequence[str],
    param_files: Sequence[Path],
    config_path: Optional[Path],
) -> Tuple[str, str, List[Dict[str, Any]], Dict[str, Any]]:
    """Return batch execution inputs derived from CLI arguments and config."""

    config = _load_cli_config(config_path)
    resolved_plugin = plugin or config.get("plugin")
    if not resolved_plugin:
        raise click.UsageError("A plugin must be specified for batch execution.")
    resolved_text = text if text is not None else config.get("text", "")
    parameter_sets = _load_parameter_sets(inline_params, param_files, config)
    if not parameter_sets:
        raise click.UsageError("At least one parameter set must be provided for batch execution.")
    output_options = config.get("output", {}) if isinstance(config.get("output"), dict) else {}
    return resolved_plugin, resolved_text, parameter_sets, output_options


@cli.command("batch", help="Execute multiple parameter sets with progress reporting.")
@click.option("--plugin", "plugin_key", help="Plugin key to execute.")
@click.option("--text", default="", help="User text shared across the batch.")
@click.option("--params", "inline_params", multiple=True, help="JSON parameter set; can be repeated.")
@click.option(
    "--params-file",
    "param_files",
    multiple=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Path to JSON/YAML parameter sets (list or mapping).",
)
@click.option("--config", type=click.Path(dir_okay=False, path_type=Path), help="Batch configuration file.")
@click.option(
    "--output-format",
    type=click.Choice(SUPPORTED_OUTPUT_FORMATS, case_sensitive=False),
    default="json",
    help="Format used when persisting aggregated batch results.",
)
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), help="Optional file for aggregated results.")
@click.option("--workers", type=int, default=None, help="Override the worker concurrency for this batch run.")
@click.option("--no-progress", is_flag=True, help="Disable the interactive progress bar.")
@click.option("--dry-run", is_flag=True, help="Display resolved jobs without executing them.")
@click.pass_context
def batch_command(
    ctx: click.Context,
    plugin_key: Optional[str],
    text: str,
    inline_params: Sequence[str],
    param_files: Sequence[Path],
    config: Optional[Path],
    output_format: str,
    output: Optional[Path],
    workers: Optional[int],
    no_progress: bool,
    dry_run: bool,
) -> None:
    """Execute a batch of plugin invocations with aggregation."""

    resolved_plugin, resolved_text, parameter_sets, output_options = _resolve_batch_inputs(
        plugin_key, text, inline_params, param_files, config
    )
    if "format" in output_options and output_format == "json":
        output_format = output_options["format"]
    if output is None and isinstance(output_options.get("path"), str):
        output = Path(output_options["path"])
    context: CLIContext = ctx.obj
    if workers:
        os.environ["ARES_MAX_CONCURRENT_TASKS"] = str(max(1, workers))
    engine = context.ensure_engine()
    jobs = [BatchJob(index=index, params=params, text=resolved_text) for index, params in enumerate(parameter_sets)]
    if dry_run:
        payload = {
            "plugin": resolved_plugin,
            "jobs": [job.params for job in jobs],
            "workers": workers,
            "output_format": output_format,
            "output_path": str(output) if output else None,
        }
        click.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    pending: List[BatchJob] = []
    for job in jobs:
        job.started_at = time.perf_counter()
        handle = engine.submit(resolved_plugin, job.text, job.params)
        if handle is None:
            job.error = "Plugin not found"
            job.duration = 0.0
        else:
            job.handle = handle
            pending.append(job)
    completed = 0
    progress_bar: Optional[click.utils.ProgressBar] = None
    if not no_progress and pending:
        progress_bar = click.progressbar(length=len(pending), label="Processing batch")
        progress_bar.render_progress()
    while pending:
        remaining: List[BatchJob] = []
        for job in pending:
            try:
                result = job.handle.result(timeout=0.05)
            except TimeoutError:
                remaining.append(job)
                if context.verbose:
                    progress = job.handle.progress()
                    message = progress.message or f"{progress.percent:.1f}%"
                    click.echo(f"Job {job.index} queued ({message})", err=True)
                continue
            except Exception as exc:  # pragma: no cover - unexpected failure safeguard
                job.error = str(exc)
                job.duration = time.perf_counter() - job.started_at
            else:
                job.result = result
                job.duration = time.perf_counter() - job.started_at
                if result.error:
                    job.error = result.text or "Execution reported an error"
            if progress_bar is not None:
                progress_bar.update(1)
            completed += 1
        if progress_bar is not None and completed >= len(pending):
            progress_bar.render_finish()
        pending = remaining
    summary_records: List[Dict[str, Any]] = []
    durations: List[float] = []
    success_count = 0
    failure_count = 0
    for job in jobs:
        record: Dict[str, Any] = {
            "index": job.index,
            "params": job.params,
            "duration_seconds": job.duration,
            "error": job.error,
        }
        if job.result is not None:
            record.update(
                {
                    "result": _result_payload(resolved_plugin, job.text, job.params, job.result, duration=job.duration),
                    "success": not job.result.error,
                }
            )
            if not job.result.error:
                success_count += 1
            else:
                failure_count += 1
        else:
            record["success"] = False
            failure_count += 1
        if job.duration is not None:
            durations.append(job.duration)
        summary_records.append(record)
    average = sum(durations) / len(durations) if durations else None
    payload = {
        "plugin": resolved_plugin,
        "results": summary_records,
        "summary": {
            "total_jobs": len(jobs),
            "successful": success_count,
            "failed": failure_count,
            "average_duration": average,
        },
    }
    _write_payload(payload, output_format=output_format, output_path=output)
    if failure_count:
        raise SystemExit(1)


@cli.command("template", help="Generate run or batch configuration templates.")
@click.option("--plugin", "plugin_key", required=True, help="Plugin key used in the template.")
@click.option(
    "--mode",
    type=click.Choice(["run", "batch"], case_sensitive=False),
    default="run",
    help="Template type to generate.",
)
@click.option(
    "--format",
    "template_format",
    type=click.Choice(["json", "yaml"], case_sensitive=False),
    default="yaml",
    help="Serialization format used for the template.",
)
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), help="Optional file to store the template.")
@click.pass_context
def template_command(
    ctx: click.Context,
    plugin_key: str,
    mode: str,
    template_format: str,
    output: Optional[Path],
) -> None:
    """Emit template configuration files for common workflows."""

    context: CLIContext = ctx.obj
    engine = context.ensure_engine()
    plugin = engine.registry.get(plugin_key)
    if plugin is None:
        raise click.ClickException(f"Unknown plugin: {plugin_key}")
    defaults = _guess_parameter_defaults(plugin)
    payload: Dict[str, Any] = {
        "plugin": plugin_key,
        "text": "Describe your objective here",
    }
    if mode.lower() == "run":
        payload["params"] = defaults
        payload["output"] = {"format": "json", "path": "result.json"}
    else:
        payload["parameter_sets"] = [defaults, defaults]
        payload["output"] = {"format": "json", "path": "batch_results.json"}
        payload["workers"] = 2
    if template_format.lower() == "json":
        text = json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default)
    else:
        text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    if output is None:
        click.echo(text)
    else:
        output.write_text(text, encoding="utf-8")


@cli.command("completion", help="Generate shell completion scripts.")
@click.argument("shell", type=click.Choice(["bash", "zsh", "fish"], case_sensitive=False))
@click.pass_context
def completion_command(ctx: click.Context, shell: str) -> None:
    """Emit shell completion script for the requested ``shell``."""

    shell = shell.lower()
    prog_name = Path(sys.argv[0]).stem or "ares"
    complete_var = f"_{prog_name.upper()}_COMPLETE"
    if shell == "bash":
        generator = BashComplete(cli, {}, prog_name, complete_var)
    elif shell == "zsh":
        generator = ZshComplete(cli, {}, prog_name, complete_var)
    else:
        generator = FishComplete(cli, {}, prog_name, complete_var)
    click.echo(generator.source())


def _escape_man(text: str) -> str:
    """Escape strings for basic roff man page output."""

    return text.replace("\\", "\\\\").replace("-", "\\-")


def _generate_man_page(command: click.Command, prog_name: str) -> str:
    """Produce a minimal man page for ``command``."""

    ctx = click.Context(command, info_name=prog_name)
    help_text = command.get_help(ctx)
    sections = [
        f".TH {prog_name.upper()} 1 \"\" \"ARES\" \"User Commands\"",
        ".SH NAME",
        f"{prog_name} \\- Adaptive Resonant Solver command-line interface",
        ".SH SYNOPSIS",
        f"{prog_name} [GLOBAL OPTIONS] COMMAND [ARGS]...",
        ".SH DESCRIPTION",
        _escape_man(help_text),
    ]
    if isinstance(command, click.Group):
        sections.append(".SH COMMANDS")
        for name, sub in sorted(command.commands.items()):
            summary = (sub.help or sub.short_help or "").strip()
            sections.append(f".TP\n\\fB{name}\\fR\n{_escape_man(summary)}")
    return "\n".join(sections)


@cli.command("manpage", help="Generate a troff-formatted man page for the CLI.")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), help="Optional man page destination.")
@click.pass_context
def manpage_command(ctx: click.Context, output: Optional[Path]) -> None:
    """Render a simple man page for offline documentation."""

    prog_name = Path(sys.argv[0]).stem or "ares"
    text = _generate_man_page(cli, prog_name)
    if output is None:
        click.echo(text)
    else:
        output.write_text(text, encoding="utf-8")


_CLI_PLUGIN_REGISTRY = discover_cli_plugins()


@cli.command("extensions", help="List registered CLI extensions and any discovery issues.")
def extensions_command() -> None:
    """Summarise available CLI extension modules."""

    if not _CLI_PLUGIN_REGISTRY.entries:
        click.echo("No CLI extensions registered.")
    else:
        for entry in _CLI_PLUGIN_REGISTRY.iter_plugins():
            description = entry.description or "(no description provided)"
            click.echo(f"{entry.name}: {description}")
    if _CLI_PLUGIN_REGISTRY.load_errors:
        click.echo("\nDiscovery errors:", err=True)
        for module, error in _CLI_PLUGIN_REGISTRY.load_errors.items():
            click.echo(f"  {module}: {error}", err=True)


for entry in _CLI_PLUGIN_REGISTRY.iter_plugins():
    try:
        entry.loader(cli)
    except Exception as exc:  # pragma: no cover - defensive guard
        click.echo(f"Failed to register CLI extension {entry.name}: {exc}", err=True)


if __name__ == "__main__":
    cli()
