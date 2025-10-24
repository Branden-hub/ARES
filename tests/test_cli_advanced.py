"""Advanced behaviour tests for the Click-based ARES CLI."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import pytest
from click.testing import CliRunner

from cli import cli


@pytest.fixture()
def cli_runner() -> CliRunner:
    """Provide a :class:`CliRunner` with isolated filesystem support."""

    return CliRunner()


def test_run_command_outputs_json(cli_runner: CliRunner, arithmetic_params: dict) -> None:
    """Running the CLI ``run`` command should emit structured JSON by default."""

    params_json = json.dumps(arithmetic_params)
    result = cli_runner.invoke(
        cli,
        ["run", "--plugin", "arithmetic_resonance", "--params", params_json, "--text", "cli test"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["plugin"] == "arithmetic_resonance"
    assert not payload["error"]


def test_run_command_dry_run(cli_runner: CliRunner, arithmetic_params: dict) -> None:
    """The ``--dry-run`` flag should avoid execution while showing resolved inputs."""

    params_json = json.dumps(arithmetic_params)
    result = cli_runner.invoke(
        cli,
        ["run", "--plugin", "arithmetic_resonance", "--params", params_json, "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["plugin"] == "arithmetic_resonance"
    assert payload["params"] == arithmetic_params


def test_batch_command_dry_run(cli_runner: CliRunner, arithmetic_params: dict) -> None:
    """Batch dry-runs should enumerate resolved jobs without execution."""

    params_blob = json.dumps(arithmetic_params)
    result = cli_runner.invoke(
        cli,
        [
            "batch",
            "--plugin",
            "arithmetic_resonance",
            "--params",
            params_blob,
            "--params",
            params_blob,
            "--dry-run",
            "--no-progress",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["plugin"] == "arithmetic_resonance"
    assert len(payload["jobs"]) == 2


def test_batch_command_csv_output(cli_runner: CliRunner, arithmetic_params: dict, tmp_path: Path) -> None:
    """Batch execution should support CSV output aggregation."""

    params_blob = json.dumps(arithmetic_params)
    output_path = tmp_path / "batch.csv"
    result = cli_runner.invoke(
        cli,
        [
            "batch",
            "--plugin",
            "arithmetic_resonance",
            "--params",
            params_blob,
            "--output-format",
            "csv",
            "--output",
            str(output_path),
            "--no-progress",
        ],
    )
    assert result.exit_code == 0, result.output
    contents = output_path.read_text(encoding="utf-8").splitlines()
    assert contents, "CSV output should not be empty"
    assert contents[0].startswith("duration_seconds") or "result" in contents[0]


def test_batch_command_hdf5_output(cli_runner: CliRunner, arithmetic_params: dict, tmp_path: Path) -> None:
    """Batch execution should be able to persist HDF5 output payloads."""

    params_blob = json.dumps(arithmetic_params)
    output_path = tmp_path / "batch.h5"
    result = cli_runner.invoke(
        cli,
        [
            "batch",
            "--plugin",
            "arithmetic_resonance",
            "--params",
            params_blob,
            "--output-format",
            "hdf5",
            "--output",
            str(output_path),
            "--no-progress",
        ],
    )
    assert result.exit_code == 0, result.output
    with h5py.File(output_path, "r") as handle:
        assert "results" in handle
        assert handle["results"].keys(), "HDF5 file should contain result groups"


def test_template_generation(cli_runner: CliRunner) -> None:
    """Template generation should include plugin metadata and default structure."""

    result = cli_runner.invoke(
        cli,
        ["template", "--plugin", "arithmetic_resonance", "--mode", "run", "--format", "json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["plugin"] == "arithmetic_resonance"
    assert "params" in payload


def test_completion_script_generation(cli_runner: CliRunner) -> None:
    """Shell completion command should emit a script for bash."""

    result = cli_runner.invoke(cli, ["completion", "bash"])
    assert result.exit_code == 0, result.output
    assert "COMP_WORDS" in result.output


def test_manpage_generation(cli_runner: CliRunner) -> None:
    """Man page command should emit troff-formatted documentation."""

    result = cli_runner.invoke(cli, ["manpage"])
    assert result.exit_code == 0, result.output
    assert ".TH" in result.output.splitlines()[0]


def test_extensions_listing_includes_health(cli_runner: CliRunner) -> None:
    """Extensions command should report the built-in health CLI plugin."""

    result = cli_runner.invoke(cli, ["extensions"])
    assert result.exit_code == 0, result.output
    assert "health" in result.output
