"""Smoke tests providing rapid feedback on core entry points."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from ares.core import Result, SolverEngine


@pytest.mark.smoke
def test_solver_engine_smoke(arithmetic_params) -> None:
    """SolverEngine should run arithmetic resonance without raising."""

    engine = SolverEngine()
    result = engine.route("arithmetic_resonance", "smoke", arithmetic_params)
    assert isinstance(result, Result)
    assert not result.error


@pytest.mark.smoke
def test_cli_list_smoke() -> None:
    """Running the CLI with --list should return JSON plugin metadata."""

    completed = subprocess.run(
        [sys.executable, "cli.py", "list"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert "arithmetic_resonance" in payload["plugins"]
