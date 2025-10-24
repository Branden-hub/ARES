"""Tests for error handling, logging, and timeout pathways."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from ares.core import Result, SolverEngine
from ares.plugin_system import Plugin


class SlowPlugin(Plugin):
    """Plugin that deliberately sleeps to trigger timeout handling."""

    name = "Slow Test"
    domain = "Test"
    purposes = ["Timeout"]
    plugin_key = "test_slow"

    def __init__(self) -> None:
        super().__init__()

    def run(self, user_text: str, params: dict, memory: dict) -> Result:
        time.sleep(0.2)
        return Result(text="completed", data={})


@pytest.fixture(autouse=True)
def configure_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure logs and error reports are written to a temporary directory."""

    monkeypatch.setenv("ARES_LOG_PATH", str(tmp_path / "ares.log"))
    monkeypatch.setenv("ARES_ERROR_DIR", str(tmp_path / "errors"))
    # Update already-imported modules to honour the temporary directory.
    from ares import error_reporting

    error_reporting.ERROR_DIR = tmp_path / "errors"
    error_reporting.ERROR_DIR.mkdir(parents=True, exist_ok=True)


def test_route_reports_validation_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The solver should surface validation errors with suggestions and error IDs."""

    monkeypatch.setenv("ARES_DEBUG", "1")
    engine = SolverEngine()
    result = engine.route("arithmetic_resonance", "", {"N": 4})

    assert result.error is True
    assert result.suggestion is not None
    assert result.error_id is not None
    error_file = tmp_path / "errors" / f"{result.error_id}.json"
    assert error_file.exists()


def test_route_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Timeouts should return structured error results."""

    monkeypatch.setenv("ARES_PLUGIN_TIMEOUT", "0.05")
    engine = SolverEngine()
    slow = SlowPlugin()
    engine.registry[slow.plugin_key] = slow
    engine.health_status[slow.plugin_key] = {"status": "ok"}

    result = engine.route(slow.plugin_key, "", {})

    assert result.error is True
    assert "timeout" in result.text.lower()
    assert result.error_id is not None
