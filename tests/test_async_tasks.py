"""Tests for asynchronous task execution and progress handling."""

from __future__ import annotations

import time

import pytest

from ares import task_manager as task_module
from ares.core import SolverEngine
from ares.task_manager import TaskStatus


pytestmark = pytest.mark.serial


@pytest.fixture(autouse=True)
def _clean_task_state() -> None:
    """Remove persisted task state between tests."""

    task_path = task_module.DATA_DIR / "tasks.json"
    if task_path.exists():
        task_path.unlink()


def _wait_for_status(handle, expected, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if handle.status() == expected:
            return
        time.sleep(0.05)
    pytest.fail(f"Task did not reach {expected} before timeout")


def test_submit_and_complete_task() -> None:
    engine = SolverEngine()
    handle = engine.submit(
        "arithmetic_resonance",
        "test", 
        {"steps": 6, "N": 101, "Pmax": 43, "sigma": 0.5, "t": 4.0},
    )
    assert handle is not None
    result = handle.result(timeout=10.0)
    assert result.error is False
    assert "Arithmetic Resonance" in result.text


def test_progress_and_stream_updates() -> None:
    engine = SolverEngine()
    handle = engine.submit(
        "arithmetic_resonance",
        "progress", 
        {"steps": 12, "N": 101, "Pmax": 43, "sigma": 0.55, "t": 6.0},
    )
    assert handle is not None
    progress = handle.progress()
    assert 0.0 <= progress.percent <= 100.0
    streams = []
    deadline = time.time() + 5.0
    while time.time() < deadline and not streams:
        streams.extend(handle.consume_stream())
        if streams:
            break
        time.sleep(0.05)
    assert streams, "expected at least one streaming update"
    result = handle.result(timeout=10.0)
    assert result.error is False


def test_cancel_task() -> None:
    engine = SolverEngine()
    handle = engine.submit(
        "arithmetic_resonance",
        "cancel", 
        {"steps": 64, "N": 101, "Pmax": 83, "sigma": 0.45, "t": 8.0},
    )
    assert handle is not None
    cancelled = handle.cancel()
    assert cancelled is True
    _wait_for_status(handle, TaskStatus.CANCELLED)
    result = handle.result(timeout=10.0)
    assert result.error is True
    assert "cancel" in result.text.lower()
