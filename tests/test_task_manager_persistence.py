"""Tests covering task manager persistence and streaming behaviour."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from ares.core import Result
from ares.task_manager import TaskManager, TaskStatus


def test_task_manager_persists_state(tmp_path: Path) -> None:
    """Task state should persist to disk and expose progress snapshots."""

    storage = tmp_path / "tasks.json"
    manager = TaskManager(max_concurrent=1, storage_path=storage)

    async def job(reporter):
        reporter.update(25.0, message="quarter")
        reporter.increment(25.0, message="half")
        reporter.stream({"partial": True})
        await asyncio.sleep(0)
        return Result(text="done", data={})

    handle = manager.submit("demo", job, user_text="", params={})
    result = handle.result(timeout=5.0)
    assert result.text == "done"
    assert handle.consume_stream()[0]["partial"] is True
    stats = manager.stats()
    assert stats[TaskStatus.COMPLETED.value] >= 1
    for _ in range(10):
        if storage.exists():
            break
        time.sleep(0.05)
    assert storage.exists()
