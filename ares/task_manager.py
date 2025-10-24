"""Asynchronous task management and progress reporting for ARES plugins."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

import aiofiles

from .logging_config import get_logger

try:  # pragma: no cover - optional typing import
    from typing import TYPE_CHECKING
except Exception:  # pragma: no cover - fallback for very old Python
    TYPE_CHECKING = False  # type: ignore

if TYPE_CHECKING:  # pragma: no cover - only used for static typing
    from .core import Result


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class TaskStatus(str, Enum):
    """Enumeration describing the lifecycle state of a task."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskProgress:
    """Structure returned to callers describing progress details."""

    percent: float
    message: str
    eta_seconds: Optional[float]
    queue_position: Optional[int]
    updated_at: float


@dataclass
class TaskRecord:
    """Internal structure used to track task execution state."""

    task_id: str
    plugin_key: str
    user_text: str
    params: Dict[str, Any]
    metadata: Dict[str, Any]
    status: TaskStatus = TaskStatus.QUEUED
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    completed: Optional[float] = None
    progress: float = 0.0
    message: str = ""
    eta_seconds: Optional[float] = None
    result: Optional["Result"] = None
    error: Optional[str] = None
    error_id: Optional[str] = None
    queue_position: Optional[int] = None
    attempts: int = 1
    cancel_requested: bool = False
    stream_buffer: List[Any] = field(default_factory=list)
    completion_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    async_task: Optional[asyncio.Task[Any]] = field(default=None, init=False, repr=False)

    def as_persistent_payload(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation for persistence."""

        return {
            "task_id": self.task_id,
            "plugin_key": self.plugin_key,
            "user_text": self.user_text,
            "params": self.params,
            "metadata": self.metadata,
            "attempts": self.attempts,
        }


class ProgressReporter:
    """Helper passed to plugin coroutines to emit progress and stream data."""

    def __init__(self, manager: "TaskManager", task_id: str) -> None:
        self._manager = manager
        self._task_id = task_id
        self._start = time.perf_counter()
        self._last_percent = 0.0

    def update(
        self,
        percent: float,
        *,
        message: str = "",
        eta_seconds: Optional[float] = None,
    ) -> None:
        """Update progress for the associated task."""

        if percent < 0:
            percent = 0.0
        if percent > 100:
            percent = 100.0
        if eta_seconds is None and percent > 0:
            elapsed = time.perf_counter() - self._start
            eta_seconds = max(0.0, (elapsed / (percent / 100.0)) - elapsed)
        self._last_percent = percent
        self._manager._update_progress(self._task_id, percent, message, eta_seconds)

    def increment(
        self,
        delta: float,
        *,
        message: str = "",
    ) -> None:
        """Increment progress by ``delta`` percent."""

        self.update(self._last_percent + delta, message=message)

    def stream(self, payload: Any) -> None:
        """Append a streaming payload for incremental UI updates."""

        self._manager._append_stream(self._task_id, payload)

    def raise_if_cancelled(self) -> None:
        """Raise :class:`asyncio.CancelledError` when cancellation requested."""

        if self._manager._is_cancelled(self._task_id):
            raise asyncio.CancelledError()

    @property
    def cancelled(self) -> bool:
        """Return ``True`` when cancellation has been requested."""

        return self._manager._is_cancelled(self._task_id)


class TaskHandle:
    """Synchronous interface exposed to callers for monitoring a task."""

    def __init__(self, manager: "TaskManager", task_id: str) -> None:
        self._manager = manager
        self.task_id = task_id

    def status(self) -> TaskStatus:
        """Return the current status of the task."""

        record = self._manager._get_record(self.task_id)
        return record.status

    def progress(self) -> TaskProgress:
        """Return the most recent progress snapshot."""

        record = self._manager._get_record(self.task_id)
        return TaskProgress(
            percent=record.progress,
            message=record.message,
            eta_seconds=record.eta_seconds,
            queue_position=record.queue_position,
            updated_at=time.time(),
        )

    def result(self, timeout: Optional[float] = None) -> "Result":
        """Return the task result, blocking until completion or ``timeout`` seconds."""

        record = self._manager._get_record(self.task_id)
        completed = record.completion_event.wait(timeout)
        if not completed:
            raise TimeoutError("Task did not complete before timeout")
        if record.result is None:
            raise RuntimeError("Task completed without producing a result")
        return self._manager._clone_result(record.result)

    def cancel(self) -> bool:
        """Request cancellation and return whether the task was running or queued."""

        return self._manager._cancel(self.task_id)

    def consume_stream(self) -> List[Any]:
        """Return streamed payloads accumulated since the last call."""

        return self._manager._consume_stream(self.task_id)


class TaskManager:
    """Coordinate asynchronous plugin tasks and expose monitoring primitives."""

    def __init__(
        self,
        *,
        max_concurrent: int = 2,
        storage_path: Optional[Path] = None,
    ) -> None:
        self._max_concurrent = max(1, max_concurrent)
        self._storage_path = storage_path or (DATA_DIR / "tasks.json")
        self._logger = get_logger("ares.task_manager")
        self._lock = threading.RLock()
        self._tasks: Dict[str, TaskRecord] = {}
        self._factories: Dict[str, Callable[[ProgressReporter], Awaitable["Result"]]] = {}
        self._queued_order: List[str] = []
        self._pending_recoveries: List[Dict[str, Any]] = []
        self._resume_callback: Optional[Callable[[Dict[str, Any]], None]] = None
        self._loop = asyncio.new_event_loop()
        self._queue: asyncio.Queue[str]
        self._semaphore: asyncio.Semaphore
        self._loop_ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="ares-task-loop",
            daemon=True,
        )
        self._thread.start()
        self._loop_ready.wait()
        self._load_state()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def submit(
        self,
        plugin_key: str,
        factory: Callable[[ProgressReporter], Awaitable["Result"]],
        *,
        user_text: str,
        params: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
        task_id: Optional[str] = None,
        resume: bool = False,
        attempts: Optional[int] = None,
    ) -> TaskHandle:
        """Queue a new task for execution and return a :class:`TaskHandle`."""

        with self._lock:
            if task_id is None:
                task_id = uuid.uuid4().hex
            record = self._tasks.get(task_id)
            if record is None:
                record = TaskRecord(
                    task_id=task_id,
                    plugin_key=plugin_key,
                    user_text=user_text,
                    params=dict(params),
                    metadata=dict(metadata or {}),
                    attempts=attempts or 1,
                )
                if resume and attempts is None:
                    record.attempts += 1
                self._tasks[task_id] = record
            else:
                record.status = TaskStatus.QUEUED
                record.error = None
                record.error_id = None
                record.completed = None
                record.result = None
                record.progress = 0.0
                record.message = ""
                record.eta_seconds = None
                record.cancel_requested = False
                record.stream_buffer.clear()
                if attempts is not None:
                    record.attempts = attempts
            self._factories[task_id] = factory
            self._queued_order.append(task_id)
            self._recompute_queue_positions()
            handle = TaskHandle(self, task_id)
            self._logger.info(
                "task_submitted",
                task_id=task_id,
                plugin=plugin_key,
                queue_length=len(self._queued_order),
                resume=resume,
            )
        asyncio.run_coroutine_threadsafe(self._queue.put(task_id), self._loop)
        self._persist_state()
        return handle

    def get_handle(self, task_id: str) -> Optional[TaskHandle]:
        """Return a handle for ``task_id`` when present."""

        with self._lock:
            if task_id not in self._tasks:
                return None
        return TaskHandle(self, task_id)

    def register_resumer(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Register a callback to requeue persisted tasks after startup."""

        with self._lock:
            self._resume_callback = callback
            pending = list(self._pending_recoveries)
            self._pending_recoveries.clear()
        for payload in pending:
            try:
                callback(payload)
            except Exception as exc:  # pragma: no cover - defensive guard
                self._logger.error("task_resume_failed", payload=payload, error=str(exc))

    def stats(self) -> Dict[str, Any]:
        """Return a snapshot of task counts per status."""

        with self._lock:
            counters = {status.value: 0 for status in TaskStatus}
            for record in self._tasks.values():
                counters[record.status.value] = counters.get(record.status.value, 0) + 1
        return counters

    def active_tasks(self) -> Dict[str, Dict[str, Any]]:
        """Return metadata for queued and running tasks."""

        with self._lock:
            return {
                task_id: {
                    "plugin_key": record.plugin_key,
                    "user_text": record.user_text,
                    "params": record.params,
                    "status": record.status.value,
                }
                for task_id, record in self._tasks.items()
                if record.status in {TaskStatus.QUEUED, TaskStatus.RUNNING}
            }

    # ------------------------------------------------------------------
    # Internal helpers invoked by :class:`ProgressReporter`
    # ------------------------------------------------------------------
    def _update_progress(
        self,
        task_id: str,
        percent: float,
        message: str,
        eta_seconds: Optional[float],
    ) -> None:
        with self._lock:
            record = self._get_record(task_id)
            record.progress = percent
            record.message = message
            record.eta_seconds = eta_seconds

    def _append_stream(self, task_id: str, payload: Any) -> None:
        with self._lock:
            record = self._get_record(task_id)
            record.stream_buffer.append(payload)

    def _consume_stream(self, task_id: str) -> List[Any]:
        with self._lock:
            record = self._get_record(task_id)
            payload = list(record.stream_buffer)
            record.stream_buffer.clear()
            return payload

    def _is_cancelled(self, task_id: str) -> bool:
        with self._lock:
            record = self._get_record(task_id)
            return record.cancel_requested

    # ------------------------------------------------------------------
    # Record access and cancellation
    # ------------------------------------------------------------------
    def _get_record(self, task_id: str) -> TaskRecord:
        record = self._tasks.get(task_id)
        if record is None:
            raise KeyError(f"Unknown task_id: {task_id}")
        return record

    def _cancel(self, task_id: str) -> bool:
        with self._lock:
            record = self._get_record(task_id)
            if record.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
                return False
            record.cancel_requested = True
            if task_id in self._queued_order:
                self._queued_order = [tid for tid in self._queued_order if tid != task_id]
                self._recompute_queue_positions()
        if record.async_task is not None:
            record.async_task.cancel()
        self._logger.info("task_cancel_requested", task_id=task_id)
        self._persist_state()
        return True

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    def _persist_state(self) -> None:
        asyncio.run_coroutine_threadsafe(self._persist_state_async(), self._loop)

    async def _persist_state_async(self) -> None:
        if self._storage_path is None:
            return
        directory = self._storage_path.parent
        directory.mkdir(parents=True, exist_ok=True)
        pending: List[Dict[str, Any]] = []
        with self._lock:
            for record in self._tasks.values():
                if record.status in {TaskStatus.QUEUED, TaskStatus.RUNNING} and not record.cancel_requested:
                    pending.append(record.as_persistent_payload())
        tmp_path = self._storage_path.with_suffix(".tmp")
        async with aiofiles.open(tmp_path, "w", encoding="utf-8") as file:
            await file.write(json.dumps(pending, ensure_ascii=False, indent=2))
        os.replace(tmp_path, self._storage_path)

    def _load_state(self) -> None:
        if not self._storage_path.exists():
            return
        try:
            with self._storage_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except Exception:  # pragma: no cover - defensive guard
            self._logger.warning("task_state_load_failed", path=str(self._storage_path))
            return
        if not isinstance(payload, list):
            return
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            self._pending_recoveries.append(entry)
        if payload:
            self._logger.info("task_state_loaded", recovered=len(payload))

    # ------------------------------------------------------------------
    # Event loop + worker coordination
    # ------------------------------------------------------------------
    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._queue = asyncio.Queue()
        self._semaphore = asyncio.Semaphore(self._max_concurrent)
        self._loop.create_task(self._worker())
        self._loop_ready.set()
        self._loop.run_forever()

    async def _worker(self) -> None:
        while True:
            task_id = await self._queue.get()
            try:
                await self._execute_task(task_id)
            finally:
                self._queue.task_done()

    async def _execute_task(self, task_id: str) -> None:
        record = self._get_record(task_id)
        if record.cancel_requested:
            self._mark_cancelled(record)
            self._persist_state()
            return
        factory = self._factories.get(task_id)
        if factory is None:
            self._logger.error("task_factory_missing", task_id=task_id)
            self._mark_failed(record, "Task factory missing", None)
            self._persist_state()
            return
        reporter = ProgressReporter(self, task_id)
        record.started = time.time()
        record.status = TaskStatus.RUNNING
        with self._lock:
            if task_id in self._queued_order:
                self._queued_order = [tid for tid in self._queued_order if tid != task_id]
                self._recompute_queue_positions()
        self._logger.info("task_started", task_id=task_id, plugin=record.plugin_key)
        async with self._semaphore:
            try:
                record.async_task = asyncio.create_task(factory(reporter))
                result = await record.async_task
            except asyncio.CancelledError:
                self._mark_cancelled(record)
            except Exception as exc:  # pragma: no cover - error path validated via tests
                self._mark_failed(record, str(exc), None)
            else:
                record.status = TaskStatus.COMPLETED
                record.completed = time.time()
                record.progress = max(100.0, record.progress)
                record.message = record.message or "Completed"
                record.result = result
                record.async_task = None
                record.completion_event.set()
                self._logger.info(
                    "task_completed",
                    task_id=task_id,
                    plugin=record.plugin_key,
                    duration=record.completed - (record.started or record.created),
                )
            finally:
                record.async_task = None
                if record.status in {TaskStatus.CANCELLED, TaskStatus.FAILED}:
                    record.completion_event.set()
        self._persist_state()

    def _mark_cancelled(self, record: TaskRecord) -> None:
        record.status = TaskStatus.CANCELLED
        record.completed = time.time()
        record.message = record.message or "Cancelled"
        record.progress = max(record.progress, 0.0)
        record.async_task = None
        if record.result is None:
            from .core import Result  # Local import to avoid circular dependency

            record.result = Result(
                text="Task cancelled by user.",
                data={"task_id": record.task_id},
                error=True,
            )
        record.completion_event.set()
        self._logger.info("task_cancelled", task_id=record.task_id)

    def _mark_failed(self, record: TaskRecord, error: str, error_id: Optional[str]) -> None:
        record.status = TaskStatus.FAILED
        record.completed = time.time()
        record.error = error
        record.error_id = error_id
        record.message = error
        record.async_task = None
        if record.result is None:
            from .core import Result  # Local import to avoid circular dependency

            payload: Dict[str, Any] = {"task_id": record.task_id, "error": error}
            if error_id:
                payload["error_id"] = error_id
            record.result = Result(text=error, data=payload, error=True)
        record.completion_event.set()
        self._logger.error("task_failed", task_id=record.task_id, error=error)

    def _recompute_queue_positions(self) -> None:
        for index, task_id in enumerate(self._queued_order, start=1):
            record = self._tasks.get(task_id)
            if record is not None:
                record.queue_position = index

    def _clone_result(self, result: "Result") -> "Result":
        from copy import deepcopy

        cloned = deepcopy(result)
        return cloned

