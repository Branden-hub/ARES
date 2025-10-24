
"""Core runtime primitives for the ARES plugin framework.

The module exposes persistence helpers, dataclasses used for message passing,
and the main :class:`SolverEngine` that orchestrates plugin discovery and
execution.
"""

import asyncio
import copy
import json
import os
import pathlib
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple, TypeVar

from .configuration import AppConfig, ConfigManager, get_config_manager
from .error_reporting import report_error
from .exceptions import (
    AresError,
    ComputationError,
    OperationTimeoutError,
    PluginError,
    ResourceLimitError,
    ValidationError,
)
from .logging_config import get_logger
from .performance import PerformanceLimits, get_performance_monitor
from .plugin_system import Plugin, PluginRegistry, discover_plugins
from .task_manager import TaskHandle, TaskManager

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .task_manager import ProgressReporter
    from .performance import PerformanceSnapshot

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True, parents=True)
MEM_PATH = DATA_DIR / "memory.json"
SKILLS_PATH = DATA_DIR / "skills.json"

# ---------------- Memory + Skills ----------------

T = TypeVar("T")


def _load_json(path: pathlib.Path, default: T) -> T:
    """Load JSON from ``path`` falling back to ``default`` on failure."""

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        # The caller-provided default mirrors the expected shape, so we return
        # it if the file is missing or malformed.
        return default


def _save_json(path: pathlib.Path, obj: Any) -> None:
    """Persist ``obj`` as JSON atomically by writing to a temporary file."""

    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as file:
        json.dump(obj, file, indent=2)
    # ``os.replace`` performs an atomic rename on most platforms, ensuring the
    # target file is either the old or new version even if the process crashes.
    os.replace(tmp, path)


def load_memory() -> Dict[str, Any]:
    """Return the persisted solver memory structure."""

    return _load_json(MEM_PATH, {"history": [], "runs": []})


def save_memory(mem: Dict[str, Any]) -> None:
    """Persist the ``mem`` structure to disk."""

    _save_json(MEM_PATH, mem)


def load_skills() -> Dict[str, Any]:
    """Load all registered custom skills from disk."""

    return _load_json(SKILLS_PATH, {"skills": {}})


def save_skills(skills: Dict[str, Any]) -> None:
    """Persist the provided custom ``skills`` mapping."""

    _save_json(SKILLS_PATH, skills)

# ---------------- Message / Result ----------------

@dataclass
class Message:
    """Represent a chat-style exchange between the user and the solver."""

    role: str
    content: str
    meta: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Result:
    """Container for plugin execution results and optional artifacts."""

    text: str
    data: Dict[str, Any] = field(default_factory=dict)
    figures: List[Tuple[str, Any]] = field(default_factory=list)  # (title, visualisation)
    skill_update: Optional[Dict[str, Any]] = None
    error: bool = False
    suggestion: Optional[str] = None
    debug_info: Optional[str] = None
    error_id: Optional[str] = None

# ---------------- Engine ----------------

class SolverEngine:
    """Coordinate plugin discovery, execution, and persistence management."""

    def __init__(self, *, disabled_plugins: Optional[Iterable[str]] = None) -> None:
        self.memory: Dict[str, Any] = load_memory()
        self.skills: Dict[str, Any] = load_skills()
        self._state_lock = threading.RLock()
        self.config_manager: ConfigManager = get_config_manager()
        self.config: AppConfig = self.config_manager.config
        perf_settings = self.config.performance
        self.performance_monitor = get_performance_monitor(
            PerformanceLimits(
                cpu_seconds=perf_settings.cpu_limit_seconds,
                memory_mb=perf_settings.memory_limit_mb,
                history=perf_settings.history,
                alert_cpu_ratio=perf_settings.alert_cpu_ratio,
                alert_memory_ratio=perf_settings.alert_memory_ratio,
            )
        )
        self._initial_disabled = set(disabled_plugins or [])
        self._config_disabled = {
            key for key, settings in self.config.plugins.items() if settings and not settings.enabled
        }
        self._disabled_plugins = set(self._initial_disabled | self._config_disabled)
        self._effective_disabled = set(self._disabled_plugins)
        self.config_manager.register_callback(self._handle_config_update)
        self.plugin_registry: Optional[PluginRegistry] = None
        self.discovery_errors: Dict[str, str] = {}
        self.plugin_errors: Dict[str, str] = {}
        self.logger = get_logger("ares.solver_engine")
        self.debug = self._resolve_debug_flag()
        self.timeout: Optional[float] = self.config.defaults.timeout_seconds
        self.health_status: Dict[str, Dict[str, Any]] = {}
        self.registry: Dict[str, Plugin] = self._load_plugins()
        self.health_status = self._run_health_checks(self.registry)
        concurrency = self._resolve_concurrency()
        self.task_manager = TaskManager(max_concurrent=concurrency)
        self.task_manager.register_resumer(self._resume_task)

    def _load_plugins(self) -> Dict[str, Plugin]:
        """Discover available plugins and instantiate enabled entries."""

        self.logger.info("plugin_discovery_start", disabled=list(self._disabled_plugins))
        registry = discover_plugins(disabled=self._disabled_plugins)
        self.plugin_registry = registry
        self.discovery_errors = {module: str(exc) for module, exc in registry.load_errors.items()}
        self.plugin_errors = {key: str(exc) for key, exc in registry.errors.items()}
        active = registry.active_plugins()
        self.logger.info(
            "plugin_discovery_end",
            active=list(active.keys()),
            discovery_errors=self.discovery_errors,
            plugin_errors=self.plugin_errors,
        )
        return active

    def _run_health_checks(self, registry: Dict[str, Plugin]) -> Dict[str, Dict[str, Any]]:
        """Execute health checks on all active plugins."""

        status: Dict[str, Dict[str, Any]] = {}
        for key, plugin in registry.items():
            try:
                status[key] = plugin.health_check()
            except Exception as exc:  # pragma: no cover - defensive guard
                status[key] = {"status": "error", "error": str(exc)}
                self.logger.error("plugin_health_check_failed", plugin=key, error=str(exc))
            else:
                self.logger.debug("plugin_health_check", plugin=key, status=status[key])
        return status

    def available(self) -> Dict[str, Tuple[str, Iterable[str]]]:
        """Return a mapping of plugin keys to metadata for CLI discovery."""

        meta = {}
        if self.plugin_registry is None:
            return meta
        for key, info in self.plugin_registry.available_metadata().items():
            if not info.get("enabled", True):
                continue
            meta[key] = (str(info.get("domain", "")), tuple(info.get("purposes", ())))
        return meta

    def health(self) -> Dict[str, Dict[str, Any]]:
        """Return cached health information for active plugins."""

        return dict(self.health_status)

    def teach_skill(self, name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a new custom skill and update the in-memory registry."""

        with self._state_lock:
            skills = self.skills
            skills.setdefault("skills", {})[name] = spec
            save_skills(skills)
            self.skills = skills
        return {"saved": True, "name": name, "spec": spec}

    def route(self, plugin_key: str, user_text: str, params: Dict[str, Any]) -> Result:
        """Execute the requested plugin while recording solver state."""

        if plugin_key not in self.registry:
            message = f"Unknown plugin: {plugin_key}"
            self.logger.error("plugin_not_found", plugin=plugin_key)
            return Result(
                text=message,
                error=True,
                suggestion="Use the --list option or UI selector to choose an available plugin.",
            )
        plugin = self.registry[plugin_key]
        bound_logger = self.logger.bind(plugin=plugin_key)
        with self._state_lock:
            memory_bytes = len(json.dumps(self.memory, default=str).encode("utf-8"))
        normalized_params = self._normalize_params(params)
        serialized_params = self._serialize_params(normalized_params)
        context = {
            "plugin": plugin_key,
            "params": serialized_params,
            "user_text": user_text,
            "memory_bytes": memory_bytes,
        }
        timeout_value = self._resolve_timeout()
        start = time.perf_counter()
        bound_logger.info(
            "plugin_execution_started",
            params=serialized_params,
            memory_bytes=memory_bytes,
            timeout=timeout_value,
        )
        handle = self._submit_task(plugin_key, plugin, user_text, normalized_params, serialized_params)
        try:
            if timeout_value and timeout_value > 0:
                res = handle.result(timeout=timeout_value)
            else:
                res = handle.result()
        except TimeoutError:
            handle.cancel()
            elapsed = time.perf_counter() - start
            exc = OperationTimeoutError(
                (
                    f"Plugin '{plugin_key}' exceeded the {timeout_value:.2f}s timeout"
                    if timeout_value
                    else "Plugin execution timed out."
                ),
                suggestion=(
                    "Reduce input complexity, adjust the timeout preset, or set ARES_PLUGIN_TIMEOUT."
                ),
                context=context,
            )
            bound_logger.error("plugin_execution_timeout", elapsed=elapsed, timeout=timeout_value)
            return self._handle_plugin_error(plugin_key, exc, context)
        except Exception as exc:  # pragma: no cover - safeguard for unforeseen failures
            bound_logger.error("plugin_execution_unexpected_error", error=str(exc))
            return self._handle_unexpected_exception(plugin_key, exc, context)
        elapsed = time.perf_counter() - start
        bound_logger.info(
            "plugin_execution_completed",
            elapsed=elapsed,
            result_keys=list(res.data.keys()),
            error=res.error,
        )
        return res

    def submit(
        self, plugin_key: str, user_text: str, params: Dict[str, Any]
    ) -> Optional[TaskHandle]:
        """Submit a plugin execution request and return a task handle."""

        plugin = self.registry.get(plugin_key)
        if plugin is None:
            self.logger.error("plugin_not_found", plugin=plugin_key)
            return None
        normalized_params = self._normalize_params(params)
        serialized_params = self._serialize_params(normalized_params)
        return self._submit_task(plugin_key, plugin, user_text, normalized_params, serialized_params)

    def _submit_task(
        self,
        plugin_key: str,
        plugin: Plugin,
        user_text: str,
        normalized_params: Any,
        serialized_params: Any,
    ) -> TaskHandle:
        """Enqueue plugin execution with the task manager."""

        params_snapshot = copy.deepcopy(normalized_params)

        async def task(reporter: Optional["ProgressReporter"]) -> Result:
            execution_params = copy.deepcopy(params_snapshot)
            return await self._execute_plugin_async(
                plugin_key,
                plugin,
                user_text,
                execution_params,
                reporter,
            )

        metadata = {
            "user_text_provided": bool(user_text.strip()),
            "queued_at": time.time(),
        }
        return self.task_manager.submit(
            plugin_key,
            task,
            user_text=user_text,
            params=serialized_params,
            metadata=metadata,
        )

    async def _execute_plugin_async(
        self,
        plugin_key: str,
        plugin: Plugin,
        user_text: str,
        params: Any,
        reporter: Optional["ProgressReporter"],
    ) -> Result:
        """Run ``plugin`` asynchronously with structured error handling."""

        with self._state_lock:
            memory_bytes = len(json.dumps(self.memory, default=str).encode("utf-8"))
        context = {
            "plugin": plugin_key,
            "params": params,
            "user_text": user_text,
            "memory_bytes": memory_bytes,
        }
        bound_logger = self.logger.bind(plugin=plugin_key)
        start = time.perf_counter()
        bound_logger.info(
            "plugin_task_execution_started",
            params=params,
            memory_bytes=memory_bytes,
        )
        tracker_cm = self.performance_monitor.track(plugin_key, params)
        tracker: Optional[Any] = None
        try:
            with tracker_cm as tracker:
                result = await plugin.run_async(user_text, params, self.memory, reporter)
        except ValidationError as exc:
            bound_logger.error("plugin_task_validation_error", error=str(exc))
            result = self._handle_plugin_error(plugin_key, exc, context)
        except ComputationError as exc:
            bound_logger.error("plugin_task_computation_error", error=str(exc))
            result = self._handle_plugin_error(plugin_key, exc, context)
        except PluginError as exc:
            bound_logger.error("plugin_task_plugin_error", error=str(exc))
            result = self._handle_plugin_error(plugin_key, exc, context)
        except ResourceLimitError as exc:
            bound_logger.error("plugin_task_resource_limit", error=str(exc))
            result = self._handle_plugin_error(plugin_key, exc, context)
        except asyncio.CancelledError:
            bound_logger.info("plugin_task_cancelled")
            raise
        except Exception as exc:  # pragma: no cover - safeguard for unforeseen failures
            bound_logger.error("plugin_task_unexpected_error", error=str(exc))
            result = self._handle_unexpected_exception(plugin_key, exc, context)
        else:
            elapsed = time.perf_counter() - start
            bound_logger.info("plugin_task_execution_completed", elapsed=elapsed)
            if tracker is not None and getattr(tracker, "snapshot", None) is not None:
                self._attach_performance_metadata(result, tracker.snapshot)
            return self._finalize_result(plugin_key, user_text, params, result)
        if reporter is not None and result.error:
            reporter.update(100.0, message="Failed", eta_seconds=0.0)
        if tracker is not None and getattr(tracker, "snapshot", None) is not None:
            self._attach_performance_metadata(result, tracker.snapshot)
        return self._finalize_result(plugin_key, user_text, params, result)

    def _finalize_result(
        self,
        plugin_key: str,
        user_text: str,
        params: Any,
        result: Result,
    ) -> Result:
        """Persist solver state updates after plugin execution."""

        timestamp = time.time()
        history_entry = {
            "t": timestamp,
            "plugin": plugin_key,
            "input": user_text,
            "params": copy.deepcopy(params),
        }
        run_entry = {
            "t": timestamp,
            "plugin": plugin_key,
            "result": {"text": result.text},
        }
        with self._state_lock:
            self.memory.setdefault("history", []).append(history_entry)
            self.memory.setdefault("runs", []).append(run_entry)
            save_memory(self.memory)
        if result.skill_update:
            name = result.skill_update.get("name", f"skill_{int(time.time())}")
            self.teach_skill(name, result.skill_update)
        return result

    def _attach_performance_metadata(self, result: Result, snapshot: "PerformanceSnapshot") -> None:
        """Augment ``result`` with structured performance information."""

        payload = {
            "duration_seconds": snapshot.duration,
            "cpu_seconds": snapshot.cpu_seconds,
            "memory_mb": snapshot.peak_memory_mb,
            "alerts": list(snapshot.alerts),
            "recommendation": snapshot.recommendation,
        }
        if snapshot.baseline_duration is not None or snapshot.baseline_memory_mb is not None:
            payload["baseline"] = {
                "duration_seconds": snapshot.baseline_duration,
                "memory_mb": snapshot.baseline_memory_mb,
            }
        if snapshot.regression:
            payload["regression"] = True
        performance_section = result.data.get("performance")
        if isinstance(performance_section, dict):
            merged = dict(performance_section)
            merged.update(payload)
            result.data["performance"] = merged
        else:
            result.data["performance"] = payload

    def _resume_task(self, payload: Dict[str, Any]) -> None:
        """Re-submit persisted tasks when the task manager restarts."""

        plugin_key = payload.get("plugin_key")
        task_id = payload.get("task_id")
        if not plugin_key or plugin_key not in self.registry:
            self.logger.warning(
                "task_resume_skipped",
                plugin=plugin_key,
                task_id=task_id,
            )
            return
        plugin = self.registry[plugin_key]
        user_text = payload.get("user_text", "")
        params_payload = payload.get("params")
        normalized_params = self._normalize_params(params_payload)
        serialized_params = self._serialize_params(normalized_params)
        metadata = payload.get("metadata") or {}
        attempts = payload.get("attempts")
        params_snapshot = copy.deepcopy(normalized_params)

        async def task(reporter: Optional["ProgressReporter"]) -> Result:
            execution_params = copy.deepcopy(params_snapshot)
            return await self._execute_plugin_async(
                plugin_key,
                plugin,
                user_text,
                execution_params,
                reporter,
            )

        self.logger.info(
            "task_resuming",
            plugin=plugin_key,
            task_id=task_id,
        )
        self.task_manager.submit(
            plugin_key,
            task,
            user_text=user_text,
            params=serialized_params,
            metadata=metadata,
            task_id=task_id,
            resume=True,
            attempts=attempts,
        )

    def _normalize_params(self, params: Any) -> Any:
        """Return plugin parameters as plain Python objects."""

        if params is None:
            return {}
        if hasattr(params, "model_dump"):
            try:
                return params.model_dump(mode="python")  # type: ignore[attr-defined]
            except TypeError:  # pragma: no cover - defensive guard
                return params.model_dump()  # type: ignore[attr-defined]
        return copy.deepcopy(params)

    def _serialize_params(self, params: Any) -> Any:
        """Return a JSON-serialisable representation of ``params``."""

        try:
            return json.loads(json.dumps(params, default=self._json_default))
        except (TypeError, ValueError):  # pragma: no cover - defensive guard
            return copy.deepcopy(params)

    @staticmethod
    def _json_default(value: Any) -> Any:
        """Fallback serializer for complex parameter values."""

        if hasattr(value, "model_dump"):
            return value.model_dump(mode="python")  # type: ignore[attr-defined]
        if isinstance(value, (set, tuple)):
            return list(value)
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="ignore")
        return str(value)

    def _resolve_concurrency(self) -> int:
        """Determine the number of concurrent tasks to run."""

        env_value = os.getenv("ARES_MAX_CONCURRENT_TASKS")
        if env_value:
            try:
                parsed = int(env_value)
            except (TypeError, ValueError):
                parsed = None
            else:
                if parsed and parsed > 0:
                    return parsed
        configured = getattr(self.config.defaults, "concurrent_tasks", None)
        if configured is not None:
            try:
                parsed = int(configured)
            except (TypeError, ValueError):
                parsed = None
            else:
                if parsed and parsed > 0:
                    return parsed
        return 2

    def get_task_handle(self, task_id: str) -> Optional[TaskHandle]:
        """Return a handle for ``task_id`` when available."""

        return self.task_manager.get_handle(task_id)

    def cancel_task(self, task_id: str) -> bool:
        """Request cancellation of a running or queued task."""

        handle = self.get_task_handle(task_id)
        if handle is None:
            return False
        return handle.cancel()

    def task_stats(self) -> Dict[str, Any]:
        """Return aggregate counts of task states."""

        return self.task_manager.stats()

    def active_tasks(self) -> Dict[str, Dict[str, Any]]:
        """Return metadata about queued and running tasks."""

        return self.task_manager.active_tasks()


    def cache_stats(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Return cache statistics for all plugins exposing cache managers."""

        stats: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for key, plugin in self.registry.items():
            managers = getattr(plugin, "cache_managers", None)
            if not callable(managers):
                continue
            cache_map: Dict[str, Dict[str, Any]] = {}
            for cache_name, manager in managers().items():
                cache_map[cache_name] = manager.stats()
            if cache_map:
                stats[key] = cache_map
        return stats

    # ------------------------------------------------------------------
    # Configuration handling
    # ------------------------------------------------------------------

    def _handle_config_update(self, config: AppConfig) -> None:
        """React to configuration updates by refreshing debug flags and plugins."""

        self.config = config
        self.debug = self._resolve_debug_flag()
        self.timeout = config.defaults.timeout_seconds
        perf_settings = config.performance
        self.performance_monitor.config = PerformanceLimits(
            cpu_seconds=perf_settings.cpu_limit_seconds,
            memory_mb=perf_settings.memory_limit_mb,
            history=perf_settings.history,
            alert_cpu_ratio=perf_settings.alert_cpu_ratio,
            alert_memory_ratio=perf_settings.alert_memory_ratio,
        )
        new_config_disabled = {
            key for key, settings in config.plugins.items() if settings and not settings.enabled
        }
        effective_disabled = set(self._initial_disabled | new_config_disabled)
        if effective_disabled != self._effective_disabled:
            self._config_disabled = new_config_disabled
            self._disabled_plugins = effective_disabled
            self._effective_disabled = effective_disabled
            self.registry = self._load_plugins()
            self.health_status = self._run_health_checks(self.registry)
        else:
            self._config_disabled = new_config_disabled

    def _resolve_debug_flag(self) -> bool:
        """Determine whether debug mode is enabled from env or configuration."""

        env_debug = os.getenv("ARES_DEBUG")
        if env_debug is not None:
            lowered = env_debug.lower()
            return lowered in {"1", "true", "yes", "on"}
        return bool(self.config.defaults.debug)

    def _resolve_timeout(self) -> Optional[float]:
        """Return the timeout to use for plugin execution."""

        timeout_env = os.getenv("ARES_PLUGIN_TIMEOUT")
        if timeout_env:
            try:
                parsed = float(timeout_env)
            except (TypeError, ValueError):  # pragma: no cover - defensive guard
                parsed = None
            else:
                if parsed > 0:
                    return parsed
                return None
        return self.timeout

    def _handle_plugin_error(
        self, plugin_key: str, exc: AresError, context: Dict[str, Any]
    ) -> Result:
        """Record structured plugin errors and return a :class:`Result`."""

        error_id = report_error(exc, context=context)
        debug_info = traceback.format_exc() if self.debug else None
        self.logger.error(
            "plugin_error_recorded",
            plugin=plugin_key,
            error=str(exc),
            error_id=error_id,
        )
        return Result(
            text=str(exc),
            data={"error_id": error_id},
            error=True,
            suggestion=exc.suggestion,
            debug_info=debug_info,
            error_id=error_id,
        )

    def _handle_unexpected_exception(
        self, plugin_key: str, exc: Exception, context: Dict[str, Any]
    ) -> Result:
        """Capture unexpected exceptions and convert them into user-facing errors."""

        error_id = report_error(exc, context=context)
        debug_info = traceback.format_exc() if self.debug else None
        message = f"Unexpected plugin failure: {exc}"
        suggestion = "Enable debug mode or inspect the logs for detailed diagnostics."
        self.logger.error(
            "plugin_unexpected_error_recorded",
            plugin=plugin_key,
            error=str(exc),
            error_id=error_id,
        )
        return Result(
            text=message,
            data={"error_id": error_id},
            error=True,
            suggestion=suggestion,
            debug_info=debug_info,
            error_id=error_id,
        )

    def clear_cache(self, plugin_key: Optional[str] = None) -> None:
        """Clear cache entries for ``plugin_key`` or all plugins when ``None``."""

        targets = [plugin_key] if plugin_key else list(self.registry.keys())
        for key in targets:
            plugin = self.registry.get(key)
            if plugin is None:
                continue
            managers = getattr(plugin, "cache_managers", None)
            if not callable(managers):
                continue
            for manager in managers().values():
                manager.clear()
