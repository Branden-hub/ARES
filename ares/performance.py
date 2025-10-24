"""Performance monitoring, profiling, and resource limit enforcement utilities."""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import psutil

from .exceptions import PluginError, ResourceLimitError
from .logging_config import get_logger

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
BASELINE_PATH = DATA_DIR / "performance_baselines.json"


@dataclass
class PerformanceSnapshot:
    """Represent a single execution profile for a plugin run."""

    plugin: str
    label: str
    params_digest: str
    started_at: float
    duration: float
    cpu_seconds: float
    memory_mb: float
    peak_memory_mb: float
    cache_hit: bool
    alerts: List[str] = field(default_factory=list)
    recommendation: Optional[str] = None
    baseline_duration: Optional[float] = None
    baseline_memory_mb: Optional[float] = None
    regression: bool = False


@dataclass
class ResourceUsage:
    """Capture instantaneous CPU and memory usage for the current process."""

    cpu_times: Tuple[float, float]
    rss: int
    vms: int

    def delta(self, other: "ResourceUsage") -> "ResourceUsageDelta":
        """Return the difference between ``self`` and ``other`` usage values."""

        user = max(0.0, other.cpu_times[0] - self.cpu_times[0])
        system = max(0.0, other.cpu_times[1] - self.cpu_times[1])
        rss_delta = max(0, other.rss - self.rss)
        vms_delta = max(0, other.vms - self.vms)
        return ResourceUsageDelta(user=user, system=system, rss=rss_delta, vms=vms_delta)


@dataclass
class ResourceUsageDelta:
    """Represents the deltas between two :class:`ResourceUsage` snapshots."""

    user: float
    system: float
    rss: int
    vms: int

    @property
    def cpu_seconds(self) -> float:
        """Return the total CPU seconds consumed."""

        return self.user + self.system


@dataclass
class PerformanceLimits:
    """Runtime configuration for performance monitoring."""

    cpu_seconds: Optional[float] = None
    memory_mb: Optional[float] = None
    history: int = 64
    alert_cpu_ratio: float = 1.5
    alert_memory_ratio: float = 1.5


class PerformanceTracker:
    """Context manager responsible for profiling a single block."""

    def __init__(
        self,
        monitor: "PerformanceMonitor",
        plugin: str,
        label: str,
        params_digest: str,
        cache_hit: bool,
    ) -> None:
        self.monitor = monitor
        self.plugin = plugin
        self.label = label
        self.params_digest = params_digest
        self.cache_hit = cache_hit
        self._process = monitor.process
        self._start_time = 0.0
        self._usage_start: Optional[ResourceUsage] = None
        self.snapshot: Optional[PerformanceSnapshot] = None
        self._tracemalloc_started = False

    def __enter__(self) -> "PerformanceTracker":
        self._start_time = time.perf_counter()
        times = self._process.cpu_times()
        memory = self._process.memory_info()
        self._usage_start = ResourceUsage((times.user, times.system), memory.rss, memory.vms)
        if not self.monitor.tracemalloc.is_tracing():
            self.monitor.tracemalloc.start()
            self._tracemalloc_started = True
        else:
            self.monitor.tracemalloc.clear_traces()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        duration = time.perf_counter() - self._start_time
        times = self._process.cpu_times()
        memory = self._process.memory_info()
        usage_end = ResourceUsage((times.user, times.system), memory.rss, memory.vms)
        delta = self._usage_start.delta(usage_end) if self._usage_start else ResourceUsageDelta(0.0, 0.0, 0, 0)
        if self.monitor.tracemalloc.is_tracing():
            _, peak = self.monitor.tracemalloc.get_traced_memory()
        else:
            peak = 0
        if self._tracemalloc_started:
            self.monitor.tracemalloc.stop()
        memory_mb = usage_end.rss / (1024**2)
        peak_mb = max(memory_mb, peak / (1024**2))
        snapshot = PerformanceSnapshot(
            plugin=self.plugin,
            label=self.label,
            params_digest=self.params_digest,
            started_at=self._start_time,
            duration=duration,
            cpu_seconds=delta.cpu_seconds,
            memory_mb=memory_mb,
            peak_memory_mb=peak_mb,
            cache_hit=self.cache_hit,
        )
        self.monitor.finalize(snapshot, exc)
        self.snapshot = snapshot


class PerformanceMonitor:
    """Collect performance measurements and provide optimisation guidance."""

    def __init__(self, config: Optional[PerformanceLimits] = None) -> None:
        self.config = config or PerformanceLimits()
        self.process = psutil.Process(os.getpid())
        self._lock = threading.RLock()
        self._history: List[PerformanceSnapshot] = []
        self._comparisons: Dict[str, Dict[str, float]] = {}
        self._baselines = self._load_baselines()
        self.tracemalloc = __import__("tracemalloc")
        self.logger = get_logger("ares.performance")

    # ------------------------------------------------------------------
    # Context management
    # ------------------------------------------------------------------
    def track(
        self,
        plugin: str,
        params: Dict[str, Any],
        *,
        label: str = "run",
        cache_hit: bool = False,
    ) -> PerformanceTracker:
        """Return a tracker to monitor an execution block."""

        digest = json.dumps(params, sort_keys=True, default=str)
        return PerformanceTracker(self, plugin, label, digest, cache_hit)

    # ------------------------------------------------------------------
    # Finalisation and storage
    # ------------------------------------------------------------------
    def finalize(self, snapshot: PerformanceSnapshot, exc: Optional[BaseException]) -> None:
        """Persist ``snapshot`` and enforce limits/alerts."""

        alerts: List[str] = []
        if self.config.cpu_seconds and snapshot.cpu_seconds > self.config.cpu_seconds:
            alerts.append(
                f"CPU usage {snapshot.cpu_seconds:.2f}s exceeded limit {self.config.cpu_seconds:.2f}s"
            )
        if self.config.memory_mb and snapshot.peak_memory_mb > self.config.memory_mb:
            alerts.append(
                f"Peak memory {snapshot.peak_memory_mb:.1f} MB exceeded limit {self.config.memory_mb:.1f} MB"
            )
        baseline = self._baselines.get(snapshot.plugin)
        if baseline:
            base_duration = baseline.get("duration")
            base_memory = baseline.get("memory_mb")
            snapshot.baseline_duration = base_duration
            snapshot.baseline_memory_mb = base_memory
            if base_duration and snapshot.duration > base_duration * self.config.alert_cpu_ratio:
                alerts.append(
                    f"Duration regression: {snapshot.duration:.3f}s vs baseline {base_duration:.3f}s"
                )
                snapshot.regression = True
            if base_memory and snapshot.peak_memory_mb > base_memory * self.config.alert_memory_ratio:
                alerts.append(
                    f"Memory regression: {snapshot.peak_memory_mb:.1f} MB vs baseline {base_memory:.1f} MB"
                )
                snapshot.regression = True
        snapshot.alerts = alerts
        if not snapshot.recommendation:
            snapshot.recommendation = self._recommend(snapshot)
        with self._lock:
            self._history.append(snapshot)
            if len(self._history) > max(1, self.config.history):
                self._history = self._history[-self.config.history :]
        if alerts and exc is None:
            self.logger.warning(
                "performance_alert",
                plugin=snapshot.plugin,
                alerts=alerts,
                duration=snapshot.duration,
                memory=snapshot.peak_memory_mb,
            )
            if any(entry.startswith("CPU usage") or entry.startswith("Peak memory") for entry in alerts):
                raise ResourceLimitError(
                    "Resource limits exceeded during plugin execution.",
                    suggestion="Reduce parameter sizes or adjust performance limits in config.",
                    context={
                        "plugin": snapshot.plugin,
                        "alerts": alerts,
                    },
                )

    # ------------------------------------------------------------------
    # Baseline handling
    # ------------------------------------------------------------------
    def _load_baselines(self) -> Dict[str, Dict[str, float]]:
        if not BASELINE_PATH.exists():
            return {}
        try:
            with BASELINE_PATH.open("r", encoding="utf-8") as file:
                return json.load(file)
        except json.JSONDecodeError:
            return {}

    def store_baseline(self, plugin: str, *, duration: float, memory_mb: float) -> None:
        """Persist a new baseline for ``plugin``."""

        with self._lock:
            self._baselines[plugin] = {"duration": duration, "memory_mb": memory_mb}
            with BASELINE_PATH.open("w", encoding="utf-8") as file:
                json.dump(self._baselines, file, indent=2)

    def comparison_for(self, plugin: str) -> Optional[Dict[str, float]]:
        """Return the recorded before/after comparison for ``plugin``."""

        with self._lock:
            return self._comparisons.get(plugin)

    def record_comparison(self, plugin: str, baseline: PerformanceSnapshot, optimized: PerformanceSnapshot) -> None:
        """Store a before/after comparison for UI display."""

        self.store_baseline(plugin, duration=optimized.duration, memory_mb=optimized.peak_memory_mb)
        with self._lock:
            self._comparisons[plugin] = {
                "baseline_duration": baseline.duration,
                "optimized_duration": optimized.duration,
                "baseline_memory_mb": baseline.peak_memory_mb,
                "optimized_memory_mb": optimized.peak_memory_mb,
            }

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    def history(self) -> List[PerformanceSnapshot]:
        """Return a copy of the collected history."""

        with self._lock:
            return list(self._history)

    def summary(self) -> Dict[str, Any]:
        """Return aggregate statistics for dashboard visualisation."""

        with self._lock:
            if not self._history:
                return {"runs": 0, "alerts": 0}
            alerts = sum(1 for snap in self._history if snap.alerts)
            duration = sum(snap.duration for snap in self._history) / len(self._history)
            memory = sum(snap.peak_memory_mb for snap in self._history) / len(self._history)
            return {
                "runs": len(self._history),
                "alerts": alerts,
                "avg_duration": duration,
                "avg_memory_mb": memory,
            }

    def adaptive_precision(self, plugin: str, requested: int) -> int:
        """Return an adjusted iteration/precision count based on system load."""

        available = psutil.virtual_memory().available / (1024**2)
        if self.config.memory_mb and available < self.config.memory_mb:
            factor = max(0.25, available / max(1.0, self.config.memory_mb))
            adjusted = max(1, int(requested * factor))
            if adjusted < requested:
                self.logger.info(
                    "precision_downgraded",
                    plugin=plugin,
                    requested=requested,
                    adjusted=adjusted,
                    available_mb=available,
                )
            return adjusted
        return requested

    def _recommend(self, snapshot: PerformanceSnapshot) -> str:
        """Return optimisation recommendations for the dashboard."""

        if snapshot.cache_hit:
            return "Cached result loaded instantly."
        if snapshot.duration > 2.0:
            return "Consider reducing steps or enabling batch caching."
        if snapshot.peak_memory_mb > 512:
            return "Use smaller datasets or enable lazy loading in configuration."
        return "Performance within expected parameters."


_monitor_instance: Optional[PerformanceMonitor] = None


def get_performance_monitor(config: Optional[PerformanceLimits] = None) -> PerformanceMonitor:
    """Return a process-wide :class:`PerformanceMonitor` singleton."""

    global _monitor_instance
    if _monitor_instance is None:
        _monitor_instance = PerformanceMonitor(config=config)
    elif config is not None:
        _monitor_instance.config = config
    return _monitor_instance


@contextlib.contextmanager
def measured_execution(
    plugin: str,
    params: Dict[str, Any],
    *,
    label: str,
    cache_hit: bool = False,
) -> Iterator[PerformanceSnapshot]:
    """Convenience wrapper returning the snapshot emitted by the monitor."""

    monitor = get_performance_monitor()
    tracker = monitor.track(plugin, params, label=label, cache_hit=cache_hit)
    with tracker:
        yield tracker

    if tracker.snapshot is None:
        raise PluginError("Performance snapshot was not recorded.")

