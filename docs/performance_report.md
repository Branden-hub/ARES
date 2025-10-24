# ARES Performance Report

## Profiling summary

| Plugin | Scenario | Duration (s) |
| ------ | -------- | ------------ |
| Arithmetic Resonance | Baseline Python loop | 0.0083 |
| Arithmetic Resonance | Optimised Numba kernel | 0.00063 |

The arithmetic resonance walk now executes **~13× faster** when the Numba-accelerated kernel is selected, reducing a representative run from ~8.3 ms to ~0.63 ms.【bcf38b†L1-L3】

## Key optimisations

- **Performance monitor** – A new `PerformanceMonitor` tracks CPU, memory, cache hits, and resource regressions with configurable limits. Each plugin execution is annotated with a structured snapshot and optional alerting when thresholds are exceeded.
- **Numba JIT acceleration** – Critical inner loops in the arithmetic resonance walker and Wasserstein distance calculation are compiled with Numba, eliminating Python overhead while retaining adaptive progress reporting.
- **Adaptive precision** – Plugins reduce sampling density (e.g., resonance steps, bridge tau points) when the monitor detects constrained memory budgets, preventing runaway resource use during heavy workloads.
- **Compressed cache storage** – Cache payloads are compressed before hitting disk or Redis backends, shrinking persisted artefacts and improving eviction efficiency.
- **Lazy dataset loading** – Physics Bridge can stream large targets from `file://` URIs, leveraging NumPy memory mapping for `.npy/.npz` payloads so multi-megabyte baselines no longer block the UI.
- **UI telemetry** – The Streamlit sidebar now surfaces aggregate profiling statistics and baseline vs optimised comparisons per plugin, while each run displays duration, CPU, memory, and actionable recommendations.

## Recommendations

1. **Warm caches with common parameter presets** to benefit from the new compression scheme without incurring recomputation penalties.
2. **Tune performance limits via `config/performance`** when deploying on constrained hardware; the monitor will enforce CPU and memory budgets automatically.
3. **Use `file://` pointers for large targets** in Physics Bridge to avoid redundant JSON parsing and to take advantage of lazy loading.
4. **Review the Streamlit performance dashboard** during demonstrations to highlight real-time savings and watch for alerts signalling regressions.
