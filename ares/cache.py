"""Caching utilities for accelerating expensive plugin computations."""

from __future__ import annotations

import hashlib
import json
import pickle
import os
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional

try:  # pragma: no cover - optional dependency
    import redis  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    redis = None  # type: ignore

from .configuration import get_config_manager


def _to_primitive(value: Any) -> Any:
    """Convert ``value`` into JSON-serializable primitives for cache keys."""

    if hasattr(value, "model_dump"):
        return _to_primitive(value.model_dump(mode="json"))  # type: ignore[attr-defined]
    if isinstance(value, Mapping):
        return {str(key): _to_primitive(val) for key, val in sorted(value.items())}
    if isinstance(value, (list, tuple, set)):
        return [_to_primitive(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="ignore")
    if hasattr(value, "tolist"):
        return _to_primitive(value.tolist())  # type: ignore[attr-defined]
    return value


def _hash_key(key: str) -> str:
    """Return a filesystem and Redis safe hash of ``key``."""

    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass
class CacheEntry:
    """Container representing a cached payload and its metadata."""

    value: Any
    created: float
    last_access: float
    size_bytes: int
    warmed: bool = False


@dataclass
class CacheStats:
    """Summary statistics reported for cache inspection and monitoring."""

    backend: str
    hits: int
    misses: int
    evictions: int
    entries: int
    size_bytes: int
    ttl: Optional[float]
    max_entries: Optional[int]
    retention_policy: str
    warmed_keys: int
    backend_requested: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly representation of the statistics."""

        hit_rate = self.hits / max(1, self.hits + self.misses)
        return {
            "backend": self.backend,
            "backend_requested": self.backend_requested,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
            "evictions": self.evictions,
            "entries": self.entries,
            "size_bytes": self.size_bytes,
            "ttl": self.ttl,
            "max_entries": self.max_entries,
            "retention_policy": self.retention_policy,
            "warmed_keys": self.warmed_keys,
        }


class CacheManager:
    """Coordinate caching for plugin computations with pluggable backends."""

    def __init__(
        self,
        name: str,
        *,
        backend: str = "memory",
        ttl: Optional[float] = None,
        max_entries: Optional[int] = None,
        retention_policy: str = "lru",
        backend_options: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.name = name
        self.ttl = ttl
        self.max_entries = max_entries
        self.retention_policy = retention_policy
        self.backend_requested = backend
        self.backend_options = dict(backend_options or {})
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._entries: "OrderedDict[str, CacheEntry]" = OrderedDict()
        self._warmed: set[str] = set()
        self._backend_type = backend
        self._cache_dir: Optional[Path] = None
        self._redis: Any = None
        self._disk_index: Dict[str, Dict[str, Any]] = {}
        if backend == "file":
            cache_root = Path(self.backend_options.get("path", Path("data/cache")))
            cache_root.mkdir(parents=True, exist_ok=True)
            self._cache_dir = cache_root / name
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_disk_entries()
        elif backend == "redis":
            self._setup_redis_backend()

    # ------------------------------------------------------------------
    # Backend initialization helpers
    # ------------------------------------------------------------------
    @property
    def backend(self) -> str:
        """Return the effective backend type."""

        return self._backend_type

    def _setup_redis_backend(self) -> None:
        """Initialize a Redis client or gracefully fall back to memory."""

        if redis is None:
            self._backend_type = "memory"
            return
        options = {"decode_responses": False}
        options.update(self.backend_options)
        try:  # pragma: no cover - network-dependent
            client = redis.Redis(**options)
            client.ping()
        except Exception:
            self._backend_type = "memory"
            return
        self._redis = client
        self._backend_type = "redis"

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_value(value: Any) -> bytes:
        """Serialize and compress ``value`` for storage."""

        return zlib.compress(pickle.dumps(value), level=3)

    @staticmethod
    def _decode_value(payload: bytes) -> Any:
        """Decompress and deserialize cached payloads."""

        try:
            data = zlib.decompress(payload)
        except zlib.error:
            data = payload
        return pickle.loads(data)

    def _load_disk_entries(self) -> None:
        """Populate the in-memory index from existing disk entries."""

        if self._cache_dir is None:
            return
        index_path = self._cache_dir / "index.json"
        if not index_path.exists():
            self._disk_index = {}
            return
        try:
            with index_path.open("r", encoding="utf-8") as file:
                raw_index = json.load(file)
        except json.JSONDecodeError:
            self._disk_index = {}
            return
        self._disk_index = {str(k): dict(v) for k, v in raw_index.items()}
        now = time.time()
        for key, meta in self._disk_index.items():
            entry_path = self._cache_dir / f"{_hash_key(key)}.bin"
            if not entry_path.exists():
                continue
            try:
                with entry_path.open("rb") as bin_file:
                    value = pickle.load(bin_file)
            except Exception:
                continue
            created = float(meta.get("created", now))
            last_access = float(meta.get("last_access", created))
            size_bytes = int(meta.get("size_bytes", entry_path.stat().st_size))
            warmed = bool(meta.get("warmed", False))
            if self.ttl is not None and (now - created) > self.ttl:
                continue
            self._entries[key] = CacheEntry(
                value=value,
                created=created,
                last_access=last_access,
                size_bytes=size_bytes,
                warmed=warmed,
            )
            if warmed:
                self._warmed.add(key)

    # ------------------------------------------------------------------
    # Key + serialization utilities
    # ------------------------------------------------------------------
    def generate_key(self, plugin_name: str, params: Any) -> str:
        """Return a normalized cache key using ``plugin_name`` and ``params``."""

        normalized = _to_primitive(params)
        payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
        return f"{plugin_name}:{payload}"

    # ------------------------------------------------------------------
    # Core cache operations
    # ------------------------------------------------------------------
    def get(self, key: str) -> Optional[Any]:
        """Return the cached payload for ``key`` when available and fresh."""

        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                value = self._get_from_backend(key)
                if value is None:
                    self._misses += 1
                    return None
                entry = value
                self._entries[key] = entry
            if self.ttl is not None and (time.time() - entry.created) > self.ttl:
                self._misses += 1
                self.invalidate(key)
                return None
            self._hits += 1
            entry.last_access = time.time()
            self._entries.move_to_end(key)
            if self._backend_type == "file":
                self._persist_entry(key, entry)
            return entry.value

    def set(self, key: str, value: Any, *, warmed: bool = False) -> None:
        """Store ``value`` under ``key`` while enforcing retention policies."""

        payload = self._encode_value(value)
        entry = CacheEntry(
            value=value,
            created=time.time(),
            last_access=time.time(),
            size_bytes=len(payload),
            warmed=warmed,
        )
        with self._lock:
            self._entries[key] = entry
            self._entries.move_to_end(key)
            if warmed:
                self._warmed.add(key)
            self._persist_entry(key, entry, payload)
            self._enforce_limits()

    def invalidate(self, key: str) -> None:
        """Remove the cached payload for ``key`` if it exists."""

        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is not None and self._backend_type == "file":
                self._delete_disk_entry(key)
            if key in self._warmed:
                self._warmed.remove(key)

    def clear(self) -> None:
        """Clear all cache entries and reset statistics."""

        with self._lock:
            self._entries.clear()
            self._warmed.clear()
            if self._backend_type == "file":
                self._purge_disk()
                self._disk_index = {}
            if self._backend_type == "redis" and self._redis is not None:  # pragma: no cover - optional
                prefix = self._redis_prefix
                keys = list(self._redis.scan_iter(match=f"{prefix}*"))
                if keys:
                    self._redis.delete(*keys)
            self._hits = 0
            self._misses = 0
            self._evictions = 0

    def get_or_compute(
        self,
        plugin_name: str,
        params: Any,
        compute: Callable[[], Any],
        *,
        warmed: bool = False,
    ) -> Any:
        """Return the cached value for ``params`` or compute and store it."""

        key = self.generate_key(plugin_name, params)
        cached = self.get(key)
        if cached is not None:
            return cached
        result = compute()
        self.set(key, result, warmed=warmed)
        return result

    # ------------------------------------------------------------------
    # Decorators and warming
    # ------------------------------------------------------------------
    def decorator(
        self,
        plugin_name: str,
        *,
        param_extractor: Callable[..., Any],
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Return a decorator that caches the wrapped callable's result."""

        def outer(func: Callable[..., Any]) -> Callable[..., Any]:
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                params = param_extractor(*args, **kwargs)
                return self.get_or_compute(plugin_name, params, lambda: func(*args, **kwargs))

            return wrapped

        return outer

    def warm(
        self,
        plugin_name: str,
        parameter_sets: Iterable[Any],
        compute: Callable[[Any], Any],
    ) -> int:
        """Populate cache entries for ``parameter_sets`` ahead of time."""

        warmed = 0
        for params in parameter_sets:
            key = self.generate_key(plugin_name, params)
            cached = self.get(key)
            if cached is not None:
                continue
            try:
                result = compute(params)
            except Exception:  # pragma: no cover - warming should not break runtime
                continue
            self.set(key, result, warmed=True)
            warmed += 1
        return warmed

    # ------------------------------------------------------------------
    # Statistics helpers
    # ------------------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        """Return statistics describing the cache's health and utilisation."""

        with self._lock:
            summary = CacheStats(
                backend=self._backend_type,
                backend_requested=self.backend_requested,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                entries=len(self._entries),
                size_bytes=sum(entry.size_bytes for entry in self._entries.values()),
                ttl=self.ttl,
                max_entries=self.max_entries,
                retention_policy=self.retention_policy,
                warmed_keys=len(self._warmed),
            )
        return summary.as_dict()

    # ------------------------------------------------------------------
    # Backend helpers
    # ------------------------------------------------------------------
    def _persist_entry(
        self,
        key: str,
        entry: CacheEntry,
        payload: Optional[bytes] = None,
    ) -> None:
        if self._backend_type == "file" and self._cache_dir is not None:
            if payload is None:
                payload = self._encode_value(entry.value)
            path = self._cache_dir / f"{_hash_key(key)}.bin"
            with path.open("wb") as file:
                file.write(payload)
            self._write_index()
        elif self._backend_type == "redis" and self._redis is not None:  # pragma: no cover - optional
            payload = payload or self._encode_value(entry.value)
            redis_key = self._redis_key(key)
            if self.ttl:
                self._redis.setex(redis_key, int(self.ttl), payload)
            else:
                self._redis.set(redis_key, payload)

    def _get_from_backend(self, key: str) -> Optional[CacheEntry]:
        if self._backend_type == "file" and self._cache_dir is not None:
            path = self._cache_dir / f"{_hash_key(key)}.bin"
            if not path.exists():
                return None
            try:
                with path.open("rb") as file:
                    raw = file.read()
            except Exception:
                return None
            try:
                value = self._decode_value(raw)
            except Exception:
                return None
            meta = self._disk_index.get(key, {})
            created = float(meta.get("created", time.time()))
            last_access = float(meta.get("last_access", created))
            warmed = bool(meta.get("warmed", False))
            meta = CacheEntry(
                value=value,
                created=created,
                last_access=last_access,
                size_bytes=path.stat().st_size,
                warmed=warmed,
            )
            return meta
        if self._backend_type == "redis" and self._redis is not None:  # pragma: no cover - optional
            payload = self._redis.get(self._redis_key(key))
            if payload is None:
                return None
            try:
                value = self._decode_value(payload)
            except Exception:
                return None
            return CacheEntry(
                value=value,
                created=time.time(),
                last_access=time.time(),
                size_bytes=len(payload),
            )
        return None

    def _delete_disk_entry(self, key: str) -> None:
        if self._cache_dir is None:
            return
        path = self._cache_dir / f"{_hash_key(key)}.bin"
        try:
            path.unlink(missing_ok=True)
        except TypeError:  # pragma: no cover - Python <3.8 safeguard
            if path.exists():
                path.unlink()
        self._write_index()

    def _purge_disk(self) -> None:
        if self._cache_dir is None:
            return
        for file in self._cache_dir.glob("*.bin"):
            try:
                file.unlink()
            except Exception:
                continue
        index = self._cache_dir / "index.json"
        if index.exists():
            try:
                index.unlink()
            except Exception:
                pass
        self._disk_index = {}

    def _write_index(self) -> None:
        if self._cache_dir is None:
            return
        index_path = self._cache_dir / "index.json"
        payload: Dict[str, Dict[str, Any]] = {}
        for key, entry in self._entries.items():
            payload[key] = {
                "created": entry.created,
                "last_access": entry.last_access,
                "size_bytes": entry.size_bytes,
                "warmed": entry.warmed,
            }
        with index_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        self._disk_index = payload

    @property
    def _redis_prefix(self) -> str:
        return f"ares:{self.name}:"

    def _redis_key(self, key: str) -> str:
        return f"{self._redis_prefix}{_hash_key(key)}"

    def _enforce_limits(self) -> None:
        if self.max_entries is None or self.max_entries <= 0:
            return
        while len(self._entries) > self.max_entries:
            key, _ = self._entries.popitem(last=False)
            if self._backend_type == "file":
                self._delete_disk_entry(key)
            if key in self._warmed:
                self._warmed.remove(key)
            self._evictions += 1


def resolve_cache_config(name: str, defaults: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return cache configuration resolved from config files and environment variables."""

    defaults = dict(defaults or {})
    manager = get_config_manager()
    config_values = manager.cache_config_for(name)
    merged: Dict[str, Any] = dict(defaults)
    for key, value in config_values.items():
        if value is not None:
            merged[key] = value

    base_prefix = "ARES_CACHE_"
    plugin_prefix = f"{base_prefix}{name.upper()}_"

    def _resolve(key: str) -> Optional[str]:
        return os.environ.get(plugin_prefix + key, os.environ.get(base_prefix + key))

    def _resolve_float(key: str, default: Optional[float]) -> Optional[float]:
        raw = _resolve(key)
        if raw is None:
            return default
        lowered = raw.lower()
        if lowered in {"", "none", "off", "disable"}:
            return None
        try:
            value = float(raw)
        except ValueError:
            return default
        return value if value > 0 else None

    def _resolve_int(key: str, default: Optional[int]) -> Optional[int]:
        raw = _resolve(key)
        if raw is None:
            return default
        lowered = raw.lower()
        if lowered in {"", "none", "off", "disable"}:
            return None
        try:
            value = int(raw)
        except ValueError:
            return default
        return value if value > 0 else None

    backend = _resolve("BACKEND") or merged.get("backend", "memory")
    ttl = _resolve_float("TTL", merged.get("ttl"))
    max_entries = _resolve_int("MAX_ENTRIES", merged.get("max_entries"))
    retention = _resolve("RETENTION") or merged.get("retention_policy", "lru")
    backend_options: Dict[str, Any] = dict(merged.get("backend_options", {}) or {})
    path = _resolve("PATH")
    if path:
        backend_options["path"] = path
    redis_url = _resolve("REDIS_URL")
    if redis_url:
        backend_options["url"] = redis_url
    return {
        "backend": backend,
        "ttl": ttl,
        "max_entries": max_entries,
        "retention_policy": retention,
        "backend_options": backend_options or None,
    }

