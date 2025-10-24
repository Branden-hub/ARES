"""Central configuration management for the ARES runtime."""

from __future__ import annotations

import copy
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .exceptions import ConfigurationError

CURRENT_CONFIG_VERSION = 1


class CacheConfig(BaseModel):
    """Cache configuration shared across plugins and cache managers."""

    model_config = ConfigDict(extra="allow")

    backend: str = "memory"
    ttl: Optional[float] = None
    max_entries: Optional[int] = None
    retention_policy: str = "lru"
    backend_options: Dict[str, Any] = Field(default_factory=dict)
    warm_on_start: bool = True

    @field_validator("ttl")
    @classmethod
    def _normalize_ttl(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if numeric > 0 else None

    @field_validator("max_entries")
    @classmethod
    def _normalize_max_entries(cls, value: Optional[int]) -> Optional[int]:
        if value is None:
            return None
        try:
            integer = int(value)
        except (TypeError, ValueError):
            return None
        return integer if integer > 0 else None


class LoggingConfig(BaseModel):
    """Structured logging settings."""

    level: str = "INFO"
    path: str = "logs/ares.log"
    max_bytes: int = 5 * 1024 * 1024
    backups: int = 5
    json_output: bool = True
    console: bool = True
    diagnose_health: bool = True

    @field_validator("level")
    @classmethod
    def _uppercase_level(cls, value: str) -> str:
        return (value or "INFO").upper()


class PerformanceSettings(BaseModel):
    """Performance and resource limit configuration."""

    cpu_limit_seconds: Optional[float] = Field(default=None, ge=0)
    memory_limit_mb: Optional[float] = Field(default=None, ge=0)
    history: int = Field(default=64, ge=1)
    alert_cpu_ratio: float = Field(default=1.5, gt=0)
    alert_memory_ratio: float = Field(default=1.5, gt=0)

    @field_validator("cpu_limit_seconds", "memory_limit_mb")
    @classmethod
    def _normalize_optional_positive(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if numeric > 0 else None


class DefaultsConfig(BaseModel):
    """Global defaults used by the solver runtime."""

    plugin: str = "arithmetic_resonance"
    debug: bool = False
    timeout_seconds: Optional[float] = Field(default=60.0)
    preset: Optional[str] = None

    @field_validator("timeout_seconds")
    @classmethod
    def _normalize_timeout(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if numeric > 0 else None


class UIConfig(BaseModel):
    """Streamlit UI configuration."""

    model_config = ConfigDict(extra="allow")

    theme: str = "plotly"
    color_palette: List[str] = Field(
        default_factory=lambda: [
            "#4c78a8",
            "#f58518",
            "#e45756",
            "#72b7b2",
            "#54a24b",
        ]
    )
    layout: str = "wide"
    show_cache_controls: bool = True
    show_debug_toggle: bool = True
    enable_configuration_editor: bool = True
    autosave_runtime_updates: bool = True


class SecureSetting(BaseModel):
    """Represents a sensitive configuration entry."""

    value: Optional[str] = None
    env: Optional[str] = None
    description: Optional[str] = None

    model_config = ConfigDict(extra="allow")

    @field_validator("env")
    @classmethod
    def _normalize_env(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return value.strip() or None

    def resolved(self) -> Optional[str]:
        """Return the resolved value using environment overrides when present."""

        if self.env:
            return os.getenv(self.env)
        return self.value

    def is_configured(self) -> bool:
        """Return ``True`` when the secure setting resolves to a non-empty value."""

        resolved = self.resolved()
        return bool(resolved)


class PluginSettings(BaseModel):
    """Per-plugin configuration including cache and secure settings."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = True
    parameters: Dict[str, Any] = Field(default_factory=dict)
    cache: Optional[CacheConfig] = None
    secure: Dict[str, SecureSetting] = Field(default_factory=dict)


class SecurityConfig(BaseModel):
    """Security policy for presenting sensitive configuration values."""

    sensitive_keys: List[str] = Field(
        default_factory=lambda: ["token", "secret", "password", "api_key", "key"]
    )
    mask: str = "\u2022\u2022\u2022\u2022"
    protect_secure_outputs: bool = True


class AppConfig(BaseModel):
    """Pydantic model describing the supported configuration schema."""

    model_config = ConfigDict(extra="allow")

    version: int = CURRENT_CONFIG_VERSION
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    performance: PerformanceSettings = Field(default_factory=PerformanceSettings)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    plugins: Dict[str, PluginSettings] = Field(default_factory=dict)
    presets: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    security: SecurityConfig = Field(default_factory=SecurityConfig)


class ConfigManager:
    """Load, validate, and mutate configuration from multiple sources."""

    def __init__(
        self,
        *,
        default_path: Optional[Path] = None,
        user_path: Optional[Path] = None,
    ) -> None:
        self._lock = threading.RLock()
        root = Path(__file__).resolve().parent.parent
        self._default_path = default_path or (root / "config" / "config.yaml")
        self._user_path = user_path or (Path.home() / ".ares" / "config.yaml")
        self._runtime_overrides: Dict[str, Any] = {}
        self._callbacks: List[Callable[[AppConfig], None]] = []
        self._default_data: Dict[str, Any] = {}
        self._user_data: Dict[str, Any] = {}
        self._env_data: Dict[str, Any] = {}
        self._config: AppConfig = AppConfig()
        self.reload()

    # ------------------------------------------------------------------
    # Loading & validation
    # ------------------------------------------------------------------
    def reload(self) -> AppConfig:
        """Reload configuration from disk and environment overrides."""

        with self._lock:
            self._default_data = self._load_yaml(self._default_path)
            self._user_data = self._load_yaml(self._user_path)
            env_path = os.getenv("ARES_CONFIG_PATH")
            self._env_data = self._load_yaml(Path(env_path)) if env_path else {}
            merged = self._merge_all()
            migrated, changed = self._migrate_if_needed(merged)
            if changed:
                # Persist migrations back to the user config so future reloads use the new version.
                self._user_data = self._merge_dicts({}, self._user_data)
                self._user_data["version"] = CURRENT_CONFIG_VERSION
                self._persist_user_config()
                merged = migrated
            try:
                config = AppConfig.model_validate(migrated)
            except ValidationError as exc:
                raise ConfigurationError(
                    f"Configuration validation failed: {exc}",
                    suggestion="Reset the configuration file or fix the reported fields.",
                ) from exc
            config = self._apply_env_overrides(config)
            self._config = config
            self._notify()
            return config

    def _apply_env_overrides(self, config: AppConfig) -> AppConfig:
        """Apply environment variable overrides to the validated model."""

        overrides = config.model_copy(deep=True)
        level_override = os.getenv("ARES_LOG_LEVEL")
        if level_override:
            overrides.logging.level = level_override.upper()
        preset_override = os.getenv("ARES_CONFIG_PRESET")
        if preset_override and preset_override in overrides.presets:
            overrides = self._apply_preset_to_model(overrides, preset_override)
        return overrides

    def _load_yaml(self, path: Path) -> Dict[str, Any]:
        """Load YAML data from ``path`` if it exists, returning a mapping."""

        if not path.exists():
            return {}
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
        except yaml.YAMLError as exc:  # pragma: no cover - depends on YAML validity
            raise ConfigurationError(
                f"Failed to parse configuration file at {path}: {exc}",
                suggestion="Correct the YAML syntax or delete the broken file.",
            ) from exc
        if not isinstance(data, dict):
            raise ConfigurationError(
                f"Configuration file at {path} must contain a mapping at the root.",
            )
        return data

    def _merge_all(self) -> Dict[str, Any]:
        return self._merge_dicts(
            copy.deepcopy(self._default_data),
            self._user_data,
            self._env_data,
            self._runtime_overrides,
        )

    def _merge_dicts(self, base: Dict[str, Any], *others: Dict[str, Any]) -> Dict[str, Any]:
        for other in others:
            if not other:
                continue
            for key, value in other.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    base[key] = self._merge_dicts(copy.deepcopy(base[key]), value)
                else:
                    base[key] = copy.deepcopy(value)
        return base

    def _migrate_if_needed(self, data: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        version = int(data.get("version", 0) or 0)
        if version >= CURRENT_CONFIG_VERSION:
            return data, False
        migrated = self._merge_dicts(copy.deepcopy(self._default_data), data)
        migrated["version"] = CURRENT_CONFIG_VERSION
        return migrated, True

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------
    @property
    def config(self) -> AppConfig:
        """Return the active validated configuration model."""

        return self._config

    def snapshot(self, *, redact: bool = False) -> Dict[str, Any]:
        """Return a dictionary representation of the configuration."""

        data = self._config.model_dump(mode="python", deep=True)
        if redact:
            for plugin_name, settings in data.get("plugins", {}).items():
                secure = settings.get("secure", {})
                for key, payload in secure.items():
                    if isinstance(payload, dict) and payload.get("value"):
                        payload["value"] = self._config.security.mask
                    payload["configured"] = bool(payload.get("value") or payload.get("env"))
        return data

    def get_plugin_settings(self, plugin_key: str) -> Optional[PluginSettings]:
        """Return configuration for ``plugin_key`` when available."""

        return self._config.plugins.get(plugin_key)

    def cache_config_for(self, plugin_key: str) -> Dict[str, Any]:
        """Return cache settings merged from the global defaults and the plugin."""

        global_cache = self._config.cache.model_dump(mode="python", exclude_none=True)
        plugin = self._config.plugins.get(plugin_key)
        if plugin and plugin.cache:
            plugin_cache = plugin.cache.model_dump(mode="python", exclude_none=True)
            return self._merge_dicts(global_cache, plugin_cache)
        return global_cache

    def resolved_secure_settings(
        self, plugin_key: str, *, redact: bool = False
    ) -> Dict[str, Optional[str]]:
        """Return secure plugin configuration values, optionally redacted."""

        plugin = self._config.plugins.get(plugin_key)
        if not plugin:
            return {}
        resolved: Dict[str, Optional[str]] = {}
        for key, setting in plugin.secure.items():
            value = setting.resolved()
            if redact and value:
                resolved[key] = self._config.security.mask
            else:
                resolved[key] = value
        return resolved

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------
    def update(
        self,
        path: Iterable[str],
        value: Any,
        *,
        persist: bool = True,
    ) -> AppConfig:
        """Update a configuration path with ``value`` and optionally persist it."""

        with self._lock:
            target = self._user_data if persist else self._runtime_overrides
            self._ensure_path(target, list(path), value)
            if persist:
                target.setdefault("version", CURRENT_CONFIG_VERSION)
            merged = self._merge_all()
            try:
                config = AppConfig.model_validate(merged)
            except ValidationError as exc:
                raise ConfigurationError(
                    f"Invalid configuration update for {'.'.join(path)}: {exc}",
                    suggestion="Revert the change or adjust the field value.",
                ) from exc
            config = self._apply_env_overrides(config)
            self._config = config
            if persist:
                self._persist_user_config()
            self._notify()
            return config

    def apply_preset(self, name: str, *, persist: bool = True) -> AppConfig:
        """Apply the configuration preset ``name``."""

        preset = self._config.presets.get(name)
        if not preset:
            raise ConfigurationError(f"Unknown configuration preset '{name}'")
        with self._lock:
            target = self._user_data if persist else self._runtime_overrides
            self._deep_merge_into(target, preset)
            self._ensure_path(target, ["defaults", "preset"], name)
            if persist:
                target.setdefault("version", CURRENT_CONFIG_VERSION)
            merged = self._merge_all()
            config = AppConfig.model_validate(merged)
            config = self._apply_env_overrides(config)
            self._config = config
            if persist:
                self._persist_user_config()
            self._notify()
            return config

    def register_callback(self, callback: Callable[[AppConfig], None]) -> None:
        """Register ``callback`` to be invoked after configuration changes."""

        with self._lock:
            self._callbacks.append(callback)
            callback(self._config)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _notify(self) -> None:
        for callback in list(self._callbacks):
            try:
                callback(self._config)
            except Exception:  # pragma: no cover - defensive guard against callbacks
                continue

    def _ensure_path(self, target: Dict[str, Any], path: List[str], value: Any) -> None:
        if not path:
            return
        cursor = target
        for segment in path[:-1]:
            cursor = cursor.setdefault(segment, {})
        cursor[path[-1]] = copy.deepcopy(value)

    def _deep_merge_into(self, target: Dict[str, Any], source: Dict[str, Any]) -> None:
        for key, value in source.items():
            if isinstance(value, dict):
                node = target.setdefault(key, {})
                if isinstance(node, dict):
                    self._deep_merge_into(node, value)
                else:
                    target[key] = copy.deepcopy(value)
            else:
                target[key] = copy.deepcopy(value)

    def _persist_user_config(self) -> None:
        path = self._user_path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._user_data
        payload.setdefault("version", CURRENT_CONFIG_VERSION)
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)

    def _apply_preset_to_model(self, model: AppConfig, preset_name: str) -> AppConfig:
        preset = model.presets.get(preset_name)
        if not preset:
            return model
        merged = self._merge_dicts(model.model_dump(mode="python", deep=True), preset)
        merged.setdefault("defaults", {})["preset"] = preset_name
        return AppConfig.model_validate(merged)


_global_manager: Optional[ConfigManager] = None
_manager_lock = threading.Lock()


def get_config_manager() -> ConfigManager:
    """Return the process-wide :class:`ConfigManager` instance."""

    global _global_manager
    if _global_manager is None:
        with _manager_lock:
            if _global_manager is None:
                _global_manager = ConfigManager()
    return _global_manager
