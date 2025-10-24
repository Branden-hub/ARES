"""Plugin registry, discovery helpers, and base class definitions."""

from __future__ import annotations

import asyncio
import importlib
import os
import pkgutil
import time
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Set, Type

from .configuration import get_config_manager
from .exceptions import PluginError
from .logging_config import get_logger

if TYPE_CHECKING:  # pragma: no cover - import for typing only
    from .cache import CacheManager
    from .core import Result
    from .task_manager import ProgressReporter


class Plugin:
    """Base class that all ARES plugins derive from."""

    plugin_key: str = ""
    name: str = "base"
    domain: str = "generic"
    purposes: List[str] = ["general"]
    dependencies: List[str] = []
    enabled: bool = True

    def __init__(self) -> None:
        self.logger = get_logger(
            f"ares.plugin.{getattr(self, 'plugin_key', '') or self.__class__.__name__.lower()}",
            plugin=getattr(self, "plugin_key", self.__class__.__name__.lower()),
        )
        self._configuration: Dict[str, Any] = {}

    def ui_params(self, st: object) -> Dict[str, object]:
        """Render Streamlit configuration widgets for the plugin."""

        return {}

    def run(self, user_text: str, params: Dict[str, object], memory: Dict[str, object]) -> "Result":
        """Execute the plugin and return a :class:`~ares.core.Result`."""

        raise NotImplementedError

    async def run_async(
        self,
        user_text: str,
        params: Dict[str, object],
        memory: Dict[str, object],
        reporter: Optional["ProgressReporter"] = None,
    ) -> "Result":
        """Asynchronous entry point delegating to :meth:`run` by default."""

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.run, user_text, params, memory)

    def cache_managers(self) -> Dict[str, "CacheManager"]:
        """Return cache managers associated with the plugin (if any)."""

        return {}

    def health_check(self) -> Dict[str, object]:
        """Return the plugin health status."""

        return {"status": "ok"}

    @property
    def configuration(self) -> Dict[str, Any]:
        """Return the configuration applied to this plugin."""

        return dict(self._configuration)

    def apply_configuration(self, config: Optional[Dict[str, Any]]) -> None:
        """Store configuration derived from configuration files and runtime overrides."""

        self._configuration = dict(config or {})


class PluginRegistry:
    """Maintain plugin registrations, metadata, and runtime instances."""

    def __init__(self) -> None:
        self._classes: Dict[str, Type[Plugin]] = {}
        self._enabled: Dict[str, bool] = {}
        self._instances: Dict[str, Plugin] = {}
        self._errors: Dict[str, Exception] = {}
        self._load_errors: Dict[str, Exception] = {}
        self.logger = get_logger("ares.plugin_registry")

    # ---------------- Registration / Metadata -----------------

    def register_class(self, plugin_cls: Type[Plugin], *, enabled: Optional[bool] = None) -> None:
        """Register ``plugin_cls`` with metadata validation."""

        if not issubclass(plugin_cls, Plugin):
            raise PluginError("Registered object must derive from Plugin")
        key = getattr(plugin_cls, "plugin_key", "") or plugin_cls.__name__.lower()
        if not isinstance(key, str):
            raise PluginError("plugin_key must be a string")
        normalized = key.strip().lower()
        if not normalized:
            raise PluginError("plugin_key must not be empty")
        existing = self._classes.get(normalized)
        if existing is plugin_cls:
            # Already registered; update enable flag when explicitly provided.
            if enabled is not None:
                self._enabled[normalized] = bool(enabled)
            return
        if existing is not None and existing is not plugin_cls:
            raise PluginError(f"plugin_key '{normalized}' is already registered")
        self._validate_metadata(plugin_cls, normalized)
        plugin_cls.plugin_key = normalized
        self._classes[normalized] = plugin_cls
        if enabled is None:
            enabled = bool(getattr(plugin_cls, "enabled", True))
        self._enabled[normalized] = bool(enabled)
        self.logger.info(
            "plugin_registered",
            plugin=normalized,
            enabled=bool(enabled),
            name=getattr(plugin_cls, "name", ""),
        )

    def _validate_metadata(self, plugin_cls: Type[Plugin], key: str) -> None:
        """Validate human metadata and dependency declarations."""

        name = getattr(plugin_cls, "name", "")
        if not isinstance(name, str) or not name.strip():
            raise PluginError(f"Plugin '{key}' must define a non-empty name")
        domain = getattr(plugin_cls, "domain", "")
        if not isinstance(domain, str) or not domain.strip():
            raise PluginError(f"Plugin '{key}' must define a non-empty domain")
        purposes = getattr(plugin_cls, "purposes", [])
        if not isinstance(purposes, list) or not purposes or not all(
            isinstance(item, str) and item.strip() for item in purposes
        ):
            raise PluginError(f"Plugin '{key}' must declare human-readable purposes")
        dependencies = getattr(plugin_cls, "dependencies", [])
        if dependencies in (None, ""):
            dependencies = []
        if not isinstance(dependencies, (list, tuple)):
            raise PluginError(f"Plugin '{key}' dependencies must be a list of plugin keys")
        normalized_deps = []
        for dep in dependencies:
            if not isinstance(dep, str) or not dep.strip():
                raise PluginError(f"Plugin '{key}' has an invalid dependency declaration")
            normalized_deps.append(dep.strip().lower())
        plugin_cls.dependencies = normalized_deps

    # ----------------- Discovery helpers -----------------

    def clear_instances(self) -> None:
        """Drop instantiated plugins and per-run errors while keeping classes."""

        self._instances.clear()
        self._errors.clear()
        self.logger.debug("registry_instances_cleared")

    def clear(self, *, include_classes: bool = False) -> None:
        """Reset the registry, optionally removing registered classes."""

        self.clear_instances()
        self._load_errors.clear()
        if include_classes:
            self._classes.clear()
            self._enabled.clear()
        self.logger.debug("registry_cleared", include_classes=include_classes)

    def record_load_error(self, module_name: str, exc: Exception) -> None:
        """Store module import errors encountered during discovery."""

        self._load_errors[module_name] = exc
        self.logger.error("plugin_module_import_error", module=module_name, error=str(exc))

    def clear_load_errors(self) -> None:
        """Remove previously recorded module import errors."""

        self._load_errors.clear()

    # ----------------- Enable / Disable -----------------

    def set_enabled(self, key: str, enabled: bool) -> None:
        """Mark a plugin as enabled or disabled."""

        if key in self._classes:
            self._enabled[key] = bool(enabled)
            self.logger.info("plugin_toggle", plugin=key, enabled=bool(enabled))

    # ----------------- Introspection -----------------

    def registered_keys(self) -> List[str]:
        """Return the list of registered plugin keys."""

        return list(self._classes.keys())

    def available_metadata(self) -> Dict[str, Dict[str, object]]:
        """Return human-readable metadata for all registered plugins."""

        meta: Dict[str, Dict[str, object]] = {}
        for key, cls in self._classes.items():
            meta[key] = {
                "name": cls.name,
                "domain": cls.domain,
                "purposes": list(cls.purposes),
                "dependencies": list(getattr(cls, "dependencies", [])),
                "enabled": self._enabled.get(key, True),
            }
        return meta

    @property
    def errors(self) -> Dict[str, Exception]:
        """Return instantiation errors keyed by plugin key."""

        return dict(self._errors)

    @property
    def load_errors(self) -> Dict[str, Exception]:
        """Return module import errors keyed by module name."""

        return dict(self._load_errors)

    # ----------------- Instantiation -----------------

    def instantiate_all(self) -> Dict[str, Plugin]:
        """Instantiate enabled plugins while enforcing dependencies."""

        self._instances.clear()
        self._errors.clear()
        try:
            order = self._resolve_dependency_order()
        except PluginError as exc:
            # Dependency cycle prevents any plugin from starting.
            self._errors["<dependency-cycle>"] = exc
            self.logger.error("plugin_dependency_cycle", error=str(exc))
            return {}
        for key in order:
            if not self._enabled.get(key, True):
                self.logger.debug("plugin_skipped_disabled", plugin=key)
                continue
            cls = self._classes[key]
            missing = [dep for dep in cls.dependencies if dep not in self._classes]
            if missing:
                self._errors[key] = PluginError(
                    f"Missing dependencies for '{key}': {', '.join(sorted(missing))}"
                )
                self.logger.error("plugin_missing_dependency", plugin=key, missing=missing)
                continue
            disabled = [dep for dep in cls.dependencies if not self._enabled.get(dep, True)]
            if disabled:
                self._errors[key] = PluginError(
                    f"Dependencies disabled for '{key}': {', '.join(sorted(disabled))}"
                )
                self.logger.error("plugin_dependency_disabled", plugin=key, disabled=disabled)
                continue
            try:
                start = time.perf_counter()
                instance = cls()
                elapsed = time.perf_counter() - start
                self._instances[key] = instance
                self.logger.info("plugin_instantiated", plugin=key, elapsed=elapsed)
            except Exception as exc:  # pragma: no cover - defensive guard
                self._errors[key] = exc
                self.logger.error("plugin_instantiation_failed", plugin=key, error=str(exc))
        return dict(self._instances)

    def _resolve_dependency_order(self) -> List[str]:
        """Return a topologically sorted plugin order based on dependencies."""

        order: List[str] = []
        visiting: Set[str] = set()
        visited: Set[str] = set()

        def visit(node: str) -> None:
            if node in visited:
                return
            if node in visiting:
                raise PluginError(f"Plugin dependency cycle detected at '{node}'")
            visiting.add(node)
            deps = getattr(self._classes[node], "dependencies", [])
            for dep in deps:
                if dep in self._classes:
                    visit(dep)
            visiting.remove(node)
            visited.add(node)
            order.append(node)

        for key in self._classes:
            visit(key)
        return order

    # ----------------- Accessors -----------------

    def active_plugins(self) -> Dict[str, Plugin]:
        """Return a copy of instantiated, enabled plugins."""

        return dict(self._instances)

    def get(self, key: str) -> Optional[Plugin]:
        """Return the instantiated plugin for ``key`` when available."""

        return self._instances.get(key)


plugin_registry = PluginRegistry()


def register_plugin(cls: Optional[Type[Plugin]] = None, *, enabled: Optional[bool] = None):
    """Decorator that registers a plugin class with the global registry."""

    def decorator(plugin_cls: Type[Plugin]) -> Type[Plugin]:
        plugin_registry.register_class(plugin_cls, enabled=enabled)
        return plugin_cls

    if cls is not None:
        return decorator(cls)
    return decorator


def discover_plugins(
    package: str = "ares.plugins", *, disabled: Optional[Iterable[str]] = None
) -> PluginRegistry:
    """Import plugin modules, apply enable/disable rules, and instantiate them."""

    logger = get_logger("ares.plugin_discovery", package=package)
    manager = get_config_manager()
    config = manager.config
    plugin_registry.clear_instances()
    plugin_registry.clear_load_errors()
    module = importlib.import_module(package)
    prefix = module.__name__ + "."
    for _finder, name, is_pkg in pkgutil.walk_packages(module.__path__, prefix):  # type: ignore[attr-defined]
        if is_pkg:
            continue
        try:
            importlib.import_module(name)
            logger.debug("plugin_module_imported", module=name)
        except Exception as exc:  # pragma: no cover - defensive guard
            plugin_registry.record_load_error(name, exc)
            logger.error("plugin_discovery_failed", module=name, error=str(exc))
    disable_set: Set[str] = set()
    env = os.environ.get("ARES_DISABLE_PLUGINS", "")
    if env:
        disable_set.update(seg.strip().lower() for seg in env.split(",") if seg.strip())
    if disabled:
        disable_set.update(seg.strip().lower() for seg in disabled if seg and seg.strip())
    disable_set.update(
        key for key, settings in config.plugins.items() if settings and not settings.enabled
    )
    for key in plugin_registry.registered_keys():
        plugin_registry.set_enabled(key, key not in disable_set)
    instantiated = plugin_registry.instantiate_all()
    for key, plugin in instantiated.items():
        settings = config.plugins.get(key)
        payload: Dict[str, Any] = {}
        if settings:
            payload = settings.model_dump(mode="python", exclude_none=False)
            payload["resolved_secure"] = manager.resolved_secure_settings(key, redact=False)
        plugin.apply_configuration(payload)
    logger.info(
        "plugin_discovery_complete",
        active=list(instantiated.keys()),
        load_errors=list(plugin_registry.load_errors.keys()),
        instantiation_errors=list(plugin_registry.errors.keys()),
    )
    return plugin_registry

