"""Registry utilities for extending the Click-based ARES CLI."""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Optional

import click


@dataclass
class CLIPluginEntry:
    """Describe a CLI plugin contribution."""

    name: str
    loader: Callable[[click.Group], None]
    description: str = ""


@dataclass
class CLIPluginRegistry:
    """Maintain registered CLI plugin loaders and discovery errors."""

    entries: Dict[str, CLIPluginEntry] = field(default_factory=dict)
    load_errors: Dict[str, str] = field(default_factory=dict)

    def register(self, entry: CLIPluginEntry) -> None:
        """Register ``entry`` by name, replacing existing metadata."""

        self.entries[entry.name] = entry

    def record_error(self, module: str, exc: Exception) -> None:
        """Persist a discovery error for ``module``."""

        self.load_errors[module] = str(exc)

    def iter_plugins(self) -> Iterable[CLIPluginEntry]:
        """Yield registered CLI plugin entries."""

        return self.entries.values()


_REGISTRY = CLIPluginRegistry()


def register_cli_plugin(
    name: Optional[str] = None,
    *,
    description: Optional[str] = None,
) -> Callable[[Callable[[click.Group], None]], Callable[[click.Group], None]]:
    """Decorator used by CLI extensions to register new commands."""

    def decorator(func: Callable[[click.Group], None]) -> Callable[[click.Group], None]:
        entry_name = name or func.__name__
        entry_description = description or (func.__doc__ or "").strip()
        _REGISTRY.register(CLIPluginEntry(entry_name, func, entry_description))
        return func

    return decorator


def discover_cli_plugins() -> CLIPluginRegistry:
    """Import modules under :mod:`ares.cli_plugins` to register extensions."""

    package = importlib.import_module(__name__)
    package_path = getattr(package, "__path__", [])
    prefix = package.__name__ + "."
    for module_info in pkgutil.iter_modules(package_path, prefix):
        module_name = module_info.name
        if module_name in _REGISTRY.load_errors:
            continue
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover - import-time errors captured once
            _REGISTRY.record_error(module_name, exc)
    return _REGISTRY


__all__ = ["CLIPluginRegistry", "discover_cli_plugins", "register_cli_plugin"]
