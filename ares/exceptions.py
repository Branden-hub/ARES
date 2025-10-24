"""Custom exception hierarchy for ARES runtime and plugins."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class AresError(Exception):
    """Base exception carrying contextual information and suggestions."""

    message: str
    suggestion: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__init__(self.message)


class ConfigurationError(AresError):
    """Raised when configuration loading or validation fails."""


class PluginError(AresError):
    """Base class for plugin-related errors."""


class ValidationError(PluginError):
    """Raised when plugin parameters fail validation."""


class ComputationError(PluginError):
    """Raised when a plugin encounters a deterministic computation failure."""


class OperationTimeoutError(PluginError):
    """Raised when a plugin execution exceeds the configured timeout."""


class ResourceLimitError(ComputationError):
    """Raised when CPU or memory limits are exceeded during execution."""


# Backwards compatibility aliases -------------------------------------------------

InvalidParameterError = ValidationError

