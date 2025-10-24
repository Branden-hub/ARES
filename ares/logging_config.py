"""Structured logging configuration for ARES."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional, Tuple

import structlog
import structlog.contextvars

from .configuration import ConfigManager, get_config_manager


def _configure_stdlib_logging(
    level: int, log_path: Path, max_bytes: int, backups: int, *, console_enabled: bool
) -> None:
    """Configure stdlib logging with log rotation."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(message)s")

    handlers = []
    file_handler = RotatingFileHandler(str(log_path), maxBytes=max_bytes, backupCount=backups)
    file_handler.setFormatter(formatter)
    handlers.append(file_handler)

    if console_enabled:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        handlers.append(console_handler)

    logging.basicConfig(level=level, handlers=handlers, force=True)


def _configure_structlog() -> None:
    """Configure structlog processors and wrappers."""

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


_configured = False
_callback_registered = False
_current_signature: Optional[Tuple[int, str, int, int, bool]] = None


def configure_logging(*, force: bool = False) -> None:
    """Configure structured logging once per interpreter."""

    global _configured
    global _current_signature
    global _callback_registered

    manager: ConfigManager = get_config_manager()
    logging_config = manager.config.logging
    level_name = logging_config.level.upper()
    level = getattr(logging, level_name, logging.INFO)
    max_bytes = int(logging_config.max_bytes)
    backups = int(logging_config.backups)
    log_path = Path(logging_config.path).expanduser().resolve()

    console_enabled = bool(logging_config.console)
    signature = (level, str(log_path), max_bytes, backups, console_enabled)
    if _configured and not force and signature == _current_signature:
        return

    _configure_stdlib_logging(
        level,
        log_path,
        max_bytes,
        backups,
        console_enabled=console_enabled,
    )
    _configure_structlog()

    _configured = True
    _current_signature = signature
    if not _callback_registered:
        _callback_registered = True
        manager.register_callback(_on_config_change)


def _on_config_change(_config: Any) -> None:
    """Re-configure logging when configuration settings change."""

    configure_logging(force=True)


def get_logger(name: str = "ares", **initial_context: Any) -> structlog.stdlib.BoundLogger:
    """Return a structlog logger bound with ``initial_context``."""

    configure_logging()
    return structlog.get_logger(name).bind(**initial_context)
