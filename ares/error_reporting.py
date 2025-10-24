"""Utilities for recording structured error reports."""

from __future__ import annotations

import json
import os
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from .logging_config import get_logger

ERROR_DIR = Path(os.getenv("ARES_ERROR_DIR", "logs/errors")).expanduser().resolve()
ERROR_DIR.mkdir(parents=True, exist_ok=True)

_logger = get_logger("ares.error_reporting")


def report_error(exc: Exception, *, context: Optional[Dict[str, Any]] = None) -> str:
    """Persist an error report and return its identifier."""

    error_id = uuid.uuid4().hex
    record = {
        "id": error_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": exc.__class__.__name__,
        "message": str(exc),
        "context": context or {},
        "traceback": traceback.format_exc(),
    }
    path = ERROR_DIR / f"{error_id}.json"
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
    except Exception as write_exc:  # pragma: no cover - best effort logging
        _logger.error(
            "error_report_write_failed",
            error_id=error_id,
            path=str(path),
            writer_error=str(write_exc),
        )
    else:
        _logger.error("error_recorded", error_id=error_id, path=str(path))
    return error_id
