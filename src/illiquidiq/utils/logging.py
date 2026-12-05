"""JSON-lines structured logging to stderr (NFR-10)."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

_ENABLED = True


def set_logging(enabled: bool) -> None:
    global _ENABLED
    _ENABLED = enabled


def log_event(stage: str, event: str, level: str = "INFO", **fields: Any) -> None:
    if not _ENABLED:
        return
    rec = {"ts": round(time.time(), 3), "level": level, "stage": stage, "event": event, **fields}
    sys.stderr.write(json.dumps(rec, default=str) + "\n")
    sys.stderr.flush()


def warn(stage: str, event: str, **fields: Any) -> None:
    log_event(stage, event, level="WARNING", **fields)
