"""Stable hashes for configs, files and frames (lineage and determinism checks)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(cfg: dict[str, Any]) -> str:
    """First 16 hex chars of SHA-256 over the canonical JSON of the config."""
    return hashlib.sha256(_canonical(cfg).encode()).hexdigest()[:16]


def stable_int(text: str) -> int:
    """Process-independent 32-bit integer for a string (Python's hash() is salted)."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
