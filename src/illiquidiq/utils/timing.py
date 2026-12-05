"""Stage timers with a run-budget guard (NFR-01, EC-60)."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from illiquidiq.utils.logging import log_event, warn


class Timings:
    """Collects per-stage wall times; warns once when 80% of the budget is used."""

    def __init__(self, budget_s: float = 120.0, warn_frac: float = 0.8) -> None:
        self.budget_s = budget_s
        self.warn_frac = warn_frac
        self.stages: dict[str, float] = {}
        self.start = time.perf_counter()
        self.warned = False

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def check_budget(self) -> bool:
        if not self.warned and self.elapsed >= self.warn_frac * self.budget_s:
            self.warned = True
            warn(
                "timing",
                "budget_80pct",
                elapsed_s=round(self.elapsed, 2),
                budget_s=self.budget_s,
                stages={k: round(v, 2) for k, v in self.stages.items()},
            )
        return self.warned

    @contextmanager
    def timed(self, stage: str, **fields: Any) -> Iterator[None]:
        t0 = time.perf_counter()
        log_event(stage, "start", **fields)
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.stages[stage] = self.stages.get(stage, 0.0) + dt
            log_event(stage, "done", seconds=round(dt, 3))
            self.check_budget()

    def as_dict(self) -> dict[str, Any]:
        return {
            "stages_s": {k: round(v, 3) for k, v in self.stages.items()},
            "total_s": round(self.elapsed, 3),
            "budget_s": self.budget_s,
            "budget_warning": self.warned,
            "peak_rss_mb": peak_rss_mb(),
        }


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process (Linux/macOS via ``resource``; None elsewhere)."""
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 1)
