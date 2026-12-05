"""Adaptive conformal inference (FR-17, SRS 7.7, EC-55).

alpha_{t+1} = alpha_t + gamma * (alpha - err_t), clipped to [alpha_min, alpha_max].
Updates use only outcomes known before day t (the caller feeds day t's trades after
valuing day t). Long-run miscoverage converges to alpha for any sequence.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from illiquidiq.utils.logging import warn


class AdaptiveConformal:
    """``per_observation=True`` applies the Gibbs-Candes step once per outcome in the day's
    batch (alpha += gamma * n_t * (alpha - err_t)); False applies it once per day."""

    def __init__(
        self,
        alpha: float,
        gamma: float,
        alpha_min: float = 1e-3,
        alpha_max: float = 0.5,
        per_observation: bool = True,
    ) -> None:
        self.per_observation = per_observation
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.alpha_t = float(alpha)
        self.history: list[float] = [self.alpha_t]
        self.clamped = 0

    def current_alpha(self) -> float:
        return self.alpha_t

    def update(self, covered: np.ndarray) -> None:
        """Feed one day's outcomes (True = inside the interval). Empty days leave alpha unchanged."""
        c = np.asarray(covered, dtype=bool)
        if c.size == 0:
            self.history.append(self.alpha_t)
            return
        err = 1.0 - float(c.mean())
        steps = c.size if self.per_observation else 1
        nxt = self.alpha_t + self.gamma * steps * (self.alpha - err)
        clipped = min(max(nxt, self.alpha_min), self.alpha_max)
        if clipped != nxt:
            self.clamped += 1
            if clipped == self.alpha_min and self.clamped == 1:
                warn("aci", "alpha_at_floor", alpha=self.alpha, alpha_t=clipped)
        self.alpha_t = clipped
        self.history.append(self.alpha_t)


def aci_replay(
    dates: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    groups: np.ndarray,
    y: np.ndarray,
    calibrator: Any,
    alpha: float,
    gamma: float,
    alpha_min: float = 1e-3,
    alpha_max: float = 0.5,
    per_observation: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Run ACI over rows in date order; returns (lo, hi, covered, alpha path).

    Rows on day t use alpha_t, which depends only on outcomes of days before t.
    """
    aci = AdaptiveConformal(alpha, gamma, alpha_min, alpha_max, per_observation)
    lo = np.empty(len(y))
    hi = np.empty(len(y))
    order_days = np.unique(dates)
    for d in order_days:
        rows = np.nonzero(dates == d)[0]
        lo[rows], hi[rows], _ = calibrator.interval(
            q_lo[rows], q_hi[rows], groups[rows], alpha=aci.current_alpha()
        )
        aci.update((y[rows] >= lo[rows]) & (y[rows] <= hi[rows]))
    return lo, hi, (y >= lo) & (y <= hi), aci.history
