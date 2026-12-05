"""Yield-to-maturity solvers (FR-05, SRS 7.3).

``f(y) = P_clean(y) - target`` is strictly decreasing for positive cash flows, so a
bracketed root is unique. Brent's method on a bracket cannot diverge; if the target
is outside the bracket after one widening, ``NoYieldSolution`` is raised.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from illiquidiq.core.pricing import CashflowMatrix, dirty_from_state, price_vector, pricing_state
from illiquidiq.core.types import BondSpec, CashFlow, NoYieldSolution

FloatArray = NDArray[np.float64]
WIDE_HI = 5.0


def yield_from_clean_price(
    spec: BondSpec,
    cfs: Sequence[CashFlow],
    settle: date,
    clean: float,
    *,
    lo: float = -0.05,
    hi: float = 1.0,
    tol: float = 1e-12,
) -> float:
    if not np.isfinite(clean) or clean <= 0:
        raise NoYieldSolution(f"{spec.isin}: target clean price {clean} must be positive and finite")
    state = pricing_state(spec, cfs, settle)

    def f(y: float) -> float:
        return dirty_from_state(state, y) - state.accrued - clean

    f_lo = f(lo)
    if f_lo < 0:
        raise NoYieldSolution(
            f"{spec.isin}: price {clean:.6f} above maximum {f_lo + clean:.6f} at y={lo:.4f} (bracket [{lo}, {hi}])"
        )
    f_hi = f(hi)
    if f_hi > 0:
        hi = WIDE_HI
        f_hi = f(hi)
        if f_hi > 0:
            raise NoYieldSolution(
                f"{spec.isin}: price {clean:.6f} below minimum {f_hi + clean:.6f} at y={hi:.4f} (bracket [{lo}, {hi}])"
            )
    if f_lo == 0:
        return lo
    if f_hi == 0:
        return hi
    return float(brentq(f, lo, hi, xtol=tol, rtol=4 * np.finfo(float).eps, maxiter=200))


def yield_vector(
    cfm: CashflowMatrix, clean: FloatArray, *, lo: float = -0.05, hi: float = 1.0, iters: int = 100
) -> FloatArray:
    """Vectorised bracketed solver (Newton with bisection safeguard). NaN where unbracketed."""
    target = np.asarray(clean, dtype=np.float64) + cfm.accrued  # dirty target
    n = cfm.n
    a = np.full(n, lo)
    b = np.full(n, hi)
    fa = price_vector(cfm, a) - target
    fb = price_vector(cfm, b) - target
    widen = fb > 0
    if np.any(widen):
        b[widen] = WIDE_HI
        fb = price_vector(cfm, b) - target
    ok = (fa >= 0) & (fb <= 0) & np.isfinite(target)
    y = np.where(ok, 0.5 * (a + b), np.nan)
    a, b = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
    y_safe = np.where(ok, y, 0.0)
    for _ in range(iters):
        base = 1.0 + y_safe / cfm.freq
        disc = cfm.amounts * base[:, None] ** (-cfm.exponents)
        p = disc.sum(axis=1) - target
        dp = -(disc * cfm.exponents).sum(axis=1) / (cfm.freq * base)
        a = np.where(p > 0, y_safe, a)  # price too high -> yield must rise
        b = np.where(p <= 0, y_safe, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = y_safe - p / dp
        inside = (newton > a) & (newton < b) & np.isfinite(newton)
        y_new = np.where(inside, newton, 0.5 * (a + b))
        if np.all(np.abs(y_new - y_safe)[ok] < 1e-14):
            y_safe = y_new
            break
        y_safe = y_new
    return np.where(ok, y_safe, np.nan)
