"""Price from yield and spread, scalar and vectorised (SRS 7.2).

Street convention: flow k (k = 0..n-1 over remaining flows) is discounted by
``(1 + y/f) ** (k + w)`` where ``w`` is the share of the current regular coupon
period still to run. Zero-coupon bonds use annual compounding over ACT/365F years.
Both the scalar and the vector path reduce a bond to the same ``(amounts,
exponents, f, accrued)`` state, so they agree to floating-point summation order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from illiquidiq.core.cashflows import (
    accrued_interest,
    current_period,
    is_ex_coupon,
    remaining_cashflows,
    remaining_fraction,
)
from illiquidiq.core.curve import YieldCurve
from illiquidiq.core.daycount import year_fraction
from illiquidiq.core.types import BondSpec, CashFlow, DayCount, PriceResult

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PricingState:
    """One bond at one settlement date, reduced to discounting inputs."""

    amounts: FloatArray  # cash amounts per face
    exponents: FloatArray  # compounding periods to each flow (k + w), or years for zeros
    freq: int  # compounding frequency (1 for zero-coupon bonds)
    accrued: float
    time_to_maturity: float  # years, ACT/365F, used for the curve lookup


def pricing_state(spec: BondSpec, cfs: Sequence[CashFlow], settle: date) -> PricingState:
    ttm = year_fraction(settle, spec.maturity_date, DayCount.ACT365F)
    if spec.is_zero:
        current_period(cfs, settle)
        return PricingState(np.array([cfs[-1].principal]), np.array([ttm]), 1, 0.0, ttm)
    rem = remaining_cashflows(cfs, settle)
    first = current_period(cfs, settle)
    w = remaining_fraction(spec, first, settle)
    amounts = np.array([cf.coupon + cf.principal for cf in rem], dtype=np.float64)
    if is_ex_coupon(spec, first, settle):
        amounts[0] -= first.coupon
    exps = np.arange(len(rem), dtype=np.float64) + w
    return PricingState(amounts, exps, spec.coupon_freq, accrued_interest(spec, cfs, settle), ttm)


def _check_yield(y: float, f: int) -> None:
    if not np.isfinite(y) or 1.0 + y / f <= 0.0:
        raise ValueError(f"yield {y} is outside the domain (1 + y/f must be positive)")


def dirty_from_state(state: PricingState, y: float) -> float:
    _check_yield(y, state.freq)
    return float(np.sum(state.amounts * (1.0 + y / state.freq) ** (-state.exponents)))


def dirty_price_from_yield(spec: BondSpec, cfs: Sequence[CashFlow], settle: date, y: float) -> float:
    return dirty_from_state(pricing_state(spec, cfs, settle), y)


def clean_price_from_yield(spec: BondSpec, cfs: Sequence[CashFlow], settle: date, y: float) -> float:
    state = pricing_state(spec, cfs, settle)
    return dirty_from_state(state, y) - state.accrued


def price_from_spread(
    spec: BondSpec, cfs: Sequence[CashFlow], settle: date, curve: YieldCurve, spread_bps: float
) -> PriceResult:
    state = pricing_state(spec, cfs, settle)
    cy = float(curve.yield_at(state.time_to_maturity))
    y = cy + spread_bps / 1e4
    dirty = dirty_from_state(state, y)
    return PriceResult(
        curve_yield=cy, yield_=y, clean=dirty - state.accrued, dirty=dirty, accrued=state.accrued
    )


@dataclass(frozen=True, slots=True)
class CashflowMatrix:
    """Many bonds' remaining flows packed as padded ``(n_bonds, max_flows)`` arrays."""

    amounts: FloatArray  # zero-padded
    exponents: FloatArray  # zero-padded (padding contributes 0 * 1)
    freq: FloatArray  # (n,)
    accrued: FloatArray  # (n,)
    time_to_maturity: FloatArray  # (n,)
    n_flows: NDArray[np.int64] | None = None  # real (unpadded) flows per row

    @property
    def n(self) -> int:
        return int(self.amounts.shape[0])

    def width_groups(self, rows: NDArray[np.int64] | None = None) -> list[tuple[NDArray[np.int64], int]]:
        """Rows grouped by power-of-two flow counts so each group is priced on a trimmed slice."""
        rows = np.arange(self.n) if rows is None else rows
        counts = (self.n_flows if self.n_flows is not None else np.full(self.n, self.amounts.shape[1]))[rows]
        width = np.maximum(1, 2 ** np.ceil(np.log2(np.maximum(counts, 1)))).astype(np.int64)
        width = np.minimum(width, self.amounts.shape[1])
        return [(rows[width == w], int(w)) for w in np.unique(width)]


def build_cashflow_matrix(states: Sequence[PricingState]) -> CashflowMatrix:
    n = len(states)
    m = max((len(s.amounts) for s in states), default=1)
    amounts = np.zeros((n, m))
    exps = np.zeros((n, m))
    for i, s in enumerate(states):
        amounts[i, : len(s.amounts)] = s.amounts
        exps[i, : len(s.exponents)] = s.exponents
    freq = np.array([s.freq for s in states], dtype=np.float64)
    accrued = np.array([s.accrued for s in states], dtype=np.float64)
    ttm = np.array([s.time_to_maturity for s in states], dtype=np.float64)
    n_flows = np.array([len(s.amounts) for s in states], dtype=np.int64)
    return CashflowMatrix(amounts, exps, freq, accrued, ttm, n_flows)


def _discount(cfm: CashflowMatrix, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Discount factors with shape ``y.shape + (max_flows,)``; ``y`` is (n,) or (n, k)."""
    y = np.asarray(y, dtype=np.float64)
    extra = y.ndim - 1
    f = cfm.freq.reshape((-1,) + (1,) * extra)
    base = 1.0 + y / f
    if np.any(base <= 0):
        raise ValueError("yield outside domain in price_vector (1 + y/f <= 0)")
    exps = cfm.exponents.reshape((cfm.n,) + (1,) * extra + (-1,))
    amounts = cfm.amounts.reshape(exps.shape)
    return amounts * base[..., None] ** (-exps), exps


def price_vector(cfm: CashflowMatrix, y: FloatArray, *, clean: bool = False) -> FloatArray:
    """Dirty (or clean) prices for every bond; ``y`` is (n,) or (n, k) yields. No per-bond loop."""
    y = np.asarray(y, dtype=np.float64)
    dirty = np.empty(y.shape)
    for rows, w in cfm.width_groups():
        sub = CashflowMatrix(
            cfm.amounts[rows, :w],
            cfm.exponents[rows, :w],
            cfm.freq[rows],
            cfm.accrued[rows],
            cfm.time_to_maturity[rows],
        )
        pv, _ = _discount(sub, y[rows])
        dirty[rows] = pv.sum(axis=-1)
    if clean:
        acc = cfm.accrued.reshape((-1,) + (1,) * (dirty.ndim - 1))
        return dirty - acc
    return dirty
