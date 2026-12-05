"""Spread -> yield -> price through the pricing core, vectorised over rows (FR-18)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.core import build_cashflow_matrix, price_vector, pricing_state, risk_vector
from illiquidiq.data.market import MarketData


def settle_dates(market: MarketData, as_of: pd.Series, lag: int) -> pd.Series:
    cal = market.calendar
    uniq = {d: pd.Timestamp(cal.add_business_days(pd.Timestamp(d).date(), lag)) for d in as_of.unique()}
    return as_of.map(uniq).astype("datetime64[ns]")


def price_rows(
    market: MarketData, isins: np.ndarray, as_of: pd.Series, settle: pd.Series, spreads: np.ndarray
) -> dict[str, Any]:
    """Price every row at each spread column. ``spreads`` is (n, k) in bps.

    The G-sec curve is the one published on ``as_of`` (the latest earlier curve when
    missing -> CURVE_STALE); the bond's tenor is measured from settlement.
    """
    specs, cfs = market.specs(), market.cashflows()
    book = market.curve_book()
    states = [pricing_state(specs[i], cfs[i], s.date()) for i, s in zip(isins, settle, strict=True)]
    cfm = build_cashflow_matrix(states)
    n = len(states)
    curve_y = np.empty(n)
    stale = np.zeros(n, dtype=bool)
    extrap = np.zeros(n, dtype=bool)
    for d, idx in pd.Series(np.arange(n)).groupby(as_of.to_numpy()).indices.items():
        curve, _, is_stale = book.get(pd.Timestamp(d).date())
        ttm = cfm.time_to_maturity[idx]
        curve_y[idx] = curve.yield_at(ttm)
        stale[idx] = is_stale
        extrap[idx] = ttm > curve.max_tenor
    y = curve_y[:, None] + np.asarray(spreads, dtype=float) / 1e4
    clean = price_vector(cfm, y, clean=True)
    risk = risk_vector(cfm, y[:, 0])
    return {
        "curve_yield": curve_y,
        "yield": y,
        "clean": clean,
        "accrued": cfm.accrued,
        "dirty": clean[:, 0] + cfm.accrued,
        "risk": risk,
        "curve_stale": stale,
        "curve_extrapolated": extrap,
    }
