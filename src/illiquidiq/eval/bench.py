"""Throughput and latency of the pricing core and the valuation engine (FR-23)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.core import build_cashflow_matrix, price_vector, pricing_state
from illiquidiq.core.pricing import dirty_from_state
from illiquidiq.data.market import MarketData


def bench_pricing(market: MarketData, n_bonds: int = 2000, repeats: int = 20) -> dict[str, Any]:
    specs, cfs = market.specs(), market.cashflows()
    settle = pd.Timestamp(market.curves["date"].max()).date()
    live = [i for i, s in specs.items() if s.issue_date < settle < s.maturity_date][:n_bonds]
    states = [pricing_state(specs[i], cfs[i], settle) for i in live]
    y = np.full(len(states), 0.085)
    t0 = time.perf_counter()
    for s in states:
        dirty_from_state(s, 0.085)
    scalar = time.perf_counter() - t0
    cfm = build_cashflow_matrix(states)
    lat = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        price_vector(cfm, y)
        lat.append(time.perf_counter() - t0)
    vec = float(np.median(lat))
    return {
        "n_bonds": len(states),
        "scalar_bonds_per_s": len(states) / scalar,
        "vector_bonds_per_s": len(states) / vec,
        "vector_speedup": scalar / vec,
    }


def bench_engine(
    valuator: Any, market: MarketData, grid: pd.DataFrame, batch: int = 1000, repeats: int = 5
) -> dict[str, Any]:
    """p50/p99 latency of valuing a ``batch``-row grid, end to end (features -> prices -> grade)."""
    rows = grid.head(batch)
    valuator.value(market, rows)  # warm caches (tape cleaning, cash flows)
    lat = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        valuator.value(market, rows)
        lat.append(time.perf_counter() - t0)
    arr = np.array(lat)
    return {
        "batch_rows": len(rows),
        "p50_s": float(np.percentile(arr, 50)),
        "p99_s": float(np.percentile(arr, 99)),
        "valuations_per_s": len(rows) / float(np.median(arr)),
    }
