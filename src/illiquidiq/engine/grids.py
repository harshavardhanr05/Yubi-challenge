"""Valuation grids: which (isin, as_of) rows each stage sees (SRS 4.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.data.market import MarketData
from illiquidiq.data.splits import Splits


def trade_grid(
    clean: pd.DataFrame,
    issuers: frozenset[str],
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """One row per cleaned trade day of the given issuers in [start, end); target = VWAP spread."""
    m = clean["issuer_id"].isin(issuers)
    if start is not None:
        m &= clean["date"] >= start
    if end is not None:
        m &= clean["date"] < end
    out = clean.loc[m, ["isin", "date", "spread_bps", "sample_weight", "volume_cr"]].rename(
        columns={"date": "as_of", "spread_bps": "y_trade", "sample_weight": "weight"}
    )
    return out.sort_values(["as_of", "isin"], kind="stable").reset_index(drop=True)


def eval_dates(market: MarketData, start: pd.Timestamp, stride: int) -> np.ndarray:
    """Every ``stride``-th business day from ``start`` (curve days and trade days)."""
    days = np.union1d(market.curves["date"].unique(), market.trades["trade_date"].unique())
    days = days[days >= np.datetime64(start)]
    out: np.ndarray = days[::stride]
    return out


def test_grid(market: MarketData, clean: pd.DataFrame, splits: Splits, cfg: Config) -> pd.DataFrame:
    """Test issuers: every trade day (whole period) plus every bond on every Nth day after the cut.

    Columns: isin, as_of, y_trade (NaN if no trade), weight, on_stride, post_cut.
    Bonds outside their life on a stride date are kept so the engine rejects them
    with MATURED / NOT_YET_ISSUED (row accounting is part of the output contract).
    """
    trades = trade_grid(clean, splits.test_issuers)
    dates = eval_dates(market, splits.cut_date, int(cfg.runtime["eval_stride"]))
    bonds = market.bonds[market.bonds["issuer_id"].isin(splits.test_issuers)]
    live = bonds[(bonds["maturity_date"] > splits.cut_date) & (bonds["issue_date"] <= splits.end)]
    stride = pd.DataFrame(
        {
            "isin": np.repeat(live["isin"].to_numpy(), len(dates)),
            "as_of": np.tile(pd.to_datetime(dates).astype("datetime64[ns]"), len(live)),
        }
    )
    stride["on_stride"] = True
    grid = trades.merge(stride, on=["isin", "as_of"], how="outer")
    grid["on_stride"] = grid["on_stride"].fillna(False).astype(bool)
    grid["post_cut"] = grid["as_of"] >= splits.cut_date
    return grid.sort_values(["as_of", "isin"], kind="stable").reset_index(drop=True)


def attach_truth(grid: pd.DataFrame, market: MarketData) -> pd.DataFrame:
    """Add the synthetic true spread (fair value) where the market carries it."""
    if market.true_spreads is None:
        grid["y_true"] = np.nan
        return grid
    ts = market.true_spreads.rename(columns={"date": "as_of", "spread_bps": "y_true"})
    return grid.merge(ts, on=["isin", "as_of"], how="left")
