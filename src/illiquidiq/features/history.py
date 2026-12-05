"""Own-bond and issuer trade history, strictly before ``as_of`` (EC-40, EC-42, EC-46).

Spreads are carried as residuals against the end-of-day bucket index on the trade
date, then re-levelled with the index known just before ``as_of``. That adjusts a
stale last trade for market moves since (EC-42) and maps another bond of the same
issuer to this bond's tenor bucket.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from illiquidiq.features.common import asof_strict


def _windowed(
    grid: pd.DataFrame, clean: pd.DataFrame, key: str, window_days: int, prefix: str
) -> pd.DataFrame:
    """Count and residual mean over [as_of - window, as_of) via cumulative sums and two as-of joins."""
    c = clean.sort_values([key, "date"], kind="stable")[[key, "date", "resid"]].copy()
    c["cnt"] = c.groupby(key).cumcount() + 1.0
    c["csum"] = c.groupby(key)["resid"].cumsum()
    right = c[[key, "date", "cnt", "csum"]]
    now = asof_strict(grid[[key, "as_of"]], right, left_on="as_of", right_on="date", by=key)
    past = grid[[key, "as_of"]].copy()
    past["as_of"] = past["as_of"] - pd.Timedelta(days=window_days)
    old = asof_strict(past, right, left_on="as_of", right_on="date", by=key)
    cnt = now["cnt"].fillna(0.0) - old["cnt"].fillna(0.0)
    csum = now["csum"].fillna(0.0) - old["csum"].fillna(0.0)
    return pd.DataFrame(
        {
            f"{prefix}_count_{window_days}d": cnt.to_numpy(),
            f"{prefix}_resid_mean": np.where(cnt > 0, csum / cnt.where(cnt > 0, 1.0), np.nan),
        },
        index=grid.index,
    )


def own_history(clean: pd.DataFrame, grid: pd.DataFrame, window_days: int = 90) -> pd.DataFrame:
    """Last own trade (spread, residual, rating, date) and the trailing-window count/mean."""
    right = clean[["isin", "date", "spread_bps", "resid", "rating_num"]].rename(
        columns={
            "date": "own_last_date",
            "spread_bps": "own_last_spread",
            "resid": "own_last_resid",
            "rating_num": "own_last_rating",
        }
    )
    last = asof_strict(grid[["isin", "as_of"]], right, left_on="as_of", right_on="own_last_date", by="isin")
    out = last[["own_last_date", "own_last_spread", "own_last_resid", "own_last_rating"]].copy()
    out["own_days_since"] = (grid["as_of"] - out["own_last_date"]).dt.days.astype(float)
    win = _windowed(grid, clean, "isin", window_days, "own")
    out["own_trade_count_90d"] = win[f"own_count_{window_days}d"]
    out["own_resid_mean"] = win["own_resid_mean"]
    return out


def issuer_history(clean: pd.DataFrame, grid: pd.DataFrame, window_days: int = 90) -> pd.DataFrame:
    """Last trade of any bond of the issuer, plus the trailing mean issuer residual."""
    right = clean[["issuer_id", "date", "resid"]].rename(
        columns={"date": "issuer_last_date", "resid": "issuer_last_resid"}
    )
    last = asof_strict(
        grid[["issuer_id", "as_of"]], right, left_on="as_of", right_on="issuer_last_date", by="issuer_id"
    )
    out = last[["issuer_last_date", "issuer_last_resid"]].copy()
    out["issuer_days_since"] = (grid["as_of"] - out["issuer_last_date"]).dt.days.astype(float)
    win = _windowed(grid, clean, "issuer_id", window_days, "issuer")
    out["issuer_trade_count_90d"] = win[f"issuer_count_{window_days}d"]
    out["issuer_resid_mean"] = win["issuer_resid_mean"]
    return out
