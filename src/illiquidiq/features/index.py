"""Daily bucket spread indices (end-of-day values; joined strictly before ``as_of``)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.features.common import bucket_key

MARKET_BUCKET = "__ALL__"


def _rolling_median(
    dates: np.ndarray, values: np.ndarray, days: np.ndarray, window: np.timedelta64
) -> np.ndarray:
    """Median of values with date in (d - window, d] for each d; NaN when the window is empty."""
    order = np.argsort(dates, kind="stable")
    dates, values = dates[order], values[order]
    hi = np.searchsorted(dates, days, side="right")
    lo = np.searchsorted(dates, days - window, side="right")
    out = np.full(len(days), np.nan)
    for i, (a, b) in enumerate(zip(lo, hi, strict=True)):
        if b > a:
            out[i] = np.median(values[a:b])
    return out


def bucket_spread_index(
    clean: pd.DataFrame,
    cfg: Config,
    days: np.ndarray,
    keys: list[str] | None = None,
    value: str = "spread_bps",
    with_market: bool = True,
) -> pd.DataFrame:
    """Rolling median spread per bucket (and the whole market), forward-filled, with an age column.

    Row ``(d, bucket)`` summarises trades dated on or before ``d``; consumers join it
    with ``allow_exact_matches=False`` so a valuation on ``d`` sees only ``d - 1``.
    """
    fc = cfg.features
    window = np.timedelta64(int(fc["index_window_days"]), "D")
    keys = list(fc["index_keys"]) if keys is None else keys
    clean = clean[clean[value].notna()]  # a missing value never enters a rolling median
    bucket = bucket_key(clean, keys).to_numpy()
    days = np.sort(np.asarray(days, dtype="datetime64[ns]"))
    dates = clean["date"].to_numpy(dtype="datetime64[ns]")
    spreads = clean[value].to_numpy(dtype=float)
    frames = []
    groups = {b: np.nonzero(bucket == b)[0] for b in np.unique(bucket)}
    if with_market:
        groups[MARKET_BUCKET] = np.arange(len(clean))
    for b, idx in sorted(groups.items()):
        level = _rolling_median(dates[idx], spreads[idx], days, window)
        s = pd.Series(level, index=days)
        day_s = pd.Series(pd.to_datetime(days))
        last_obs = day_s.where(~np.isnan(level)).ffill()
        frames.append(
            pd.DataFrame(
                {
                    "date": days,
                    "bucket": b,
                    "index_level": s.ffill().to_numpy(),
                    "index_age_days": (day_s - last_obs).dt.days.to_numpy(dtype=float),
                }
            )
        )
    out = pd.concat(frames, ignore_index=True)
    lagged = out.groupby("bucket")["index_level"].shift(5)
    out["index_change_5d"] = (out["index_level"] - lagged).fillna(0.0)
    return out
