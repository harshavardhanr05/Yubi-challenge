"""Comparable-bond statistics over a trailing window, strictly before ``as_of`` (EC-41).

Buckets are (rating band, sector group, tenor bucket). When a bucket has fewer than
``comparables_min_count`` trades in the window, the statistics come from the k
nearest trades on (rating notch, log tenor, sector group), so sparse buckets still
get an estimate; ``comp_count`` always reports the raw bucket count for flagging.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from illiquidiq.config import Config


def _stats(v: np.ndarray) -> tuple[float, float]:
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    return float(q50), float(q75 - q25)


def comparables(clean: pd.DataFrame, grid: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """``grid`` needs ``as_of, comp_bucket, rating_num, tenor_rem, sector_group``."""
    fc = cfg.features
    window = np.timedelta64(int(fc["comparables_window_days"]), "D")
    k_min, k = int(fc["comparables_min_count"]), int(fc["knn_k"])
    c = clean.sort_values("date", kind="stable")
    c_dates = c["date"].to_numpy(dtype="datetime64[ns]")
    c_bucket = (
        c["rating_band"].astype(str)
        + "|"
        + c["sector_group"].astype(str)
        + "|"
        + c["tenor_bucket"].astype(str)
    ).to_numpy()
    c_spread = c["spread_bps"].to_numpy(dtype=float)
    c_rating = c["rating_num"].to_numpy(dtype=float)
    c_logt = np.log1p(c["tenor_rem"].to_numpy(dtype=float))
    c_sector = c["sector_group"].astype(str).to_numpy()
    med = np.full(len(grid), np.nan)
    iqr = np.full(len(grid), np.nan)
    cnt = np.zeros(len(grid))
    g = grid.reset_index(drop=True)
    g_rating = g["rating_num"].to_numpy(dtype=float)
    g_logt = np.log1p(g["tenor_rem"].to_numpy(dtype=float))
    g_sector = g["sector_group"].astype(str).to_numpy()
    for as_of, rows in g.groupby("as_of", sort=True).indices.items():
        d = np.datetime64(as_of, "ns")
        lo = np.searchsorted(c_dates, d - window, side="left")
        hi = np.searchsorted(c_dates, d, side="left")  # strictly before as_of
        if hi <= lo:
            continue
        wb, ws = c_bucket[lo:hi], c_spread[lo:hi]
        sub = g.iloc[rows]
        for bucket, brows in sub.groupby("comp_bucket", sort=False).indices.items():
            idx = rows[brows]
            mask = wb == bucket
            n = int(mask.sum())
            cnt[idx] = n
            if n >= k_min:
                med[idx], iqr[idx] = _stats(ws[mask])
                continue
            for r in idx:  # per-row kNN so a row never depends on other rows in the batch
                dist = (
                    np.abs(c_rating[lo:hi] - g_rating[r])
                    + np.abs(c_logt[lo:hi] - g_logt[r]) / 0.5
                    + (c_sector[lo:hi] != g_sector[r]).astype(float)
                )
                nn = np.argsort(dist, kind="stable")[: min(k, hi - lo)]
                med[r], iqr[r] = _stats(ws[nn])
    return pd.DataFrame({"comp_median": med, "comp_iqr": iqr, "comp_count": cnt}, index=grid.index)
