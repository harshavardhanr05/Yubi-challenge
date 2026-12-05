"""Trade-tape cleaning (FR-12, EC-13, EC-33, EC-43, EC-44).

Each cleaned row depends only on trades and curves of its own trade date, so a
tape cleaned once can be joined point-in-time without look-ahead.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.core import build_cashflow_matrix, pricing_state, yield_vector
from illiquidiq.data.market import MarketData
from illiquidiq.data.schema import RejectCode
from illiquidiq.features.common import RATING_NUM, rating_band, sector_group, tenor_bucket
from illiquidiq.utils.logging import log_event, warn


def _recompute_spreads(tr: pd.DataFrame, market: MarketData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Yield from clean price (vectorised solver) and spread over the trade-date curve."""
    specs, cfs = market.specs(), market.cashflows()
    keys = pd.MultiIndex.from_arrays([tr["isin"], tr["settle_date"]])
    combo = keys.codes[0].astype(np.int64) * (keys.levels[1].size + 1) + keys.codes[1].astype(np.int64)
    uniq, inverse = np.unique(combo, return_inverse=True)
    first = pd.Series(np.arange(len(tr))).groupby(inverse).first().to_numpy()
    states, ok_u = [], np.ones(len(uniq), dtype=bool)
    isins, settles = tr["isin"].to_numpy(), tr["settle_date"].dt.date.to_numpy()
    for u, i in enumerate(first):  # one pricing state per (isin, settlement date)
        spec = specs[isins[i]]
        try:
            states.append(pricing_state(spec, cfs[isins[i]], settles[i]))
        except ValueError:
            ok_u[u] = False
            states.append(pricing_state(spec, cfs[isins[i]], spec.issue_date))
    ok = ok_u[inverse]
    cfm = build_cashflow_matrix([states[u] for u in inverse])
    y = yield_vector(cfm, tr["clean_price"].to_numpy(dtype=float))
    y[~ok] = np.nan
    book = market.curve_book()
    cy = np.full(len(tr), np.nan)
    for d, idx in tr.groupby("trade_date").indices.items():
        try:
            curve, _, _ = book.get(pd.Timestamp(d).date())
        except KeyError:
            continue
        cy[idx] = curve.yield_at(cfm.time_to_maturity[idx])
    return y, cy, cfm.time_to_maturity


def _robust_z(tr: pd.DataFrame, c: dict[str, Any]) -> np.ndarray:
    """Robust z of each spread vs its same-day bucket median (MAD scale, floored)."""
    z = np.full(len(tr), np.nan)
    keys_list = [["trade_date", *c["group_keys"]], ["trade_date", "rating_band"], ["trade_date"]]
    for keys in keys_list:
        need = np.isnan(z)
        if not need.any():
            break
        g = tr.groupby(keys, sort=False)["spread_bps"]
        med = g.transform("median").to_numpy()
        mad = (
            (tr["spread_bps"] - med)
            .abs()
            .groupby([tr[k] for k in keys], sort=False)
            .transform("median")
            .to_numpy()
        )
        size = g.transform("size").to_numpy()
        scale = np.maximum(1.4826 * mad, float(c["min_scale_bps"]))
        cand = (tr["spread_bps"].to_numpy() - med) / scale
        use = need & (size >= int(c["min_group"]))
        if keys == keys_list[-1]:
            use = need
        z[use] = cand[use]
    return z


def clean_trades(market: MarketData, cfg: Config, trades: pd.DataFrame | None = None) -> pd.DataFrame:
    """Recompute yields/spreads, drop or down-weight outliers, VWAP-aggregate per (isin, day)."""
    fc = cfg.features
    c = fc["cleaning"]
    tr = (market.trades if trades is None else trades).copy()
    bonds = market.bonds.set_index("isin")
    tr["issuer_id"] = bonds.loc[tr["isin"], "issuer_id"].to_numpy()
    y, cy, ttm = _recompute_spreads(tr, market)
    tr["yield_calc"], tr["tenor_rem"] = y, ttm
    tr["spread_bps"] = (y - cy) * 1e4
    stats: dict[str, int] = {"in": len(tr)}
    if "yield_pct" in tr.columns:
        mismatch = tr["yield_pct"].notna() & (
            np.abs(tr["yield_pct"] - y * 100) * 100 > float(c["yield_mismatch_bps"])
        )
        stats[RejectCode.PRICE_YIELD_MISMATCH.value] = int(mismatch.sum())
        if mismatch.any():
            warn(
                "clean_trades",
                RejectCode.PRICE_YIELD_MISMATCH.value,
                rows=int(mismatch.sum()),
                action="stated yield replaced by recomputed yield",
            )
    bad = ~np.isfinite(tr["spread_bps"].to_numpy()) | (tr["spread_bps"] < float(c["spread_floor_bps"]))
    stats[RejectCode.RANGE_VIOLATION.value] = int(bad.sum())
    tr = tr[~bad]
    # rating in force on the trade date (same-day information; trades are never later than it)
    ratings = market.ratings_long().rename(columns={"date": "rating_date"})
    tr = pd.merge_asof(
        tr.sort_values("trade_date", kind="stable"),
        ratings.sort_values("rating_date"),
        left_on="trade_date",
        right_on="rating_date",
        by="issuer_id",
        direction="backward",
    )
    tr["rating"] = tr["rating"].fillna("NR")
    tr["rating_num"] = tr["rating"].map(RATING_NUM).astype(float)
    tr["rating_band"] = rating_band(tr["rating"], fc).to_numpy()
    sectors = market.issuers.set_index("issuer_id")["sector"]
    tr["sector_group"] = sector_group(sectors.reindex(tr["issuer_id"]).reset_index(drop=True), fc).to_numpy()
    tr["sector_name"] = sectors.reindex(tr["issuer_id"]).to_numpy()
    tr["tenor_bucket"] = tenor_bucket(tr["tenor_rem"], fc)
    z = _robust_z(tr.reset_index(drop=True), c)
    ow = np.where(
        np.abs(z) > float(c["z_drop"]),
        0.0,
        np.where(np.abs(z) > float(c["z_downweight"]), float(c["downweight"]), 1.0),
    )
    stats["dropped_outliers"] = int((ow == 0).sum())
    stats["downweighted"] = int((ow == float(c["downweight"])).sum())
    tr = tr.reset_index(drop=True)
    tr["ow"] = ow
    tr = tr[tr["ow"] > 0]
    tr["w"] = tr["quantity_cr"] * tr["ow"]
    tr["ws"] = tr["w"] * tr["spread_bps"]
    tr["wow"] = tr["quantity_cr"] * tr["ow"]
    agg = (
        tr.groupby(["isin", "trade_date"], sort=True)
        .agg(
            issuer_id=("issuer_id", "first"),
            ws=("ws", "sum"),
            w=("w", "sum"),
            volume_cr=("quantity_cr", "sum"),
            n_trades=("trade_id", "size"),
            wow=("wow", "sum"),
            rating_num=("rating_num", "first"),
            rating_band=("rating_band", "first"),
            sector_group=("sector_group", "first"),
            sector_name=("sector_name", "first"),
            tenor_rem=("tenor_rem", "mean"),
            tenor_bucket=("tenor_bucket", "first"),
        )
        .reset_index()
    )
    agg["spread_bps"] = agg["ws"] / agg["w"]
    agg["ow"] = agg["wow"] / agg["volume_cr"]
    agg["sample_weight"] = (1.0 + np.log1p(agg["volume_cr"])) * agg["ow"]
    out = agg.drop(columns=["ws", "w", "wow"]).rename(columns={"trade_date": "date"})
    stats["rows_out"] = len(out)
    log_event("clean_trades", "summary", **stats)
    out.attrs["stats"] = stats
    return out
