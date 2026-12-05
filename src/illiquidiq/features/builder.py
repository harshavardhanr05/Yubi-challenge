"""Point-in-time feature matrix for (isin, as_of) rows (FR-11, INV-13).

Every time-dependent join excludes data dated on or after ``as_of``:
clean trades, bucket indices, ratings and the G-sec curve all come from strictly
earlier dates. ``FEATURES`` is the single source of truth for model column order.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.data.market import MarketData
from illiquidiq.features.common import (
    RATING_NUM,
    SECTOR_CODE,
    SENIORITY_CODE,
    asof_strict,
    bucket_key,
    liquidity_tier,
    rating_band,
    sector_group,
    tenor_bucket,
    years_between,
)
from illiquidiq.features.comparables import comparables
from illiquidiq.features.history import issuer_history, own_history
from illiquidiq.features.index import MARKET_BUCKET, bucket_spread_index
from illiquidiq.features.trades_clean import clean_trades

FEATURES: tuple[str, ...] = (
    "rating_num",
    "sector",
    "seniority",
    "tenor_rem",
    "coupon",
    "log_issue_size",
    "age",
    "freq",
    "curve_yield",
    "curve_slope_2_10",
    "own_last_spread_adj",
    "own_days_since",
    "own_trade_count_90d",
    "own_mean_adj",
    "issuer_last_spread_adj",
    "issuer_days_since",
    "issuer_mean_adj",
    "comp_median",
    "comp_iqr",
    "comp_count",
    "index_level",
    "index_change_5d",
    "index_age_days",
    "mkt_level",
    "mkt_change_5d",
    "rating_changed_since_trade",
    "d_own_mean",
    "d_issuer",
    "d_comp",
    "d_index",
    "sector_resid",
    "sector_resid_change_5d",
)
CATEGORICAL: tuple[str, ...] = ("sector", "seniority")


def prepare_context(market: MarketData, cfg: Config) -> dict[str, Any]:
    """Clean the tape and build indices once per (market, config); cached on the market."""
    key = f"feature_ctx:{cfg.hash}"
    if key in market.cache:
        ctx: dict[str, Any] = market.cache[key]
        return ctx
    clean = clean_trades(market, cfg)
    stats = dict(clean.attrs.get("stats", {}))
    days = np.union1d(market.curves["date"].unique(), clean["date"].unique())
    index = bucket_spread_index(clean, cfg, days)
    clean["bucket"] = bucket_key(clean, list(cfg.features["index_keys"]))
    lvl = index.rename(columns={"index_level": "idx_eod"})[["date", "bucket", "idx_eod"]]
    clean = clean.merge(lvl, on=["date", "bucket"], how="left")
    clean["resid"] = clean["spread_bps"] - clean["idx_eod"]
    sector = bucket_spread_index(
        clean, cfg, days, keys=list(cfg.features["sector_index_keys"]), value="resid", with_market=False
    )
    ctx = {"clean": clean, "index": index, "sector_index": sector, "clean_stats": stats}
    market.cache[key] = ctx
    return ctx


def _curve_features(market: MarketData, as_of: pd.Series, tenor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    book = market.curve_book()
    cy = np.full(len(as_of), np.nan)
    slope = np.full(len(as_of), np.nan)
    for d, idx in as_of.reset_index(drop=True).groupby(as_of.to_numpy()).indices.items():
        try:
            curve, _, _ = book.get(pd.Timestamp(d).date(), strictly_before=True)
        except KeyError:
            continue
        cy[idx] = curve.yield_at(tenor[idx]) * 100
        slope[idx] = (curve.yield_at(10.0) - curve.yield_at(2.0)) * 100
    return cy, slope


def _static(market: MarketData, g: pd.DataFrame, fc: dict[str, Any]) -> pd.DataFrame:
    b = market.bonds.set_index("isin")
    rows = b.reindex(g["isin"])
    out = pd.DataFrame(index=g.index)
    out["issuer_id"] = rows["issuer_id"].to_numpy()
    out["coupon"] = rows["coupon_rate"].to_numpy(dtype=float)
    out["freq"] = rows["coupon_freq"].to_numpy(dtype=float)
    out["log_issue_size"] = np.log(rows["issue_size_cr"].to_numpy(dtype=float))
    out["tenor_rem"] = years_between(
        g["as_of"], rows["maturity_date"].reset_index(drop=True).set_axis(g.index)
    )
    out["age"] = years_between(rows["issue_date"].reset_index(drop=True).set_axis(g.index), g["as_of"])
    out["seniority"] = rows["seniority"].map(SENIORITY_CODE).to_numpy(dtype=float)
    out["has_option"] = (rows["has_call"].astype(bool) | rows["has_put"].astype(bool)).to_numpy()
    sectors = market.issuers.set_index("issuer_id")["sector"].reindex(out["issuer_id"])
    out["sector_name"] = sectors.to_numpy()
    out["sector"] = sectors.map(SECTOR_CODE).to_numpy(dtype=float)
    out["sector_group"] = sector_group(sectors.reset_index(drop=True), fc).to_numpy()
    return out


def build_features(market: MarketData, grid: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per grid row (same index), with ``FEATURES`` plus keys used by flags and groups."""
    fc = cfg.features
    ctx = prepare_context(market, cfg)
    g = grid[["isin", "as_of"]].copy()
    g["as_of"] = pd.to_datetime(g["as_of"]).astype("datetime64[ns]")
    f = pd.concat([g, _static(market, g, fc)], axis=1)
    rat = asof_strict(
        f[["issuer_id", "as_of"]],
        market.ratings_long().rename(columns={"date": "rating_date"}),
        left_on="as_of",
        right_on="rating_date",
        by="issuer_id",
    )
    f["rating"] = rat["rating"].fillna("NR").to_numpy()
    f["rating_num"] = f["rating"].map(RATING_NUM).astype(float)
    f["rating_band"] = rating_band(f["rating"], fc).to_numpy()
    f["tenor_bucket"] = tenor_bucket(f["tenor_rem"], fc)
    f["curve_yield"], f["curve_slope_2_10"] = _curve_features(market, f["as_of"], f["tenor_rem"].to_numpy())
    idx = ctx["index"]
    f["bucket"] = bucket_key(f, list(fc["index_keys"]))
    now = asof_strict(
        f[["bucket", "as_of"]],
        idx.rename(columns={"date": "idx_date"}),
        left_on="as_of",
        right_on="idx_date",
        by="bucket",
    )
    f["index_level"], f["index_change_5d"] = now["index_level"], now["index_change_5d"]
    f["index_age_days"] = now["index_age_days"]
    mk = idx[idx["bucket"] == MARKET_BUCKET].rename(columns={"date": "idx_date"})
    mkt = asof_strict(f[["as_of"]], mk, left_on="as_of", right_on="idx_date")
    f["mkt_level"], f["mkt_change_5d"] = mkt["index_level"], mkt["index_change_5d"]
    f["index_level"] = f["index_level"].fillna(f["mkt_level"])
    f["sbucket"] = bucket_key(f, list(fc["sector_index_keys"]))
    sec = ctx["sector_index"].rename(
        columns={
            "date": "sec_date",
            "bucket": "sbucket",
            "index_level": "sector_resid",
            "index_change_5d": "sector_resid_change_5d",
        }
    )
    sj = asof_strict(f[["sbucket", "as_of"]], sec, left_on="as_of", right_on="sec_date", by="sbucket")
    f["sector_resid"] = sj["sector_resid"].fillna(0.0).to_numpy()  # no sector print yet -> no deviation
    f["sector_resid_change_5d"] = sj["sector_resid_change_5d"].fillna(0.0).to_numpy()
    clean = ctx["clean"]
    own = own_history(clean, f, int(fc["trade_count_window_days"]))
    iss = issuer_history(clean, f, int(fc["trade_count_window_days"]))
    f = pd.concat([f, own, iss], axis=1)
    f["own_last_spread_adj"] = f["own_last_resid"] + f["index_level"]
    f["own_mean_adj"] = f["own_resid_mean"] + f["index_level"]
    f["issuer_last_spread_adj"] = f["issuer_last_resid"] + f["index_level"]
    f["issuer_mean_adj"] = f["issuer_resid_mean"] + f["index_level"]
    f["rating_changed_since_trade"] = (
        f["own_last_rating"].notna() & (f["own_last_rating"] != f["rating_num"])
    ).astype(float)
    f["comp_bucket"] = f["rating_band"] + "|" + f["sector_group"] + "|" + f["tenor_bucket"].astype(str)
    f = pd.concat([f, comparables(clean, f, cfg)], axis=1)
    anchor = f["own_last_spread_adj"].copy()
    for alt in ("issuer_mean_adj", "comp_median", "index_level", "mkt_level"):
        anchor = anchor.fillna(f[alt])
    f["anchor"] = anchor
    f["d_own_mean"] = f["own_mean_adj"] - anchor
    f["d_issuer"] = f["issuer_mean_adj"] - anchor
    f["d_comp"] = f["comp_median"] - anchor
    f["d_index"] = f["index_level"] - anchor
    f["liquidity_tier"] = liquidity_tier(f["own_trade_count_90d"], fc)
    return f
