"""Backtest on held-out issuers: exchangeable pre-cut trades plus the time-ordered test period (FR-20)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.data.market import MarketData
from illiquidiq.data.splits import Splits
from illiquidiq.engine.grids import attach_truth, test_grid
from illiquidiq.engine.pricing_step import price_rows
from illiquidiq.engine.training import level_columns, mondrian_groups
from illiquidiq.engine.valuator import LEVELS, ValuationResult, Valuator
from illiquidiq.features.builder import FEATURES, prepare_context
from illiquidiq.models.aci import aci_replay
from illiquidiq.models.registry import ModelBundle


@dataclass
class BacktestResult:
    rows: pd.DataFrame
    valuations: pd.DataFrame
    rejections: pd.DataFrame
    rolling: pd.DataFrame
    aci_alpha: dict[str, list[float]]
    gamma_sensitivity: list[dict[str, Any]]
    meta: dict[str, Any] = field(default_factory=dict)


def _period(as_of: pd.Series, cut: pd.Timestamp, meta: dict[str, Any], shock_days: int = 5) -> np.ndarray:
    out = np.where(as_of < cut, "pre_cut", "post_cut").astype(object)
    if "stress_start" not in meta:
        return out
    s0, s1 = pd.Timestamp(meta["stress_start"]), pd.Timestamp(meta["stress_end"])
    post_days = np.sort(as_of[as_of >= cut].unique())
    after = post_days[post_days >= s0]
    shock_end = pd.Timestamp(after[min(len(after) - 1, shock_days - 1)]) if len(after) else s0
    out = np.where((as_of >= cut) & (as_of < s0), "post_calm", out)
    out = np.where((as_of >= s0) & (as_of <= shock_end), "shock_week", out)
    out = np.where((as_of > shock_end) & (as_of <= s1), "stress_rest", out)
    out = np.where(as_of > s1, "post_shock", out)
    return out


def _frame(r: ValuationResult, grid: pd.DataFrame, bundle: ModelBundle, cfg: Config) -> pd.DataFrame:
    f, v = r.features, r.valuations
    qs = tuple(bundle.extra["quantiles"])
    df = pd.DataFrame(index=v.index)
    for c in ("isin", "as_of", "spread_bps", "clean_price", "grade", "flags", "settle_date"):
        df[c] = v[c]
    for c in ("issuer_id", "rating_band", "liquidity_tier", "sector_name", "tenor_rem", "own_days_since"):
        df[c] = f[c].to_numpy()
    df["group"] = mondrian_groups(f, cfg)
    for c in ("y_trade", "y_true", "on_stride"):
        df[c] = grid.loc[v.index, c].to_numpy()
    for j, q in enumerate(qs):
        df[f"q{q:g}"] = r.quantiles[:, j]
    df["carry"] = bundle.models["carry"].predict(f[list(FEATURES)])
    df["matrix"] = bundle.models["matrix"].predict(f[list(FEATURES)])
    for name, alpha in LEVELS:
        df[f"static_lo_{name}"], df[f"static_hi_{name}"] = r.static[name]
        df[f"aci_lo_{name}"], df[f"aci_hi_{name}"] = v[f"spread_lo_{name}"], v[f"spread_hi_{name}"]
        lo_c, hi_c = level_columns(alpha, qs)
        plo, phi, _ = bundle.extra["pooled"][f"{alpha:.2f}"].interval(
            r.quantiles[:, lo_c], r.quantiles[:, hi_c], None, center=df["spread_bps"].to_numpy()
        )
        df[f"pooled_lo_{name}"] = np.minimum(plo, df["spread_bps"])
        df[f"pooled_hi_{name}"] = np.maximum(phi, df["spread_bps"])
    return df


def _rolling(rows: pd.DataFrame, window: int) -> pd.DataFrame:
    t = rows[(rows["period"] != "pre_cut") & rows["y_trade"].notna()]
    y = t["y_trade"]
    daily = (
        pd.DataFrame(
            {
                "as_of": t["as_of"],
                "static": ((y >= t["static_lo_90"]) & (y <= t["static_hi_90"])).astype(float),
                "aci": ((y >= t["aci_lo_90"]) & (y <= t["aci_hi_90"])).astype(float),
            }
        )
        .groupby("as_of")
        .agg(static=("static", "sum"), aci=("aci", "sum"), n=("static", "size"))
    )
    roll = daily.rolling(window, min_periods=1).sum()
    return pd.DataFrame(
        {
            "as_of": daily.index,
            "n_day": daily["n"].to_numpy(),
            "static_cov": (roll["static"] / roll["n"]).to_numpy(),
            "aci_cov": (roll["aci"] / roll["n"]).to_numpy(),
        }
    ).reset_index(drop=True)


def _gamma_grid(rows: pd.DataFrame, bundle: ModelBundle, cfg: Config) -> list[dict[str, Any]]:
    t = rows[(rows["period"] != "pre_cut") & rows["y_trade"].notna()].sort_values("as_of", kind="stable")
    qs = tuple(bundle.extra["quantiles"])
    lo_c, hi_c = level_columns(0.10, qs)
    q_lo, q_hi = t[f"q{qs[lo_c]:g}"].to_numpy(), t[f"q{qs[hi_c]:g}"].to_numpy()
    ac = cfg.conformal["aci"]
    out = []
    for gamma in [0.0, *ac["gamma_grid"]]:
        lo, hi, cov, _ = aci_replay(
            t["as_of"].to_numpy(),
            q_lo,
            q_hi,
            t["group"].to_numpy(),
            t["y_trade"].to_numpy(),
            bundle.calibrators["0.10"],
            0.10,
            float(gamma),
            ac["alpha_min"],
            ac["alpha_max"],
            bool(ac.get("per_observation", True)),
        )
        shock = (t["period"] == "shock_week").to_numpy()
        out.append(
            {
                "gamma": float(gamma),
                "coverage": float(cov.mean()),
                "mean_width": float((hi - lo).mean()),
                "shock_week_coverage": float(cov[shock].mean()) if shock.any() else None,
            }
        )
    return out


def run_backtest(market: MarketData, splits: Splits, bundle: ModelBundle, cfg: Config) -> BacktestResult:
    clean = prepare_context(market, cfg)["clean"]
    grid = attach_truth(test_grid(market, clean, splits, cfg), market)
    meta = dict(market.cache.get("meta", {}))
    pre = grid[~grid["post_cut"] & grid["y_trade"].notna()]
    post = grid[grid["post_cut"]]
    val = Valuator(bundle, cfg)
    r_pre = val.value(market, pre)
    feed_src = post[post["y_trade"].notna()]

    def feed(d: pd.Timestamp) -> pd.Series:
        return feed_src.loc[feed_src["as_of"] == d, "y_trade"]

    r_post = val.value(market, post, online_aci=True, truth_feed=feed)
    rows = pd.concat([_frame(r_pre, grid, bundle, cfg), _frame(r_post, grid, bundle, cfg)])
    rows = rows.sort_values(["as_of", "isin"], kind="stable").reset_index(drop=True)
    rows["period"] = _period(rows["as_of"], splits.cut_date, meta)
    has_true = rows["y_true"].notna().to_numpy()
    true_px = np.full(len(rows), np.nan)
    if has_true.any():
        sub = rows[has_true]
        true_px[has_true] = price_rows(
            market,
            sub["isin"].to_numpy(),
            sub["as_of"],
            sub["settle_date"],
            sub["y_true"].to_numpy()[:, None],
        )["clean"][:, 0]
    rows["true_clean_price"] = true_px
    valuations = pd.concat([r_pre.valuations, r_post.valuations]).sort_values(
        ["isin", "as_of"], kind="stable"
    )
    rejections = pd.concat([r_pre.rejections, r_post.rejections], ignore_index=True)
    meta.update(
        cut_date=str(splits.cut_date.date()),
        eval_stride=int(cfg.runtime["eval_stride"]),
        n_test_issuers=len(splits.test_issuers),
        grid_rows=len(pre) + len(post),
    )
    return BacktestResult(
        rows,
        valuations.reset_index(drop=True),
        rejections,
        _rolling(rows, int(cfg.runtime["rolling_window_days"])),
        r_post.aci_alpha,
        _gamma_grid(rows, bundle, cfg),
        meta,
    )
