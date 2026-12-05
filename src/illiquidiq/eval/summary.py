"""Assemble every metric of SRS 10.2 into one JSON-ready dict."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.engine.valuator import LEVELS
from illiquidiq.eval.backtest import BacktestResult
from illiquidiq.eval.metrics import (
    bootstrap_ci,
    coverage_by,
    crps_from_quantiles,
    interval_metrics,
    pinball_per_quantile,
    point_metrics,
    reliability_curve,
    spearman,
)
from illiquidiq.eval.stress import stress_slices

MODELS = (("gbm", "spread_bps"), ("carry", "carry"), ("matrix", "matrix"))


def _qcols(rows: pd.DataFrame, qs: tuple[float, ...]) -> np.ndarray:
    return rows[[f"q{q:g}" for q in qs]].to_numpy()


def evidence(rows: pd.DataFrame, stale_days: float) -> pd.Series:
    never = rows["own_days_since"].isna()
    stale = rows["own_days_since"] > stale_days
    return pd.Series(
        np.where(never, "never traded", np.where(stale, "stale own trade", "traded recently")),
        index=rows.index,
    )


def _point(rows: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for target in ("y_true", "y_trade"):
        out[target] = {m: point_metrics(rows[target].to_numpy(), rows[c].to_numpy()) for m, c in MODELS}
    out["price_mae_per_100"] = float(np.nanmean(np.abs(rows["clean_price"] - rows["true_clean_price"])))
    splits = {
        "rating_band": rows["rating_band"],
        "liquidity_tier": rows["liquidity_tier"],
        "own_history": np.where(rows["own_days_since"].isna(), "none", "yes"),
        "period": rows["period"],
    }
    by: dict[str, Any] = {}
    for name, key in splits.items():
        by[name] = {
            str(g): {m: point_metrics(grp["y_true"].to_numpy(), grp[c].to_numpy())["mae"] for m, c in MODELS}
            for g, grp in rows.groupby(np.asarray(key), sort=True)
        }
    out["mae_true_by"] = by
    return out


def _intervals(rows: pd.DataFrame) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    out: dict[str, Any] = {}
    sets = {
        "exchangeable_trades": rows[(rows["period"] == "pre_cut") & rows["y_trade"].notna()],
        "post_cut_trades": rows[(rows["period"] != "pre_cut") & rows["y_trade"].notna()],
        "post_cut_true": rows[(rows["period"] != "pre_cut") & rows["y_true"].notna()],
    }
    for sname, sub in sets.items():
        y = sub["y_trade"] if "trades" in sname else sub["y_true"]
        out[sname] = {
            f"{kind}_{name}": interval_metrics(
                y.to_numpy(), sub[f"{kind}_lo_{name}"].to_numpy(), sub[f"{kind}_hi_{name}"].to_numpy(), alpha
            )
            for kind in ("static", "aci", "pooled")
            for name, alpha in LEVELS
        }
    ex = sets["exchangeable_trades"]
    tables = {}
    for kind in ("pooled", "static"):
        d = pd.DataFrame(
            {
                "group": ex["group"],
                "covered": (ex["y_trade"] >= ex[f"{kind}_lo_90"]) & (ex["y_trade"] <= ex[f"{kind}_hi_90"]),
            }
        )
        tables[kind] = coverage_by(d, "group")
    gaps = {k: float((0.9 - t.loc[t["n"] >= 30, "coverage"]).max()) for k, t in tables.items()}
    out["by_group_90"] = {k: t.to_dict(orient="records") for k, t in tables.items()}
    out["worst_group_gap_90"] = {"pooled": gaps["pooled"], "mondrian": gaps["static"]}
    return out, tables


def _recovery(res: BacktestResult, target: float, tol: float) -> dict[str, Any]:
    meta, roll = res.meta, res.rolling
    if "stress_start" not in meta or roll.empty:
        return {}
    after = roll[roll["as_of"] >= pd.Timestamp(meta["stress_start"])].reset_index(drop=True)
    out: dict[str, Any] = {}
    thr = target - tol
    for kind in ("static", "aci"):
        cov = after[f"{kind}_cov"].to_numpy()
        if len(cov) == 0:
            continue
        if cov.min() >= thr:
            days: int | None = 0
        else:
            low = int(np.argmin(cov))
            ok = np.nonzero(cov[low:] >= thr)[0]
            days = int(low + ok[0]) if len(ok) else None
        out[kind] = {"min_rolling_coverage": float(cov.min()), "days_to_recover": days}
    return out


def build_metrics(
    res: BacktestResult, cfg: Config, extra: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = res.rows
    qs = tuple(extra["quantiles"])
    point = _point(rows)
    intervals, tables = _intervals(rows)
    ex = rows[(rows["period"] == "pre_cut") & rows["y_trade"].notna()]
    dist = {
        "pinball_per_quantile": dict(
            zip(
                [f"{q:g}" for q in qs],
                pinball_per_quantile(ex["y_trade"].to_numpy(), _qcols(ex, qs), qs).tolist(),
                strict=True,
            )
        ),
        "crps": crps_from_quantiles(ex["y_trade"].to_numpy(), _qcols(ex, qs), qs),
        "reliability_exchangeable": reliability_curve(ex["y_trade"].to_numpy(), _qcols(ex, qs), qs).to_dict(
            "list"
        ),
    }
    post_t = rows[(rows["period"] != "pre_cut") & rows["y_trade"].notna()]
    dist["reliability_post_cut"] = reliability_curve(
        post_t["y_trade"].to_numpy(), _qcols(post_t, qs), qs
    ).to_dict("list")
    pit = (ex["y_trade"].to_numpy()[:, None] > _qcols(ex, qs)).sum(axis=1)
    dist["pit_histogram"] = np.bincount(pit, minlength=len(qs) + 1).tolist()
    fv = rows[rows["y_true"].notna()].copy()
    fv["width90"] = fv["aci_hi_90"] - fv["aci_lo_90"]
    fv["abs_err"] = (fv["spread_bps"] - fv["y_true"]).abs()
    fv["evidence"] = evidence(fv, float(cfg.flags["stale_own_days"]))
    flag_w = {
        f: float(fv.loc[fv["flags"].map(lambda x, f=f: f in x), "width90"].mean())
        for f in sorted({x for fl in fv["flags"] for x in fl})
    }
    uq = {
        "spearman_width_vs_abs_error": spearman(fv["width90"].to_numpy(), fv["abs_err"].to_numpy()),
        "mean_width90_by_evidence": fv.groupby("evidence")["width90"].mean().to_dict(),
        "mean_width90_by_flag": flag_w,
    }
    n_boot = int(cfg.runtime["bootstrap_n"])
    fvt = fv.reset_index(drop=True)
    conf = {
        "mae_true_gbm_ci95": bootstrap_ci(
            lambda a, b: float(np.mean(np.abs(a - b))),
            fvt["spread_bps"].to_numpy(),
            fvt["y_true"].to_numpy(),
            blocks=fvt["isin"].map(dict(zip(rows["isin"], rows["issuer_id"], strict=False))).to_numpy(),
            n=n_boot,
            seed=cfg.seed,
        ),
        "coverage90_exchangeable_ci95": bootstrap_ci(
            lambda y, lo, hi: float(np.mean((y >= lo) & (y <= hi))),
            ex["y_trade"].to_numpy(),
            ex["static_lo_90"].to_numpy(),
            ex["static_hi_90"].to_numpy(),
            blocks=ex["issuer_id"].to_numpy(),
            n=n_boot,
            seed=cfg.seed,
        ),
    }
    rec = _recovery(res, 0.9, float(cfg.runtime["recovery_tolerance"]))
    grades = rows.loc[rows["on_stride"].astype(bool), "grade"].value_counts().sort_index().to_dict()
    gbm = point["y_true"]
    acceptance = {
        "FR14_gbm_beats_baselines": bool(gbm["gbm"]["mae"] < min(gbm["carry"]["mae"], gbm["matrix"]["mae"])),
        "FR15_exchangeable_coverage": {
            n: intervals["exchangeable_trades"][f"static_{n}"]["passes"] for n, _ in LEVELS
        },
        "FR16_mondrian_gap_smaller": bool(
            intervals["worst_group_gap_90"]["mondrian"] <= intervals["worst_group_gap_90"]["pooled"]
        ),
        "FR17_aci_recovery_days": rec.get("aci", {}).get("days_to_recover"),
        "EC39_never_traded_wider": bool(
            uq["mean_width90_by_evidence"].get("never traded", 0)
            > uq["mean_width90_by_evidence"].get("traded recently", np.inf)
        ),
    }
    metrics = {
        "run": {"seed": cfg.seed, "config_hash": cfg.hash, "model_version": extra.get("version")},
        "data": extra.get("data", {}),
        "backtest": res.meta,
        "point": point,
        "interval": intervals,
        "distribution": dist,
        "calibration_under_shift": {
            "recovery": rec,
            "gamma_sensitivity": res.gamma_sensitivity,
            "aci_final_alpha": {k: v[-1] for k, v in res.aci_alpha.items()},
        },
        "uncertainty_quality": uq,
        "statistical_confidence": conf,
        "grades_on_stride_rows": grades,
        "stress_slices": stress_slices(rows),
        "acceptance": acceptance,
    }
    return metrics, {"group_tables": tables, "fair_value": fv}
