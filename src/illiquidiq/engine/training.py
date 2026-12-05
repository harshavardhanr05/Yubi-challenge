"""Train baselines and quantile models, then calibrate (SRS 4.2 steps 4-5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.data.market import MarketData
from illiquidiq.data.splits import Splits
from illiquidiq.engine.grids import trade_grid
from illiquidiq.features.builder import CATEGORICAL, FEATURES, build_features, prepare_context
from illiquidiq.features.common import bucket_key
from illiquidiq.models.baseline import LastTradeCarry, MatrixPricer
from illiquidiq.models.conformal import CQRCalibrator
from illiquidiq.models.quantile_gbm import QuantileGBM
from illiquidiq.models.registry import ModelBundle
from illiquidiq.utils.logging import log_event


def level_columns(alpha: float, quantiles: tuple[float, ...]) -> tuple[int, int]:
    lo = quantiles.index(min(quantiles, key=lambda q: abs(q - alpha / 2)))
    hi = quantiles.index(min(quantiles, key=lambda q: abs(q - (1 - alpha / 2))))
    return lo, hi


def mondrian_groups(f: pd.DataFrame, cfg: Config) -> np.ndarray:
    out: np.ndarray = bucket_key(f, list(cfg.conformal["mondrian_keys"])).to_numpy(dtype=object)
    return out


def fill_anchor(f: pd.DataFrame, priors: dict[str, float], global_prior: float) -> np.ndarray:
    """Point-in-time anchor, falling back to the training prior of the rating band."""
    prior = f["rating_band"].map(priors).fillna(global_prior)
    out: np.ndarray = f["anchor"].fillna(prior).to_numpy(dtype=float)
    return out


def _ood_ranges(X: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    lo_q, hi_q = (float(q) for q in cfg.flags["ood_quantiles"])
    ranges = {
        c: (float(np.nanquantile(X[c], lo_q)), float(np.nanquantile(X[c], hi_q)))
        for c in cfg.flags["ood_features"]
    }
    seen = {c: sorted(float(v) for v in X[c].dropna().unique()) for c in CATEGORICAL}
    return {"ranges": ranges, "categories": seen}


def fit_bundle(market: MarketData, splits: Splits, cfg: Config) -> tuple[ModelBundle, dict[str, Any]]:
    ctx = prepare_context(market, cfg)
    clean = ctx["clean"]
    tr_grid = trade_grid(clean, splits.train_issuers, end=splits.cut_date)
    cal_grid = trade_grid(clean, splits.cal_issuers, end=splits.cut_date)
    ftr = build_features(market, tr_grid, cfg)
    fcal = build_features(market, cal_grid, cfg)
    y_tr = tr_grid["y_trade"].to_numpy()
    priors = pd.Series(y_tr).groupby(ftr["rating_band"].to_numpy()).median().to_dict()
    global_prior = float(np.median(y_tr))
    anchor_tr = fill_anchor(ftr, priors, global_prior)
    X_tr = ftr[list(FEATURES)]
    params = {**cfg.model["lgbm"], "num_threads": int(cfg.runtime["num_threads"])}
    quantiles = tuple(float(q) for q in cfg.model["quantiles"])
    gbm = QuantileGBM(quantiles, params, cfg.seed, CATEGORICAL)
    gbm.fit(X_tr, y_tr, w=tr_grid["weight"].to_numpy(), offset=anchor_tr)
    carry = LastTradeCarry().fit(X_tr, y_tr)
    matrix = MatrixPricer(list(cfg.features["tenor_bucket_edges"])).fit(X_tr, y_tr)
    q_cal = gbm.predict(fcal[list(FEATURES)], offset=fill_anchor(fcal, priors, global_prior))
    y_cal = cal_grid["y_trade"].to_numpy()
    groups = mondrian_groups(fcal, cfg)
    issuers = fcal["issuer_id"].to_numpy()
    cc = cfg.conformal
    min_cl = int(cc.get("min_group_issuers", 1))
    mondrian: dict[str, CQRCalibrator] = {}
    pooled: dict[str, CQRCalibrator] = {}
    ref_widths: dict[str, float] = {}
    for alpha in (float(a) for a in cc["alphas"]):
        lo, hi = level_columns(alpha, quantiles)
        args = (q_cal[:, lo], q_cal[:, hi], y_cal)
        mondrian[f"{alpha:.2f}"] = CQRCalibrator(
            alpha, cc["min_group_size"], cc["max_width_bps"], min_cl
        ).fit(*args, groups, issuers)
        pooled[f"{alpha:.2f}"] = CQRCalibrator(alpha, cc["min_group_size"], cc["max_width_bps"]).fit(
            *args, None
        )
        if abs(alpha - 0.10) < 1e-9:
            l90, h90, _ = mondrian[f"{alpha:.2f}"].interval(q_cal[:, lo], q_cal[:, hi], groups)
            w = pd.Series(h90 - l90)
            ref_widths = w.groupby(fcal["rating_band"].to_numpy()).median().to_dict()
            ref_widths["__all__"] = float(w.median())
    extra = {
        "quantiles": quantiles,
        "priors": priors,
        "global_prior": global_prior,
        "ref_widths": ref_widths,
        "train_ranges": _ood_ranges(X_tr, cfg),
        "pooled": pooled,
        "n_train": len(tr_grid),
        "n_cal": len(cal_grid),
    }
    info = {"train_rows": len(tr_grid), "cal_rows": len(cal_grid), "cal_groups": int(len(set(groups)))}
    log_event("train", "fitted", **info)
    bundle = ModelBundle(
        {"gbm": gbm, "carry": carry, "matrix": matrix}, mondrian, list(FEATURES), cfg.hash, extra
    )
    return bundle, info
