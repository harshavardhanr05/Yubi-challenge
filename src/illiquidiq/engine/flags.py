"""Low-confidence flags per valuation (FR-19, SRS 5.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config

FLAG_ORDER: tuple[str, ...] = (
    "NO_OWN_HISTORY",
    "STALE_OWN_TRADE",
    "NO_ISSUER_HISTORY",
    "FEW_COMPARABLES",
    "OOD_FEATURE",
    "RATING_CHANGED_SINCE_TRADE",
    "CURVE_STALE",
    "CURVE_EXTRAPOLATED",
    "INTERVAL_CAPPED",
    "GROUP_FALLBACK",
    "EMBEDDED_OPTION_IGNORED",
    "DISTRESSED",
)
EVIDENCE_FLAGS = FLAG_ORDER[:4]  # the "first four rows" that block grade A
HARD_D_FLAGS = ("OOD_FEATURE", "INTERVAL_CAPPED", "DISTRESSED")


def ood_mask(features: pd.DataFrame, train_ranges: dict[str, Any]) -> np.ndarray:
    m = np.zeros(len(features), dtype=bool)
    for col, (lo, hi) in train_ranges["ranges"].items():
        v = features[col].to_numpy(dtype=float)
        m |= (v < lo) | (v > hi)
    for col, seen in train_ranges["categories"].items():
        m |= ~features[col].isin(seen).to_numpy()
    return m


def compute_flags(
    features: pd.DataFrame, intervals: dict[str, np.ndarray], cfg: Config, train_ranges: dict[str, Any]
) -> pd.Series:
    """``intervals`` carries per-row booleans ``capped``, ``fallback``, ``curve_stale``,
    ``curve_extrapolated`` and the point ``spread``. Returns a list of flag codes per row."""
    fl = cfg.flags
    conds = {
        "NO_OWN_HISTORY": features["own_last_date"].isna().to_numpy(),
        "STALE_OWN_TRADE": (features["own_days_since"] > float(fl["stale_own_days"])).to_numpy(),
        "NO_ISSUER_HISTORY": ~(features["issuer_days_since"] <= float(fl["issuer_window_days"])).to_numpy(),
        "FEW_COMPARABLES": (features["comp_count"] < float(fl["few_comparables"])).to_numpy(),
        "OOD_FEATURE": ood_mask(features, train_ranges),
        "RATING_CHANGED_SINCE_TRADE": features["rating_changed_since_trade"].to_numpy() > 0,
        "CURVE_STALE": intervals["curve_stale"],
        "CURVE_EXTRAPOLATED": intervals["curve_extrapolated"],
        "INTERVAL_CAPPED": intervals["capped"],
        "GROUP_FALLBACK": intervals["fallback"],
        "EMBEDDED_OPTION_IGNORED": features["has_option"].to_numpy(dtype=bool),
        "DISTRESSED": intervals["spread"] > float(fl["distressed_bps"]),
    }
    mat = np.column_stack([np.asarray(conds[k], dtype=bool) for k in FLAG_ORDER])
    names = np.array(FLAG_ORDER, dtype=object)
    return pd.Series([list(names[row]) for row in mat], index=features.index, dtype=object)
