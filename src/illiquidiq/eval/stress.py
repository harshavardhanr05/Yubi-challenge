"""Metrics sliced by regime and rating band (pre-stress, shock week, post-shock)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from illiquidiq.eval.metrics import interval_metrics, point_metrics


def stress_slices(rows: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for period, grp in rows.groupby("period", sort=True):
        t = grp[grp["y_trade"].notna()]
        out[str(period)] = {
            "point_true": point_metrics(grp["y_true"].to_numpy(), grp["spread_bps"].to_numpy()),
            "static_90_trade": interval_metrics(t["y_trade"], t["static_lo_90"], t["static_hi_90"], 0.10),
            "aci_90_trade": interval_metrics(t["y_trade"], t["aci_lo_90"], t["aci_hi_90"], 0.10),
        }
    by_band: dict[str, Any] = {}
    for band, grp in rows[rows["period"] != "pre_cut"].groupby("rating_band", sort=True):
        t = grp[grp["y_trade"].notna()]
        by_band[str(band)] = {
            "point_true": point_metrics(grp["y_true"].to_numpy(), grp["spread_bps"].to_numpy()),
            "aci_90_trade": interval_metrics(t["y_trade"], t["aci_lo_90"], t["aci_hi_90"], 0.10),
        }
    out["post_cut_by_rating_band"] = by_band
    return out
