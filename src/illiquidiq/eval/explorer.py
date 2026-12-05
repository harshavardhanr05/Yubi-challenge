"""Interactive, fully offline bond explorer embedded in report.html (SUBMISSION section 3).

`build_payload` turns the backtest valuations into a compact column-oriented JSON document;
`explorer_html` wraps it with the static markup and script from `explorer_assets`.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.engine.flags import FLAG_ORDER
from illiquidiq.eval.backtest import BacktestResult
from illiquidiq.eval.explorer_assets import BODY, CSS, JS

FLAG_TEXT: dict[str, str] = {
    "NO_OWN_HISTORY": "this bond has never traded before the valuation date",
    "STALE_OWN_TRADE": "the bond's last trade is older than the configured staleness limit",
    "NO_ISSUER_HISTORY": "no bond of this issuer traded recently, so there is no issuer signal",
    "FEW_COMPARABLES": "too few comparable bonds traded in the bucket recently",
    "OOD_FEATURE": "a feature lies outside the range seen in training; the model is extrapolating",
    "RATING_CHANGED_SINCE_TRADE": "the rating changed since the last own trade, so that trade is out of date",
    "CURVE_STALE": "no G-sec curve on this date; the latest earlier curve was used",
    "CURVE_EXTRAPOLATED": "maturity is beyond the last curve tenor; the curve is extrapolated flat",
    "INTERVAL_CAPPED": "the conformal quantile was infinite or too large; width set to the configured maximum",
    "GROUP_FALLBACK": "the Mondrian group had too few calibration points; the parent group was used",
    "EMBEDDED_OPTION_IGNORED": "the bond has a call or put that the pricing ignores",
    "DISTRESSED": "spread is very high; quoting on price is more appropriate than on yield",
}
GRADE_TEXT: dict[str, str] = {
    "A": "A: narrow 90% interval for its rating band and no evidence flags. High confidence.",
    "B": "B: interval close to the rating-band norm, or an evidence flag capped the grade.",
    "C": "C: interval clearly wider than the rating-band norm. Use with caution.",
    "D": "D: very wide interval, or a hard flag (out-of-distribution, capped, distressed). Low confidence.",
}
_PER_ROW: dict[str, str] = {
    "s": "spread_bps",
    "lo80": "spread_lo_80",
    "hi80": "spread_hi_80",
    "lo90": "spread_lo_90",
    "hi90": "spread_hi_90",
    "lo95": "spread_lo_95",
    "hi95": "spread_hi_95",
    "p": "clean_price",
    "pl80": "clean_lo_80",
    "ph80": "clean_hi_80",
    "pl90": "clean_lo_90",
    "ph90": "clean_hi_90",
    "pl95": "clean_lo_95",
    "ph95": "clean_hi_95",
    "yl": "yield_pct",
    "du": "mod_duration",
    "dv": "dv01",
    "nc": "n_comparables",
    "ds": "days_since_last_trade",
    "t": "y_true",
    "y": "y_trade",
    "tp": "true_clean_price",
}


def _col(s: pd.Series, nd: int = 3) -> list[float | None]:
    a = s.to_numpy(dtype=float)
    return [round(float(x), nd) if np.isfinite(x) else None for x in a]


def _iso(ts: Any) -> str:
    return str(pd.Timestamp(ts).date())


def build_payload(res: BacktestResult) -> dict[str, Any]:
    """Column-oriented per-bond series; the key set is fixed by `_PER_ROW` plus d, g, f, r, x, l."""
    extra = [
        "isin",
        "as_of",
        "y_true",
        "y_trade",
        "true_clean_price",
        "rating_band",
        "liquidity_tier",
        "sector_name",
    ]
    rows = res.rows[extra].drop_duplicates(["isin", "as_of"])
    v = res.valuations.merge(rows, on=["isin", "as_of"], how="left").sort_values(
        ["isin", "as_of"], kind="stable"
    )
    dates = sorted(v["as_of"].unique())
    pos = {d: i for i, d in enumerate(dates)}
    flag_idx = {f: i for i, f in enumerate(FLAG_ORDER)}
    bonds: dict[str, Any] = {}
    for isin, g in v.groupby("isin", sort=True):
        b: dict[str, Any] = {k: _col(g[c], 2 if k in {"nc", "ds"} else 4) for k, c in _PER_ROW.items()}
        b["d"] = [pos[d] for d in g["as_of"]]
        b["g"] = [str(x) for x in g["grade"]]
        b["f"] = [sorted(flag_idx[str(f)] for f in fl) for fl in g["flags"]]
        last = g.iloc[-1]
        b["r"], b["x"], b["l"] = (str(last[c]) for c in ("rating_band", "sector_name", "liquidity_tier"))
        bonds[str(isin)] = b
    meta = res.meta
    stress = [_iso(meta["stress_start"]), _iso(meta["stress_end"])] if "stress_start" in meta else None
    return {
        "dates": [_iso(d) for d in dates],
        "bonds": bonds,
        "flags": [[f, FLAG_TEXT[f]] for f in FLAG_ORDER],
        "grades": GRADE_TEXT,
        "stress": stress,
    }


def explorer_html(payload: dict[str, Any]) -> tuple[str, str]:
    """Return (css, body) for embedding; the JSON is made safe inside a <script> element."""
    data = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    block = f'<script type="application/json" id="xp-data">{data}</script>'
    return CSS, f"{BODY}{block}<script>{JS}</script>"
