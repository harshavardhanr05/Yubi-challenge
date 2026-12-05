"""Valuation-time rejections and output contract (EC-17, EC-18, SRS 5.3)."""

from __future__ import annotations

import pandas as pd

from illiquidiq.engine.valuator import Valuator
from tests.conftest import Pipeline

OUTPUT_COLUMNS = {
    "isin",
    "as_of",
    "settle_date",
    "spread_bps",
    "spread_lo_80",
    "spread_hi_80",
    "spread_lo_90",
    "spread_hi_90",
    "spread_lo_95",
    "spread_hi_95",
    "curve_yield_pct",
    "yield_pct",
    "clean_price",
    "dirty_price",
    "accrued",
    "clean_lo_80",
    "clean_hi_80",
    "clean_lo_90",
    "clean_hi_90",
    "clean_lo_95",
    "clean_hi_95",
    "mod_duration",
    "convexity",
    "dv01",
    "n_comparables",
    "days_since_last_trade",
    "issuer_traded_recently",
    "grade",
    "flags",
    "model_version",
    "config_hash",
    "seed",
}


def test_matured_and_not_yet_issued_rejected(tiny_pipeline: Pipeline) -> None:
    """EC-17 / EC-18: valuation on/after maturity -> MATURED; before issue -> NOT_YET_ISSUED."""
    md = tiny_pipeline.market
    b = md.bonds.iloc[0]
    later = md.bonds.sort_values("issue_date").iloc[-1]
    grid = pd.DataFrame(
        {
            "isin": [b["isin"], b["isin"], later["isin"], "INE0000ZZZZ0"],
            "as_of": [
                b["maturity_date"],
                b["maturity_date"] + pd.Timedelta(days=30),
                later["issue_date"] - pd.Timedelta(days=1),
                md.curves["date"].iloc[-1],
            ],
        }
    )
    res = Valuator(tiny_pipeline.bundle, tiny_pipeline.cfg).value(md, grid)
    assert list(res.rejections["code"]) == ["MATURED", "MATURED", "NOT_YET_ISSUED", "ORPHAN_REFERENCE"]
    assert len(res.valuations) == 0


def test_output_schema(tiny_pipeline: Pipeline) -> None:
    v = tiny_pipeline.result.valuations
    assert set(v.columns) >= OUTPUT_COLUMNS
    assert (v["seed"] == tiny_pipeline.cfg.seed).all()
    assert (v["config_hash"] == tiny_pipeline.cfg.hash).all()
