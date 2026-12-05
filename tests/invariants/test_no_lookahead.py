"""INV-13 / EC-45: data dated on or after as_of never changes that date's features or spreads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from illiquidiq.data.io import validate_market
from illiquidiq.engine.valuator import Valuator
from illiquidiq.features.builder import FEATURES, build_features
from tests.conftest import Pipeline

SPREAD_COLS = [
    "spread_bps",
    "spread_lo_80",
    "spread_hi_80",
    "spread_lo_90",
    "spread_hi_90",
    "spread_lo_95",
    "spread_hi_95",
]


def _raw(market_dir: Path) -> dict[str, pd.DataFrame]:
    return {n: pd.read_parquet(market_dir / f"{n}.parquet") for n in ("issuers", "bonds", "curves", "trades")}


def _perturb(raw: dict[str, pd.DataFrame], as_of: pd.Timestamp) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(0)
    out = {k: v.copy() for k, v in raw.items()}
    t = out["trades"]
    fut = pd.to_datetime(t["trade_date"]) >= as_of
    t.loc[fut, "clean_price"] = t.loc[fut, "clean_price"] * rng.uniform(0.9, 1.1, fut.sum())
    t.loc[fut, "yield_pct"] = np.nan
    out["trades"] = t.drop(index=t.index[fut][::3])  # delete a third of the future trades
    c = out["curves"]
    c.loc[pd.to_datetime(c["date"]) >= as_of, "yield_pct"] += 1.5
    iss = out["issuers"]
    hist = json.loads(iss.loc[0, "rating_history"])
    hist.append({"date": as_of.date().isoformat(), "rating": "BB_AND_BELOW"})
    iss.loc[0, "rating_history"] = json.dumps(hist)
    return out


def test_inv13_future_data_is_invisible(market_dir: Path, tiny_pipeline: Pipeline) -> None:
    cfg = tiny_pipeline.cfg
    raw = _raw(market_dir)
    days = np.sort(pd.to_datetime(raw["curves"]["date"]).unique())
    as_of = pd.Timestamp(days[int(len(days) * 0.8)])
    bonds = raw["bonds"]
    live = bonds[
        (pd.to_datetime(bonds["issue_date"]) < as_of)
        & (pd.to_datetime(bonds["maturity_date"]) > as_of + pd.Timedelta(days=10))
    ]
    grid = pd.DataFrame({"isin": live["isin"].to_numpy(), "as_of": as_of})
    base_md, pert_md = validate_market(raw), validate_market(_perturb(raw, as_of))
    f0 = build_features(base_md, grid, cfg)[list(FEATURES)]
    f1 = build_features(pert_md, grid, cfg)[list(FEATURES)]
    pd.testing.assert_frame_equal(f0, f1)
    val = Valuator(tiny_pipeline.bundle, cfg)
    v0 = val.value(base_md, grid).valuations[SPREAD_COLS]
    v1 = val.value(pert_md, grid).valuations[SPREAD_COLS]
    pd.testing.assert_frame_equal(v0, v1)
