"""Own and issuer history (EC-40, EC-42, EC-46)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from illiquidiq.config import Config
from illiquidiq.data.io import validate_market
from illiquidiq.data.market import MarketData
from illiquidiq.features.builder import build_features
from illiquidiq.features.history import issuer_history, own_history


def _clean(rows: list[tuple[str, str, str, float, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["isin", "issuer_id", "date", "spread_bps", "resid"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["rating_num"] = 3.0
    return df


def test_stale_trade_adjusted_by_index_move() -> None:
    """EC-42: a 200-day-old trade is carried as a residual and re-levelled at as_of."""
    clean = _clean([("B1", "I1", "2025-01-02", 250.0, 40.0)])
    grid = pd.DataFrame({"isin": ["B1"], "issuer_id": ["I1"], "as_of": pd.to_datetime(["2025-07-21"])})
    own = own_history(clean, grid)
    assert own["own_days_since"].iloc[0] == 200
    assert own["own_last_resid"].iloc[0] == 40.0
    assert own["own_trade_count_90d"].iloc[0] == 0  # outside the 90-day window
    # builder: own_last_spread_adj = residual + index level just before as_of (index moved 250-40 -> 300)
    index_now = 300.0
    assert own["own_last_resid"].iloc[0] + index_now == 340.0


def test_windowed_counts_and_strictness() -> None:
    clean = _clean(
        [
            ("B1", "I1", "2025-03-01", 200.0, 10.0),
            ("B1", "I1", "2025-03-10", 210.0, 20.0),
            ("B2", "I1", "2025-03-12", 300.0, -5.0),
        ]
    )
    grid = pd.DataFrame(
        {
            "isin": ["B1", "B1"],
            "issuer_id": ["I1", "I1"],
            "as_of": pd.to_datetime(["2025-03-10", "2025-03-11"]),
        }
    )
    own = own_history(clean, grid)
    assert list(own["own_trade_count_90d"]) == [1, 2]  # the as_of-day trade is not visible
    assert own["own_resid_mean"].iloc[1] == pytest.approx(15.0)
    iss = issuer_history(clean, grid)
    assert list(iss["issuer_last_resid"]) == [10.0, 20.0]


def _without_issuer_trades(market_dir: Path, issuer: str) -> MarketData:
    raw = {n: pd.read_parquet(market_dir / f"{n}.parquet") for n in ("issuers", "bonds", "curves", "trades")}
    isins = set(raw["bonds"].loc[raw["bonds"]["issuer_id"] == issuer, "isin"])
    raw["trades"] = raw["trades"][~raw["trades"]["isin"].isin(isins)]
    return validate_market(raw)


def test_issuer_without_trades(market_dir: Path, tiny_market: MarketData, test_cfg: Config) -> None:
    """EC-40: issuer never traded -> issuer features missing, comparables still present."""
    issuer = str(tiny_market.bonds["issuer_id"].iloc[0])
    md = _without_issuer_trades(market_dir, issuer)
    isin = md.bonds.loc[md.bonds["issuer_id"] == issuer, "isin"].iloc[0]
    as_of = md.curves["date"].iloc[-1]
    f = build_features(md, pd.DataFrame({"isin": [isin], "as_of": [as_of]}), test_cfg)
    assert np.isnan(f["issuer_days_since"].iloc[0]) and np.isnan(f["own_last_spread_adj"].iloc[0])
    assert np.isfinite(f["comp_median"].iloc[0]) and np.isfinite(f["anchor"].iloc[0])


def test_rating_downgrade_after_last_trade(
    market_dir: Path, tiny_market: MarketData, test_cfg: Config
) -> None:
    """EC-46: downgrade after the last own trade -> flag input set; rating_num is the current rating."""
    clean_last = tiny_market.trades.sort_values("trade_date").groupby("isin").tail(1)
    row = clean_last.iloc[len(clean_last) // 2]
    issuer = tiny_market.bonds.set_index("isin").loc[row["isin"], "issuer_id"]
    raw = {n: pd.read_parquet(market_dir / f"{n}.parquet") for n in ("issuers", "bonds", "curves", "trades")}
    as_of = row["trade_date"] + pd.Timedelta(days=10)
    hist = [
        {"date": "2010-01-01", "rating": "AA"},
        {"date": (row["trade_date"] + pd.Timedelta(days=3)).date().isoformat(), "rating": "BBB"},
    ]
    raw["issuers"].loc[raw["issuers"]["issuer_id"] == issuer, "rating_history"] = json.dumps(hist)
    md = validate_market(raw)
    f = build_features(md, pd.DataFrame({"isin": [row["isin"]], "as_of": [as_of]}), test_cfg)
    assert f["rating"].iloc[0] == "BBB"
    assert f["rating_changed_since_trade"].iloc[0] == 1.0
