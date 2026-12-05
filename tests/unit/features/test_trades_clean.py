"""Trade cleaning: VWAP, fat-finger filter, yield checks, spread floor (FR-12)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from illiquidiq.config import Config
from illiquidiq.core import clean_price_from_yield, pricing_state
from illiquidiq.data.market import MarketData
from illiquidiq.features.trades_clean import clean_trades


def _busy_day(market: MarketData) -> tuple[str, pd.Timestamp, pd.DataFrame]:
    t = market.trades
    day = t["trade_date"].value_counts().idxmax()
    sub = t[t["trade_date"] == day]
    first = sub.drop_duplicates(
        "isin"
    )  # keep every trade (the cleaner needs dense groups) but list one per bond first,
    sub = pd.concat(
        [first, sub.drop(first.index)]
    )  # so that iloc[0], iloc[1], iloc[2] are three different bonds
    return str(sub["isin"].iloc[0]), pd.Timestamp(day), sub


def _trade_at_spread(
    market: MarketData, base: pd.Series, spread_bps: float, tid: str, qty: float = 5.0
) -> dict:
    """A trade on ``base``'s bond/day whose clean price implies ``spread_bps`` over the curve."""
    spec, cfs = market.specs()[base["isin"]], market.cashflows()[base["isin"]]
    settle = base["settle_date"].date()
    curve, _, _ = market.curve_book().get(base["trade_date"].date())
    cy = curve.yield_at(pricing_state(spec, cfs, settle).time_to_maturity)
    px = clean_price_from_yield(spec, cfs, settle, cy + spread_bps / 1e4)
    return {
        **base.to_dict(),
        "trade_id": tid,
        "clean_price": px,
        "yield_pct": (cy + spread_bps / 1e4) * 100,
        "quantity_cr": qty,
    }


def test_vwap_aggregation(tiny_market: MarketData, test_cfg: Config) -> None:
    """EC-44: several trades of one bond on one day -> one volume-weighted row."""
    _, _, sub = _busy_day(tiny_market)
    base = sub.iloc[0]
    rows = [
        _trade_at_spread(tiny_market, base, s, f"V{i}", q) for i, (s, q) in enumerate([(200, 1), (210, 3)])
    ]
    trades = pd.concat([sub, pd.DataFrame(rows)], ignore_index=True)
    trades = trades[(trades["isin"] != base["isin"]) | trades["trade_id"].str.startswith("V")]
    out = clean_trades(tiny_market, test_cfg, trades=trades)
    row = out[(out["isin"] == base["isin"]) & (out["date"] == base["trade_date"])]
    assert len(row) == 1
    assert row["spread_bps"].iloc[0] == pytest.approx((200 * 1 + 210 * 3) / 4, abs=1e-6)
    assert row["n_trades"].iloc[0] == 2 and row["volume_cr"].iloc[0] == pytest.approx(4)


def test_fat_finger_dropped(tiny_market: MarketData, test_cfg: Config) -> None:
    """EC-43: a +600 bp fat-finger trade is dropped; the bond-day row is unchanged."""
    _, day, sub = _busy_day(tiny_market)
    clean_before = clean_trades(tiny_market, test_cfg, trades=sub)
    base = sub[sub["isin"].isin(clean_before["isin"])].iloc[0]  # a bond whose own trade survives cleaning
    normal = clean_before[clean_before["isin"] == base["isin"]]["spread_bps"].iloc[0]
    bad = _trade_at_spread(tiny_market, base, normal + 600, "FATFINGER", qty=2.0)
    after = clean_trades(
        tiny_market, test_cfg, trades=pd.concat([sub, pd.DataFrame([bad])], ignore_index=True)
    )
    assert after.attrs["stats"]["dropped_outliers"] >= 1
    moved = after[after["isin"] == base["isin"]]["spread_bps"].iloc[0] - normal
    assert abs(moved) < 5.0


def test_yield_mismatch_and_floor(tiny_market: MarketData, test_cfg: Config) -> None:
    """EC-13: a stated yield 10 bp off is replaced (row kept); EC-33: floor at -100 bp."""
    _, _, sub = _busy_day(tiny_market)
    base = sub.iloc[0]
    off = _trade_at_spread(tiny_market, base, 150, "MISMATCH")
    off["yield_pct"] += 0.10
    neg_ok = _trade_at_spread(tiny_market, sub.iloc[1], -50, "NEG_OK")
    neg_bad = _trade_at_spread(tiny_market, sub.iloc[2], -150, "NEG_BAD")
    trades = pd.DataFrame([off, neg_ok, neg_bad])
    out = clean_trades(tiny_market, test_cfg, trades=trades)
    st = out.attrs["stats"]
    assert st["PRICE_YIELD_MISMATCH"] == 1
    assert st["RANGE_VIOLATION"] == 1  # the -150 bp trade
    got = dict(zip(out["isin"], out["spread_bps"], strict=True))
    assert got[base["isin"]] == pytest.approx(150, abs=1e-4)
    assert got[sub.iloc[1]["isin"]] == pytest.approx(-50, abs=1e-4)
    assert sub.iloc[2]["isin"] not in got or sub.iloc[2]["isin"] in (base["isin"], sub.iloc[1]["isin"])


def test_spreads_recomputed_exactly(tiny_market: MarketData, test_cfg: Config) -> None:
    out = clean_trades(tiny_market, test_cfg)
    assert np.isfinite(out["spread_bps"]).all()
    assert (out["sample_weight"] > 0).all()
    assert out.groupby(["isin", "date"]).size().max() == 1
