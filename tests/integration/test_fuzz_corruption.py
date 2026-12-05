"""NFR-05 / EC-05 / EC-12 / INV-16: corrupted input never stops a batch; every bad row is rejected with a code."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from illiquidiq.data.io import validate_market
from illiquidiq.data.schema import RejectCode
from illiquidiq.engine.valuator import Valuator
from tests.conftest import Pipeline

GARBAGE: list[object] = [None, np.nan, "garbage", "", -999, 1e18, 0, "2099-13-45", "1e999", " "]
TABLES = ("issuers", "bonds", "curves", "trades")


def _corrupt(market_dir: Path, seed: int, frac: float) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    raw: dict[str, pd.DataFrame] = {}
    for name in TABLES:
        df = pd.read_parquet(market_dir / f"{name}.parquet").astype(object)
        n = max(1, int(frac * df.size))
        for r, c in zip(rng.integers(0, len(df), n), rng.integers(0, df.shape[1], n), strict=True):
            df.iat[int(r), int(c)] = GARBAGE[int(rng.integers(0, len(GARBAGE)))]
        dup = df.iloc[rng.integers(0, len(df), 5)]  # duplicated keys
        raw[name] = pd.concat([df, dup], ignore_index=True)
    return raw


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_corrupted_market_is_accounted_and_valued(
    tiny_pipeline: Pipeline, market_dir: Path, seed: int
) -> None:
    raw = _corrupt(market_dir, seed, frac=0.03)
    md = validate_market(raw)  # must not raise: bad rows are rejected, not fatal
    codes = {c.value if hasattr(c, "value") else str(c) for c in RejectCode}
    assert md.rejections["code"].astype(str).isin(codes).all()
    assert len(md.rejections) > 0
    for table, c in md.cache["load_counts"].items():  # EC-12: in = accepted + rejected
        assert c["in"] == c["accepted"] + c["rejected"], table
        assert c["rejected"] > 0, table
    dates = md.curves["date"]
    for as_of in (dates.iloc[0], dates.iloc[len(dates) // 2], dates.iloc[-1]):
        grid = pd.DataFrame({"isin": md.bonds["isin"], "as_of": as_of})
        res = Valuator(tiny_pipeline.bundle, tiny_pipeline.cfg).value(md, grid)  # INV-16 on corrupted data
        valued, rejected = set(res.valuations["isin"]), set(res.rejections["key"])
        assert valued | rejected == set(md.bonds["isin"]) and not valued & rejected
        assert np.isfinite(res.valuations[["spread_bps", "clean_price", "yield_pct"]].to_numpy()).all()
        assert res.valuations["grade"].isin(list("ABCD")).all()
