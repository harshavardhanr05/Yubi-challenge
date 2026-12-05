"""EC-12 load accounting and INV-16 valuation accounting."""

from __future__ import annotations

import pandas as pd

from illiquidiq.engine.valuator import Valuator
from tests.conftest import Pipeline


def test_ec12_rows_in_equals_accepted_plus_rejected(tiny_pipeline: Pipeline) -> None:
    for table, c in tiny_pipeline.market.cache["load_counts"].items():
        assert c["in"] == c["accepted"] + c["rejected"], table


def test_inv16_every_bond_valued_or_rejected_never_both(tiny_pipeline: Pipeline) -> None:
    md = tiny_pipeline.market
    for as_of in (
        md.curves["date"].iloc[0],
        md.curves["date"].iloc[len(md.curves) // 2],
        md.curves["date"].iloc[-1],
    ):
        grid = pd.DataFrame({"isin": md.bonds["isin"], "as_of": as_of})
        res = Valuator(tiny_pipeline.bundle, tiny_pipeline.cfg).value(md, grid)
        valued, rejected = set(res.valuations["isin"]), set(res.rejections["key"])
        assert valued | rejected == set(md.bonds["isin"])
        assert not valued & rejected
