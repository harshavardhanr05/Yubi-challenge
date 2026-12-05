"""INV-10 ordering, INV-11 nesting, INV-12 price bounds from swapped spread bounds."""

from __future__ import annotations

import numpy as np

from illiquidiq.engine.pricing_step import price_rows
from tests.conftest import Pipeline

LEVELS = ("80", "90", "95")


def test_inv10_inv11_ordering_and_nesting(tiny_pipeline: Pipeline) -> None:
    v = tiny_pipeline.result.valuations
    for lvl in LEVELS:
        assert (v[f"spread_lo_{lvl}"] <= v["spread_bps"]).all() and (
            v["spread_bps"] <= v[f"spread_hi_{lvl}"]
        ).all()
    assert (v["spread_lo_95"] <= v["spread_lo_90"]).all() and (v["spread_lo_90"] <= v["spread_lo_80"]).all()
    assert (v["spread_hi_80"] <= v["spread_hi_90"]).all() and (v["spread_hi_90"] <= v["spread_hi_95"]).all()


def test_inv12_price_bounds_recomputed(tiny_pipeline: Pipeline) -> None:
    v = tiny_pipeline.result.valuations.sample(400, random_state=0)
    for lvl in LEVELS:
        px = price_rows(
            tiny_pipeline.market,
            v["isin"].to_numpy(),
            v["as_of"],
            v["settle_date"],
            v[[f"spread_hi_{lvl}", f"spread_lo_{lvl}"]].to_numpy(),
        )["clean"]
        assert np.allclose(px[:, 0], v[f"clean_lo_{lvl}"], atol=1e-9)  # price low <- spread high
        assert np.allclose(px[:, 1], v[f"clean_hi_{lvl}"], atol=1e-9)
        assert (v[f"clean_lo_{lvl}"] <= v["clean_price"]).all() and (
            v["clean_price"] <= v[f"clean_hi_{lvl}"]
        ).all()
