"""EC-62: different seed, ratings one notch worse, spreads +30%, liquidity halved.

The model code and the model/conformal configuration are unchanged; the model is
retrained on the shifted market (as in production) and must stay calibrated.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from illiquidiq.config import load_config
from illiquidiq.data.generator import generate_market
from illiquidiq.data.io import load_market, write_market
from illiquidiq.data.splits import make_splits
from illiquidiq.engine.training import fit_bundle
from illiquidiq.eval.backtest import run_backtest
from tests.conftest import TEST_CONFIG


@pytest.mark.slow
def test_shifted_generator_stays_calibrated(tmp_path: Path) -> None:
    cfg = load_config(
        TEST_CONFIG,
        overrides={
            "seed": 777,
            "generator": {
                "rating_shift_notches": 1,
                "spread": {"scale": 1.3},
                "liquidity": {"multiplier": 0.5},
                "n_issuers": 120,
            },
        },
    )
    write_market(generate_market(cfg), tmp_path)
    md = load_market(tmp_path)
    splits = make_splits(md, cfg)
    bundle, _ = fit_bundle(md, splits, cfg)
    rows = run_backtest(md, splits, bundle, cfg).rows
    ex = rows[(rows["period"] == "pre_cut") & rows["y_trade"].notna()]
    n = len(ex)
    assert n > 200
    for lvl, alpha in (("80", 0.2), ("90", 0.1), ("95", 0.05)):
        cov = ((ex["y_trade"] >= ex[f"static_lo_{lvl}"]) & (ex["y_trade"] <= ex[f"static_hi_{lvl}"])).mean()
        assert cov >= 1 - alpha - 3 * math.sqrt(alpha * (1 - alpha) / n), (lvl, cov, n)
