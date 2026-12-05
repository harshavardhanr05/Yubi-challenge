"""Shared fixtures: a tiny generated market and one shared pipeline run (configs/test.yaml)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from illiquidiq.config import Config, load_config
from illiquidiq.core import BondSpec, Calendar, DayCount
from illiquidiq.data.generator import generate_market
from illiquidiq.data.io import load_market, write_market
from illiquidiq.data.market import MarketData
from illiquidiq.data.splits import Splits, make_splits
from illiquidiq.engine.training import fit_bundle
from illiquidiq.eval.backtest import BacktestResult, run_backtest
from illiquidiq.models.registry import ModelBundle
from illiquidiq.pipeline import holidays
from illiquidiq.utils.logging import set_logging

ROOT = Path(__file__).resolve().parents[1]
TEST_CONFIG = ROOT / "configs" / "test.yaml"

set_logging(False)


@pytest.fixture(scope="session")
def test_cfg() -> Config:
    return load_config(TEST_CONFIG)


@pytest.fixture(scope="session")
def market_dir(tmp_path_factory: pytest.TempPathFactory, test_cfg: Config) -> Path:
    d = tmp_path_factory.mktemp("market")
    write_market(generate_market(test_cfg), d)
    return d


def fresh_market(market_dir: Path, cfg: Config) -> MarketData:
    return load_market(market_dir, holidays(cfg))


@pytest.fixture(scope="session")
def tiny_market(market_dir: Path, test_cfg: Config) -> MarketData:
    return fresh_market(market_dir, test_cfg)


@dataclass
class Pipeline:
    cfg: Config
    market: MarketData
    splits: Splits
    bundle: ModelBundle
    result: BacktestResult
    info: dict[str, Any]


@pytest.fixture(scope="session")
def tiny_pipeline(tiny_market: MarketData, test_cfg: Config) -> Pipeline:
    splits = make_splits(tiny_market, test_cfg)
    bundle, info = fit_bundle(tiny_market, splits, test_cfg)
    result = run_backtest(tiny_market, splits, bundle, test_cfg)
    return Pipeline(test_cfg, tiny_market, splits, bundle, result, info)


@pytest.fixture()
def bond_factory():  # type: ignore[no-untyped-def]
    def make(**kw: Any) -> BondSpec:
        base: dict[str, Any] = dict(
            isin="INE000000001",
            issue_date=date(2024, 3, 15),
            maturity_date=date(2030, 3, 15),
            coupon_rate=0.08,
            coupon_freq=2,
            day_count=DayCount.ACTACT_ICMA,
        )
        base.update(kw)
        return BondSpec(**base)

    return make


@pytest.fixture()
def calendar_in() -> Calendar:
    return Calendar([date(2026, 1, 26), date(2026, 8, 15)])
