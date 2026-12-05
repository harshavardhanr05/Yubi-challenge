"""Issuer-level and time splits (SRS 4.2, EC-57, INV-18)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.data.market import MarketData
from illiquidiq.utils.seeding import child_rng


class SplitLeakError(AssertionError):
    """Train, calibration and test issuer sets overlap."""


@dataclass(frozen=True)
class Splits:
    train_issuers: frozenset[str]
    cal_issuers: frozenset[str]
    test_issuers: frozenset[str]
    start: pd.Timestamp
    cut_date: pd.Timestamp  # rows dated >= cut_date are test-only
    end: pd.Timestamp

    def role(self, issuer_ids: pd.Series) -> pd.Series:
        out = pd.Series("none", index=issuer_ids.index, dtype=object)
        out[issuer_ids.isin(self.train_issuers)] = "train"
        out[issuer_ids.isin(self.cal_issuers)] = "cal"
        out[issuer_ids.isin(self.test_issuers)] = "test"
        return out


def assert_disjoint(s: Splits) -> None:
    pairs = (
        ("train", s.train_issuers, "cal", s.cal_issuers),
        ("train", s.train_issuers, "test", s.test_issuers),
        ("cal", s.cal_issuers, "test", s.test_issuers),
    )
    for a, sa, b, sb in pairs:
        both = sa & sb
        if both:
            raise SplitLeakError(f"{a} and {b} share issuers: {sorted(both)[:5]}")


def make_splits(market: MarketData, cfg: Config) -> Splits:
    sp = cfg.split
    issuers = np.array(sorted(market.issuers["issuer_id"].astype(str)))
    perm = child_rng(cfg.seed, "splits").permutation(len(issuers))
    n_train = int(round(float(sp["train"]) * len(issuers)))
    n_cal = int(round(float(sp["cal"]) * len(issuers)))
    shuffled = issuers[perm]
    days = np.sort(market.curves["date"].unique())
    cut = pd.Timestamp(days[min(len(days) - 1, int(float(sp["time_cut"]) * len(days)))])
    s = Splits(
        train_issuers=frozenset(shuffled[:n_train]),
        cal_issuers=frozenset(shuffled[n_train : n_train + n_cal]),
        test_issuers=frozenset(shuffled[n_train + n_cal :]),
        start=pd.Timestamp(days[0]),
        cut_date=cut,
        end=pd.Timestamp(days[-1]),
    )
    assert_disjoint(s)
    return s
