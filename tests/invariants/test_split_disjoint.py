"""INV-18 / EC-57: train, calibration and test issuers are disjoint; overlap fails the run."""

from __future__ import annotations

from dataclasses import replace

import pytest

from illiquidiq.data.splits import SplitLeakError, assert_disjoint
from tests.conftest import Pipeline


def test_inv18_disjoint(tiny_pipeline: Pipeline) -> None:
    s = tiny_pipeline.splits
    assert not (s.train_issuers & s.cal_issuers) and not (s.train_issuers & s.test_issuers)
    assert not (s.cal_issuers & s.test_issuers)
    assert len(s.train_issuers | s.cal_issuers | s.test_issuers) == len(tiny_pipeline.market.issuers)
    assert s.start < s.cut_date < s.end


def test_ec57_overlap_fails() -> None:
    import pandas as pd

    from illiquidiq.data.splits import Splits

    s = Splits(
        frozenset({"A"}),
        frozenset({"B"}),
        frozenset({"C"}),
        pd.Timestamp("2025-01-01"),
        pd.Timestamp("2025-06-01"),
        pd.Timestamp("2025-12-01"),
    )
    assert_disjoint(s)
    with pytest.raises(SplitLeakError, match="cal and test"):
        assert_disjoint(replace(s, test_issuers=frozenset({"B", "C"})))
