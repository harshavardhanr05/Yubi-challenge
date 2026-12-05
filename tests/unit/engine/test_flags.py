"""Every flag has a trigger, and grading follows SRS 5.4 (FR-19, EC-54)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.engine.flags import FLAG_ORDER, compute_flags
from illiquidiq.engine.grading import grade

RANGES = {"ranges": {"tenor_rem": (0.5, 30.0)}, "categories": {"sector": [0.0, 1.0]}}


def _features(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "own_last_date": pd.to_datetime(["2025-01-01"] * n),
            "own_days_since": [5.0] * n,
            "issuer_days_since": [5.0] * n,
            "comp_count": [20.0] * n,
            "rating_changed_since_trade": [0.0] * n,
            "has_option": [False] * n,
            "tenor_rem": [5.0] * n,
            "sector": [0.0] * n,
        }
    )


def _iv(n: int) -> dict[str, np.ndarray]:
    z = np.zeros(n, dtype=bool)
    return {
        "capped": z.copy(),
        "fallback": z.copy(),
        "curve_stale": z.copy(),
        "curve_extrapolated": z.copy(),
        "spread": np.full(n, 200.0),
    }


def test_each_flag_triggers(test_cfg: Config) -> None:
    n = len(FLAG_ORDER) + 1
    f, iv = _features(n), _iv(n)
    f.loc[0, "own_last_date"] = pd.NaT
    f.loc[1, "own_days_since"] = 45
    f.loc[2, "issuer_days_since"] = np.nan
    f.loc[3, "comp_count"] = 2
    f.loc[4, "tenor_rem"] = 45.0  # EC-54: 45-year tenor outside the training range
    f.loc[5, "rating_changed_since_trade"] = 1.0
    iv["curve_stale"][6] = True
    iv["curve_extrapolated"][7] = True
    iv["capped"][8] = True
    iv["fallback"][9] = True
    f.loc[10, "has_option"] = True
    iv["spread"][11] = 1200.0
    flags = compute_flags(f, iv, test_cfg, RANGES)
    for i, name in enumerate(FLAG_ORDER):
        assert flags.iloc[i] == [name], (i, name, flags.iloc[i])
    assert flags.iloc[-1] == []


def test_unseen_sector_is_ood(test_cfg: Config) -> None:
    f = _features(1)
    f.loc[0, "sector"] = 7.0
    assert "OOD_FEATURE" in compute_flags(f, _iv(1), test_cfg, RANGES).iloc[0]


def test_grading_rules() -> None:
    ref = {"AA": 100.0, "__all__": 120.0}
    flags = pd.Series([[], ["NO_OWN_HISTORY"], [], [], [], ["OOD_FEATURE"], []])
    widths = np.array([70.0, 70.0, 120.0, 190.0, 250.0, 50.0, 70.0])
    bands = np.array(["AA"] * 6 + ["UNKNOWN"])
    g = grade(widths, bands, flags, ref)
    assert list(g) == ["A", "B", "B", "C", "D", "D", "A"]
