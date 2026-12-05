"""Golden bonds (SRS 9.3): hand-derived values in golden_bonds.json vs the pricing core."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from illiquidiq.core import (
    BondSpec,
    Calendar,
    DayCount,
    accrued_interest,
    build_cashflows,
    clean_price_from_yield,
    coupon_dates,
    dirty_price_from_yield,
    risk_measures,
    yield_from_clean_price,
)

CASES = json.loads(Path(__file__).with_name("golden_bonds.json").read_text())
CAL = Calendar()


def _spec(c: dict) -> BondSpec:  # type: ignore[type-arg]
    s = c["spec"]
    amort = tuple((date.fromisoformat(d), f) for d, f in s.get("amortization", []))
    return BondSpec(
        "INE000000001",
        date.fromisoformat(s["issue"]),
        date.fromisoformat(s["maturity"]),
        s["coupon"],
        s["freq"],
        DayCount(s["dc"]),
        amortization=amort,
        record_days=s.get("record_days", 0),
    )


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_golden_bond(case: dict) -> None:  # type: ignore[type-arg]
    spec = _spec(case)
    cfs = build_cashflows(spec, CAL)
    settle = date.fromisoformat(case["settle"])
    if "clean_target" in case:
        y = yield_from_clean_price(spec, cfs, settle, case["clean_target"])
        assert y == pytest.approx(case["yield_expected"], abs=1e-9)
        assert y > 0.10
        return
    y = case["y"]
    assert accrued_interest(spec, cfs, settle) == pytest.approx(case["accrued"], abs=1e-10)
    assert dirty_price_from_yield(spec, cfs, settle, y) == pytest.approx(case["dirty"], abs=1e-10)
    assert clean_price_from_yield(spec, cfs, settle, y) == pytest.approx(case["clean"], abs=1e-10)
    if "macaulay" in case:
        assert risk_measures(spec, cfs, settle, y).macaulay == pytest.approx(case["macaulay"], abs=1e-12)
    if "first_coupon" in case:
        assert cfs[0].coupon == pytest.approx(case["first_coupon"], abs=1e-12)
    if "schedule_head" in case:
        head = [u.isoformat() for u, _ in coupon_dates(spec, CAL)][: len(case["schedule_head"])]
        assert head == case["schedule_head"]


def test_golden_set_has_ten_bonds() -> None:
    assert len(CASES) == 10
