"""Schema validation and reject codes (FR-10, EC-02..EC-11, EC-14)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from illiquidiq.data.schema import BondRow, CurveRow, IssuerRow, TradeRow, parse_date, validate_table


def bond(**kw: Any) -> dict[str, Any]:
    row: dict[str, Any] = dict(
        isin="INE000000011",
        issuer_id="ISS00001",
        issue_date="2024-01-15",
        maturity_date="2030-01-15",
        coupon_rate=8.5,
        coupon_freq=2,
        day_count="ACT365F",
        issue_size_cr=500,
        seniority="SENIOR_SECURED",
    )
    row.update(kw)
    return row


def codes(rows: list[dict[str, Any]], model: type) -> list[str]:  # type: ignore[type-arg]
    acc, rej = validate_table(pd.DataFrame(rows), model)
    assert len(acc) + len(rej) == len(rows)
    return list(rej["code"])


@pytest.mark.parametrize("field", ["isin", "maturity_date", "coupon_rate"])
def test_missing_required_field(field: str) -> None:
    """EC-02: required field null -> SCHEMA_MISSING_FIELD, batch continues."""
    assert codes([bond(**{field: None}), bond(isin="INE000000021")], BondRow) == ["SCHEMA_MISSING_FIELD"]


def test_duplicates_keep_first() -> None:
    """EC-03: repeated ISIN keeps the first copy."""
    acc, rej = validate_table(pd.DataFrame([bond(), bond(coupon_rate=9.0), bond()]), BondRow)
    assert len(acc) == 1 and acc.iloc[0]["coupon_rate"] == 8.5
    assert list(rej["code"]) == ["DUPLICATE_KEY", "DUPLICATE_KEY"]


def test_bad_dates() -> None:
    """EC-04: maturity before issue -> BAD_DATES (also first coupon outside life)."""
    assert codes([bond(maturity_date="2023-01-01")], BondRow) == ["BAD_DATES"]
    assert codes([bond(first_coupon_date="2031-01-01")], BondRow) == ["BAD_DATES"]
    assert codes([bond(maturity_date="2080-01-15")], BondRow) == ["BAD_DATES"]


@pytest.mark.parametrize("coupon", [-0.5, 30.5])
def test_coupon_range(coupon: float) -> None:
    """EC-05: coupon negative or above 30% -> RANGE_VIOLATION."""
    assert codes([bond(coupon_rate=coupon)], BondRow) == ["RANGE_VIOLATION"]


def test_enums_and_aliases() -> None:
    """EC-06: unknown enum rejected; case-insensitive aliases accepted."""
    acc, rej = validate_table(
        pd.DataFrame(
            [
                bond(day_count="act/365"),
                bond(isin="INE000000021", day_count="A/365F"),
                bond(isin="INE000000031", day_count="30/360"),
                bond(isin="INE000000041", day_count="ACT/999"),
            ]
        ),
        BondRow,
    )
    assert list(acc["day_count"]) == ["ACT365F", "ACT365F", "30_360"]
    assert list(rej["code"]) == ["UNKNOWN_ENUM"]
    assert codes([{"issuer_id": "I1", "sector": "SPACE", "rating_history": "[]"}], IssuerRow) == [
        "UNKNOWN_ENUM"
    ]


def test_numbers_with_commas() -> None:
    """EC-07: "1,000.5" parses; garbage is SCHEMA_BAD_TYPE."""
    acc, _ = validate_table(pd.DataFrame([bond(issue_size_cr="1,000.5")]), BondRow)
    assert acc.iloc[0]["issue_size_cr"] == 1000.5
    assert codes([bond(issue_size_cr="lots")], BondRow) == ["SCHEMA_BAD_TYPE"]


def test_date_formats() -> None:
    """EC-08: ISO and DD-MM-YYYY accepted; ambiguous formats rejected."""
    assert parse_date("15-01-2024") == parse_date("2024-01-15")
    assert codes([bond(issue_date="01/15/2024")], BondRow) == ["SCHEMA_BAD_TYPE"]
    assert codes([bond(issue_date="31-02-2024")], BondRow) == ["SCHEMA_BAD_TYPE"]


def test_amortization_sum() -> None:
    """EC-10: redemptions summing to 99.5 -> AMORTIZATION_SUM."""
    am = json.dumps([{"date": "2028-01-15", "pct_of_face": 50}, {"date": "2030-01-15", "pct_of_face": 49.5}])
    assert codes([bond(amortization=am)], BondRow) == ["AMORTIZATION_SUM"]
    ok = json.dumps([{"date": "2028-01-15", "pct_of_face": 50}, {"date": "2030-01-15", "pct_of_face": 50}])
    assert codes([bond(amortization=ok)], BondRow) == []


@pytest.mark.parametrize("flag", ["is_perpetual", "is_floating"])
def test_out_of_scope(flag: str) -> None:
    """EC-11: perpetual or floating-rate bonds -> OUT_OF_SCOPE_INSTRUMENT (even without maturity)."""
    assert codes([bond(**{flag: True, "maturity_date": None})], BondRow) == ["OUT_OF_SCOPE_INSTRUMENT"]


def test_extra_columns_ignored() -> None:
    """EC-14: unknown columns are ignored, not an error."""
    acc, rej = validate_table(pd.DataFrame([bond(my_custom_col="x")]), BondRow)
    assert len(acc) == 1 and len(rej) == 0 and "my_custom_col" not in acc.columns


def test_trade_and_curve_rules() -> None:
    trade = dict(
        trade_id="T1",
        isin="INE000000011",
        trade_date="2025-01-02",
        settle_date="2025-01-03",
        clean_price=99.5,
        quantity_cr=5,
    )
    assert codes([trade], TradeRow) == []
    assert codes([{**trade, "settle_date": "2025-01-01"}], TradeRow) == ["BAD_DATES"]
    assert codes([{**trade, "clean_price": 0}], TradeRow) == ["RANGE_VIOLATION"]
    assert codes([{**trade, "clean_price": 301}], TradeRow) == ["RANGE_VIOLATION"]
    assert codes([{"date": "2025-01-02", "tenor_years": 0, "yield_pct": 7}], CurveRow) == ["RANGE_VIOLATION"]


def test_zero_coupon_consistency_and_bad_isin() -> None:
    assert codes([bond(coupon_freq=0, coupon_rate=5)], BondRow) == ["RANGE_VIOLATION"]
    assert codes([bond(coupon_freq=3)], BondRow) == ["RANGE_VIOLATION"]
    assert codes([bond(isin="BAD")], BondRow) == ["SCHEMA_BAD_TYPE"]


@pytest.mark.parametrize("bad", ["1e999", "inf", "-inf", float("inf")])
def test_infinite_numbers_rejected(bad: object) -> None:
    """NFR-05: inf never reaches the maths; the row is rejected with a code, not accepted."""
    assert codes([bond(coupon_rate=bad)], BondRow) == ["SCHEMA_BAD_TYPE"]
    assert codes([dict(date="2025-01-01", tenor_years=bad, yield_pct=7.0)], CurveRow) == ["SCHEMA_BAD_TYPE"]


@pytest.mark.parametrize("bad", ["nan", float("nan")])
def test_nan_in_required_number_rejected(bad: object) -> None:
    """NFR-05: NaN in a required field is rejected (missing or bad type), never accepted."""
    assert codes([bond(coupon_rate=bad)], BondRow)[0] in {"SCHEMA_BAD_TYPE", "SCHEMA_MISSING_FIELD"}


def test_nan_trade_yield_is_treated_as_missing() -> None:
    """The optional trade yield may be absent (NaN from Parquet); it is not a rejection."""
    row = dict(trade_id="T1", isin="INE000000011", trade_date="2025-01-02", settle_date="2025-01-03")
    assert codes([dict(row, clean_price=99.0, quantity_cr=1.0, yield_pct=float("nan"))], TradeRow) == []


@pytest.mark.parametrize("days", [367, 10**18])
def test_record_days_upper_bound(days: int) -> None:
    """NFR-05: an absurd record window is RANGE_VIOLATION, not an OverflowError downstream."""
    assert codes([bond(record_days=days)], BondRow) == ["RANGE_VIOLATION"]
    assert codes([bond(record_days=15)], BondRow) == []
