"""Validated market data plus cached derived objects (specs, cash flows, curves)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.core import (
    BDC,
    BondSpec,
    Calendar,
    CashFlow,
    CurveBook,
    DayCount,
    InterpolatedCurve,
    build_cashflows,
)


def _d(v: Any) -> date:
    if isinstance(v, pd.Timestamp):
        return v.date()
    if isinstance(v, str):
        return date.fromisoformat(v)
    return v  # type: ignore[no-any-return]


def _json_list(v: Any) -> list[dict[str, Any]]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    if isinstance(v, str):
        return json.loads(v) if v.strip() else []
    return list(v)


def bond_spec_from_row(row: dict[str, Any]) -> BondSpec:
    """Schema row (coupon in % p.a.) -> core ``BondSpec`` (decimal rates, fractions of face)."""
    amort = tuple(
        sorted((_d(a["date"]), float(a["pct_of_face"]) / 100.0) for a in _json_list(row.get("amortization")))
    )
    step = tuple(
        sorted(
            (_d(s["from_date"]), float(s["coupon_rate"]) / 100.0)
            for s in _json_list(row.get("step_schedule"))
        )
    )
    fc = row.get("first_coupon_date")
    return BondSpec(
        isin=str(row["isin"]),
        issue_date=_d(row["issue_date"]),
        maturity_date=_d(row["maturity_date"]),
        coupon_rate=float(row["coupon_rate"]) / 100.0,
        coupon_freq=int(row["coupon_freq"]),
        day_count=DayCount(str(row["day_count"])),
        face=float(row.get("face_value", 100.0) or 100.0),
        first_coupon_date=None
        if fc is None or fc is pd.NaT or (isinstance(fc, float) and np.isnan(fc))
        else _d(fc),
        pay_bdc=BDC(str(row.get("bdc") or "FOLLOWING")),
        amortization=amort,
        step_schedule=step,
        record_days=int(row.get("record_days", 0) or 0),
    )


@dataclass
class MarketData:
    """Accepted input tables (dates as ``datetime64``) plus the load rejections."""

    issuers: pd.DataFrame
    bonds: pd.DataFrame
    curves: pd.DataFrame
    trades: pd.DataFrame
    rejections: pd.DataFrame
    true_spreads: pd.DataFrame | None = None
    holidays: tuple[date, ...] = ()
    cache: dict[str, Any] = field(default_factory=dict)

    @property
    def calendar(self) -> Calendar:
        if "calendar" not in self.cache:
            self.cache["calendar"] = Calendar(self.holidays)
        cal: Calendar = self.cache["calendar"]
        return cal

    def specs(self) -> dict[str, BondSpec]:
        if "specs" not in self.cache:
            self.cache["specs"] = {
                r["isin"]: bond_spec_from_row(r) for r in self.bonds.to_dict(orient="records")
            }
        specs: dict[str, BondSpec] = self.cache["specs"]
        return specs

    def cashflows(self) -> dict[str, tuple[CashFlow, ...]]:
        if "cfs" not in self.cache:
            cal = self.calendar
            self.cache["cfs"] = {isin: build_cashflows(s, cal) for isin, s in self.specs().items()}
        cfs: dict[str, tuple[CashFlow, ...]] = self.cache["cfs"]
        return cfs

    def curve_book(self) -> CurveBook:
        if "curve_book" not in self.cache:
            book: dict[date, InterpolatedCurve] = {}
            for d, grp in self.curves.groupby("date", sort=True):
                g = grp.sort_values("tenor_years")
                book[pd.Timestamp(d).date()] = InterpolatedCurve(
                    g["tenor_years"].to_numpy(), g["yield_pct"].to_numpy() / 100.0
                )
            self.cache["curve_book"] = CurveBook(book)
        cb: CurveBook = self.cache["curve_book"]
        return cb

    def ratings_long(self) -> pd.DataFrame:
        """Rating history as rows ``(issuer_id, date, rating)`` sorted by date."""
        if "ratings_long" not in self.cache:
            rows = [
                (r["issuer_id"], pd.Timestamp(h["date"]), h["rating"])
                for r in self.issuers.to_dict(orient="records")
                for h in _json_list(r["rating_history"])
            ]
            df = pd.DataFrame(rows, columns=["issuer_id", "date", "rating"])
            df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
            self.cache["ratings_long"] = df.sort_values(["date", "issuer_id"], kind="stable").reset_index(
                drop=True
            )
        rl: pd.DataFrame = self.cache["ratings_long"]
        return rl
