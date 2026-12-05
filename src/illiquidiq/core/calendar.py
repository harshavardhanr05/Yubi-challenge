"""Business-day calendar: weekends plus an optional holiday set."""

from __future__ import annotations

import calendar as _cal
from collections.abc import Iterable
from datetime import date, timedelta

from illiquidiq.core.types import BDC


def add_months(d: date, months: int, *, eom: bool = False) -> date:
    """Shift ``d`` by whole months, clamping the day; with ``eom`` month-ends stay month-ends."""
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    last = _cal.monthrange(year, month)[1]
    if eom and is_month_end(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))


def is_month_end(d: date) -> bool:
    return d.day == _cal.monthrange(d.year, d.month)[1]


class Calendar:
    """Weekends (Sat/Sun) and an optional set of holidays are non-business days."""

    __slots__ = ("holidays",)

    def __init__(self, holidays: Iterable[date] = ()) -> None:
        self.holidays: frozenset[date] = frozenset(holidays)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def _roll(self, d: date, step: int) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=step)
        return d

    def adjust(self, d: date, bdc: BDC) -> date:
        if bdc is BDC.UNADJUSTED:
            return d
        if bdc is BDC.FOLLOWING:
            return self._roll(d, 1)
        if bdc is BDC.PRECEDING:
            return self._roll(d, -1)
        # MOD_FOLLOWING: following unless it crosses into the next month
        fwd = self._roll(d, 1)
        return fwd if fwd.month == d.month else self._roll(d, -1)

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        while remaining:
            d += timedelta(days=step)
            if self.is_business_day(d):
                remaining -= 1
        return d

    def business_days(self, start: date, count: int) -> list[date]:
        """The first ``count`` business days on or after ``start``."""
        out: list[date] = []
        d = start
        while len(out) < count:
            if self.is_business_day(d):
                out.append(d)
            d += timedelta(days=1)
        return out
