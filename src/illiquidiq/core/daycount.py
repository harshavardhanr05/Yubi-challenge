"""Day-count fractions (SRS 7.1)."""

from __future__ import annotations

from datetime import date

from illiquidiq.core.calendar import add_months
from illiquidiq.core.types import DayCount


def _is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _thirty_360(start: date, end: date, *, european: bool) -> float:
    d1, d2 = start.day, end.day
    if european:
        d1 = min(d1, 30)
        d2 = min(d2, 30)
    else:  # Bond Basis (30/360 ISDA without the end-of-February rule)
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return days / 360.0


def _act_act_isda(start: date, end: date) -> float:
    if start == end:
        return 0.0
    total = 0.0
    cursor = start
    while cursor < end:
        year_end = date(cursor.year + 1, 1, 1)
        stop = min(year_end, end)
        basis = 366.0 if _is_leap(cursor.year) else 365.0
        total += (stop - cursor).days / basis
        cursor = stop
    return total


def _act_act_icma(start: date, end: date, ref_start: date, ref_end: date, freq: int) -> float:
    """ICMA: days / (freq * days in reference period); long stubs split into notional periods."""
    if start == end:
        return 0.0
    months = 12 // freq
    ref_days = (ref_end - ref_start).days
    if ref_days <= 0:
        raise ValueError("ICMA reference period must have positive length")
    if start < ref_start:
        # long first stub: the part before ref_start uses the previous notional period
        prev_ref = add_months(ref_start, -months)
        head_end = min(ref_start, end)
        return _act_act_icma(start, head_end, prev_ref, ref_start, freq) + (
            _act_act_icma(ref_start, end, ref_start, ref_end, freq) if end > ref_start else 0.0
        )
    if end > ref_end:
        next_ref = add_months(ref_end, months)
        tail_start = max(start, ref_end)
        head = _act_act_icma(start, ref_end, ref_start, ref_end, freq) if start < ref_end else 0.0
        return head + _act_act_icma(tail_start, end, ref_end, next_ref, freq)
    return (end - start).days / (freq * ref_days)


def year_fraction(
    start: date,
    end: date,
    dc: DayCount,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
) -> float:
    """Year fraction between ``start`` and ``end`` (``start <= end``) under ``dc``.

    ACT/ACT ICMA needs the coupon reference period and frequency; when they are
    omitted the accrual period itself is treated as one regular period.
    """
    if end < start:
        return -year_fraction(end, start, dc, ref_start=ref_start, ref_end=ref_end, freq=freq)
    if dc is DayCount.ACT365F:
        return (end - start).days / 365.0
    if dc is DayCount.THIRTY_360:
        return _thirty_360(start, end, european=False)
    if dc is DayCount.THIRTY_E_360:
        return _thirty_360(start, end, european=True)
    if dc is DayCount.ACTACT_ISDA:
        return _act_act_isda(start, end)
    if dc is DayCount.ACTACT_ICMA:
        f = freq or 1
        rs = ref_start if ref_start is not None else start
        re_ = ref_end if ref_end is not None else end
        if rs == re_:
            return 0.0
        return _act_act_icma(start, end, rs, re_, f)
    raise ValueError(f"unsupported day count {dc!r}")
