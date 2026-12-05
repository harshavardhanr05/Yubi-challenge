"""Coupon schedule generation (FR-02): backward from maturity with EOM rule and stubs."""

from __future__ import annotations

from datetime import date

from illiquidiq.core.calendar import Calendar, add_months, is_month_end
from illiquidiq.core.types import BondSpec


def coupon_dates(spec: BondSpec, cal: Calendar) -> list[tuple[date, date]]:
    """Schedule boundaries as ``(unadjusted, payment-adjusted)`` pairs.

    The first element is the issue (accrual start) date and the last is maturity,
    so consecutive pairs delimit accrual periods. Dates are generated backward from
    maturity; a period shorter or longer than regular at the front is a stub. When
    ``first_coupon_date`` is given, regular dates stop there and ``[issue, first]``
    becomes the (short or long) first period.
    """
    issue, maturity = spec.issue_date, spec.maturity_date
    if spec.is_zero:
        raw = [issue, maturity]
    else:
        months = spec.months_per_period
        eom = spec.eom and is_month_end(maturity)
        stop = spec.first_coupon_date or issue
        backward = [maturity]
        k = 1
        while True:
            d = add_months(maturity, -k * months, eom=eom)
            if d <= stop:
                break
            backward.append(d)
            k += 1
        first = spec.first_coupon_date
        if first is not None and first < maturity and first not in backward:
            backward.append(first)
        backward.append(issue)
        raw = backward[::-1]
    out = [(raw[0], raw[0])]
    out.extend((d, cal.adjust(d, spec.pay_bdc)) for d in raw[1:])
    return out


def regular_ref_start(spec: BondSpec, period_end: date) -> date:
    """Start of the notional regular period ending at ``period_end`` (for ICMA stubs)."""
    eom = spec.eom and is_month_end(spec.maturity_date)
    return add_months(period_end, -spec.months_per_period, eom=eom)
