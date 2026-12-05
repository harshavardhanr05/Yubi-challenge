"""Cash-flow construction and accrued interest (FR-03, FR-04, FR-08)."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from datetime import date, timedelta

from illiquidiq.core.calendar import Calendar
from illiquidiq.core.daycount import year_fraction
from illiquidiq.core.schedule import coupon_dates, regular_ref_start
from illiquidiq.core.types import BondSpec, CashFlow


def _rate_for(spec: BondSpec, period_start: date) -> float:
    rate = spec.coupon_rate
    for from_date, r in sorted(spec.step_schedule):
        if from_date <= period_start:
            rate = r
    return rate


def _principal_schedule(spec: BondSpec, ends: Sequence[date]) -> list[float]:
    """Principal repaid at each period end; amortisation dates map to the next schedule date."""
    paid = [0.0] * len(ends)
    for amort_date, frac in spec.amortization:
        idx = next((i for i, e in enumerate(ends) if e >= amort_date), len(ends) - 1)
        paid[idx] += frac * spec.face
    # whatever is still outstanding is repaid at maturity (exact for bullets)
    paid[-1] += spec.face - sum(paid)
    return paid


def build_cashflows(spec: BondSpec, cal: Calendar) -> tuple[CashFlow, ...]:
    sched = coupon_dates(spec, cal)
    if spec.is_zero:
        mat_unadj, mat_pay = sched[-1]
        return (
            CashFlow(
                spec.issue_date,
                mat_unadj,
                mat_pay,
                0.0,
                spec.face,
                spec.face,
                spec.issue_date,
                mat_unadj,
                0.0,
            ),
        )
    acc = [sched[0][0]] + [cal.adjust(u, spec.accrual_bdc) for u, _ in sched[1:]]
    ends_unadj = [u for u, _ in sched[1:]]
    principal = _principal_schedule(spec, ends_unadj)
    flows: list[CashFlow] = []
    outstanding = spec.face
    for i in range(len(acc) - 1):
        start, end = acc[i], acc[i + 1]
        ref_start = regular_ref_start(spec, end) if i == 0 else start
        rate = _rate_for(spec, sched[i][0])
        yf = year_fraction(
            start, end, spec.day_count, ref_start=ref_start, ref_end=end, freq=spec.coupon_freq
        )
        coupon = rate * outstanding * yf
        flows.append(
            CashFlow(start, end, sched[i + 1][1], coupon, principal[i], outstanding, ref_start, end, rate)
        )
        outstanding -= principal[i]
    return tuple(flows)


def remaining_cashflows(cfs: Sequence[CashFlow], settle: date) -> tuple[CashFlow, ...]:
    """Flows whose accrual period ends strictly after settlement (a coupon on ``settle`` is excluded)."""
    return tuple(cfs[bisect_right(cfs, settle, key=lambda cf: cf.accrual_end) :])


def is_ex_coupon(spec: BondSpec, cf: CashFlow, settle: date) -> bool:
    """Inside the record-date window the buyer does not receive ``cf``'s coupon."""
    if spec.record_days <= 0 or spec.is_zero:
        return False
    return cf.accrual_end - timedelta(days=spec.record_days) < settle < cf.accrual_end


def _yf(spec: BondSpec, cf: CashFlow, a: date, b: date) -> float:
    return year_fraction(
        a, b, spec.day_count, ref_start=cf.ref_start, ref_end=cf.ref_end, freq=spec.coupon_freq
    )


def current_period(cfs: Sequence[CashFlow], settle: date) -> CashFlow:
    rem = remaining_cashflows(cfs, settle)
    if not rem:
        raise ValueError(f"settlement {settle} is on or after maturity")
    if settle < cfs[0].accrual_start:
        raise ValueError(f"settlement {settle} is before the bond's issue date")
    return rem[0]


def accrued_interest(spec: BondSpec, cfs: Sequence[CashFlow], settle: date) -> float:
    """Accrued interest per ``spec.face``; negative inside the record-date window."""
    if spec.is_zero:
        current_period(cfs, settle)
        return 0.0
    cf = current_period(cfs, settle)
    if settle <= cf.accrual_start:
        return 0.0
    if is_ex_coupon(spec, cf, settle):
        return -cf.rate * cf.outstanding * _yf(spec, cf, settle, cf.accrual_end)
    return cf.rate * cf.outstanding * _yf(spec, cf, cf.accrual_start, settle)


def remaining_fraction(spec: BondSpec, cf: CashFlow, settle: date) -> float:
    """``w``: share of a regular coupon period still to run (>1 inside a long first stub)."""
    ref_start = cf.ref_start or cf.accrual_start
    ref_end = cf.ref_end or cf.accrual_end
    full = year_fraction(
        ref_start, ref_end, spec.day_count, ref_start=ref_start, ref_end=ref_end, freq=spec.coupon_freq
    )
    start = max(settle, cf.accrual_start)
    return _yf(spec, cf, start, cf.accrual_end) / full
