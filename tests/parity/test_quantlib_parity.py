"""Parity with QuantLib on 1,000 random bonds (FR-01, FR-02, FR-04, EC-29).

QuantLib is a dev-only dependency; the module is skipped with a reason when absent.

What is compared, and why:
* Year fractions for all five day counts (to 1e-12).
* Unadjusted and FOLLOWING-adjusted schedules (backward generation, EOM rule).
* Accrued interest for every day count, including short first coupons (ICMA stubs).
* Clean prices for ACT/ACT ICMA, and for 30/360 with coupon days <= 28, where
  QuantLib's yield-based pricing reduces exactly to the street convention. For ACT/365F QuantLib discounts on
  actual year fractions instead of (k + w) / f periods; that is a documented
  convention difference, not an error, so ACT/365F prices are not compared.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from illiquidiq.core import (
    BDC,
    BondSpec,
    Calendar,
    DayCount,
    accrued_interest,
    build_cashflows,
    clean_price_from_yield,
    coupon_dates,
    year_fraction,
)

ql = pytest.importorskip("QuantLib", reason="QuantLib not installed (dev dependency only)")

N_BONDS = 1000
FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qd(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def pyd(d: ql.Date) -> date:
    return date(d.year(), d.month(), d.dayOfMonth())


def ql_dc(dc: DayCount, sched: object | None = None) -> object:
    return {
        DayCount.ACT365F: lambda: ql.Actual365Fixed(),
        DayCount.THIRTY_360: lambda: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: lambda: ql.Thirty360(ql.Thirty360.European),
        DayCount.ACTACT_ISDA: lambda: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACTACT_ICMA: lambda: ql.ActualActual(ql.ActualActual.ISMA, sched),
    }[dc]()


def _random_bonds(seed: int = 20261206) -> list[BondSpec]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(N_BONDS):
        freq = int(rng.choice([1, 2, 4, 12]))
        issue = date(2016, 1, 1) + timedelta(days=int(rng.integers(0, 3000)))
        if rng.random() < 0.15:  # month-end maturities exercise the EOM rule
            m = issue.replace(day=1) + timedelta(days=int(rng.integers(400, 20 * 365)))
            mat = (m.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        else:
            mat = issue + timedelta(days=int(rng.integers(400, 20 * 365)))
        out.append(
            BondSpec(
                f"INE{i:08d}1",
                issue,
                mat,
                float(rng.uniform(0.0, 0.18)),
                freq,
                list(DayCount)[i % 5],
                pay_bdc=BDC.UNADJUSTED,
            )
        )
    return out


BONDS = _random_bonds()
CAL = Calendar()  # weekends only


def _ql_schedule(spec: BondSpec, cal: object, bdc: int) -> object:
    return ql.Schedule(
        qd(spec.issue_date),
        qd(spec.maturity_date),
        ql.Period(12 // spec.coupon_freq, ql.Months),
        cal,
        bdc,
        bdc,
        ql.DateGeneration.Backward,
        spec.eom,
    )


def test_year_fraction_parity() -> None:
    rng = np.random.default_rng(1)
    for _ in range(N_BONDS):
        a = date(2010, 1, 1) + timedelta(days=int(rng.integers(0, 6000)))
        b = a + timedelta(days=int(rng.integers(0, 4000)))
        for dc in (DayCount.ACT365F, DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.ACTACT_ISDA):
            assert year_fraction(a, b, dc) == pytest.approx(ql_dc(dc).yearFraction(qd(a), qd(b)), abs=1e-12)


def test_schedule_parity_unadjusted_and_following() -> None:
    """Unadjusted schedules match exactly; payment dates match QuantLib's FOLLOWING roll.

    QuantLib applies its EOM rule to the last *business* day of a month when a
    calendar is attached; the SRS defines EOM on calendar month-ends, so adjusted
    dates are compared as QuantLib's adjustment of the shared unadjusted schedule.
    """
    weekend = ql.WeekendsOnly()
    for spec in BONDS:
        mine = coupon_dates(spec, CAL)
        theirs = [pyd(d) for d in _ql_schedule(spec, ql.NullCalendar(), ql.Unadjusted)]
        assert [u for u, _ in mine] == theirs, spec
        adj_spec = BondSpec(
            spec.isin,
            spec.issue_date,
            spec.maturity_date,
            spec.coupon_rate,
            spec.coupon_freq,
            spec.day_count,
            pay_bdc=BDC.FOLLOWING,
        )
        ql_adj = [pyd(weekend.adjust(qd(d), ql.Following)) for d in theirs]
        assert [a for _, a in coupon_dates(adj_spec, CAL)][1:] == ql_adj[1:]


def test_accrued_and_price_parity() -> None:
    rng = np.random.default_rng(2)
    checked_prices = 0
    for spec in BONDS:
        sched = _ql_schedule(spec, ql.NullCalendar(), ql.Unadjusted)
        dc = ql_dc(spec.day_count, sched)
        bond = ql.FixedRateBond(0, 100.0, sched, [spec.coupon_rate], dc, ql.Unadjusted)
        cfs = build_cashflows(spec, CAL)
        span = (spec.maturity_date - spec.issue_date).days
        settle = spec.issue_date + timedelta(days=int(rng.integers(1, span - 1)))
        ql.Settings.instance().evaluationDate = qd(settle)
        assert accrued_interest(spec, cfs, settle) == pytest.approx(
            ql.BondFunctions.accruedAmount(bond, qd(settle)), abs=1e-9
        ), spec
        regular = settle >= cfs[0].accrual_end
        # QuantLib's 30/360 time from settlement to a 31st-of-month flow gains a day
        # (Bond Basis D2 rule), so it equals the street (k + w)/f exponent only when
        # the coupon day is <= 28. ICMA reduces to the street convention always.
        # Settlement on the 31st under Bond Basis makes accrued (30/30) + remaining
        # (1/30) exceed one period; QuantLib's stepwise first-period discounting
        # resolves that differently from SRS 7.2, so that quirk is excluded here
        # (accrued parity above still covers it).
        same_convention = spec.day_count is DayCount.ACTACT_ICMA or (
            spec.day_count is DayCount.THIRTY_360
            and all(cf.accrual_end.day <= 28 for cf in cfs)
            and settle.day != 31
        )
        if regular and same_convention:
            y = float(rng.uniform(0.01, 0.20))
            ref = ql.BondFunctions.cleanPrice(bond, y, dc, ql.Compounded, FREQ[spec.coupon_freq], qd(settle))
            assert clean_price_from_yield(spec, cfs, settle, y) == pytest.approx(ref, abs=1e-9), spec
            checked_prices += 1
    assert checked_prices > 200
