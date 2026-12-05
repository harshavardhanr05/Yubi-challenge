from datetime import date

import pytest

from illiquidiq.core import DayCount, year_fraction


def test_act365f_basic() -> None:
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCount.ACT365F) == pytest.approx(
        366 / 365, abs=1e-15
    )


def test_leap_year_spanning_feb29() -> None:
    """EC-21: ISDA splits by calendar year; ACT/365F uses 365; 30/360 per rule."""
    s, e = date(2023, 12, 15), date(2024, 3, 15)
    isda = year_fraction(s, e, DayCount.ACTACT_ISDA)
    assert isda == pytest.approx(17 / 365 + 74 / 366, abs=1e-15)
    assert year_fraction(s, e, DayCount.ACT365F) == pytest.approx(91 / 365, abs=1e-15)
    assert year_fraction(s, e, DayCount.THIRTY_360) == pytest.approx(90 / 360, abs=1e-15)
    # Feb 29 end date: Bond Basis applies no end-of-February adjustment
    assert year_fraction(date(2024, 1, 29), date(2024, 2, 29), DayCount.THIRTY_360) == pytest.approx(30 / 360)


def test_thirty_360_on_the_31st() -> None:
    """EC-22: textbook Bond Basis vs 30E/360 results."""
    # D1=31 -> 30, D2=31 and D1>=30 -> 30
    assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), DayCount.THIRTY_360) == pytest.approx(60 / 360)
    assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), DayCount.THIRTY_E_360) == pytest.approx(
        60 / 360
    )
    # D1 < 30: Bond Basis keeps D2 = 31, 30E caps it
    assert year_fraction(date(2024, 1, 15), date(2024, 3, 31), DayCount.THIRTY_360) == pytest.approx(76 / 360)
    assert year_fraction(date(2024, 1, 15), date(2024, 3, 31), DayCount.THIRTY_E_360) == pytest.approx(
        75 / 360
    )


def test_icma_regular_period_is_one_over_freq() -> None:
    s, e = date(2025, 3, 15), date(2025, 9, 15)
    assert year_fraction(s, e, DayCount.ACTACT_ICMA, ref_start=s, ref_end=e, freq=2) == pytest.approx(
        0.5, abs=1e-15
    )
    mid = date(2025, 7, 22)
    assert year_fraction(s, mid, DayCount.ACTACT_ICMA, ref_start=s, ref_end=e, freq=2) == pytest.approx(
        129 / (2 * 184)
    )


def test_icma_long_stub_splits_into_notional_periods() -> None:
    """EC-24: a long first period is two notional periods for ICMA accrual."""
    yf = year_fraction(
        date(2024, 11, 1),
        date(2025, 9, 15),
        DayCount.ACTACT_ICMA,
        ref_start=date(2025, 3, 15),
        ref_end=date(2025, 9, 15),
        freq=2,
    )
    head = (date(2025, 3, 15) - date(2024, 11, 1)).days / (2 * (date(2025, 3, 15) - date(2024, 9, 15)).days)
    assert yf == pytest.approx(head + 0.5, abs=1e-15)


def test_icma_without_reference_defaults_to_period() -> None:
    assert year_fraction(date(2025, 1, 1), date(2026, 1, 1), DayCount.ACTACT_ICMA) == pytest.approx(1.0)
    assert year_fraction(date(2025, 1, 1), date(2025, 1, 1), DayCount.ACTACT_ICMA) == 0.0


def test_reversed_dates_are_negative() -> None:
    assert year_fraction(date(2025, 1, 2), date(2025, 1, 1), DayCount.ACT365F) == pytest.approx(-1 / 365)


@pytest.mark.parametrize("dc", list(DayCount))
def test_zero_length(dc: DayCount) -> None:
    assert year_fraction(date(2024, 2, 29), date(2024, 2, 29), dc) == 0.0


def test_icma_long_final_stub_and_bad_reference() -> None:
    """Accrual running past the reference period end splits into the next notional period."""
    s, e = date(2025, 3, 15), date(2025, 9, 15)
    yf = year_fraction(s, date(2025, 11, 15), DayCount.ACTACT_ICMA, ref_start=s, ref_end=e, freq=2)
    tail = (date(2025, 11, 15) - e).days / (2 * (date(2026, 3, 15) - e).days)
    assert yf == pytest.approx(0.5 + tail, abs=1e-15)
    with pytest.raises(ValueError):
        year_fraction(s, e, DayCount.ACTACT_ICMA, ref_start=e, ref_end=s, freq=2)
    assert year_fraction(s, e, DayCount.ACTACT_ICMA, ref_start=s, ref_end=s, freq=2) == 0.0
    with pytest.raises(ValueError):
        year_fraction(s, e, "ACT/360")  # type: ignore[arg-type]
