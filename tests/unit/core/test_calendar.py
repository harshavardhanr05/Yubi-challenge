from datetime import date

from illiquidiq.core import BDC, Calendar, add_months


def test_holiday_skipped_on_t_plus_one() -> None:
    """EC-30: T+1 settlement skips a supplied holiday (Republic Day, 26 Jan 2026, Monday)."""
    cal = Calendar(holidays=[date(2026, 1, 26)])
    assert cal.add_business_days(date(2026, 1, 23), 1) == date(2026, 1, 27)
    assert Calendar().add_business_days(date(2026, 1, 23), 1) == date(2026, 1, 26)


def test_adjust_conventions() -> None:
    cal = Calendar()
    sat = date(2025, 5, 31)  # Saturday, month end
    assert cal.adjust(sat, BDC.UNADJUSTED) == sat
    assert cal.adjust(sat, BDC.FOLLOWING) == date(2025, 6, 2)
    assert cal.adjust(sat, BDC.MOD_FOLLOWING) == date(2025, 5, 30)
    assert cal.adjust(sat, BDC.PRECEDING) == date(2025, 5, 30)
    assert cal.adjust(date(2025, 6, 14), BDC.MOD_FOLLOWING) == date(2025, 6, 16)


def test_negative_business_days_and_listing() -> None:
    cal = Calendar()
    assert cal.add_business_days(date(2025, 6, 2), -1) == date(2025, 5, 30)
    days = cal.business_days(date(2025, 5, 30), 3)
    assert days == [date(2025, 5, 30), date(2025, 6, 2), date(2025, 6, 3)]


def test_add_months_eom() -> None:
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), 1, eom=True) == date(2025, 3, 31)
    assert add_months(date(2025, 2, 28), 1, eom=False) == date(2025, 3, 28)
    assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)
