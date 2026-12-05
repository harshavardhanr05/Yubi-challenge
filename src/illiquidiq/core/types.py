"""Immutable value types shared by the pricing core.

Everything in ``illiquidiq.core`` is pure: no I/O, no randomness, no pandas.
Rates are decimals (0.0825 == 8.25 %), amounts are per ``face`` units.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum


class DayCount(StrEnum):
    ACT365F = "ACT365F"
    ACTACT_ICMA = "ACTACT_ICMA"
    ACTACT_ISDA = "ACTACT_ISDA"
    THIRTY_360 = "30_360"
    THIRTY_E_360 = "30E_360"


class BDC(StrEnum):
    FOLLOWING = "FOLLOWING"
    MOD_FOLLOWING = "MOD_FOLLOWING"
    PRECEDING = "PRECEDING"
    UNADJUSTED = "UNADJUSTED"


VALID_FREQUENCIES: tuple[int, ...] = (0, 1, 2, 4, 12)


class NoYieldSolution(ValueError):
    """Raised when no yield in the allowed bracket reproduces the target price."""


@dataclass(frozen=True, slots=True)
class BondSpec:
    isin: str
    issue_date: date
    maturity_date: date
    coupon_rate: float  # decimal, 0.0825
    coupon_freq: int  # 0 = zero-coupon
    day_count: DayCount
    face: float = 100.0
    first_coupon_date: date | None = None
    accrual_bdc: BDC = BDC.UNADJUSTED
    pay_bdc: BDC = BDC.FOLLOWING
    eom: bool = True
    amortization: tuple[tuple[date, float], ...] = ()  # (date, fraction of face)
    step_schedule: tuple[tuple[date, float], ...] = ()  # (from_date, rate)
    record_days: int = 0

    def __post_init__(self) -> None:
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"{self.isin}: maturity must be after issue")
        if self.coupon_freq not in VALID_FREQUENCIES:
            raise ValueError(f"{self.isin}: coupon_freq {self.coupon_freq} not in {VALID_FREQUENCIES}")
        if self.face <= 0:
            raise ValueError(f"{self.isin}: face must be positive")
        if self.amortization:
            total = sum(f for _, f in self.amortization)
            if abs(total - 1.0) > 1e-4:
                raise ValueError(f"{self.isin}: amortization fractions sum to {total}, expected 1")

    @property
    def is_zero(self) -> bool:
        return self.coupon_freq == 0

    @property
    def months_per_period(self) -> int:
        return 12 // self.coupon_freq if self.coupon_freq else 0


@dataclass(frozen=True, slots=True)
class CashFlow:
    accrual_start: date
    accrual_end: date
    pay_date: date
    coupon: float  # coupon amount paid at pay_date
    principal: float  # principal repaid at pay_date
    outstanding: float  # principal outstanding during the accrual period
    ref_start: date | None = None  # notional reference period (ICMA stubs)
    ref_end: date | None = None
    rate: float = 0.0  # coupon rate in force for the period


@dataclass(frozen=True, slots=True)
class PriceResult:
    curve_yield: float
    yield_: float
    clean: float
    dirty: float
    accrued: float


@dataclass(frozen=True, slots=True)
class RiskResult:
    macaulay: float
    modified: float
    convexity: float
    dv01: float
