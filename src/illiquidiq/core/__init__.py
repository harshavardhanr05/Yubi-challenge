"""Pure, deterministic bond math. Depends only on numpy and scipy."""

from illiquidiq.core.calendar import Calendar, add_months
from illiquidiq.core.cashflows import accrued_interest, build_cashflows, remaining_cashflows
from illiquidiq.core.curve import CurveBook, InterpolatedCurve, NelsonSiegelCurve, YieldCurve
from illiquidiq.core.daycount import year_fraction
from illiquidiq.core.pricing import (
    CashflowMatrix,
    PricingState,
    build_cashflow_matrix,
    clean_price_from_yield,
    dirty_price_from_yield,
    price_from_spread,
    price_vector,
    pricing_state,
)
from illiquidiq.core.risk import risk_measures, risk_vector
from illiquidiq.core.schedule import coupon_dates
from illiquidiq.core.solver import yield_from_clean_price, yield_vector
from illiquidiq.core.types import BDC, BondSpec, CashFlow, DayCount, NoYieldSolution, PriceResult, RiskResult

__all__ = [
    "BDC",
    "BondSpec",
    "Calendar",
    "CurveBook",
    "CashFlow",
    "CashflowMatrix",
    "DayCount",
    "InterpolatedCurve",
    "NelsonSiegelCurve",
    "NoYieldSolution",
    "PriceResult",
    "PricingState",
    "RiskResult",
    "YieldCurve",
    "accrued_interest",
    "add_months",
    "build_cashflow_matrix",
    "build_cashflows",
    "clean_price_from_yield",
    "coupon_dates",
    "dirty_price_from_yield",
    "price_from_spread",
    "price_vector",
    "pricing_state",
    "remaining_cashflows",
    "risk_measures",
    "risk_vector",
    "year_fraction",
    "yield_from_clean_price",
    "yield_vector",
]
