"""Duration, convexity and DV01 (FR-06, SRS 7.3), scalar and vectorised.

With t_k = e_k / f (e_k the discount exponent in periods):
  D_mac = sum(t_k PV_k) / P,  D_mod = D_mac / (1 + y/f),
  C = sum(PV_k t_k (t_k + 1/f)) / (P (1 + y/f)^2),  DV01 = D_mod * P * 1e-4.
P is the dirty price, so these are exact derivatives of the pricing function.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
from numpy.typing import NDArray

from illiquidiq.core.pricing import CashflowMatrix, pricing_state
from illiquidiq.core.types import BondSpec, CashFlow, RiskResult

FloatArray = NDArray[np.float64]


def risk_measures(spec: BondSpec, cfs: Sequence[CashFlow], settle: date, y: float) -> RiskResult:
    state = pricing_state(spec, cfs, settle)
    f = float(state.freq)
    base = 1.0 + y / f
    if base <= 0:
        raise ValueError(f"yield {y} outside domain")
    pv = state.amounts * base ** (-state.exponents)
    p = float(pv.sum())
    if p <= 0:
        raise ValueError("risk undefined for a non-positive price")
    t = state.exponents / f
    mac = float((t * pv).sum() / p)
    mod = mac / base
    conv = float((pv * t * (t + 1.0 / f)).sum() / (p * base**2))
    return RiskResult(macaulay=mac, modified=mod, convexity=conv, dv01=mod * p * 1e-4)


def risk_vector(cfm: CashflowMatrix, y: FloatArray) -> dict[str, FloatArray]:
    """Vectorised risk for every bond in ``cfm`` at yields ``y`` (n,)."""
    f = cfm.freq
    base = 1.0 + np.asarray(y, dtype=np.float64) / f
    pv = cfm.amounts * base[:, None] ** (-cfm.exponents)
    p = pv.sum(axis=1)
    t = cfm.exponents / f[:, None]
    mac = (t * pv).sum(axis=1) / p
    mod = mac / base
    conv = (pv * t * (t + 1.0 / f[:, None])).sum(axis=1) / (p * base**2)
    return {"macaulay": mac, "modified": mod, "convexity": conv, "dv01": mod * p * 1e-4, "dirty": p}
