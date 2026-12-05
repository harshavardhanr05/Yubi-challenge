"""Confidence grade A-D from relative 90% interval width and flags (SRS 5.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from illiquidiq.engine.flags import EVIDENCE_FLAGS, HARD_D_FLAGS


def grade(
    width90: np.ndarray,
    rating_band: np.ndarray,
    flags: pd.Series,
    ref_widths: dict[str, float],
    *,
    a_max: float = 0.75,
    b_max: float = 1.25,
    c_max: float = 2.0,
) -> np.ndarray:
    """A <= a_max x band median width and no evidence flags; B <= b_max; C <= c_max; else D.
    Any of OOD_FEATURE, INTERVAL_CAPPED, DISTRESSED forces D."""
    ref = np.array(
        [ref_widths.get(str(b), ref_widths.get("__all__", np.nan)) for b in rating_band], dtype=float
    )
    ratio = np.asarray(width90, dtype=float) / ref
    evidence = np.array([any(f in EVIDENCE_FLAGS for f in fl) for fl in flags], dtype=bool)
    hard = np.array([any(f in HARD_D_FLAGS for f in fl) for fl in flags], dtype=bool)
    out = np.where(ratio <= a_max, "A", np.where(ratio <= b_max, "B", np.where(ratio <= c_max, "C", "D")))
    out = np.where((out == "A") & evidence, "B", out)
    out = np.where(hard | ~np.isfinite(ratio), "D", out)
    return out.astype(object)
