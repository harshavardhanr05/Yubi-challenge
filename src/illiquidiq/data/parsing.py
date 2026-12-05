"""Reject codes, enumerations and tolerant value parsers used by the input schemas."""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from enum import StrEnum
from typing import Any

import pandas as pd


class RejectCode(StrEnum):
    SCHEMA_MISSING_FIELD = "SCHEMA_MISSING_FIELD"
    SCHEMA_BAD_TYPE = "SCHEMA_BAD_TYPE"
    DUPLICATE_KEY = "DUPLICATE_KEY"
    BAD_DATES = "BAD_DATES"
    RANGE_VIOLATION = "RANGE_VIOLATION"
    UNKNOWN_ENUM = "UNKNOWN_ENUM"
    ORPHAN_REFERENCE = "ORPHAN_REFERENCE"
    AMORTIZATION_SUM = "AMORTIZATION_SUM"
    OUT_OF_SCOPE_INSTRUMENT = "OUT_OF_SCOPE_INSTRUMENT"
    MATURED = "MATURED"
    NOT_YET_ISSUED = "NOT_YET_ISSUED"
    PRICE_YIELD_MISMATCH = "PRICE_YIELD_MISMATCH"


RATINGS: tuple[str, ...] = (
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BBB-",
    "BB_AND_BELOW",
    "NR",
)
SECTORS: tuple[str, ...] = (
    "NBFC",
    "BANK",
    "PSU",
    "INFRA",
    "REALTY",
    "MANUFACTURING",
    "POWER",
    "MFI",
    "OTHER",
)
SENIORITIES: tuple[str, ...] = ("SENIOR_SECURED", "SENIOR_UNSECURED", "SUBORDINATED")
BDCS: tuple[str, ...] = ("FOLLOWING", "MOD_FOLLOWING", "PRECEDING", "UNADJUSTED")
DAY_COUNT_ALIASES: dict[str, str] = {
    "ACT365F": "ACT365F",
    "ACT/365F": "ACT365F",
    "ACT/365": "ACT365F",
    "A/365F": "ACT365F",
    "ACT365": "ACT365F",
    "ACTUAL/365 FIXED": "ACT365F",
    "ACTACT_ICMA": "ACTACT_ICMA",
    "ACT/ACT ICMA": "ACTACT_ICMA",
    "ACT/ACT ISMA": "ACTACT_ICMA",
    "ACTACT_ISDA": "ACTACT_ISDA",
    "ACT/ACT ISDA": "ACTACT_ISDA",
    "30_360": "30_360",
    "30/360": "30_360",
    "30/360 BOND BASIS": "30_360",
    "BOND BASIS": "30_360",
    "30E_360": "30E_360",
    "30E/360": "30E_360",
    "EUROBOND BASIS": "30E_360",
}
RATING_ALIASES: dict[str, str] = {r: r for r in RATINGS} | {
    "BB+": "BB_AND_BELOW",
    "BB": "BB_AND_BELOW",
    "BB-": "BB_AND_BELOW",
    "B": "BB_AND_BELOW",
    "C": "BB_AND_BELOW",
    "D": "BB_AND_BELOW",
    "UNRATED": "NR",
}
ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
_DMY_RE = re.compile(r"^(\d{2})-(\d{2})-(\d{4})$")
_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SCHEMA_VERSION = "1"


def _fail(code: RejectCode, detail: str) -> ValueError:
    return ValueError(f"{code.value}: {detail}")


def parse_float(v: Any) -> Any:
    """Accept numbers and numeric strings with thousands separators (EC-07)."""
    if isinstance(v, str):
        s = v.strip().replace(",", "")
        try:
            v = float(s)
        except ValueError as exc:
            raise _fail(RejectCode.SCHEMA_BAD_TYPE, f"not a number: {v!r}") from exc
    if isinstance(v, int | float) and not isinstance(v, bool) and not math.isfinite(v):
        raise _fail(RejectCode.SCHEMA_BAD_TYPE, f"non-finite number: {v!r}")  # NaN/inf never reach the maths
    return v


def parse_date(v: Any) -> Any:
    """ISO ``YYYY-MM-DD`` or ``DD-MM-YYYY`` only; anything else is rejected (EC-08)."""
    if isinstance(v, datetime | pd.Timestamp):
        return v.date()
    if isinstance(v, date):
        return v
    if isinstance(v, str):
        s = v.strip()
        try:
            if _ISO_RE.match(s):
                return date.fromisoformat(s)
            m = _DMY_RE.match(s)
            if m:
                return date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError as exc:
            raise _fail(RejectCode.SCHEMA_BAD_TYPE, f"invalid date {v!r}") from exc
        raise _fail(RejectCode.SCHEMA_BAD_TYPE, f"ambiguous or unsupported date format {v!r}")
    raise _fail(RejectCode.SCHEMA_BAD_TYPE, f"not a date: {v!r}")


def enum_value(v: Any, allowed: tuple[str, ...] | dict[str, str], what: str) -> str:
    key = str(v).strip().upper()
    if isinstance(allowed, dict):
        if key in allowed:
            return allowed[key]
    elif key in allowed:
        return key
    raise _fail(RejectCode.UNKNOWN_ENUM, f"unknown {what} {v!r}")


def parse_json_list(v: Any) -> list[dict[str, Any]]:
    if v is None:
        return []
    if isinstance(v, str):
        if not v.strip():
            return []
        try:
            v = json.loads(v)
        except json.JSONDecodeError as exc:
            raise _fail(RejectCode.SCHEMA_BAD_TYPE, "invalid JSON list") from exc
    if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
        raise _fail(RejectCode.SCHEMA_BAD_TYPE, "expected a list of objects")
    return v


def _truthy(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y")
    return bool(v) and not (isinstance(v, float) and math.isnan(v))


def _is_missing(v: Any) -> bool:
    if v is None or v is pd.NaT:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and not v.strip()
