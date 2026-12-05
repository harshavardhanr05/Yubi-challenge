"""Input schemas and row validation with reason codes (SRS 5.1, 5.2, FR-10)."""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from enum import StrEnum
from typing import Any, ClassVar

import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from illiquidiq.utils.logging import warn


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


RATINGS: tuple[str, ...] = ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB_AND_BELOW", "NR")
SECTORS: tuple[str, ...] = ("NBFC", "BANK", "PSU", "INFRA", "REALTY", "MANUFACTURING", "POWER", "MFI", "OTHER")
SENIORITIES: tuple[str, ...] = ("SENIOR_SECURED", "SENIOR_UNSECURED", "SUBORDINATED")
BDCS: tuple[str, ...] = ("FOLLOWING", "MOD_FOLLOWING", "PRECEDING", "UNADJUSTED")
DAY_COUNT_ALIASES: dict[str, str] = {
    "ACT365F": "ACT365F", "ACT/365F": "ACT365F", "ACT/365": "ACT365F", "A/365F": "ACT365F", "ACT365": "ACT365F",
    "ACTUAL/365 FIXED": "ACT365F", "ACTACT_ICMA": "ACTACT_ICMA", "ACT/ACT ICMA": "ACTACT_ICMA",
    "ACT/ACT ISMA": "ACTACT_ICMA", "ACTACT_ISDA": "ACTACT_ISDA", "ACT/ACT ISDA": "ACTACT_ISDA", "30_360": "30_360",
    "30/360": "30_360", "30/360 BOND BASIS": "30_360", "BOND BASIS": "30_360", "30E_360": "30E_360",
    "30E/360": "30E_360", "EUROBOND BASIS": "30E_360",
}
RATING_ALIASES: dict[str, str] = {r: r for r in RATINGS} | {
    "BB+": "BB_AND_BELOW", "BB": "BB_AND_BELOW", "BB-": "BB_AND_BELOW", "B": "BB_AND_BELOW", "C": "BB_AND_BELOW",
    "D": "BB_AND_BELOW", "UNRATED": "NR",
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
            return float(s)
        except ValueError as exc:
            raise _fail(RejectCode.SCHEMA_BAD_TYPE, f"not a number: {v!r}") from exc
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


class _Row(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    KEY: ClassVar[str | None] = None
    TABLE: ClassVar[str] = ""


class IssuerRow(_Row):
    KEY: ClassVar[str | None] = "issuer_id"
    TABLE: ClassVar[str] = "issuers"
    issuer_id: str
    sector: str
    rating_history: list[dict[str, Any]]

    @field_validator("sector", mode="before")
    @classmethod
    def _sector(cls, v: Any) -> str:
        return enum_value(v, SECTORS, "sector")

    @field_validator("rating_history", mode="before")
    @classmethod
    def _ratings(cls, v: Any) -> list[dict[str, Any]]:
        items = parse_json_list(v)
        if not items:
            raise _fail(RejectCode.SCHEMA_MISSING_FIELD, "rating_history is empty")
        out = [{"date": parse_date(i.get("date")), "rating": enum_value(i.get("rating"), RATING_ALIASES, "rating")}
               for i in items]
        out.sort(key=lambda x: x["date"])
        return [{"date": i["date"].isoformat(), "rating": i["rating"]} for i in out]


class BondRow(_Row):
    KEY: ClassVar[str | None] = "isin"
    TABLE: ClassVar[str] = "bonds"
    isin: str
    issuer_id: str
    issue_date: date
    maturity_date: date
    first_coupon_date: date | None = None
    coupon_rate: float
    coupon_freq: int
    day_count: str
    bdc: str = "FOLLOWING"
    face_value: float = 100.0
    issue_size_cr: float
    amortization: list[dict[str, Any]] = []
    step_schedule: list[dict[str, Any]] = []
    seniority: str = "SENIOR_UNSECURED"
    has_call: bool = False
    has_put: bool = False
    record_days: int = 0

    @model_validator(mode="before")
    @classmethod
    def _scope(cls, data: Any) -> Any:
        if isinstance(data, dict) and (_truthy(data.get("is_perpetual")) or _truthy(data.get("is_floating"))):
            raise _fail(RejectCode.OUT_OF_SCOPE_INSTRUMENT, "perpetual or floating-rate bond")
        return data

    _dates = field_validator("issue_date", "maturity_date", "first_coupon_date", mode="before")(
        classmethod(lambda cls, v: None if v is None else parse_date(v)))
    _floats = field_validator("coupon_rate", "face_value", "issue_size_cr", "coupon_freq", mode="before")(
        classmethod(lambda cls, v: parse_float(v)))

    @field_validator("isin")
    @classmethod
    def _isin(cls, v: str) -> str:
        if not ISIN_RE.match(v):
            raise _fail(RejectCode.SCHEMA_BAD_TYPE, f"malformed ISIN {v!r}")
        return v

    @field_validator("day_count", mode="before")
    @classmethod
    def _dc(cls, v: Any) -> str:
        return enum_value(v, DAY_COUNT_ALIASES, "day count")

    @field_validator("bdc", mode="before")
    @classmethod
    def _bdc(cls, v: Any) -> str:
        return enum_value(v, BDCS, "business-day convention")

    @field_validator("seniority", mode="before")
    @classmethod
    def _sen(cls, v: Any) -> str:
        return enum_value(v, SENIORITIES, "seniority")

    @field_validator("amortization", "step_schedule", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[dict[str, Any]]:
        return parse_json_list(v)

    @model_validator(mode="after")
    def _rules(self) -> BondRow:
        if not 0.0 <= self.coupon_rate <= 30.0:
            raise _fail(RejectCode.RANGE_VIOLATION, f"coupon_rate {self.coupon_rate} outside [0, 30]")
        if self.coupon_freq not in (0, 1, 2, 4, 12):
            raise _fail(RejectCode.RANGE_VIOLATION, f"coupon_freq {self.coupon_freq} not in 0/1/2/4/12")
        if self.coupon_freq == 0 and self.coupon_rate > 0:
            raise _fail(RejectCode.RANGE_VIOLATION, "zero-coupon bond with a positive coupon")
        if self.face_value <= 0 or self.issue_size_cr <= 0 or self.record_days < 0:
            raise _fail(RejectCode.RANGE_VIOLATION, "face_value, issue_size_cr must be > 0")
        if self.maturity_date <= self.issue_date:
            raise _fail(RejectCode.BAD_DATES, "maturity on or before issue")
        if (self.maturity_date - self.issue_date).days > 50 * 366:
            raise _fail(RejectCode.BAD_DATES, "maturity more than 50 years after issue")
        fc = self.first_coupon_date
        if fc is not None and not self.issue_date < fc <= self.maturity_date:
            raise _fail(RejectCode.BAD_DATES, "first coupon outside (issue, maturity]")
        if self.amortization:
            total = sum(float(parse_float(a.get("pct_of_face", 0))) for a in self.amortization)
            if abs(total - 100.0) > 0.01:
                raise _fail(RejectCode.AMORTIZATION_SUM, f"redemptions sum to {total}")
            for a in self.amortization:
                if not self.issue_date < parse_date(a.get("date")) <= self.maturity_date:
                    raise _fail(RejectCode.BAD_DATES, "amortisation date outside (issue, maturity]")
        for s in self.step_schedule:
            parse_date(s.get("from_date"))
            if not 0.0 <= float(parse_float(s.get("coupon_rate"))) <= 30.0:
                raise _fail(RejectCode.RANGE_VIOLATION, "step coupon outside [0, 30]")
        return self


class CurveRow(_Row):
    TABLE: ClassVar[str] = "curves"
    date: date
    tenor_years: float
    yield_pct: float

    _d = field_validator("date", mode="before")(classmethod(lambda cls, v: parse_date(v)))
    _f = field_validator("tenor_years", "yield_pct", mode="before")(classmethod(lambda cls, v: parse_float(v)))

    @model_validator(mode="after")
    def _rules(self) -> CurveRow:
        if self.tenor_years <= 0 or not -5.0 <= self.yield_pct <= 30.0:
            raise _fail(RejectCode.RANGE_VIOLATION, "tenor must be > 0 and yield in [-5, 30]")
        return self


class TradeRow(_Row):
    KEY: ClassVar[str | None] = "trade_id"
    TABLE: ClassVar[str] = "trades"
    trade_id: str
    isin: str
    trade_date: date
    settle_date: date
    clean_price: float
    yield_pct: float | None = None
    quantity_cr: float

    _d = field_validator("trade_date", "settle_date", mode="before")(classmethod(lambda cls, v: parse_date(v)))
    _f = field_validator("clean_price", "quantity_cr", "yield_pct", mode="before")(
        classmethod(lambda cls, v: None if v is None else parse_float(v)))

    @model_validator(mode="after")
    def _rules(self) -> TradeRow:
        if self.settle_date < self.trade_date:
            raise _fail(RejectCode.BAD_DATES, "settlement before trade date")
        if not 0.0 < self.clean_price <= 300.0 or self.quantity_cr <= 0:
            raise _fail(RejectCode.RANGE_VIOLATION, "clean_price outside (0, 300] or quantity <= 0")
        return self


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


def _code_from(err: ValidationError) -> tuple[RejectCode, str]:
    first = err.errors()[0]
    msg = str(first.get("msg", ""))
    for code in RejectCode:
        if code.value in msg:
            return code, msg.split(f"{code.value}: ", 1)[-1]
    loc = ".".join(str(x) for x in first.get("loc", ()))
    if first.get("type") == "missing":
        return RejectCode.SCHEMA_MISSING_FIELD, f"{loc} is required"
    return RejectCode.SCHEMA_BAD_TYPE, f"{loc}: {msg}"


def validate_table(df: pd.DataFrame, model: type[_Row]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate every row. Returns ``(accepted, rejected)``; rows_in = accepted + rejected."""
    extra = sorted(set(df.columns) - set(model.model_fields) - {"is_perpetual", "is_floating"})
    if extra:
        warn("validate", "extra_columns_ignored", table=model.TABLE, columns=extra)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, rec in enumerate(df.to_dict(orient="records")):
        clean = {k: v for k, v in rec.items() if not _is_missing(v)}
        key = str(clean.get(model.KEY, "")) if model.KEY else ""
        try:
            row = model.model_validate(clean)
        except ValidationError as err:
            code, detail = _code_from(err)
            rejected.append({"table": model.TABLE, "row": i, "key": key, "code": code.value, "detail": detail})
            continue
        if model.KEY:
            if key in seen:
                rejected.append({"table": model.TABLE, "row": i, "key": key, "code": RejectCode.DUPLICATE_KEY.value,
                                 "detail": f"repeated {model.KEY}"})
                continue
            seen.add(key)
        accepted.append(row.model_dump())
    acc = pd.DataFrame(accepted, columns=list(model.model_fields))
    rej = pd.DataFrame(rejected, columns=["table", "row", "key", "code", "detail"])
    assert len(acc) + len(rej) == len(df), "accounting identity violated"
    return acc, rej
