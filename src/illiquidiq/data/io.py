"""Reading and writing market files with validation and accounting (FR-10, EC-01, EC-12)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from illiquidiq.data.market import MarketData
from illiquidiq.data.schema import BondRow, CurveRow, IssuerRow, RejectCode, TradeRow, validate_table
from illiquidiq.utils.logging import log_event, warn

TABLES = ("issuers", "bonds", "curves", "trades")
DATE_COLS = {
    "bonds": ("issue_date", "maturity_date", "first_coupon_date"),
    "curves": ("date",),
    "trades": ("trade_date", "settle_date"),
    "true_spreads": ("date",),
}
PRICE_PREFIXES = ("clean", "dirty", "accrued")
SPREAD_PREFIXES = ("spread",)


class NoInputRows(RuntimeError):
    """A required input table is empty (EC-01); the CLI maps this to exit code 2."""


def _round_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """Prices to 6 dp and spreads to 0.01 bp, only at the export boundary (NFR-07, EC-38)."""
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_float_dtype(out[c]):
            continue
        if c.startswith(PRICE_PREFIXES):
            out[c] = out[c].round(6)
        elif c.startswith(SPREAD_PREFIXES):
            out[c] = out[c].round(2)
    return out


def write_parquet(
    df: pd.DataFrame, path: Path, *, sort_by: list[str] | None = None, round_values: bool = True
) -> None:
    """Deterministic Parquet: stable column order, sorted rows, no index, fixed writer options."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = _round_for_export(df) if round_values else df
    if sort_by:
        out = out.sort_values(sort_by, kind="stable")
    table = pa.Table.from_pandas(out.reset_index(drop=True), preserve_index=False)
    table = table.replace_schema_metadata(None)
    pq.write_table(table, path, compression="zstd", use_dictionary=True, write_statistics=False)


def _read_table(base: Path, name: str) -> pd.DataFrame:
    for ext, reader in ((".parquet", pd.read_parquet), (".csv", lambda p: pd.read_csv(p, dtype=str))):
        p = base / f"{name}{ext}"
        if p.exists():
            return reader(p)  # type: ignore[no-any-return]
    raise FileNotFoundError(f"missing input table {name}(.parquet|.csv) in {base}")


def _to_datetime(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df


def _reject(
    df: pd.DataFrame, mask: pd.Series, table: str, key: str, code: RejectCode, detail: str
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "table": table,
            "row": df.index[mask],
            "key": df.loc[mask, key].astype(str) if key else "",
            "code": code.value,
            "detail": detail,
        }
    )


def _check_curves(curves: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """At least 4 tenors per date, strictly increasing (whole date rejected otherwise)."""
    counts = curves.groupby("date")["tenor_years"].agg(["count", "nunique"])
    bad_dates = counts.index[(counts["count"] < 4) | (counts["count"] != counts["nunique"])]
    mask = curves["date"].isin(bad_dates)
    rej = pd.DataFrame(
        {
            "table": "curves",
            "row": curves.index[mask],
            "key": curves.loc[mask, "date"].astype(str),
            "code": RejectCode.RANGE_VIOLATION.value,
            "detail": "fewer than 4 distinct tenors on date",
        }
    )
    return curves[~mask], rej


def validate_market(raw: dict[str, pd.DataFrame], holidays: tuple[date, ...] = ()) -> MarketData:
    for name in TABLES:
        if raw[name] is None or len(raw[name]) == 0:
            raise NoInputRows(f"NO_INPUT_ROWS: table '{name}' has zero rows")
    issuers, r_iss = validate_table(raw["issuers"], IssuerRow)
    bonds, r_bonds = validate_table(raw["bonds"], BondRow)
    curves, r_curves = validate_table(raw["curves"], CurveRow)
    trades, r_trades = validate_table(raw["trades"], TradeRow)
    orphan_b = ~bonds["issuer_id"].isin(issuers["issuer_id"])
    r_orphan_b = _reject(bonds, orphan_b, "bonds", "isin", RejectCode.ORPHAN_REFERENCE, "issuer not found")
    bonds = bonds[~orphan_b]
    orphan_t = ~trades["isin"].isin(bonds["isin"])
    r_orphan_t = _reject(
        trades, orphan_t, "trades", "trade_id", RejectCode.ORPHAN_REFERENCE, "isin not found"
    )
    trades = trades[~orphan_t]
    curves = _to_datetime(curves, DATE_COLS["curves"])
    curves, r_curve_dates = _check_curves(curves)
    parts = [r for r in (r_iss, r_bonds, r_orphan_b, r_curves, r_curve_dates, r_trades, r_orphan_t) if len(r)]
    rejections = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["table", "row", "key", "code", "detail"])
    )
    counts: dict[str, Any] = {}
    for name, acc in (("issuers", issuers), ("bonds", bonds), ("curves", curves), ("trades", trades)):
        n_rej = int((rejections["table"] == name).sum()) if len(rejections) else 0
        assert len(acc) + n_rej == len(raw[name]), f"accounting identity violated for {name}"
        counts[name] = {"in": len(raw[name]), "accepted": len(acc), "rejected": n_rej}
    log_event("load", "validated", counts=counts)
    if len(rejections):
        warn("load", "rows_rejected", by_code=rejections["code"].value_counts().to_dict())
    for name, acc in (("issuers", issuers), ("bonds", bonds), ("curves", curves), ("trades", trades)):
        if len(acc) == 0:
            raise NoInputRows(f"NO_INPUT_ROWS: no valid rows left in '{name}'")
    md = MarketData(
        issuers=issuers.reset_index(drop=True),
        bonds=_to_datetime(bonds.reset_index(drop=True), DATE_COLS["bonds"]),
        curves=curves.sort_values(["date", "tenor_years"]).reset_index(drop=True),
        trades=_to_datetime(trades.reset_index(drop=True), DATE_COLS["trades"]),
        rejections=rejections.reset_index(drop=True),
        holidays=holidays,
    )
    md.cache["load_counts"] = counts
    return md


def load_market(path: Path, holidays: tuple[date, ...] = ()) -> MarketData:
    """Read the four input tables (Parquet or CSV) from ``path``, validate, and account for rows."""
    path = Path(path)
    raw = {name: _read_table(path, name) for name in TABLES}
    md = validate_market(raw, holidays)
    ts = path / "true_spreads.parquet"
    if ts.exists():
        md.true_spreads = _to_datetime(pd.read_parquet(ts), DATE_COLS["true_spreads"])
    meta = path / "meta.json"
    md.cache["meta"] = json.loads(meta.read_text()) if meta.exists() else {}
    return md


def write_market(gm: Any, out: Path) -> dict[str, str]:
    """Write a GeneratedMarket's tables as Parquet plus ``meta.json``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keys = {
        "issuers": ["issuer_id"],
        "bonds": ["isin"],
        "curves": ["date", "tenor_years"],
        "true_spreads": ["isin", "date"],
        "trades": ["trade_id"],
    }
    paths = {}
    for name, sort in keys.items():
        df = getattr(gm, name).copy()
        df.attrs = {}
        for c in DATE_COLS.get(name, ()):
            if c in df.columns and df[c].notna().any():
                df[c] = pd.to_datetime(df[c]).astype("datetime64[ms]")
        p = out / f"{name}.parquet"
        write_parquet(df, p, sort_by=sort, round_values=False)
        paths[name] = str(p)
    (out / "meta.json").write_text(json.dumps(gm.meta, indent=2, sort_keys=True) + "\n")
    return paths


def finite_check(df: pd.DataFrame) -> None:
    """INV-17: no NaN/inf in numeric output columns."""
    num = df.select_dtypes(include=[np.number])
    bad = [c for c in num.columns if not np.all(np.isfinite(num[c].to_numpy(dtype=float)))]
    if bad:
        raise ValueError(f"non-finite values in output columns: {bad}")
