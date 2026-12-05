"""I/O: orphan references, curve checks, export rounding, determinism of the generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from illiquidiq.config import Config
from illiquidiq.data.generator import generate_market
from illiquidiq.data.io import (
    NoInputRows,
    finite_check,
    load_market,
    validate_market,
    write_market,
    write_parquet,
)
from illiquidiq.utils.hashing import file_sha256


def _raw(market_dir: Path) -> dict[str, pd.DataFrame]:
    return {n: pd.read_parquet(market_dir / f"{n}.parquet") for n in ("issuers", "bonds", "curves", "trades")}


def test_orphans_rejected(market_dir: Path) -> None:
    """EC-09: a trade for an unknown ISIN and a bond for an unknown issuer are ORPHAN_REFERENCE."""
    raw = _raw(market_dir)
    t = raw["trades"].iloc[[0]].copy()
    t["trade_id"], t["isin"] = "TORPHAN", "INE99999999X9"
    raw["trades"] = pd.concat([raw["trades"], t], ignore_index=True)
    b = raw["bonds"].iloc[[0]].copy()
    b["isin"], b["issuer_id"] = "INE8888888X8", "NOBODY"
    raw["bonds"] = pd.concat([raw["bonds"], b], ignore_index=True)
    md = validate_market(raw)
    orphans = md.rejections[md.rejections["code"] == "ORPHAN_REFERENCE"]
    assert set(orphans["key"]) == {"TORPHAN", "INE8888888X8"}


def test_sparse_curve_date_rejected(market_dir: Path) -> None:
    raw = _raw(market_dir)
    d = raw["curves"]["date"].iloc[0]
    keep = raw["curves"][raw["curves"]["date"] != d]
    raw["curves"] = pd.concat([keep, raw["curves"][raw["curves"]["date"] == d].head(3)], ignore_index=True)
    md = validate_market(raw)
    assert (md.rejections["code"] == "RANGE_VIOLATION").sum() == 3
    assert pd.Timestamp(d) not in set(md.curves["date"])


def test_empty_table_raises(market_dir: Path) -> None:
    raw = _raw(market_dir)
    raw["trades"] = raw["trades"].head(0)
    with pytest.raises(NoInputRows, match="NO_INPUT_ROWS"):
        validate_market(raw)


def test_export_rounding_only_at_boundary(tmp_path: Path) -> None:
    """EC-38: prices to 6 dp and spreads to 0.01 bp in write_parquet; inputs untouched."""
    df = pd.DataFrame({"clean_price": [99.1234567891], "spread_bps": [123.456789], "dv01": [0.0123456789]})
    write_parquet(df, tmp_path / "x.parquet")
    back = pd.read_parquet(tmp_path / "x.parquet")
    assert back["clean_price"].iloc[0] == 99.123457
    assert back["spread_bps"].iloc[0] == 123.46
    assert back["dv01"].iloc[0] == 0.0123456789
    assert df["clean_price"].iloc[0] == 99.1234567891


def test_finite_check() -> None:
    finite_check(pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]}))
    with pytest.raises(ValueError, match="non-finite"):
        finite_check(pd.DataFrame({"a": [1.0, np.inf]}))


def test_generator_same_seed_byte_identical(test_cfg: Config, tmp_path: Path) -> None:
    """FR-09: same seed -> byte-identical files; a different seed changes the trades."""
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    write_market(generate_market(test_cfg), a)
    write_market(generate_market(test_cfg), b)
    write_market(generate_market(test_cfg, seed=test_cfg.seed + 1), c)
    for name in ("issuers", "bonds", "curves", "true_spreads", "trades"):
        assert file_sha256(a / f"{name}.parquet") == file_sha256(b / f"{name}.parquet"), name
    assert file_sha256(a / "trades.parquet") != file_sha256(c / "trades.parquet")


def test_generator_reads_its_config(test_cfg: Config) -> None:
    """Generator parameters come from config: scaling spreads scales the true spreads."""
    base = generate_market(test_cfg).true_spreads["spread_bps"].median()
    scaled = generate_market(test_cfg.with_overrides({"generator": {"spread": {"scale": 1.3}}}))
    assert scaled.true_spreads["spread_bps"].median() == pytest.approx(1.3 * base, rel=0.02)


def test_load_market_roundtrip(market_dir: Path) -> None:
    md = load_market(market_dir)
    counts = md.cache["load_counts"]
    for name, c in counts.items():
        assert c["in"] == c["accepted"] + c["rejected"], name
    assert md.true_spreads is not None and "stress_start" in md.cache["meta"]
