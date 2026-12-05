"""Offline bond explorer embedded in report.html (SUBMISSION section 3, FR-19, FR-21).

Covers: column alignment, null handling, flag indexing, grade/flag explanations for every
FLAG_ORDER entry, script-safe JSON embedding, determinism and a JavaScript syntax check.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from illiquidiq.engine.flags import FLAG_ORDER
from illiquidiq.eval import explorer
from illiquidiq.eval.explorer_assets import JS


def _fake_result(isins: list[str]) -> SimpleNamespace:
    dates = pd.to_datetime(["2025-01-01", "2025-01-06", "2025-01-13"]).astype("datetime64[ns]")
    rec = []
    for i, isin in enumerate(isins):
        for j, d in enumerate(dates):
            rec.append(
                {
                    "isin": isin,
                    "as_of": d,
                    "spread_bps": 100.0 + i + j,
                    "spread_lo_80": 90.0,
                    "spread_hi_80": 110.0,
                    "spread_lo_90": 80.0,
                    "spread_hi_90": 120.0,
                    "spread_lo_95": 70.0,
                    "spread_hi_95": 130.0,
                    "clean_price": 99.0,
                    "clean_lo_80": 98.0,
                    "clean_hi_80": 100.0,
                    "clean_lo_90": 97.0,
                    "clean_hi_90": 101.0,
                    "clean_lo_95": 96.0,
                    "clean_hi_95": 102.0,
                    "yield_pct": 8.0,
                    "mod_duration": 3.0,
                    "dv01": 0.03,
                    "n_comparables": 7.0,
                    "days_since_last_trade": -1.0 if j == 0 else 4.0,
                    "grade": "ABCD"[j],
                    "flags": ["NO_OWN_HISTORY", "GROUP_FALLBACK"] if j == 0 else [],
                }
            )
    val = pd.DataFrame(rec)
    rows = val[["isin", "as_of"]].assign(
        y_true=np.where(val["as_of"] == dates[1], np.nan, 101.0),
        y_trade=np.where(val["as_of"] == dates[2], 99.5, np.nan),
        true_clean_price=99.1,
        rating_band="AA",
        liquidity_tier="LIQUID",
        sector_name="INFRA",
    )
    meta = {"stress_start": dates[1], "stress_end": dates[2]}
    return SimpleNamespace(valuations=val, rows=rows, meta=meta)


def test_payload_columns_aligned_and_nulls() -> None:
    p = explorer.build_payload(_fake_result(["INE0000000A1", "INE0000000B2"]))  # type: ignore[arg-type]
    assert sorted(p["bonds"]) == ["INE0000000A1", "INE0000000B2"]
    assert p["dates"] == ["2025-01-01", "2025-01-06", "2025-01-13"]
    assert p["stress"] == ["2025-01-06", "2025-01-13"]
    b = p["bonds"]["INE0000000A1"]
    n = len(b["d"])
    assert n == 3
    for k, col in b.items():
        if k in {"r", "x", "l"}:
            continue
        assert len(col) == n, k
    assert b["t"] == [101.0, None, 101.0]  # missing true spread becomes null, not NaN
    assert b["y"] == [None, None, 99.5]
    assert b["g"] == ["A", "B", "C"]
    assert (b["r"], b["x"], b["l"]) == ("AA", "INFRA", "LIQUID")
    assert all(0 <= i < len(p["dates"]) for i in b["d"])


def test_flag_indices_resolve_to_names() -> None:
    p = explorer.build_payload(_fake_result(["INE0000000A1"]))  # type: ignore[arg-type]
    names = [p["flags"][j][0] for j in p["bonds"]["INE0000000A1"]["f"][0]]
    assert sorted(names) == ["GROUP_FALLBACK", "NO_OWN_HISTORY"]
    assert p["bonds"]["INE0000000A1"]["f"][1] == []


def test_every_flag_and_grade_has_an_explanation() -> None:
    """FR-19: each flag the engine can raise is explained to the user, in engine order."""
    assert [f for f, _ in explorer.build_payload(_fake_result(["INE0000000A1"]))["flags"]] == list(FLAG_ORDER)  # type: ignore[arg-type]
    assert set(explorer.FLAG_TEXT) == set(FLAG_ORDER)
    assert all(t.strip() for t in explorer.FLAG_TEXT.values())
    assert set(explorer.GRADE_TEXT) == set("ABCD")


def test_embedding_is_script_safe_and_round_trips() -> None:
    payload = explorer.build_payload(_fake_result(["INE0000000A1"]))  # type: ignore[arg-type]
    payload["bonds"]["</script><img src=x onerror=alert(1)>"] = payload["bonds"]["INE0000000A1"]
    _, body = explorer.explorer_html(payload)
    data = re.search(r'id="xp-data">(.*?)</script>', body, re.S)
    assert data is not None
    assert "<" not in data.group(1) and ">" not in data.group(1)
    assert json.loads(data.group(1)) == payload


def test_explorer_html_is_deterministic() -> None:
    p = explorer.build_payload(_fake_result(["INE0000000A1", "INE0000000B2"]))  # type: ignore[arg-type]
    assert explorer.explorer_html(p) == explorer.explorer_html(p)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_parses(tmp_path) -> None:  # type: ignore[no-untyped-def]
    f = tmp_path / "explorer.js"
    f.write_text(JS, encoding="utf-8")
    r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
