"""FR-24 contract test for POST /value (skipped when the api group is not installed)."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.conftest import Pipeline

fastapi = pytest.importorskip("fastapi", reason="api dependency group not installed")
from fastapi.testclient import TestClient  # noqa: E402

from illiquidiq.api import app as api  # noqa: E402
from illiquidiq.engine.valuator import Valuator  # noqa: E402


def test_value_contract(tiny_pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api, "_engine", lambda: (Valuator(tiny_pipeline.bundle, tiny_pipeline.cfg), tiny_pipeline.market)
    )
    md = tiny_pipeline.market
    as_of = pd.Timestamp(md.curves["date"].iloc[-1]).date().isoformat()
    client = TestClient(api.app)
    res = client.post(
        "/value", json={"isins": list(md.bonds["isin"].head(5)) + ["INE0000ZZZZ0"], "as_of": as_of}
    )
    assert res.status_code == 200
    body = res.json()
    rows = body["valuations"]
    assert rows and {"isin", "spread_bps", "spread_lo_90", "clean_price", "grade", "flags"} <= set(rows[0])
    assert any(r["code"] == "ORPHAN_REFERENCE" for r in body["rejections"])
    assert client.post("/value", json={"isins": [], "as_of": as_of}).status_code == 422
    assert client.post("/value", json={"isins": ["X"], "as_of": "31-12-2025"}).status_code == 422
