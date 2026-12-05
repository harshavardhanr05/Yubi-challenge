"""FastAPI app: ``POST /value`` returns SRS 5.3 valuation rows (FR-24).

    ILLIQUIDIQ_CONFIG=configs/fast.yaml ILLIQUIDIQ_DATA=out/data ILLIQUIDIQ_MODEL=out/models \
        uv run --group api uvicorn illiquidiq.api.app:app
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from illiquidiq.config import load_config
from illiquidiq.data.io import load_market
from illiquidiq.engine.valuator import Valuator
from illiquidiq.models.registry import load_bundle
from illiquidiq.pipeline import holidays

app = FastAPI(title="IlliquidIQ", version="1.0.0")


class ValueRequest(BaseModel):
    isins: list[str] = Field(min_length=1, max_length=10_000)
    as_of: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class ValueResponse(BaseModel):
    valuations: list[dict[str, Any]]
    rejections: list[dict[str, Any]]


@lru_cache(maxsize=1)
def _engine() -> tuple[Any, Any]:
    cfg = load_config(os.environ.get("ILLIQUIDIQ_CONFIG", "configs/fast.yaml"))
    market = load_market(Path(os.environ.get("ILLIQUIDIQ_DATA", "out/data")), holidays(cfg))
    bundle = load_bundle(Path(os.environ.get("ILLIQUIDIQ_MODEL", "out/models")), cfg_hash=cfg.hash)
    return Valuator(bundle, cfg), market


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    return out.to_dict(orient="records")  # type: ignore[return-value]


@app.post("/value", response_model=ValueResponse)
def value(req: ValueRequest) -> ValueResponse:
    valuator, market = _engine()
    grid = pd.DataFrame({"isin": req.isins, "as_of": pd.Timestamp(req.as_of)})
    try:
        res = valuator.value(market, grid)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=f"no market data for {req.as_of}: {exc}") from exc
    return ValueResponse(valuations=_records(res.valuations), rejections=_records(res.rejections))
