"""NFR-04: generator parameters are read only by the generator; no spread tables elsewhere."""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "illiquidiq"
GENERATOR_FILES = {"generator.py", "generator_market.py", "generator_dynamics.py"}
BANNED = re.compile(
    r"\.generator\b|level_bps|sector_premium_bps|seniority_bps|issuer_sigma|outlier_bps|jump_bps"
)


def test_only_generator_reads_generator_config() -> None:
    offenders = []
    for path in SRC.rglob("*.py"):
        if path.name in GENERATOR_FILES or path.parent.name == "data" and path.name == "generator.py":
            continue
        text = path.read_text(encoding="utf-8")
        if path.name == "pipeline.py":
            text = text.replace("from illiquidiq.data.generator import", "")
        for i, line in enumerate(text.splitlines(), 1):
            if BANNED.search(line):
                offenders.append(f"{path.relative_to(SRC)}:{i}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_no_numeric_spread_tables_in_models_engine_features() -> None:
    table = re.compile(r"\{\s*[\"'](AAA|AA\+?|BBB)[\"']\s*:\s*-?\d")
    for pkg in ("models", "engine", "features"):
        for path in (SRC / pkg).rglob("*.py"):
            assert not table.search(path.read_text(encoding="utf-8")), path
