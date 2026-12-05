"""Configuration loading. YAML files may ``extends:`` a base file; sections merge deeply."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from illiquidiq.utils.hashing import config_hash

SECTIONS = ("generator", "split", "features", "model", "conformal", "flags", "grading", "runtime")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config {path} must be a mapping")
    parent = raw.pop("extends", None)
    if parent:
        return deep_merge(_read((path.parent / parent).resolve()), raw)
    return raw


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]
    source: str = ""
    hash: str = field(default="")

    def __post_init__(self) -> None:
        missing = [s for s in ("seed", *SECTIONS) if s not in self.raw]
        if missing:
            raise ValueError(f"config is missing sections: {missing}")
        object.__setattr__(self, "hash", config_hash(self.raw))

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    def __getattr__(self, name: str) -> dict[str, Any]:
        if name in SECTIONS:
            section: dict[str, Any] = self.raw[name]
            return section
        raise AttributeError(name)

    def with_overrides(self, overrides: dict[str, Any]) -> Config:
        return Config(deep_merge(self.raw, overrides), source=self.source)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    p = Path(path)
    raw = _read(p)
    if overrides:
        raw = deep_merge(raw, overrides)
    return Config(raw, source=str(p))
