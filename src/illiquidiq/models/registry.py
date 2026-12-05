"""Model bundle persistence with a manifest that guards against mismatches (EC-56)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib

from illiquidiq import __version__
from illiquidiq.data.schema import SCHEMA_VERSION
from illiquidiq.utils.hashing import file_sha256

BUNDLE_FILE = "bundle.joblib"
MANIFEST_FILE = "manifest.json"


class BundleMismatch(RuntimeError):
    """The saved bundle does not match the current feature list, schema or config."""


@dataclass
class ModelBundle:
    models: dict[str, Any]
    calibrators: dict[str, Any]
    feature_list: list[str]
    cfg_hash: str
    extra: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @property
    def version(self) -> str:
        return f"illiquidiq-{__version__}+{self.cfg_hash}"


def save_bundle(
    path: Path,
    models: dict[str, Any],
    calibrators: dict[str, Any],
    feature_list: list[str],
    cfg_hash: str,
    extra: dict[str, Any] | None = None,
) -> ModelBundle:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    bundle = ModelBundle(models, calibrators, list(feature_list), cfg_hash, dict(extra or {}))
    joblib.dump(bundle, path / BUNDLE_FILE, compress=3)
    manifest = {
        "version": bundle.version,
        "cfg_hash": cfg_hash,
        "schema_version": SCHEMA_VERSION,
        "feature_list": list(feature_list),
        "sha256": file_sha256(path / BUNDLE_FILE),
    }
    (path / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return bundle


def load_bundle(
    path: Path, *, feature_list: list[str] | None = None, cfg_hash: str | None = None
) -> ModelBundle:
    """Load and verify a bundle; refuses on checksum, schema, feature-list or config mismatch."""
    from illiquidiq.features.builder import FEATURES

    path = Path(path)
    manifest = json.loads((path / MANIFEST_FILE).read_text())
    if file_sha256(path / BUNDLE_FILE) != manifest["sha256"]:
        raise BundleMismatch(f"{path / BUNDLE_FILE}: checksum does not match manifest")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise BundleMismatch(f"schema version {manifest['schema_version']} != {SCHEMA_VERSION}")
    expected = list(FEATURES) if feature_list is None else list(feature_list)
    if manifest["feature_list"] != expected:
        raise BundleMismatch("feature list of the saved bundle differs from the current FEATURES")
    if cfg_hash is not None and manifest["cfg_hash"] != cfg_hash:
        raise BundleMismatch(
            f"bundle trained with config {manifest['cfg_hash']}, current config is {cfg_hash}"
        )
    bundle: ModelBundle = joblib.load(path / BUNDLE_FILE)
    return bundle
