"""Model bundle guard (EC-56)."""

from __future__ import annotations

from pathlib import Path

import pytest

from illiquidiq.models.registry import BundleMismatch, load_bundle, save_bundle

FEATS = ["a", "b"]


def test_roundtrip_and_refusals(tmp_path: Path) -> None:
    save_bundle(tmp_path, {"m": 1}, {"c": 2}, FEATS, "hash1", {"x": 3})
    b = load_bundle(tmp_path, feature_list=FEATS, cfg_hash="hash1")
    assert b.models == {"m": 1} and b.extra == {"x": 3} and b.version.endswith("hash1")
    with pytest.raises(BundleMismatch, match="config"):
        load_bundle(tmp_path, feature_list=FEATS, cfg_hash="other")
    with pytest.raises(BundleMismatch, match="feature list"):
        load_bundle(tmp_path, feature_list=["a"], cfg_hash="hash1")
    with pytest.raises(BundleMismatch, match="feature list"):
        load_bundle(tmp_path)  # current FEATURES differ from ["a", "b"]


def test_tampered_bundle_refused(tmp_path: Path) -> None:
    save_bundle(tmp_path, {"m": 1}, {}, FEATS, "h")
    (tmp_path / "bundle.joblib").write_bytes(b"tampered")
    with pytest.raises(BundleMismatch, match="checksum"):
        load_bundle(tmp_path, feature_list=FEATS)
