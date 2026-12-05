"""Conformalized quantile regression with Mondrian groups (FR-15, FR-16, SRS 7.5-7.6).

Scores E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i)). The offset is the
ceil((n+1)(1-alpha))-th smallest score; it is infinite when that rank exceeds n
(EC-52), in which case the engine caps the width and flags the row. Groups with
fewer than ``min_group_size`` points fall back to the parent group (first key),
then to the pooled set (EC-53).
"""

from __future__ import annotations

import math
from typing import Self

import numpy as np

ROOT = "__all__"


def conformal_quantile(sorted_scores: np.ndarray, alpha: float) -> float:
    n = len(sorted_scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if n == 0 or k > n:
        return math.inf
    return float(sorted_scores[max(k, 1) - 1])


def parent_of(group: str) -> str:
    return group.split("|", 1)[0]


class CQRCalibrator:
    def __init__(
        self,
        alpha: float,
        min_group_size: int = 50,
        max_width_bps: float = 1500.0,
        min_group_clusters: int = 1,
    ) -> None:
        self.alpha = float(alpha)
        self.min_group_size = int(min_group_size)
        self.min_group_clusters = int(min_group_clusters)
        self.max_width_bps = float(max_width_bps)
        self.scores: dict[str, np.ndarray] = {}
        self.n_clusters: dict[str, int] = {}

    def fit(
        self,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None,
        clusters: np.ndarray | None = None,
    ) -> Self:
        """``clusters`` (e.g. issuer ids) count independent units: scores within an issuer are
        correlated, so a group needs enough distinct issuers as well as enough rows."""
        e = np.maximum(np.asarray(q_lo) - y, np.asarray(y) - q_hi)
        cl = np.asarray(clusters, dtype=object) if clusters is not None else np.arange(len(e)).astype(object)
        self.scores = {ROOT: np.sort(e)}
        self.n_clusters = {ROOT: len(set(cl))}
        if groups is not None:
            g = np.asarray(groups, dtype=object)
            parents = np.array([parent_of(x) for x in g], dtype=object)
            keyed = [(str(k), parents == k) for k in np.unique(parents)]
            keyed += [(str(k), g == k) for k in np.unique(g) if "|" in str(k)]
            for key, m in keyed:
                self.scores[key] = np.sort(e[m])
                self.n_clusters[key] = len(set(cl[m]))
        return self

    def _big_enough(self, key: str) -> bool:
        return (
            len(self.scores.get(key, ())) >= self.min_group_size
            and self.n_clusters.get(key, 0) >= self.min_group_clusters
        )

    def resolve(self, group: str) -> tuple[str, bool]:
        """Group actually used, and whether it is a fallback (GROUP_FALLBACK)."""
        if self._big_enough(group):
            return group, False
        parent = parent_of(group)
        if parent != group and self._big_enough(parent):
            return parent, True
        return ROOT, group != ROOT

    def offsets(self, groups: np.ndarray | None, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per-row offset Q and fallback mask; ``alpha`` overrides the level (used by ACI)."""
        a = self.alpha if alpha is None else float(alpha)
        if groups is None:
            q = conformal_quantile(self.scores[ROOT], a)
            return np.array([q]), np.array([False])
        g = np.asarray(groups, dtype=object)
        uniq, inv = np.unique(g, return_inverse=True)
        qs = np.empty(len(uniq))
        fb = np.zeros(len(uniq), dtype=bool)
        for i, key in enumerate(uniq):
            used, fb[i] = self.resolve(str(key))
            qs[i] = conformal_quantile(self.scores[used], a)
        return qs[inv], fb[inv]

    def interval(
        self,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
        groups: np.ndarray | None,
        alpha: float | None = None,
        center: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calibrated ``(lo, hi, capped_mask)``; infinite or over-wide intervals are capped."""
        q, _ = self.offsets(groups if groups is not None else None, alpha)
        q = np.broadcast_to(q, np.shape(q_lo))
        with np.errstate(invalid="ignore"):
            lo = np.asarray(q_lo, dtype=float) - q
            hi = np.asarray(q_hi, dtype=float) + q
        capped = ~np.isfinite(q) | ~((hi - lo) <= self.max_width_bps)
        mid = (
            0.5 * (np.asarray(q_lo) + np.asarray(q_hi)) if center is None else np.asarray(center, dtype=float)
        )
        half = 0.5 * self.max_width_bps
        lo = np.where(capped, mid - half, lo)
        hi = np.where(capped, mid + half, hi)
        return lo, hi, capped
