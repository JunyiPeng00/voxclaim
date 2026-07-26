from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from .core import TIERS, mask_id


@dataclass(frozen=True)
class LogisticHead:
    head_id: str
    tiers: tuple[str, ...]
    coef: tuple[float, ...]
    intercept: float
    train_count: int

    def transform(self, values: np.ndarray) -> np.ndarray:
        x = values.astype(np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        coef = np.asarray(self.coef, dtype=np.float64)
        return x @ coef + float(self.intercept)

    def to_json(self) -> dict[str, Any]:
        return {
            "head_id": self.head_id,
            "tiers": list(self.tiers),
            "coef": [float(value) for value in self.coef],
            "intercept": float(self.intercept),
            "train_count": int(self.train_count),
        }

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> "LogisticHead":
        return cls(
            head_id=str(row["head_id"]),
            tiers=tuple(str(item) for item in row["tiers"]),
            coef=tuple(float(item) for item in row["coef"]),
            intercept=float(row["intercept"]),
            train_count=int(row["train_count"]),
        )


@dataclass(frozen=True)
class CalibrationBundle:
    schema: str
    seed: int
    tier_heads: dict[str, LogisticHead]
    fusion_heads: dict[str, LogisticHead]
    pair_score_path: str

    def tier_llrs(self, scores_by_tier: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            tier: self.tier_heads[tier].transform(scores_by_tier[tier]).astype(np.float64)
            for tier in TIERS
        }

    def fuse(self, llrs_by_tier: dict[str, np.ndarray], tiers: tuple[str, ...] | list[str]) -> np.ndarray:
        ordered = tuple(tier for tier in TIERS if tier in set(tiers))
        key = mask_id(ordered)
        matrix = np.stack([llrs_by_tier[tier] for tier in ordered], axis=1)
        return self.fusion_heads[key].transform(matrix).astype(np.float64)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": int(self.seed),
            "tier_heads": {key: value.to_json() for key, value in sorted(self.tier_heads.items())},
            "fusion_heads": {key: value.to_json() for key, value in sorted(self.fusion_heads.items())},
            "pair_score_path": self.pair_score_path,
        }

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> "CalibrationBundle":
        return cls(
            schema=str(row["schema"]),
            seed=int(row["seed"]),
            tier_heads={str(key): LogisticHead.from_json(value) for key, value in row["tier_heads"].items()},
            fusion_heads={str(key): LogisticHead.from_json(value) for key, value in row["fusion_heads"].items()},
            pair_score_path=str(row["pair_score_path"]),
        )


def fit_logistic_head(head_id: str, tiers: tuple[str, ...], x: np.ndarray, labels: np.ndarray) -> LogisticHead:
    x = x.astype(np.float64)
    labels = labels.astype(int)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if np.unique(labels).size < 2 or np.unique(x, axis=0).shape[0] < 2:
        coef = tuple(0.0 for _ in range(x.shape[1]))
        return LogisticHead(head_id=head_id, tiers=tiers, coef=coef, intercept=0.0, train_count=len(labels))
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(x, labels)
    return LogisticHead(
        head_id=head_id,
        tiers=tiers,
        coef=tuple(float(value) for value in model.coef_[0]),
        intercept=float(model.intercept_[0]),
        train_count=len(labels),
    )


def fit_bundle(pair_scores: dict[str, np.ndarray], labels: np.ndarray, *, seed: int, pair_score_path: str) -> CalibrationBundle:
    tier_heads = {
        tier: fit_logistic_head(f"vox2_k10_{tier}_score_to_llr", (tier,), pair_scores[tier], labels)
        for tier in TIERS
    }
    tier_llrs = {
        tier: tier_heads[tier].transform(pair_scores[tier]).astype(np.float64)
        for tier in TIERS
    }
    fusion_heads: dict[str, LogisticHead] = {}
    for mask_bits in range(1, 1 << len(TIERS)):
        tiers = tuple(tier for idx, tier in enumerate(TIERS) if mask_bits & (1 << idx))
        key = mask_id(tiers)
        x = np.stack([tier_llrs[tier] for tier in tiers], axis=1)
        fusion_heads[key] = fit_logistic_head(f"vox2_k10_fusion_{key}", tiers, x, labels)
    return CalibrationBundle(
        schema="spkreasoner.system2.calibration.v1",
        seed=int(seed),
        tier_heads=tier_heads,
        fusion_heads=fusion_heads,
        pair_score_path=pair_score_path,
    )
