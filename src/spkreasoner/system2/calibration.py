from __future__ import annotations

import math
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
    prior_log_odds: float = 0.0
    calibration_mode: str = "balanced_loglr"

    def __post_init__(self) -> None:
        if len(self.tiers) == 0:
            raise ValueError(f"LogisticHead {self.head_id!r} must specify at least one tier")
        if len(self.coef) != len(self.tiers):
            raise ValueError(
                f"LogisticHead {self.head_id!r} coef/tier length mismatch: {len(self.coef)} vs {len(self.tiers)}"
            )
        if not all(math.isfinite(float(c)) for c in self.coef):
            raise ValueError(f"LogisticHead {self.head_id!r} contains non-finite coefficients")
        if not math.isfinite(float(self.intercept)):
            raise ValueError(f"LogisticHead {self.head_id!r} contains non-finite intercept")
        if not math.isfinite(float(self.prior_log_odds)):
            raise ValueError(f"LogisticHead {self.head_id!r} contains non-finite prior_log_odds")
        if int(self.train_count) < 0:
            raise ValueError(f"LogisticHead {self.head_id!r} train_count must be >= 0")

    def transform(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if x.shape[1] != len(self.coef):
            raise ValueError(
                f"LogisticHead {self.head_id!r} expects {len(self.coef)} features, got {x.shape[1]}"
            )
        coef = np.asarray(self.coef, dtype=np.float64)
        return x @ coef + float(self.intercept)

    def to_json(self) -> dict[str, Any]:
        return {
            "head_id": self.head_id,
            "tiers": list(self.tiers),
            "coef": [float(value) for value in self.coef],
            "intercept": float(self.intercept),
            "train_count": int(self.train_count),
            "prior_log_odds": float(self.prior_log_odds),
            "calibration_mode": str(self.calibration_mode),
        }

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> "LogisticHead":
        return cls(
            head_id=str(row["head_id"]),
            tiers=tuple(str(item) for item in row["tiers"]),
            coef=tuple(float(item) for item in row["coef"]),
            intercept=float(row["intercept"]),
            train_count=int(row["train_count"]),
            prior_log_odds=float(row.get("prior_log_odds", 0.0)),
            calibration_mode=str(row.get("calibration_mode", "legacy_v1_unweighted")),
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
        head = self.fusion_heads[key]
        if tuple(head.tiers) != ordered:
            raise ValueError(
                f"fusion head {head.head_id!r} tier order {head.tiers} does not match canonical order {ordered}"
            )
        matrix = np.stack([llrs_by_tier[tier] for tier in ordered], axis=1)
        return head.transform(matrix).astype(np.float64)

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


def fit_logistic_head(
    head_id: str,
    tiers: tuple[str, ...],
    x: np.ndarray,
    labels: np.ndarray,
    *,
    balance_classes: bool = True,
    reject_single_class: bool = False,
) -> LogisticHead:
    """Fit a calibrated affine log-LR head.

    When `balance_classes=True` (default), equal-prior class weighting directly minimizes
    parametric C_llr and yields calibrated log-LRs (effective prior log-odds = 0).
    When `balance_classes=False`, unweighted posterior log-odds are converted to log-LR
    by subtracting empirical training prior log-odds exactly once.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_raw = np.asarray(labels, dtype=np.float64).reshape(-1)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    if x_arr.shape[0] != y_raw.shape[0]:
        raise ValueError(f"x and labels length mismatch: {x_arr.shape[0]} vs {y_raw.shape[0]}")
    if np.any(~np.isfinite(x_arr)):
        raise ValueError("features contain non-finite values")
    if np.any(~np.isfinite(y_raw)) or not np.all((y_raw == 0.0) | (y_raw == 1.0)):
        raise ValueError("labels must be exact binary values (0 or 1)")
    y = y_raw.astype(np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        if reject_single_class:
            raise ValueError("cannot fit logistic LR head on single-class labels")
        coef = tuple(0.0 for _ in range(x_arr.shape[1]))
        return LogisticHead(
            head_id=head_id,
            tiers=tiers,
            coef=coef,
            intercept=0.0,
            train_count=len(y),
            prior_log_odds=0.0,
            calibration_mode="uninformative_single_class",
        )
    prior_lo = float(math.log(float(n_pos) / float(n_neg)))
    if np.unique(x_arr, axis=0).shape[0] < 2:
        coef = tuple(0.0 for _ in range(x_arr.shape[1]))
        return LogisticHead(
            head_id=head_id,
            tiers=tiers,
            coef=coef,
            intercept=0.0,
            train_count=len(y),
            prior_log_odds=prior_lo,
            calibration_mode="uninformative_constant_features",
        )
    if balance_classes:
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, class_weight="balanced")
        model.fit(x_arr, y)
        intercept = float(model.intercept_[0])
        mode = "balanced_loglr"
    else:
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        model.fit(x_arr, y)
        intercept = float(model.intercept_[0]) - prior_lo
        mode = "prior_adjusted_loglr"
    return LogisticHead(
        head_id=head_id,
        tiers=tiers,
        coef=tuple(float(value) for value in model.coef_[0]),
        intercept=intercept,
        train_count=len(y),
        prior_log_odds=prior_lo,
        calibration_mode=mode,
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
        schema="spkreasoner.system2.calibration.v2",
        seed=int(seed),
        tier_heads=tier_heads,
        fusion_heads=fusion_heads,
        pair_score_path=pair_score_path,
    )
