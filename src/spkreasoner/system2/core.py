from __future__ import annotations

import math

TIERS = ("T1", "T2", "T3")
TAU_CONFIDENT = 2.0


def _require_finite_log_lr(log_lr: float) -> float:
    if isinstance(log_lr, bool):
        raise ValueError("log_lr must be a real number, not bool")
    val = float(log_lr)
    if not math.isfinite(val):
        raise ValueError(f"log_lr must be finite, got {log_lr!r}")
    return val


def binary_label(log_lr: float) -> str:
    return "accept" if _require_finite_log_lr(log_lr) >= 0.0 else "reject"


def strength_label(log_lr: float) -> str:
    """Legacy natural-log (nats) verbal strength buckets (preserved for v1 compatibility)."""
    mag = abs(_require_finite_log_lr(log_lr))
    if mag < 1.0:
        return "inconclusive"
    if mag < 2.0:
        return "weak"
    if mag < 4.0:
        return "moderate"
    if mag < 8.0:
        return "strong"
    return "very_strong"


def enfsi_strength_label(log_lr: float) -> str:
    """Forensic ENFSI (2015) verbal scale using base-10 log-likelihood ratio |log10(LR)|.

    Bands follow ENFSI 2015: [0.5, 1) weak (with <0.5 separated as inconclusive for
    near-neutral LRs), [1, 2) moderate, [2, 3) moderately_strong, [3, 4) strong,
    [4, 6) very_strong (LR 10^4 to 10^6), and >= 6 extremely_strong (LR >= 10^6).
    """
    mag_log10 = abs(_require_finite_log_lr(log_lr)) / math.log(10.0)
    if mag_log10 < 0.5:
        return "inconclusive"
    if mag_log10 < 1.0:
        return "weak"
    if mag_log10 < 2.0:
        return "moderate"
    if mag_log10 < 3.0:
        return "moderately_strong"
    if mag_log10 < 4.0:
        return "strong"
    if mag_log10 < 6.0:
        return "very_strong"
    return "extremely_strong"


def posterior_same(log_lr: float, prior: float = 0.5) -> float:
    val = _require_finite_log_lr(log_lr)
    prior = min(max(float(prior), 1e-9), 1.0 - 1e-9)
    logit = val + math.log(prior / (1.0 - prior))
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_value = math.exp(logit)
    return exp_value / (1.0 + exp_value)


def mask_id(tiers: list[str] | tuple[str, ...]) -> str:
    cleaned = tuple(tier for tier in TIERS if tier in set(tiers))
    if not cleaned:
        raise ValueError("at least one tier is required")
    return "+".join(cleaned)
