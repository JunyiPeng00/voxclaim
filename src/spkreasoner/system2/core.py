from __future__ import annotations

import math

TIERS = ("T1", "T2", "T3")
TAU_CONFIDENT = 2.0


def binary_label(log_lr: float) -> str:
    return "accept" if float(log_lr) >= 0.0 else "reject"


def strength_label(log_lr: float) -> str:
    mag = abs(float(log_lr))
    if mag < 1.0:
        return "inconclusive"
    if mag < 2.0:
        return "weak"
    if mag < 4.0:
        return "moderate"
    if mag < 8.0:
        return "strong"
    return "very_strong"


def posterior_same(log_lr: float, prior: float = 0.5) -> float:
    prior = min(max(float(prior), 1e-9), 1.0 - 1e-9)
    logit = float(log_lr) + math.log(prior / (1.0 - prior))
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_value = math.exp(logit)
    return exp_value / (1.0 + exp_value)


def mask_id(tiers: list[str] | tuple[str, ...]) -> str:
    cleaned = tuple(tier for tier in TIERS if tier in set(tiers))
    if not cleaned:
        raise ValueError("at least one tier is required")
    return "+".join(cleaned)
