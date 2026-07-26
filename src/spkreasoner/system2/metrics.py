from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve


def eer(scores: np.ndarray, labels: np.ndarray) -> float:
    fpr, tpr, _thresholds = roc_curve(labels.astype(int), scores.astype(np.float64))
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def min_dcf(scores: np.ndarray, labels: np.ndarray, p_target: float = 0.01) -> float:
    order = np.argsort(scores)[::-1]
    y = labels[order].astype(int)
    tar = int(np.sum(y == 1))
    non = int(np.sum(y == 0))
    if tar == 0 or non == 0:
        return float("nan")
    tar_accept = np.cumsum(y == 1)
    non_accept = np.cumsum(y == 0)
    p_miss = np.r_[1.0, 1.0 - tar_accept / tar]
    p_fa = np.r_[0.0, non_accept / non]
    dcf = p_target * p_miss + (1.0 - p_target) * p_fa
    return float(np.min(dcf) / min(p_target, 1.0 - p_target))


def cllr_from_loglr(loglr: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(bool)
    tar = loglr[labels].astype(np.float64)
    non = loglr[~labels].astype(np.float64)
    if tar.size == 0 or non.size == 0:
        return float("nan")
    c_tar = np.mean(np.logaddexp(0.0, -tar) / np.log(2.0))
    c_non = np.mean(np.logaddexp(0.0, non) / np.log(2.0))
    return float(0.5 * (c_tar + c_non))


def min_cllr_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = scores.astype(np.float64).reshape(-1, 1)
    labels = labels.astype(int)
    if np.unique(scores).size < 2 or np.unique(labels).size < 2:
        return cllr_from_loglr(np.zeros(len(labels), dtype=np.float64), labels)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(scores, labels)
    return cllr_from_loglr(model.decision_function(scores).astype(np.float64), labels)


def metric_block(scores_or_loglr: np.ndarray, labels: np.ndarray, *, scores_are_loglr: bool = True) -> dict[str, float]:
    values = scores_or_loglr.astype(np.float64)
    labels = labels.astype(int)
    out: dict[str, float] = {
        "eer": eer(values, labels),
        "min_dcf_0p01": min_dcf(values, labels, 0.01),
        "auc": float(roc_auc_score(labels, values)),
        "cllr_min": min_cllr_from_scores(values, labels),
    }
    out["cllr_actual"] = cllr_from_loglr(values, labels) if scores_are_loglr else out["cllr_min"]
    return out


def summarize_by_mask(scores_by_mask: dict[str, np.ndarray], labels: np.ndarray) -> dict[str, dict[str, float]]:
    return {name: metric_block(scores, labels, scores_are_loglr=True) for name, scores in sorted(scores_by_mask.items())}


def json_float_dict(block: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in block.items():
        if isinstance(value, dict):
            out[key] = json_float_dict(value)
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = float(value)
        else:
            out[key] = value
    return out
