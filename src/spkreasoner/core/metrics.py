from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve


def _validate_scores_labels(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    allow_inf: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y_raw = np.asarray(labels, dtype=np.float64).reshape(-1)
    if s.shape[0] != y_raw.shape[0]:
        raise ValueError(f"scores and labels length mismatch: {s.shape[0]} vs {y_raw.shape[0]}")
    if np.any(np.isnan(s)):
        raise ValueError("scores contain NaN values")
    if not allow_inf and np.any(~np.isfinite(s)):
        raise ValueError("scores contain non-finite (+/-inf) values")
    if np.any(~np.isfinite(y_raw)) or not np.all((y_raw == 0.0) | (y_raw == 1.0)):
        raise ValueError("labels must be exact binary values (0 or 1)")
    y = y_raw.astype(np.int64)
    return s, y


def eer_nearest_point(scores: np.ndarray, labels: np.ndarray) -> float:
    """Legacy nearest-ROC-vertex EER approximation (retained only for historical parity checks)."""
    s, y = _validate_scores_labels(scores, labels)
    if s.size == 0 or np.unique(y).size < 2:
        return float("nan")
    fpr, tpr, _thresholds = roc_curve(y, s)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact linearly interpolated ROC Equal Error Rate (FPR == FNR crossing)."""
    s, y = _validate_scores_labels(scores, labels)
    if s.size == 0 or np.unique(y).size < 2:
        return float("nan")
    fpr, tpr, _thresholds = roc_curve(y, s, drop_intermediate=False)
    # g = fpr + tpr - 1 = fpr - fnr runs monotonically from -1 to +1 along the ROC curve.
    g = fpr + tpr - 1.0
    zero_idx = np.flatnonzero(g == 0.0)
    if zero_idx.size > 0:
        return float(fpr[int(zero_idx[0])])
    # Locate the unique adjacent pair bracketing the sign change g[i] < 0 < g[i + 1].
    neg_idx = np.flatnonzero(g < 0.0)
    if neg_idx.size == 0:
        return float(fpr[0])
    i = int(neg_idx[-1])
    if i + 1 >= g.size:
        return float(fpr[-1])
    denom = float(g[i + 1] - g[i])
    if denom <= 0.0:
        return float(0.5 * (fpr[i] + (1.0 - tpr[i])))
    t = float(-g[i]) / denom
    return float(fpr[i] + t * (fpr[i + 1] - fpr[i]))


def min_dcf(scores: np.ndarray, labels: np.ndarray, p_target: float = 0.01) -> float:
    """Tie-grouped minimum Detection Cost Function (invariant to permutation of tied scores)."""
    s, y = _validate_scores_labels(scores, labels)
    tar = int(np.sum(y == 1))
    non = int(np.sum(y == 0))
    if tar == 0 or non == 0:
        return float("nan")
    if not (0.0 < float(p_target) < 1.0):
        raise ValueError(f"p_target must lie in (0, 1), got {p_target}")

    # Sort descending and aggregate counts across identical score ties so thresholds
    # only occur between distinct score values (with reject-all and accept-all endpoints).
    order = np.argsort(s, kind="mergesort")[::-1]
    s_sorted = s[order]
    y_sorted = y[order]
    is_group_end = np.r_[s_sorted[:-1] != s_sorted[1:], True]
    end_indices = np.flatnonzero(is_group_end)

    tar_cum = np.cumsum(y_sorted == 1)[end_indices]
    non_cum = np.cumsum(y_sorted == 0)[end_indices]
    p_miss = np.r_[1.0, 1.0 - tar_cum / float(tar)]
    p_fa = np.r_[0.0, non_cum / float(non)]
    dcf = float(p_target) * p_miss + (1.0 - float(p_target)) * p_fa
    return float(np.min(dcf) / min(float(p_target), 1.0 - float(p_target)))


def cllr_from_loglr(loglr: np.ndarray, labels: np.ndarray) -> float:
    s, y = _validate_scores_labels(loglr, labels, allow_inf=True)
    mask = y.astype(bool)
    tar = s[mask]
    non = s[~mask]
    if tar.size == 0 or non.size == 0:
        return float("nan")
    c_tar = np.mean(np.logaddexp(0.0, -tar) / np.log(2.0))
    c_non = np.mean(np.logaddexp(0.0, non) / np.log(2.0))
    return float(0.5 * (c_tar + c_non))


def pav_isotonic_loglr(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Exact non-parametric Pool Adjacent Violators (PAV) optimal log-LR mapping.

    Aggregates tied scores first and solves equal-prior weighted PAV so the resulting
    monotonic log-LRs globally minimize C_llr (Brümmer & du Preez, 2006).
    """
    s, y = _validate_scores_labels(scores, labels)
    n_tar = int(np.sum(y == 1))
    n_non = int(np.sum(y == 0))
    if n_tar == 0 or n_non == 0:
        return np.full(s.shape, np.nan, dtype=np.float64)

    unique_scores, inverse = np.unique(s, return_inverse=True)
    n_groups = unique_scores.size
    tar_counts = np.bincount(inverse, weights=(y == 1).astype(np.float64), minlength=n_groups)
    non_counts = np.bincount(inverse, weights=(y == 0).astype(np.float64), minlength=n_groups)

    # Equal-prior masses per unique score group
    w_tar = tar_counts / (2.0 * float(n_tar))
    w_non = non_counts / (2.0 * float(n_non))

    # Stack of pooled blocks: [tar_mass, non_mass, start_group, end_group]
    blocks: list[list[float | int]] = []
    for g in range(n_groups):
        bt = float(w_tar[g])
        bn = float(w_non[g])
        start = g
        end = g
        while blocks:
            pt = float(blocks[-1][0])
            pn = float(blocks[-1][1])
            # Violates non-decreasing posterior pt/(pt+pn) <= bt/(bt+bn)
            # <=> pt * bn > bt * pn (exact cross-multiplication avoids 0/0)
            if pt * bn > bt * pn:
                prev = blocks.pop()
                bt += float(prev[0])
                bn += float(prev[1])
                start = int(prev[2])
            else:
                break
        blocks.append([bt, bn, start, end])

    group_llrs = np.empty(n_groups, dtype=np.float64)
    for bt_val, bn_val, start_g, end_g in blocks:
        bt_f = float(bt_val)
        bn_f = float(bn_val)
        if bt_f <= 0.0:
            llr = -np.inf
        elif bn_f <= 0.0:
            llr = np.inf
        else:
            llr = float(np.log(bt_f / bn_f))
        group_llrs[int(start_g) : int(end_g) + 1] = llr

    return group_llrs[inverse]


def min_cllr_pav(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact non-parametric discrimination bound C_llr^{min} via PAV isotonic regression."""
    s, y = _validate_scores_labels(scores, labels)
    if s.size == 0 or np.unique(y).size < 2:
        return float("nan")
    opt_llr = pav_isotonic_loglr(s, y)
    return cllr_from_loglr(opt_llr, y)


def min_cllr_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    """Parametric 1D affine-logistic C_llr surrogate (kept for v1 schema compatibility).

    Note: unlike `min_cllr_pav` (constrained to monotone non-decreasing maps), an
    unconstrained logistic fit can invert scores with a negative slope, so
    `min_cllr_pav <= min_cllr_from_scores` holds for positive-slope scorers.
    """
    s, y = _validate_scores_labels(scores, labels)
    if s.size == 0 or np.unique(y).size < 2:
        return float("nan")
    if np.unique(s).size < 2:
        return cllr_from_loglr(np.zeros(len(y), dtype=np.float64), y)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, class_weight="balanced")
    model.fit(s.reshape(-1, 1), y)
    return cllr_from_loglr(model.decision_function(s.reshape(-1, 1)).astype(np.float64), y)


def metric_block(
    scores_or_loglr: np.ndarray,
    labels: np.ndarray,
    *,
    scores_are_loglr: bool = True,
) -> dict[str, float | None]:
    values, y = _validate_scores_labels(scores_or_loglr, labels)
    single_class = values.size == 0 or np.unique(y).size < 2
    auc = float("nan") if single_class else float(roc_auc_score(y, values))
    out: dict[str, float | None] = {
        "eer": eer(values, y),
        "min_dcf_0p01": min_dcf(values, y, 0.01),
        "auc": auc,
        "cllr_min": min_cllr_from_scores(values, y),
        "cllr_min_pav": min_cllr_pav(values, y),
        "cllr_actual": cllr_from_loglr(values, y) if scores_are_loglr else None,
    }
    return out


def summarize_by_mask(
    scores_by_mask: dict[str, np.ndarray],
    labels: np.ndarray,
) -> dict[str, dict[str, float | None]]:
    return {
        name: metric_block(scores, labels, scores_are_loglr=True)
        for name, scores in sorted(scores_by_mask.items())
    }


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
