from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .common import l2_normalize


def compute_pmiss_pfa(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(scores)
    labels = labels[order].astype(bool)
    weights = np.ones(labels.shape, dtype=np.float64)
    target_weights = weights * labels.astype(np.float64)
    impostor_weights = weights * (~labels).astype(np.float64)
    fnr = np.cumsum(target_weights) / np.sum(target_weights)
    fpr = 1.0 - np.cumsum(impostor_weights) / np.sum(impostor_weights)
    return fnr, fpr


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    fnr, fpr = compute_pmiss_pfa(scores, labels)
    diff = fnr - fpr
    crossing_left = np.flatnonzero(diff >= 0)
    crossing_right = np.flatnonzero(diff < 0)
    sorted_scores = np.sort(scores)
    if crossing_left.size == 0 or crossing_right.size == 0:
        index = int(np.argmin(np.abs(diff)))
        return float((fnr[index] + fpr[index]) / 2.0), float(sorted_scores[index])
    x1 = int(crossing_left[0])
    x2 = int(crossing_right[-1])
    denom = fpr[x2] - fpr[x1] - (fnr[x2] - fnr[x1])
    alpha = 0.0 if abs(float(denom)) < 1e-12 else float((fnr[x1] - fpr[x1]) / denom)
    return float(fnr[x1] + alpha * (fnr[x2] - fnr[x1])), float(sorted_scores[x1])


def min_dcf(scores: np.ndarray, labels: np.ndarray, p_target: float = 0.01) -> float:
    fnr, fpr = compute_pmiss_pfa(scores, labels)
    c_det = np.min(fnr * p_target + fpr * (1.0 - p_target))
    return float(c_det / min(p_target, 1.0 - p_target))


def cllr_from_loglr(loglr: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(bool)
    tar = loglr[labels]
    non = loglr[~labels]
    if tar.size == 0 or non.size == 0:
        return float("nan")
    c_tar = np.mean(np.logaddexp(0.0, -tar) / np.log(2.0))
    c_non = np.mean(np.logaddexp(0.0, non) / np.log(2.0))
    return float(0.5 * (c_tar + c_non))


def cllr_blocks(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if np.unique(scores).size < 2:
        zero = np.zeros(scores.shape[0], dtype=np.float64)
        value = cllr_from_loglr(zero, labels)
        return {"cllr_min": value, "cllr_actual": value}
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
    except Exception:
        return {"cllr_min": float("nan"), "cllr_actual": float("nan")}

    x = scores.astype(np.float64).reshape(-1, 1)
    y = labels.astype(int)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(x, y)
    min_loglr = model.decision_function(x).astype(np.float64)
    class_counts = np.bincount(y, minlength=2)
    n_splits = int(min(5, class_counts.min()))
    if n_splits < 2:
        return {"cllr_min": cllr_from_loglr(min_loglr, y), "cllr_actual": cllr_from_loglr(min_loglr, y)}
    actual_loglr = np.zeros(len(scores), dtype=np.float64)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=606060)
    for train_idx, test_idx in folds.split(x, y):
        fold = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        fold.fit(x[train_idx], y[train_idx])
        actual_loglr[test_idx] = fold.decision_function(x[test_idx])
    return {
        "cllr_min": cllr_from_loglr(min_loglr, y),
        "cllr_actual": cllr_from_loglr(actual_loglr, y),
    }


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    sorted_scores = scores[order]
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    start = 0
    while start < sorted_scores.shape[0]:
        end = start + 1
        while end < sorted_scores.shape[0] and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    sum_pos = float(ranks[labels].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def metric_block(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    eer, threshold = compute_eer(scores, labels)
    out = {
        "eer": float(eer),
        "eer_percent": float(eer * 100.0),
        "eer_threshold": float(threshold),
        "min_dcf_p01": min_dcf(scores, labels, 0.01),
        "auc": roc_auc(scores, labels),
    }
    out.update(cllr_blocks(scores, labels))
    return out


def cosine_scores_for_trials(trials: list[dict[str, Any]], embeddings: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    scores = np.empty(len(trials), dtype=np.float64)
    labels = np.empty(len(trials), dtype=bool)
    for index, trial in enumerate(trials):
        left = embeddings[str(trial["utt1"])]
        right = embeddings[str(trial["utt2"])]
        denom = max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-12)
        scores[index] = float(np.dot(left, right) / denom)
        labels[index] = bool(trial["target"])
    return scores, labels


def topn_mean_std(embeddings: np.ndarray, cohort: np.ndarray, top_n: int) -> tuple[np.ndarray, np.ndarray]:
    embeddings = l2_normalize(embeddings.astype(np.float64))
    cohort = l2_normalize(cohort.astype(np.float64))
    top_n = min(int(top_n), cohort.shape[0])
    if top_n <= 0:
        raise ValueError("AS-Norm requires at least one cohort embedding")
    scores = embeddings @ cohort.T
    partition = np.partition(scores, kth=scores.shape[1] - top_n, axis=1)[:, -top_n:]
    return np.mean(partition, axis=1), np.std(partition, axis=1).clip(min=1e-6)


def cohort_speaker_means(cohort_embeddings: dict[str, np.ndarray], cohort_speakers: dict[str, str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = defaultdict(int)
    all_embeddings = []
    for utt_id, embedding in cohort_embeddings.items():
        speaker = str(cohort_speakers[utt_id])
        vector = embedding.astype(np.float64)
        all_embeddings.append(vector)
        if speaker not in sums:
            sums[speaker] = np.zeros_like(vector, dtype=np.float64)
        sums[speaker] += vector
        counts[speaker] += 1
    speaker_ids = sorted(sums)
    speaker_matrix = np.stack([sums[speaker] / float(counts[speaker]) for speaker in speaker_ids], axis=0)
    mean_vec = np.stack(all_embeddings, axis=0).mean(axis=0)
    return speaker_ids, speaker_matrix, mean_vec


def asnorm_scores_for_trials(
    trials: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    cohort_matrix: np.ndarray,
    mean_vec: np.ndarray,
    top_n: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_scores = np.empty(len(trials), dtype=np.float64)
    labels = np.empty(len(trials), dtype=bool)
    unique_utts = sorted({str(trial["utt1"]) for trial in trials} | {str(trial["utt2"]) for trial in trials})
    utt_matrix = np.stack([embeddings[utt_id].astype(np.float64) - mean_vec for utt_id in unique_utts], axis=0)
    utt_to_index = {utt_id: index for index, utt_id in enumerate(unique_utts)}
    cohort_centered = cohort_matrix.astype(np.float64) - mean_vec
    means, stds = topn_mean_std(utt_matrix, cohort_centered, top_n)
    normed_scores = np.empty(len(trials), dtype=np.float64)
    for index, trial in enumerate(trials):
        left_idx = utt_to_index[str(trial["utt1"])]
        right_idx = utt_to_index[str(trial["utt2"])]
        left = utt_matrix[left_idx]
        right = utt_matrix[right_idx]
        raw_scores[index] = float(np.dot(left, right) / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-12))
        normed_scores[index] = 0.5 * (
            (raw_scores[index] - means[left_idx]) / stds[left_idx]
            + (raw_scores[index] - means[right_idx]) / stds[right_idx]
        )
        labels[index] = bool(trial["target"])
    return normed_scores, raw_scores, labels
