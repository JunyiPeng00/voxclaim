from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def safe_l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = matrix.astype(np.float32, copy=False)
    denom = np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    return (matrix / denom).astype(np.float32)


def row_cosine(normed: np.ndarray, left_idx: np.ndarray, right_idx: np.ndarray) -> np.ndarray:
    return np.sum(normed[left_idx] * normed[right_idx], axis=1).astype(np.float32)


def topn_side_stats(
    normed: np.ndarray,
    cohort_normed: np.ndarray,
    top_n: int = 300,
    chunk_size: int = 1024,
    label: str = "side",
    *,
    utt_speakers: Sequence[str] | None = None,
    cohort_speakers: Sequence[str] | None = None,
    std_floor: float = 1e-6,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-N adaptive cohort mean/std, optionally excluding own-speaker cohort rows."""
    if cohort_normed.shape[0] == 0:
        raise ValueError("cohort_normed must be non-empty")
    if int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if not (math.isfinite(float(std_floor)) and float(std_floor) > 0.0):
        raise ValueError(f"std_floor must be finite and > 0, got {std_floor}")
    if (utt_speakers is None) != (cohort_speakers is None):
        raise ValueError("utt_speakers and cohort_speakers must either both be provided or both be None")
    exclude_own = utt_speakers is not None and cohort_speakers is not None
    if exclude_own:
        if len(utt_speakers) != normed.shape[0]:
            raise ValueError("utt_speakers length must match normed rows")
        if len(cohort_speakers) != cohort_normed.shape[0]:
            raise ValueError("cohort_speakers length must match cohort_normed rows")
        cohort_idx_by_spk: dict[str, list[int]] = {}
        for idx, spk in enumerate(cohort_speakers):
            cohort_idx_by_spk.setdefault(str(spk), []).append(idx)
        max_self_cols = max((len(cohort_idx_by_spk.get(str(s), ())) for s in utt_speakers), default=0)
    else:
        cohort_idx_by_spk = {}
        max_self_cols = 0

    means = np.empty(normed.shape[0], dtype=np.float32)
    stds = np.empty(normed.shape[0], dtype=np.float32)
    max_cohort = cohort_normed.shape[0] - max_self_cols if exclude_own else cohort_normed.shape[0]
    k = min(int(top_n), max_cohort)
    if k <= 0:
        raise ValueError(f"top_n must be >= 1 with available cohort size {max_cohort}, got {top_n}")
    kth = cohort_normed.shape[0] - k
    for start in range(0, normed.shape[0], chunk_size):
        end = min(start + chunk_size, normed.shape[0])
        scores = normed[start:end] @ cohort_normed.T
        if exclude_own:
            scores = np.array(scores, dtype=np.float32, copy=True)
            for offset in range(end - start):
                spk = str(utt_speakers[start + offset])
                cols = cohort_idx_by_spk.get(spk)
                if cols:
                    scores[offset, cols] = -np.inf
        top = np.partition(scores, kth=kth, axis=1)[:, -k:]
        means[start:end] = top.mean(axis=1)
        stds[start:end] = np.maximum(top.std(axis=1), float(std_floor))
        if verbose and (end == normed.shape[0] or end % (chunk_size * 10) == 0):
            print(f"[system2] {label} side stats {end}/{normed.shape[0]}", flush=True)
    return means, stds


def asnorm_pair_scores(
    base: np.ndarray,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    return (
        0.5 * ((base - means[left_idx]) / stds[left_idx] + (base - means[right_idx]) / stds[right_idx])
    ).astype(np.float32)
