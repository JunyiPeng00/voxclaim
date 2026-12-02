from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def fit_named_subspace(
    concept: np.ndarray,
    emb: np.ndarray,
    *,
    ridge: float = 1e-3,
    svd_rel_tol: float = 1e-3,
    standardize_concept: bool = True,
) -> dict[str, Any]:
    """Fit orthonormal basis spanning the linear ridge projection from named features to embeddings."""
    x = np.asarray(concept, dtype=np.float64)
    y = np.asarray(emb, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"concept/emb shape mismatch: {x.shape} vs {y.shape}")
    if x.shape[0] == 0:
        raise ValueError("cannot fit named subspace on empty arrays")
    if standardize_concept:
        x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)
    emb_mean = y.mean(axis=0)
    centered = y - emb_mean
    gram = x.T @ x + float(ridge) * np.eye(x.shape[1], dtype=np.float64)
    coef = np.linalg.solve(gram, x.T @ centered)
    u, singular, _vt = np.linalg.svd(coef.T, full_matrices=False)
    if singular.size == 0 or float(singular[0]) <= 1e-12:
        rank = 0
        basis = np.zeros((y.shape[1], 0), dtype=np.float64)
    else:
        rank = int(np.sum(singular > singular[0] * float(svd_rel_tol)))
        rank = min(rank, y.shape[1], x.shape[1])
        basis = u[:, :rank]
    return {
        "embedding_mean": emb_mean,
        "basis": basis,
        "singular_values": singular,
        "rank": rank,
    }


def residualize(emb: np.ndarray, fit: Mapping[str, Any]) -> np.ndarray:
    """Project out the fitted named-attribute subspace from speaker embeddings."""
    centered = emb - fit["embedding_mean"]
    basis = fit["basis"]
    return centered - (centered @ basis) @ basis.T
