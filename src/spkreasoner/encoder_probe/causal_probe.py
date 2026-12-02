from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _stratified_k_folds(labels: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(labels, dtype=int).reshape(-1)
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    k = max(2, int(n_splits))
    per_fold: list[list[int]] = [[] for _ in range(k)]
    for cls in classes:
        idx = np.flatnonzero(y == cls).copy()
        rng.shuffle(idx)
        for fold_idx, chunk in enumerate(np.array_split(idx, k)):
            per_fold[fold_idx].extend(chunk.tolist())
    all_idx = np.arange(y.shape[0], dtype=int)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_idx in range(k):
        test_idx = np.sort(np.asarray(per_fold[fold_idx], dtype=int))
        if test_idx.size == 0:
            continue
        mask = np.ones(y.shape[0], dtype=bool)
        mask[test_idx] = False
        train_idx = all_idx[mask]
        if train_idx.size > 0:
            folds.append((train_idx, test_idx))
    return folds


def _eval_linear_probe_cv(x: np.ndarray, y: np.ndarray, *, n_splits: int = 5, seed: int = 606060, c_reg: float = 1.0) -> float:
    folds = _stratified_k_folds(y, n_splits=n_splits, seed=seed)
    correct = 0
    total = 0
    for train_idx, test_idx in folds:
        if np.unique(y[train_idx]).size < 2:
            continue
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x[train_idx])
        x_te = scaler.transform(x[test_idx])
        clf = LogisticRegression(C=float(c_reg), max_iter=500, solver="lbfgs")
        clf.fit(x_tr, y[train_idx])
        preds = clf.predict(x_te)
        correct += int(np.sum(preds == y[test_idx]))
        total += int(test_idx.size)
    return float(correct / total) if total > 0 else float("nan")


def control_task_selectivity(
    representations: np.ndarray,
    labels: np.ndarray,
    *,
    control_unit_ids: Sequence[str] | None = None,
    n_splits: int = 5,
    c_reg: float = 1.0,
    seed: int = 606060,
) -> dict[str, Any]:
    """Hewitt & Liang (2019) control-task selectivity for linear representation probes.

    Compares true-label probe CV accuracy against a matched-capacity probe trained on
    randomly assigned control labels (mapped per `control_unit_ids` when supplied, or
    per-sample matching the empirical class prior otherwise).
    """
    x = np.asarray(representations, dtype=np.float64)
    y_raw = np.asarray(labels).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y_raw.shape[0]:
        raise ValueError(f"representations/labels shape mismatch: {x.shape} vs {y_raw.shape}")
    if np.any(~np.isfinite(x)):
        raise ValueError("representations must be finite")
    classes, y = np.unique(y_raw, return_inverse=True)
    if classes.size < 2:
        raise ValueError("control_task_selectivity requires at least 2 classes")

    rng = np.random.default_rng(seed)
    counts = np.bincount(y, minlength=classes.size).astype(np.float64)
    probs = counts / counts.sum()
    if control_unit_ids is not None:
        if len(control_unit_ids) != y.shape[0]:
            raise ValueError("control_unit_ids length must match samples")
        unique_units = sorted({str(u) for u in control_unit_ids})
        unit_to_ctrl = {u: int(rng.choice(classes.size, p=probs)) for u in unique_units}
        y_ctrl = np.asarray([unit_to_ctrl[str(u)] for u in control_unit_ids], dtype=int)
    else:
        y_ctrl = rng.choice(classes.size, size=y.shape[0], p=probs).astype(int)

    true_acc = _eval_linear_probe_cv(x, y, n_splits=n_splits, seed=seed, c_reg=c_reg)
    ctrl_acc = _eval_linear_probe_cv(x, y_ctrl, n_splits=n_splits, seed=seed + 1, c_reg=c_reg)
    return {
        "schema": "spkreasoner.csl2.pillar3.control_task_selectivity.v1",
        "num_samples": int(x.shape[0]),
        "num_classes": int(classes.size),
        "true_accuracy": true_acc,
        "control_accuracy": ctrl_acc,
        "selectivity": float(true_acc - ctrl_acc) if math.isfinite(true_acc) and math.isfinite(ctrl_acc) else float("nan"),
    }


def online_codelength_mdl(
    representations: np.ndarray,
    labels: np.ndarray,
    *,
    fractions: Sequence[float] = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
    c_reg: float = 1.0,
    seed: int = 606060,
) -> dict[str, Any]:
    """Voita & Titov (2020) prequential online codelength (MDL) in bits."""
    x = np.asarray(representations, dtype=np.float64)
    y_raw = np.asarray(labels).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y_raw.shape[0]:
        raise ValueError(f"representations/labels shape mismatch: {x.shape} vs {y_raw.shape}")
    if np.any(~np.isfinite(x)):
        raise ValueError("representations must be finite")
    classes, y = np.unique(y_raw, return_inverse=True)
    num_classes = int(classes.size)
    if num_classes < 2:
        raise ValueError("online_codelength_mdl requires at least 2 classes")

    n = int(x.shape[0])
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    x_perm = x[order]
    y_perm = y[order]

    # Build strictly increasing cumulative block cutoffs ending at n
    cuts: list[int] = []
    for frac in sorted(set(float(f) for f in fractions if 0.0 < float(f) <= 1.0)):
        c = max(1, min(n, int(round(frac * n))))
        if not cuts or c > cuts[-1]:
            cuts.append(c)
    if not cuts or cuts[-1] != n:
        cuts.append(n)

    uniform_bits = float(n * math.log2(num_classes))
    block_bits: list[dict[str, Any]] = []

    # Block 0 encoded under uniform distribution
    t0 = cuts[0]
    b0_bits = float(t0 * math.log2(num_classes))
    total_bits = b0_bits
    block_bits.append({"block": 0, "start": 0, "end": t0, "bits": b0_bits, "bits_per_sample": math.log2(num_classes)})

    for b_idx in range(1, len(cuts)):
        prev_end = cuts[b_idx - 1]
        cur_end = cuts[b_idx]
        x_tr, y_tr = x_perm[:prev_end], y_perm[:prev_end]
        x_te, y_te = x_perm[prev_end:cur_end], y_perm[prev_end:cur_end]
        seen_classes = np.unique(y_tr)
        if seen_classes.size < 2:
            bits = float(len(y_te) * math.log2(num_classes))
        else:
            scaler = StandardScaler()
            x_tr_s = scaler.fit_transform(x_tr)
            x_te_s = scaler.transform(x_te)
            clf = LogisticRegression(C=float(c_reg), max_iter=500, solver="lbfgs")
            clf.fit(x_tr_s, y_tr)
            probs = clf.predict_proba(x_te_s)
            class_to_col = {int(c): idx for idx, c in enumerate(clf.classes_)}
            # Normalized full-alphabet smoothing so sum_c p_full(c) == 1.0 even with unseen classes
            eps = 1e-6
            bits = 0.0
            for row_i, lbl in enumerate(y_te):
                p_full = np.full(num_classes, eps / float(num_classes), dtype=np.float64)
                for cls_id, col in class_to_col.items():
                    p_full[cls_id] += (1.0 - eps) * float(probs[row_i, col])
                p_full /= float(np.sum(p_full))
                bits += -math.log2(max(float(p_full[int(lbl)]), 1e-12))
        total_bits += bits
        block_bits.append(
            {
                "block": b_idx,
                "start": prev_end,
                "end": cur_end,
                "bits": float(bits),
                "bits_per_sample": float(bits / max(1, cur_end - prev_end)),
            }
        )

    return {
        "schema": "spkreasoner.csl2.pillar3.online_mdl.v1",
        "num_samples": n,
        "num_classes": num_classes,
        "uniform_codelength_bits": uniform_bits,
        "online_codelength_bits": float(total_bits),
        "compression_ratio": float(uniform_bits / total_bits) if total_bits > 0 else float("nan"),
        "blocks": block_bits,
    }


@dataclass(frozen=True)
class LEACEEraser:
    """Closed-form LEACE (Belrose et al., 2023) least-squares linear concept eraser."""

    mean_h: np.ndarray  # [D]
    proj_matrix: np.ndarray  # [D, D], applied as mean_h + (H - mean_h) @ proj_matrix.T
    erased_rank: int
    pre_erasure_max_cov: float = 0.0
    post_erasure_max_cov: float = 0.0
    rel_erasure_residual: float = 0.0

    def erase_numpy(self, representations: np.ndarray) -> np.ndarray:
        h = np.asarray(representations, dtype=np.float64)
        return self.mean_h + (h - self.mean_h) @ self.proj_matrix.T

    def erase_torch(self, tensor: torch.Tensor) -> torch.Tensor:
        orig_dtype = tensor.dtype
        mean_t = torch.as_tensor(self.mean_h, device=tensor.device, dtype=torch.float64)
        proj_t = torch.as_tensor(self.proj_matrix.T, device=tensor.device, dtype=torch.float64)
        out = mean_t + (tensor.to(dtype=torch.float64) - mean_t) @ proj_t
        return out.to(dtype=orig_dtype)


def _max_abs_cross_cov(h: np.ndarray, labels: np.ndarray, num_classes: int | None = None) -> float:
    h_arr = np.asarray(h, dtype=np.float64)
    y_raw = np.asarray(labels).reshape(-1)
    classes, y_idx = np.unique(y_raw, return_inverse=True)
    k = int(num_classes) if num_classes is not None else int(classes.size)
    n = int(h_arr.shape[0])
    if n < 2 or k < 1:
        return 0.0
    z = np.zeros((n, max(k, int(classes.size))), dtype=np.float64)
    z[np.arange(n), y_idx] = 1.0
    hc = h_arr - h_arr.mean(axis=0)
    zc = z - z.mean(axis=0)
    return float(np.max(np.abs((hc.T @ zc) / float(n))))


def _max_abs_cross_corr(h: np.ndarray, labels: np.ndarray, num_classes: int | None = None) -> float:
    """Scale-invariant max |Corr(H_j, Z_k)| across active feature channels and classes."""
    h_arr = np.asarray(h, dtype=np.float64)
    y_raw = np.asarray(labels).reshape(-1)
    classes, y_idx = np.unique(y_raw, return_inverse=True)
    k = int(num_classes) if num_classes is not None else int(classes.size)
    n = int(h_arr.shape[0])
    if n < 2 or k < 1:
        return 0.0
    z = np.zeros((n, max(k, int(classes.size))), dtype=np.float64)
    z[np.arange(n), y_idx] = 1.0
    hc = h_arr - h_arr.mean(axis=0)
    zc = z - z.mean(axis=0)
    h_std = np.sqrt(np.mean(hc * hc, axis=0))
    z_std = np.sqrt(np.mean(zc * zc, axis=0))
    active_h = h_std > 1e-12
    active_z = z_std > 1e-12
    if not np.any(active_h) or not np.any(active_z):
        return 0.0
    corr = ((hc[:, active_h] / h_std[active_h]).T @ (zc[:, active_z] / z_std[active_z])) / float(n)
    return float(np.max(np.abs(corr)))


def fit_leace_eraser(
    representations: np.ndarray,
    labels: np.ndarray,
    *,
    eig_rel_tol: float = 1e-12,
    svd_rel_tol: float = 1e-10,
    verify_erasure: bool = True,
) -> LEACEEraser:
    """Fit exact closed-form LEACE linear eraser guaranteeing Cov(P(H), Z) = 0.

    Uses exact affine-equivariant diagonal preconditioning (unit-variance coordinates) prior
    to eigendecomposition so extreme LLM massive-activation scale ratios (e.g. 10^7+) never
    truncate concept-bearing directions.
    """
    h = np.asarray(representations, dtype=np.float64)
    y_raw = np.asarray(labels).reshape(-1)
    if h.ndim != 2 or h.shape[0] != y_raw.shape[0]:
        raise ValueError(f"representations/labels shape mismatch: {h.shape} vs {y_raw.shape}")
    if h.shape[0] < 2:
        raise ValueError("fit_leace_eraser requires at least 2 samples")
    if np.any(~np.isfinite(h)):
        raise ValueError("representations must be finite")

    classes, y_idx = np.unique(y_raw, return_inverse=True)
    n, d = h.shape
    z = np.zeros((n, classes.size), dtype=np.float64)
    z[np.arange(n), y_idx] = 1.0

    mean_h = h.mean(axis=0)
    mean_z = z.mean(axis=0)
    hc = h - mean_h
    zc = z - mean_z

    sigma_hz_raw = (hc.T @ zc) / float(n)
    pre_cov = float(np.max(np.abs(sigma_hz_raw))) if sigma_hz_raw.size else 0.0
    if pre_cov <= 0.0:
        return LEACEEraser(
            mean_h=mean_h,
            proj_matrix=np.eye(d, dtype=np.float64),
            erased_rank=0,
            pre_erasure_max_cov=0.0,
            post_erasure_max_cov=0.0,
            rel_erasure_residual=0.0,
        )

    # Diagonal scale preconditioning: LEACE is affine-equivariant under invertible diagonal scaling D,
    # collapsing condition numbers caused by massive activations while preserving exact optimality.
    scales = np.sqrt(np.mean(hc * hc, axis=0))
    active = scales > 0.0
    if not np.any(active):
        return LEACEEraser(
            mean_h=mean_h,
            proj_matrix=np.eye(d, dtype=np.float64),
            erased_rank=0,
            pre_erasure_max_cov=pre_cov,
            post_erasure_max_cov=pre_cov,
            rel_erasure_residual=1.0,
        )
    s_act = scales[active]
    hc_scaled = hc[:, active] / s_act[None, :]
    sigma_hh_s = (hc_scaled.T @ hc_scaled) / float(n)
    sigma_hz_s = (hc_scaled.T @ zc) / float(n)

    eigvals, eigvecs = np.linalg.eigh(sigma_hh_s)
    max_eig = float(np.max(eigvals)) if eigvals.size else 0.0
    if max_eig <= 0.0:
        return LEACEEraser(
            mean_h=mean_h,
            proj_matrix=np.eye(d, dtype=np.float64),
            erased_rank=0,
            pre_erasure_max_cov=pre_cov,
            post_erasure_max_cov=pre_cov,
            rel_erasure_residual=1.0,
        )

    keep = eigvals > max_eig * float(eig_rel_tol)
    q = eigvecs[:, keep]
    lam = eigvals[keep]
    sqrt_hh = (q * np.sqrt(lam)) @ q.T
    pinv_sqrt_hh = (q / np.sqrt(lam)) @ q.T

    m = pinv_sqrt_hh @ sigma_hz_s
    u, s, _vt = np.linalg.svd(m, full_matrices=False)
    if s.size == 0 or float(s[0]) <= 0.0:
        return LEACEEraser(
            mean_h=mean_h,
            proj_matrix=np.eye(d, dtype=np.float64),
            erased_rank=0,
            pre_erasure_max_cov=pre_cov,
            post_erasure_max_cov=pre_cov,
            rel_erasure_residual=1.0,
        )
    rank = int(np.sum(s > float(s[0]) * float(svd_rel_tol)))
    if rank == 0:
        return LEACEEraser(
            mean_h=mean_h,
            proj_matrix=np.eye(d, dtype=np.float64),
            erased_rank=0,
            pre_erasure_max_cov=pre_cov,
            post_erasure_max_cov=pre_cov,
            rel_erasure_residual=1.0,
        )

    u_r = u[:, :rank]
    proj_scaled = np.eye(int(np.sum(active)), dtype=np.float64) - (sqrt_hh @ u_r) @ (u_r.T @ pinv_sqrt_hh)
    # Transform oblique projection back from unit-variance coordinates: P = D @ P_scaled @ D^{-1}
    proj = np.eye(d, dtype=np.float64)
    act_idx = np.flatnonzero(active)
    proj_act = (s_act[:, None] * proj_scaled) / s_act[None, :]
    proj[np.ix_(act_idx, act_idx)] = proj_act

    h_erased = mean_h + hc @ proj.T
    post_cov = float(np.max(np.abs(((h_erased - h_erased.mean(axis=0)).T @ zc) / float(n))))
    rel_res = float(post_cov / max(pre_cov, 1e-12))
    if verify_erasure and pre_cov > 1e-12 and rel_res > 1e-4:
        raise RuntimeError(
            f"LEACE erasure verification failed: rel_erasure_residual={rel_res:.3e} "
            f"(pre_cov={pre_cov:.3e}, post_cov={post_cov:.3e})"
        )
    return LEACEEraser(
        mean_h=mean_h,
        proj_matrix=proj,
        erased_rank=rank,
        pre_erasure_max_cov=pre_cov,
        post_erasure_max_cov=post_cov,
        rel_erasure_residual=rel_res,
    )


def fit_random_subspace_eraser(
    representations: np.ndarray,
    rank: int,
    *,
    seed: int = 606060,
) -> LEACEEraser:
    """Equal-rank random-direction orthogonal erasure control matched to a LEACE eraser's rank.

    Samples an orthonormal basis of dimension `rank` inside the span of centered `representations`
    and projects it out, providing a matched-rank control for distortion, WER, and PPL checks.
    """
    h = np.asarray(representations, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] < 2:
        raise ValueError("fit_random_subspace_eraser requires a 2D array with >= 2 samples")
    if np.any(~np.isfinite(h)):
        raise ValueError("representations must be finite")
    r = int(rank)
    d = int(h.shape[1])
    mean_h = h.mean(axis=0)
    if r <= 0:
        return LEACEEraser(mean_h=mean_h, proj_matrix=np.eye(d, dtype=np.float64), erased_rank=0)
    if r >= d:
        return LEACEEraser(mean_h=mean_h, proj_matrix=np.zeros((d, d), dtype=np.float64), erased_rank=d)
    rng = np.random.default_rng(seed)
    hc = h - mean_h
    _u, s, vt = np.linalg.svd(hc, full_matrices=False)
    support_dim = int(np.sum(s > float(s[0]) * 1e-12)) if s.size and float(s[0]) > 0.0 else 0
    eff_r = min(r, support_dim)
    if eff_r == 0:
        return LEACEEraser(mean_h=mean_h, proj_matrix=np.eye(d, dtype=np.float64), erased_rank=0)
    basis_support = vt[:support_dim].T  # [D, support_dim]
    rand_mat = rng.normal(size=(support_dim, eff_r))
    q_rand, _ = np.linalg.qr(rand_mat, mode="reduced")
    u_r = basis_support @ q_rand  # [D, eff_r], orthonormal columns
    proj = np.eye(d, dtype=np.float64) - u_r @ u_r.T
    return LEACEEraser(mean_h=mean_h, proj_matrix=proj, erased_rank=eff_r)


def nonlinear_residual_probe(
    representations: np.ndarray,
    labels: np.ndarray,
    *,
    backend: str = "rbf_svc",
    n_splits: int = 5,
    seed: int = 606060,
) -> dict[str, Any]:
    """Evaluate whether nonlinear speaker structure survives after linear erasure (e.g. LEACE)."""
    x = np.asarray(representations, dtype=np.float64)
    y_raw = np.asarray(labels).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y_raw.shape[0]:
        raise ValueError(f"representations/labels shape mismatch: {x.shape} vs {y_raw.shape}")
    if np.any(~np.isfinite(x)):
        raise ValueError("representations must be finite")
    classes, y = np.unique(y_raw, return_inverse=True)
    if classes.size < 2:
        raise ValueError("nonlinear_residual_probe requires at least 2 classes")

    folds = _stratified_k_folds(y, n_splits=n_splits, seed=seed)
    correct = 0
    total = 0
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        if np.unique(y[train_idx]).size < 2:
            continue
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x[train_idx])
        x_te = scaler.transform(x[test_idx])
        if backend == "rbf_svc":
            clf = SVC(kernel="rbf", C=2.0, gamma="scale")
        elif backend == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=int(seed) + fold_idx)
        else:
            raise ValueError(f"unsupported nonlinear probe backend: {backend!r}")
        clf.fit(x_tr, y[train_idx])
        preds = clf.predict(x_te)
        correct += int(np.sum(preds == y[test_idx]))
        total += int(test_idx.size)
    acc = float(correct / total) if total > 0 else float("nan")
    chance = float(1.0 / classes.size)
    return {
        "schema": "spkreasoner.csl2.pillar3.nonlinear_residual_probe.v1",
        "backend": backend,
        "num_samples": int(x.shape[0]),
        "num_classes": int(classes.size),
        "accuracy": acc,
        "chance_accuracy": chance,
        "above_chance": float(acc - chance) if math.isfinite(acc) else float("nan"),
    }


def evaluate_leace_out_of_sample(
    representations: np.ndarray,
    labels: np.ndarray,
    *,
    test_fraction: float = 0.30,
    probe_train_fraction: float | None = None,
    nonlinear_backend: str = "rbf_svc",
    c_reg: float = 1.0,
    seed: int = 606060,
) -> dict[str, Any]:
    """Leak-free out-of-sample evaluation of LEACE vs equal-rank random subspace erasure.

    By default (`probe_train_fraction=None`), performs a strict **3-way stratified split**
    (`eraser_train` / `probe_train` / `holdout`) whenever every class has >= 2 non-holdout
    samples so post-erasure linear and nonlinear probes are trained on a partition completely
    disjoint from the LEACE eraser fit (avoiding the in-sample Cov=0 artifact). Set
    `probe_train_fraction=0.0` to explicitly select the legacy 2-way shared-train split.
    """
    x = np.asarray(representations, dtype=np.float64)
    y_raw = np.asarray(labels).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y_raw.shape[0]:
        raise ValueError(f"representations/labels shape mismatch: {x.shape} vs {y_raw.shape}")
    if np.any(~np.isfinite(x)):
        raise ValueError("representations must be finite")
    if not (0.05 <= float(test_fraction) <= 0.8):
        raise ValueError(f"test_fraction must lie in [0.05, 0.8], got {test_fraction}")
    if probe_train_fraction is not None and not (0.0 <= float(probe_train_fraction) < 1.0 - float(test_fraction)):
        raise ValueError(
            f"probe_train_fraction must lie in [0.0, 1 - test_fraction), got {probe_train_fraction}"
        )
    classes, y = np.unique(y_raw, return_inverse=True)
    if classes.size < 2:
        raise ValueError("evaluate_leace_out_of_sample requires at least 2 classes")

    rng = np.random.default_rng(seed)
    eraser_idx_list: list[int] = []
    probe_idx_list: list[int] = []
    test_idx_list: list[int] = []

    use_three_way = probe_train_fraction is None or float(probe_train_fraction) > 0.0
    if use_three_way:
        min_rem = min(
            int(np.sum(y == cls)) - max(1, int(round(int(np.sum(y == cls)) * float(test_fraction))))
            for cls in range(classes.size)
        )
        if min_rem < 2:
            if probe_train_fraction is not None:
                raise ValueError(
                    "each class needs >= 2 non-holdout samples for a disjoint 3-way eraser/probe/holdout split"
                )
            use_three_way = False

    for cls in range(classes.size):
        idx = np.flatnonzero(y == cls).copy()
        rng.shuffle(idx)
        n_te = max(1, int(round(idx.size * float(test_fraction))))
        rem = idx.size - n_te
        if rem < 1:
            raise ValueError(f"class {cls} has too few samples ({idx.size}) for train/holdout split")
        test_idx_list.extend(idx[:n_te].tolist())
        rem_idx = idx[n_te:]
        if use_three_way:
            if probe_train_fraction is None:
                n_probe = max(1, rem // 2)
            else:
                n_probe = max(1, min(rem - 1, int(round(idx.size * float(probe_train_fraction)))))
            probe_idx_list.extend(rem_idx[:n_probe].tolist())
            eraser_idx_list.extend(rem_idx[n_probe:].tolist())
        else:
            eraser_idx_list.extend(rem_idx.tolist())

    er_idx = np.sort(np.asarray(eraser_idx_list, dtype=int))
    te_idx = np.sort(np.asarray(test_idx_list, dtype=int))
    if use_three_way:
        pr_idx = np.sort(np.asarray(probe_idx_list, dtype=int))
        probe_split_mode = "disjoint_3way"
    else:
        pr_idx = er_idx
        probe_split_mode = "shared_eraser_train"

    x_er, y_er = x[er_idx], y[er_idx]
    x_pr, y_pr = x[pr_idx], y[pr_idx]
    x_te, y_te = x[te_idx], y[te_idx]

    leace = fit_leace_eraser(x_er, y_er)
    rand_ctrl = fit_random_subspace_eraser(x_er, leace.erased_rank, seed=seed)

    x_pr_leace = leace.erase_numpy(x_pr)
    x_te_leace = leace.erase_numpy(x_te)
    x_pr_rand = rand_ctrl.erase_numpy(x_pr)
    x_te_rand = rand_ctrl.erase_numpy(x_te)

    def _fit_eval_linear(tr_feat: np.ndarray, te_feat: np.ndarray) -> float:
        scaler = StandardScaler()
        clf = LogisticRegression(C=float(c_reg), max_iter=500, solver="lbfgs")
        clf.fit(scaler.fit_transform(tr_feat), y_pr)
        return float(np.mean(clf.predict(scaler.transform(te_feat)) == y_te))

    def _fit_eval_nonlinear(tr_feat: np.ndarray, te_feat: np.ndarray) -> float:
        scaler = StandardScaler()
        if nonlinear_backend == "rbf_svc":
            clf: Any = SVC(kernel="rbf", C=2.0, gamma="scale")
        elif nonlinear_backend == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=int(seed))
        else:
            raise ValueError(f"unsupported nonlinear_backend: {nonlinear_backend!r}")
        clf.fit(scaler.fit_transform(tr_feat), y_pr)
        return float(np.mean(clf.predict(scaler.transform(te_feat)) == y_te))

    def _rel_l2_distortion(orig: np.ndarray, mod: np.ndarray) -> float:
        denom = np.maximum(np.linalg.norm(orig, axis=1), 1e-12)
        return float(np.mean(np.linalg.norm(mod - orig, axis=1) / denom))

    return {
        "schema": "spkreasoner.csl2.pillar3.leace_out_of_sample.v1",
        "probe_split_mode": probe_split_mode,
        "num_train": int(er_idx.size + (pr_idx.size if use_three_way else 0)),
        "num_eraser_train": int(er_idx.size),
        "num_probe_train": int(pr_idx.size),
        "num_holdout": int(te_idx.size),
        "num_classes": int(classes.size),
        "chance_accuracy": float(1.0 / classes.size),
        "leace_rank": int(leace.erased_rank),
        "random_control_rank": int(rand_ctrl.erased_rank),
        "train_cov_pre": float(leace.pre_erasure_max_cov),
        "train_cov_post_leace": float(leace.post_erasure_max_cov),
        "holdout_cov_pre": _max_abs_cross_cov(x_te, y_te, classes.size),
        "holdout_cov_post_leace": _max_abs_cross_cov(x_te_leace, y_te, classes.size),
        "holdout_cov_post_random": _max_abs_cross_cov(x_te_rand, y_te, classes.size),
        "holdout_max_corr_pre": _max_abs_cross_corr(x_te, y_te, classes.size),
        "holdout_max_corr_post_leace": _max_abs_cross_corr(x_te_leace, y_te, classes.size),
        "holdout_max_corr_post_random": _max_abs_cross_corr(x_te_rand, y_te, classes.size),
        "holdout_linear_acc_pre": _fit_eval_linear(x_pr, x_te),
        "holdout_linear_acc_post_leace": _fit_eval_linear(x_pr_leace, x_te_leace),
        "holdout_linear_acc_post_random": _fit_eval_linear(x_pr_rand, x_te_rand),
        "holdout_nonlinear_acc_post_leace": _fit_eval_nonlinear(x_pr_leace, x_te_leace),
        "holdout_rel_l2_distortion_leace": _rel_l2_distortion(x_te, x_te_leace),
        "holdout_rel_l2_distortion_random": _rel_l2_distortion(x_te, x_te_rand),
    }


@dataclass(frozen=True)
class MinimalPairPatchSpec:
    """Validated same-text, different-speaker minimal pair for confound-free audio-token patching."""

    donor_utt: str
    recipient_utt: str
    donor_speaker: str
    recipient_speaker: str
    normalized_text: str


def build_minimal_pair_patch_spec(
    donor_utt: str,
    recipient_utt: str,
    *,
    donor_text: str,
    recipient_text: str,
    donor_speaker: str,
    recipient_speaker: str,
    require_same_text: bool = True,
) -> MinimalPairPatchSpec:
    """Enforce same-text, different-speaker minimal pair (e.g. VCTK parallel sentences) to avoid content confounds."""
    norm_d = " ".join(str(donor_text).strip().lower().split())
    norm_r = " ".join(str(recipient_text).strip().lower().split())
    if str(donor_speaker).strip() == str(recipient_speaker).strip():
        raise ValueError("minimal-pair patching requires distinct donor and recipient speakers")
    if require_same_text and (not norm_d or norm_d != norm_r):
        raise ValueError(
            f"minimal-pair patching requires identical transcript text to avoid content confounds: {norm_d!r} != {norm_r!r}"
        )
    return MinimalPairPatchSpec(
        donor_utt=str(donor_utt),
        recipient_utt=str(recipient_utt),
        donor_speaker=str(donor_speaker),
        recipient_speaker=str(recipient_speaker),
        normalized_text=norm_d,
    )


class DecoderHookController:
    """Reusable PyTorch forward-hook controller for decoder capture, LEACE erasure, and token patching."""

    def __init__(self, layer_modules: Mapping[int, torch.nn.Module]) -> None:
        self.layer_modules = dict(layer_modules)
        self._handles: list[Any] = []
        self.captured: dict[int, torch.Tensor] = {}
        self.patch_applied_count: int = 0
        self.patch_skipped_count: int = 0
        self._forward_call_counts: dict[int, int] = {}
        self._leace_call_counts: dict[int, int] = {}

    def reset_pass_state(self) -> None:
        """Reset per-generation forward counters (both audio-patch and LEACE) and captured prefill states."""
        self.captured.clear()
        self.patch_applied_count = 0
        self.patch_skipped_count = 0
        self._forward_call_counts.clear()
        self._leace_call_counts.clear()

    @staticmethod
    def _unpack_output(output: Any) -> tuple[torch.Tensor, bool, tuple[Any, ...]]:
        if isinstance(output, tuple):
            return output[0], True, output[1:]
        return output, False, ()

    @staticmethod
    def _repack_output(tensor: torch.Tensor, was_tuple: bool, tail: tuple[Any, ...]) -> Any:
        return (tensor, *tail) if was_tuple else tensor

    def attach_capture(
        self,
        layers: Sequence[int],
        *,
        detach_cpu: bool = True,
        capture_prefill_only: bool = True,
    ) -> "DecoderHookController":
        self.captured.clear()
        for layer_idx in layers:
            module = self.layer_modules[int(layer_idx)]

            def _hook(
                _mod: torch.nn.Module,
                _inp: Any,
                out: Any,
                idx: int = int(layer_idx),
                prefill_only: bool = bool(capture_prefill_only),
            ) -> Any:
                if prefill_only and idx in self.captured:
                    return out
                hidden, _is_tup, _tail = self._unpack_output(out)
                self.captured[idx] = hidden.detach().cpu() if detach_cpu else hidden.detach()
                return out

            self._handles.append(module.register_forward_hook(_hook))
        return self

    def attach_leace_intervention(
        self,
        erasers_by_layer: Mapping[int, LEACEEraser],
        *,
        token_slice: slice | None = None,
        first_pass_only: bool = False,
    ) -> "DecoderHookController":
        self._leace_call_counts.clear()
        for layer_idx, eraser in erasers_by_layer.items():
            module = self.layer_modules[int(layer_idx)]

            def _hook(
                _mod: torch.nn.Module,
                _inp: Any,
                out: Any,
                idx: int = int(layer_idx),
                er: LEACEEraser = eraser,
                slc: slice | None = token_slice,
                once: bool = bool(first_pass_only),
            ) -> Any:
                call_num = self._leace_call_counts.get(idx, 0)
                self._leace_call_counts[idx] = call_num + 1
                if once and call_num > 0:
                    return out
                hidden, is_tup, tail = self._unpack_output(out)
                patched = hidden.clone()
                if slc is None:
                    patched = er.erase_torch(patched)
                else:
                    patched[:, slc, :] = er.erase_torch(patched[:, slc, :])
                return self._repack_output(patched, is_tup, tail)

            self._handles.append(module.register_forward_hook(_hook))
        return self

    def attach_audio_token_patch(
        self,
        donor_states_by_layer: Mapping[int, torch.Tensor],
        *,
        token_slice: slice,
        first_pass_only: bool = True,
        strict: bool = True,
    ) -> "DecoderHookController":
        self.patch_applied_count = 0
        self.patch_skipped_count = 0
        self._forward_call_counts.clear()
        for layer_idx, donor in donor_states_by_layer.items():
            module = self.layer_modules[int(layer_idx)]

            def _hook(
                _mod: torch.nn.Module,
                _inp: Any,
                out: Any,
                idx: int = int(layer_idx),
                donor_t: torch.Tensor = donor,
                slc: slice = token_slice,
                once: bool = bool(first_pass_only),
                is_strict: bool = bool(strict),
            ) -> Any:
                call_num = self._forward_call_counts.get(idx, 0)
                self._forward_call_counts[idx] = call_num + 1
                # first_pass_only strictly limits patching to the initial prefill pass (call_num == 0)
                if once and call_num > 0:
                    self.patch_skipped_count += 1
                    return out
                hidden, is_tup, tail = self._unpack_output(out)
                if hidden.ndim != 3 or donor_t.ndim != 3:
                    if is_strict:
                        raise ValueError(
                            f"layer {idx} audio patch expects 3D [B, T, D] tensors, got hidden={tuple(hidden.shape)} donor={tuple(donor_t.shape)}"
                        )
                    self.patch_skipped_count += 1
                    return out
                if int(donor_t.shape[0]) != int(hidden.shape[0]) or int(donor_t.shape[2]) != int(hidden.shape[2]):
                    if is_strict:
                        raise ValueError(
                            f"layer {idx} audio patch batch/dim mismatch: hidden={tuple(hidden.shape)} donor={tuple(donor_t.shape)}"
                        )
                    self.patch_skipped_count += 1
                    return out
                seq_len = int(hidden.shape[1])
                start, stop, step = slc.indices(seq_len)
                target_len = len(range(start, stop, step))
                if target_len == 0:
                    if is_strict:
                        raise ValueError(f"layer {idx} audio patch slice {slc} resolved to empty range for seq_len={seq_len}")
                    self.patch_skipped_count += 1
                    return out
                src = donor_t.to(device=hidden.device, dtype=hidden.dtype)
                patched = hidden.clone()
                if src.shape[1] == seq_len:
                    patched[:, slc, :] = src[:, slc, :]
                elif src.shape[1] == target_len:
                    patched[:, slc, :] = src
                else:
                    if is_strict:
                        raise ValueError(
                            f"layer {idx} audio patch length mismatch: donor T={int(src.shape[1])} incompatible with seq_len={seq_len} or slice len={target_len}"
                        )
                    self.patch_skipped_count += 1
                    return out
                self.patch_applied_count += 1
                return self._repack_output(patched, is_tup, tail)

            self._handles.append(module.register_forward_hook(_hook))
        return self

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "DecoderHookController":
        return self

    def __exit__(self, *args: Any) -> None:
        self.remove()
