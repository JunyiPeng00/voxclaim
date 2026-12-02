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
            # Smooth unseen classes slightly so log2 never explodes if an unseen class appears in test block
            eps = 1e-6
            bits = 0.0
            for row_i, lbl in enumerate(y_te):
                col = class_to_col.get(int(lbl))
                p = float(probs[row_i, col]) if col is not None else eps
                bits += -math.log2(max(p, 1e-12))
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

    def erase_numpy(self, representations: np.ndarray) -> np.ndarray:
        h = np.asarray(representations, dtype=np.float64)
        return self.mean_h + (h - self.mean_h) @ self.proj_matrix.T

    def erase_torch(self, tensor: torch.Tensor) -> torch.Tensor:
        orig_dtype = tensor.dtype
        mean_t = torch.as_tensor(self.mean_h, device=tensor.device, dtype=torch.float32)
        proj_t = torch.as_tensor(self.proj_matrix.T, device=tensor.device, dtype=torch.float32)
        out = mean_t + (tensor.float() - mean_t) @ proj_t
        return out.to(dtype=orig_dtype)


def fit_leace_eraser(
    representations: np.ndarray,
    labels: np.ndarray,
    *,
    eig_rel_tol: float = 1e-12,
    svd_rel_tol: float = 1e-10,
) -> LEACEEraser:
    """Fit exact closed-form LEACE linear eraser guaranteeing Cov(P(H), Z) = 0."""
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

    sigma_hh = (hc.T @ hc) / float(n)
    sigma_hz = (hc.T @ zc) / float(n)

    eigvals, eigvecs = np.linalg.eigh(sigma_hh)
    max_eig = float(np.max(eigvals)) if eigvals.size else 0.0
    if max_eig <= 0.0:
        return LEACEEraser(mean_h=mean_h, proj_matrix=np.eye(d, dtype=np.float64), erased_rank=0)

    keep = eigvals > max_eig * float(eig_rel_tol)
    q = eigvecs[:, keep]
    lam = eigvals[keep]
    sqrt_hh = (q * np.sqrt(lam)) @ q.T
    pinv_sqrt_hh = (q / np.sqrt(lam)) @ q.T

    m = pinv_sqrt_hh @ sigma_hz
    u, s, _vt = np.linalg.svd(m, full_matrices=False)
    if s.size == 0 or float(s[0]) <= 0.0:
        return LEACEEraser(mean_h=mean_h, proj_matrix=np.eye(d, dtype=np.float64), erased_rank=0)
    rank = int(np.sum(s > float(s[0]) * float(svd_rel_tol)))
    if rank == 0:
        return LEACEEraser(mean_h=mean_h, proj_matrix=np.eye(d, dtype=np.float64), erased_rank=0)

    u_r = u[:, :rank]
    # Oblique LEACE projection: P = I - Sigma_HH^{1/2} U_r U_r^T Sigma_HH^{+1/2}
    # Guarantees P @ Sigma_HZ = 0 while minimizing E[||P(H) - H||^2].
    proj = np.eye(d, dtype=np.float64) - (sqrt_hh @ u_r) @ (u_r.T @ pinv_sqrt_hh)
    return LEACEEraser(mean_h=mean_h, proj_matrix=proj, erased_rank=rank)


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
        self._patched_layers_once: set[int] = set()

    @staticmethod
    def _unpack_output(output: Any) -> tuple[torch.Tensor, bool, tuple[Any, ...]]:
        if isinstance(output, tuple):
            return output[0], True, output[1:]
        return output, False, ()

    @staticmethod
    def _repack_output(tensor: torch.Tensor, was_tuple: bool, tail: tuple[Any, ...]) -> Any:
        return (tensor, *tail) if was_tuple else tensor

    def attach_capture(self, layers: Sequence[int], *, detach_cpu: bool = True) -> "DecoderHookController":
        self.captured.clear()
        for layer_idx in layers:
            module = self.layer_modules[int(layer_idx)]

            def _hook(_mod: torch.nn.Module, _inp: Any, out: Any, idx: int = int(layer_idx)) -> Any:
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
    ) -> "DecoderHookController":
        for layer_idx, eraser in erasers_by_layer.items():
            module = self.layer_modules[int(layer_idx)]

            def _hook(
                _mod: torch.nn.Module,
                _inp: Any,
                out: Any,
                er: LEACEEraser = eraser,
                slc: slice | None = token_slice,
            ) -> Any:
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
    ) -> "DecoderHookController":
        self._patched_layers_once.clear()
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
            ) -> Any:
                if once and idx in self._patched_layers_once:
                    self.patch_skipped_count += 1
                    return out
                hidden, is_tup, tail = self._unpack_output(out)
                seq_len = int(hidden.shape[1])
                start, stop, step = slc.indices(seq_len)
                target_len = len(range(start, stop, step))
                if target_len == 0:
                    self.patch_skipped_count += 1
                    return out
                src = donor_t.to(device=hidden.device, dtype=hidden.dtype)
                patched = hidden.clone()
                if src.shape[1] == seq_len:
                    patched[:, slc, :] = src[:, slc, :]
                elif src.shape[1] == target_len:
                    patched[:, slc, :] = src
                else:
                    self.patch_skipped_count += 1
                    return out
                self.patch_applied_count += 1
                if once:
                    self._patched_layers_once.add(idx)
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
