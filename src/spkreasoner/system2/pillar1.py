from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from spkreasoner.core.metrics import cllr_from_loglr, eer, metric_block, min_cllr_pav, min_dcf

from .calibration import CalibrationBundle, LogisticHead, fit_logistic_head
from .core import TIERS, binary_label, enfsi_strength_label, mask_id
from .trace_ops import (
    calibrated_decisive_tier,
    conflict_flag,
    detect_perceptual_claim,
    evidence_by_tier,
    format_float,
    fuse_evidence,
    rendered_report,
)


def _validate_binary_labels(labels: np.ndarray) -> np.ndarray:
    y_raw = np.asarray(labels, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(y_raw)) or not np.all((y_raw == 0.0) | (y_raw == 1.0)):
        raise ValueError("labels must be exact binary values (0 or 1)")
    return y_raw.astype(np.int64)


def _build_cv_folds(
    n_samples: int,
    labels: np.ndarray,
    *,
    speaker_groups: Sequence[str] | None = None,
    speaker_pairs: Sequence[tuple[str, str]] | None = None,
    n_splits: int = 5,
    seed: int = 606060,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Deterministic K-fold split with explicit dual-endpoint speaker-disjointness auditing.

    - When `speaker_pairs` (enroll_speaker, test_speaker) is provided, speakers are partitioned
      into K disjoint sets S_0..S_{K-1}; fold k trains strictly on trials with BOTH endpoints
      outside S_k and tests strictly on trials with BOTH endpoints inside S_k (zero overlap on
      either trial endpoint; cross-partition impostors are excluded and audited explicitly).
    - When only single-sided `speaker_groups` is provided, groups are kept disjoint across folds
      and `cv_disjointness` is reported honestly as `"single_group_only"`.
    - When neither is provided, falls back to stratified trial splits (`"trial_stratified_only"`).
    """
    k = max(2, int(n_splits))
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples, dtype=int)

    if speaker_pairs is not None:
        if len(speaker_pairs) != n_samples:
            raise ValueError(f"speaker_pairs length {len(speaker_pairs)} != n_samples {n_samples}")
        pairs = [(str(e), str(t)) for e, t in speaker_pairs]
        unique_spks = sorted({s for pair in pairs for s in pair})
        if len(unique_spks) < 2:
            raise ValueError("need at least 2 distinct speakers for dual-endpoint speaker-disjoint CV")
        eff_k = min(k, len(unique_spks))
        perm_spks = np.asarray(unique_spks, dtype=object)
        rng.shuffle(perm_spks)
        spk_folds = [set(chunk.tolist()) for chunk in np.array_split(perm_spks, eff_k)]
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        evaluated_mask = np.zeros(n_samples, dtype=bool)
        for test_spks in spk_folds:
            test_mask = np.asarray([(e in test_spks and t in test_spks) for e, t in pairs], dtype=bool)
            train_mask = np.asarray([(e not in test_spks and t not in test_spks) for e, t in pairs], dtype=bool)
            train_idx = indices[train_mask]
            test_idx = indices[test_mask]
            if train_idx.size > 0 and test_idx.size > 0:
                tr_spks = {s for idx in train_idx for s in pairs[int(idx)]}
                te_spks = {s for idx in test_idx for s in pairs[int(idx)]}
                if not tr_spks.isdisjoint(te_spks):
                    raise RuntimeError("internal error: dual-endpoint train/test speaker overlap detected")
                folds.append((train_idx, test_idx))
                evaluated_mask[test_idx] = True
        if not folds:
            raise ValueError("could not form non-empty dual-endpoint speaker-disjoint folds")
        n_eval = int(np.sum(evaluated_mask))
        audit = {
            "cv_disjointness": "dual_endpoint_strict",
            "speaker_disjoint_cv": True,
            "dual_endpoint_speaker_disjoint": True,
            "num_unique_speakers": len(unique_spks),
            "num_folds": len(folds),
            "n_total": int(n_samples),
            "n_evaluated": n_eval,
            "n_excluded_cross_partition": int(n_samples - n_eval),
            "train_test_speaker_overlap": 0,
            "evaluated_indices": np.flatnonzero(evaluated_mask),
        }
        return folds, audit

    if speaker_groups is None:
        pos = indices[labels == 1].copy()
        neg = indices[labels == 0].copy()
        rng.shuffle(pos)
        rng.shuffle(neg)
        pos_folds = np.array_split(pos, k)
        neg_folds = np.array_split(neg, k)
        folds = []
        for fold_idx in range(k):
            test_idx = np.sort(np.concatenate([pos_folds[fold_idx], neg_folds[fold_idx]]))
            train_mask = np.ones(n_samples, dtype=bool)
            train_mask[test_idx] = False
            folds.append((indices[train_mask], test_idx))
        audit = {
            "cv_disjointness": "trial_stratified_only",
            "speaker_disjoint_cv": False,
            "dual_endpoint_speaker_disjoint": False,
            "num_folds": len(folds),
            "n_total": int(n_samples),
            "n_evaluated": int(n_samples),
            "n_excluded_cross_partition": 0,
            "evaluated_indices": indices,
        }
        return folds, audit

    if len(speaker_groups) != n_samples:
        raise ValueError(f"speaker_groups length {len(speaker_groups)} != n_samples {n_samples}")
    unique_groups = sorted({str(g) for g in speaker_groups})
    if len(unique_groups) < 2:
        raise ValueError("need at least 2 distinct speaker groups for speaker-disjoint CV")
    eff_k = min(k, len(unique_groups))
    perm_groups = np.asarray(unique_groups, dtype=object)
    rng.shuffle(perm_groups)
    group_folds = [set(chunk.tolist()) for chunk in np.array_split(perm_groups, eff_k)]
    folds = []
    for test_groups in group_folds:
        test_mask = np.asarray([str(g) in test_groups for g in speaker_groups], dtype=bool)
        train_idx = indices[~test_mask]
        test_idx = indices[test_mask]
        if train_idx.size > 0 and test_idx.size > 0:
            folds.append((train_idx, test_idx))
    if not folds:
        raise ValueError("could not form non-empty speaker-disjoint folds")
    audit = {
        "cv_disjointness": "single_group_only",
        "speaker_disjoint_cv": True,
        "dual_endpoint_speaker_disjoint": False,
        "num_unique_groups": len(unique_groups),
        "num_folds": len(folds),
        "n_total": int(n_samples),
        "n_evaluated": int(n_samples),
        "n_excluded_cross_partition": 0,
        "evaluated_indices": indices,
    }
    return folds, audit


def _speaker_disjoint_folds(
    n_samples: int,
    labels: np.ndarray,
    speaker_groups: Sequence[str] | None,
    n_splits: int = 5,
    seed: int = 606060,
    *,
    speaker_pairs: Sequence[tuple[str, str]] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Backward-compatible wrapper returning only the fold index pairs."""
    folds, _ = _build_cv_folds(
        n_samples,
        labels,
        speaker_groups=speaker_groups,
        speaker_pairs=speaker_pairs,
        n_splits=n_splits,
        seed=seed,
    )
    return folds


@dataclass(frozen=True)
class RawT1Calibrator:
    """Calibrator for bounded raw T1 similarity scores [0, 1] without AS-Norm."""

    mode: str  # "affine" or "pav_table"
    head: LogisticHead | None = None
    bin_edges: tuple[float, ...] = ()
    bin_llrs: tuple[float, ...] = ()
    bin_support: tuple[int, ...] = ()
    dirichlet_alpha: float = 0.5

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        s = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        if np.any(~np.isfinite(s)):
            raise ValueError("raw T1 scores must be finite")
        if self.mode == "affine":
            assert self.head is not None
            return self.head.transform(s).astype(np.float64)
        if self.mode == "pav_table":
            if not self.bin_edges:
                return np.zeros_like(s, dtype=np.float64)
            edges = np.asarray(self.bin_edges, dtype=np.float64)
            llrs = np.asarray(self.bin_llrs, dtype=np.float64)
            idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(llrs) - 1)
            return llrs[idx].astype(np.float64)
        raise ValueError(f"unknown RawT1Calibrator mode: {self.mode}")


def fit_raw_t1_calibrator(
    raw_scores: np.ndarray,
    labels: np.ndarray,
    *,
    mode: str = "affine",
    dirichlet_alpha: float = 0.5,
    head_id: str = "raw_t1_v2",
    check_unit_interval: bool = True,
) -> RawT1Calibrator:
    """Fit bounded raw-T1 calibrator (balanced affine log-LR or Dirichlet-smoothed weighted PAV table)."""
    s = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    y = _validate_binary_labels(labels)
    if s.shape[0] != y.shape[0]:
        raise ValueError("raw_scores and labels length mismatch")
    if s.size == 0:
        raise ValueError("raw_scores must be non-empty")
    if np.any(~np.isfinite(s)):
        raise ValueError("raw_scores must be finite")
    if check_unit_interval and (float(np.min(s)) < -1e-9 or float(np.max(s)) > 1.0 + 1e-9):
        raise ValueError(f"raw T1 scores expected in [0, 1], got range [{np.min(s):.4f}, {np.max(s):.4f}]")
    if mode == "affine":
        head = fit_logistic_head(head_id, ("T1",), s, y, balance_classes=True)
        return RawT1Calibrator(mode="affine", head=head)
    if mode == "pav_table":
        alpha = float(dirichlet_alpha)
        if not (math.isfinite(alpha) and alpha > 0.0):
            raise ValueError("dirichlet_alpha must be finite and > 0 for smoothed PAV table")
        unique_s, inv = np.unique(s, return_inverse=True)
        n_bins = int(unique_s.size)
        n_tar = int(np.sum(y == 1))
        n_non = int(np.sum(y == 0))
        support = np.bincount(inv, minlength=n_bins).astype(int)
        if n_tar == 0 or n_non == 0:
            raise ValueError("fit_raw_t1_calibrator(mode='pav_table') requires both target and non-target labels")
        tar_counts = np.bincount(inv, weights=(y == 1).astype(np.float64), minlength=n_bins)
        non_counts = np.bincount(inv, weights=(y == 0).astype(np.float64), minlength=n_bins)
        # Symmetric B-bin Dirichlet smoothing BEFORE weighted PAV so the resulting isotonic log-LRs
        # exactly minimize the smoothed equal-prior C_llr without post-hoc monotonicity distortion.
        w_tar = 0.5 * (tar_counts + alpha) / (float(n_tar) + float(n_bins) * alpha)
        w_non = 0.5 * (non_counts + alpha) / (float(n_non) + float(n_bins) * alpha)
        blocks: list[list[float | int]] = []
        for g in range(n_bins):
            bt = float(w_tar[g])
            bn = float(w_non[g])
            start = g
            end = g
            while blocks:
                pt = float(blocks[-1][0])
                pn = float(blocks[-1][1])
                if pt * bn > bt * pn:
                    prev = blocks.pop()
                    bt += float(prev[0])
                    bn += float(prev[1])
                    start = int(prev[2])
                else:
                    break
            blocks.append([bt, bn, start, end])
        smoothed_llrs = np.empty(n_bins, dtype=np.float64)
        for bt_val, bn_val, start_g, end_g in blocks:
            smoothed_llrs[int(start_g) : int(end_g) + 1] = float(math.log(float(bt_val) / float(bn_val)))
        return RawT1Calibrator(
            mode="pav_table",
            bin_edges=tuple(float(v) for v in unique_s),
            bin_llrs=tuple(float(v) for v in smoothed_llrs),
            bin_support=tuple(int(v) for v in support),
            dirichlet_alpha=alpha,
        )
    raise ValueError(f"unsupported mode: {mode!r}")


def _fit_predict_fold_llr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    backend: str = "logistic",
    seed: int = 606060,
) -> tuple[np.ndarray, int]:
    """Fit a linear or nonlinear fusion backend on a training fold and emit calibrated held-out log-LRs.

    Returns (log_lrs, convergence_warning_count).
    """
    if np.any(~np.isfinite(x_train)) or np.any(~np.isfinite(x_test)):
        raise ValueError("fold features contain non-finite values")
    if np.unique(y_train).size < 2 or np.unique(x_train, axis=0).shape[0] < 2:
        # Uninformative fold (single class or constant features) -> exact neutral log-LR = 0.0
        return np.zeros(x_test.shape[0], dtype=np.float64), 0
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    prior_log_odds = math.log(n_pos / n_neg)

    if backend == "logistic":
        # fit_logistic_head(balance_classes=True) already returns balanced log-LR (no prior subtraction!)
        head = fit_logistic_head(
            "cv_logistic",
            tuple(f"f{i}" for i in range(x_train.shape[1])),
            x_train,
            y_train,
            balance_classes=True,
        )
        return head.transform(x_test).astype(np.float64), 0

    if backend == "mlp":
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_train)
        x_te_s = scaler.transform(x_test)
        use_es = bool(x_train.shape[0] >= 1000 and min(int(n_pos), int(n_neg)) >= 100)
        clf = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            alpha=1e-2,
            max_iter=800,
            random_state=int(seed),
            early_stopping=use_es,
            n_iter_no_change=20,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(x_tr_s, y_train)
        n_conv_warn = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))
        probs = np.clip(clf.predict_proba(x_te_s)[:, 1], 1e-6, 1.0 - 1e-6)
        return (np.log(probs / (1.0 - probs)) - prior_log_odds).astype(np.float64), n_conv_warn

    if backend == "hist_gbdt":
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=100,
            learning_rate=0.05,
            min_samples_leaf=max(5, min(20, x_train.shape[0] // 20)),
            random_state=int(seed),
        )
        clf.fit(x_train, y_train)
        probs = np.clip(clf.predict_proba(x_test)[:, 1], 1e-6, 1.0 - 1e-6)
        return (np.log(probs / (1.0 - probs)) - prior_log_odds).astype(np.float64), 0

    raise ValueError(f"unsupported backend {backend!r}; expected one of 'logistic', 'mlp', 'hist_gbdt'")


def operational_verbalizability_gap(
    scores_by_scorer: Mapping[str, np.ndarray],
    labels: np.ndarray,
    *,
    backend: str = "logistic",
    attribute_inventory: Sequence[str] | None = None,
    speaker_groups: Sequence[str] | None = None,
    speaker_pairs: Sequence[tuple[str, str]] | None = None,
    n_splits: int = 5,
    seed: int = 606060,
    named_key: str = "named_only",
    residual_key: str = "residual_only",
    full_key: str = "full_only",
) -> dict[str, Any]:
    """Empirical operational verbalizability gap relative to an explicit attribute inventory & backend family.

    Pass `speaker_pairs=[(enroll_spk, test_spk), ...]` for strict dual-endpoint speaker-disjoint
    verification CV (zero speaker overlap on either trial endpoint).
    """
    y = _validate_binary_labels(labels)
    folds, cv_audit = _build_cv_folds(
        y.shape[0],
        y,
        speaker_groups=speaker_groups,
        speaker_pairs=speaker_pairs,
        n_splits=n_splits,
        seed=seed,
    )
    eval_idx = cv_audit["evaluated_indices"]

    per_scorer: dict[str, dict[str, Any]] = {}
    for name, raw in sorted(scores_by_scorer.items()):
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 1:
            x = arr.reshape(-1, 1)
        elif arr.ndim == 2:
            x = arr
        else:
            raise ValueError(f"scorer {name!r} must be 1D or 2D, got shape {arr.shape}")
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"scorer {name!r} row count {x.shape[0]} != labels {y.shape[0]}")
        if np.any(~np.isfinite(x)):
            raise ValueError(f"scorer {name!r} contains non-finite values")

        cv_llr = np.full(y.shape[0], np.nan, dtype=np.float64)
        conv_warnings = 0
        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            preds, n_warn = _fit_predict_fold_llr(
                x[train_idx],
                y[train_idx],
                x[test_idx],
                backend=backend,
                seed=int(seed) + fold_idx,
            )
            cv_llr[test_idx] = preds
            conv_warnings += n_warn

        eval_llr = cv_llr[eval_idx]
        eval_y = y[eval_idx]
        if np.any(~np.isfinite(eval_llr)):
            raise ValueError(f"scorer {name!r} produced non-finite out-of-fold predictions")
        mb = metric_block(eval_llr, eval_y, scores_are_loglr=True)
        cv_pav = float(mb["cllr_min_pav"])
        raw_pav = float(min_cllr_pav(arr.reshape(-1)[eval_idx], eval_y)) if arr.ndim == 1 else None
        cllr_act = float(mb["cllr_actual"]) if mb["cllr_actual"] is not None else float("nan")
        per_scorer[name] = {
            "backend": backend,
            "n_evaluated": int(eval_y.shape[0]),
            "n_pos_evaluated": int(np.sum(eval_y == 1)),
            "n_neg_evaluated": int(np.sum(eval_y == 0)),
            "convergence_warnings": int(conv_warnings),
            "eer": float(mb["eer"]),
            "min_dcf_0p01": float(mb["min_dcf_0p01"]),
            "auc": float(mb["auc"]),
            "cllr_min_pav": cv_pav,
            "cllr_min_pav_diagnostic_note": "In-sample PAV discrimination diagnostic on OOF scores (not held-out calibration).",
            "cllr_min_pav_raw_1d": raw_pav,
            "cllr_actual_cv": cllr_act,
            "calibration_loss_cv": float(cllr_act - cv_pav) if math.isfinite(cllr_act) and math.isfinite(cv_pav) else float("nan"),
            "operational_info_bits": max(0.0, 1.0 - cv_pav) if math.isfinite(cv_pav) else float("nan"),
            "info_bits_bound": max(0.0, 1.0 - cv_pav) if math.isfinite(cv_pav) else float("nan"),
        }

    cv_summary = {k: v for k, v in cv_audit.items() if k != "evaluated_indices"}
    gap: dict[str, Any] = {
        **cv_summary,
        "backend": backend,
        "attribute_inventory": list(attribute_inventory) if attribute_inventory is not None else None,
        "named_key": named_key,
        "residual_key": residual_key,
        "full_key": full_key,
        "scope_note": (
            "Empirical operational gap relative to the specified attribute_inventory and backend family; "
            "not an open-set theoretical upper bound."
        ),
    }
    if named_key in per_scorer and full_key in per_scorer:
        i_named = float(per_scorer[named_key]["operational_info_bits"])
        i_full = float(per_scorer[full_key]["operational_info_bits"])
        i_resid = float(per_scorer[residual_key]["operational_info_bits"]) if residual_key in per_scorer else None
        raw_ratio = (i_named / i_full) if i_full > 1e-12 else float("nan")
        clamped_ratio = min(max(raw_ratio, 0.0), 1.0) if math.isfinite(raw_ratio) else float("nan")
        gap.update(
            {
                "I_named_bits": i_named,
                "I_full_bits": i_full,
                "I_residual_bits": i_resid,
                "verbalizable_fraction": clamped_ratio,
                "verbalizable_fraction_unclamped": raw_ratio,
                "named_exceeds_full": bool(math.isfinite(raw_ratio) and raw_ratio > 1.0),
                "unverbalizable_gap_bits": max(0.0, i_full - i_named),
                "operational_cllr_gap": float(
                    per_scorer[named_key]["cllr_actual_cv"] - per_scorer[full_key]["cllr_actual_cv"]
                ),
            }
        )
    return {
        "schema": "spkreasoner.csl2.pillar1.operational_verbalizability_gap.v2",
        "scorers": per_scorer,
        "operational_gap": gap,
        "bound": gap,  # backward-compatible alias
    }


def cllr_verbalizability_decomposition(
    scores_by_scorer: Mapping[str, np.ndarray],
    labels: np.ndarray,
    *,
    backend: str = "logistic",
    attribute_inventory: Sequence[str] | None = None,
    speaker_groups: Sequence[str] | None = None,
    speaker_pairs: Sequence[tuple[str, str]] | None = None,
    n_splits: int = 5,
    seed: int = 606060,
    named_key: str = "named_only",
    residual_key: str = "residual_only",
    full_key: str = "full_only",
) -> dict[str, Any]:
    """Backward-compatible wrapper around `operational_verbalizability_gap`."""
    return operational_verbalizability_gap(
        scores_by_scorer,
        labels,
        backend=backend,
        attribute_inventory=attribute_inventory,
        speaker_groups=speaker_groups,
        speaker_pairs=speaker_pairs,
        n_splits=n_splits,
        seed=seed,
        named_key=named_key,
        residual_key=residual_key,
        full_key=full_key,
    )


def attribute_saturation_curve(
    ordered_blocks: Sequence[tuple[str, np.ndarray]],
    labels: np.ndarray,
    *,
    backend: str = "logistic",
    speaker_groups: Sequence[str] | None = None,
    speaker_pairs: Sequence[tuple[str, str]] | None = None,
    n_splits: int = 5,
    seed: int = 606060,
) -> dict[str, Any]:
    """Incremental attribute-block saturation curve under a chosen linear or nonlinear fusion backend."""
    if not ordered_blocks:
        raise ValueError("ordered_blocks must be non-empty")
    y = _validate_binary_labels(labels)
    folds, cv_audit = _build_cv_folds(
        y.shape[0],
        y,
        speaker_groups=speaker_groups,
        speaker_pairs=speaker_pairs,
        n_splits=n_splits,
        seed=seed,
    )
    eval_idx = cv_audit["evaluated_indices"]

    stacked_cols: list[np.ndarray] = []
    cumulative_names: list[str] = []
    steps: list[dict[str, Any]] = []
    prev_cllr: float | None = None

    for block_name, raw_block in ordered_blocks:
        arr = np.asarray(raw_block, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[0] != y.shape[0]:
            raise ValueError(f"block {block_name!r} shape {arr.shape} incompatible with labels {y.shape}")
        if np.any(~np.isfinite(arr)):
            raise ValueError(f"block {block_name!r} contains non-finite values")
        stacked_cols.append(arr)
        cumulative_names.append(str(block_name))
        x_cum = np.concatenate(stacked_cols, axis=1)

        cv_llr = np.full(y.shape[0], np.nan, dtype=np.float64)
        conv_warnings = 0
        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            preds, n_warn = _fit_predict_fold_llr(
                x_cum[train_idx],
                y[train_idx],
                x_cum[test_idx],
                backend=backend,
                seed=int(seed) + fold_idx,
            )
            cv_llr[test_idx] = preds
            conv_warnings += n_warn
        eval_llr = cv_llr[eval_idx]
        eval_y = y[eval_idx]
        if np.any(~np.isfinite(eval_llr)):
            raise ValueError(f"saturation step {block_name!r} produced non-finite OOF predictions")
        mb = metric_block(eval_llr, eval_y, scores_are_loglr=True)
        cllr_act = float(mb["cllr_actual"]) if mb["cllr_actual"] is not None else float("nan")
        delta = (cllr_act - prev_cllr) if (prev_cllr is not None and math.isfinite(cllr_act)) else None
        steps.append(
            {
                "step": len(steps) + 1,
                "added_block": str(block_name),
                "active_blocks": list(cumulative_names),
                "num_features": int(x_cum.shape[1]),
                "n_evaluated": int(eval_y.shape[0]),
                "convergence_warnings": int(conv_warnings),
                "eer": float(mb["eer"]),
                "cllr_min_pav": float(mb["cllr_min_pav"]),
                "cllr_actual_cv": cllr_act,
                "delta_cllr_actual_cv": delta,
            }
        )
        prev_cllr = cllr_act

    cv_summary = {k: v for k, v in cv_audit.items() if k != "evaluated_indices"}
    return {
        "schema": "spkreasoner.csl2.pillar1.attribute_saturation_curve.v1",
        "backend": backend,
        **cv_summary,
        "steps": steps,
    }


def explanation_channel_cllr(
    explanations: Sequence[str],
    labels: np.ndarray,
    *,
    speaker_groups: Sequence[str] | None = None,
    speaker_pairs: Sequence[tuple[str, str]] | None = None,
    n_splits: int = 5,
    max_features: int = 4000,
    c_reg: float = 1.0,
    seed: int = 606060,
) -> dict[str, Any]:
    """Non-circular explanation-channel C_llr metric (CSL 2.0 Pillar 1).

    Treats generated natural-language explanations themselves as an information channel:
    trains an external out-of-fold TF-IDF + balanced logistic predictor strictly on training-fold
    explanations to recover held-out log-LRs, then evaluates held-out C_llr.
    """
    if int(max_features) <= 0:
        raise ValueError(f"max_features must be positive, got {max_features}")
    if not (math.isfinite(float(c_reg)) and float(c_reg) > 0.0):
        raise ValueError(f"c_reg must be finite and > 0, got {c_reg}")
    texts = [str(t or "") for t in explanations]
    y = _validate_binary_labels(labels)
    if len(texts) != y.shape[0]:
        raise ValueError(f"explanations length {len(texts)} != labels {y.shape[0]}")
    if y.shape[0] < 4 or np.unique(y).size < 2:
        raise ValueError("explanation_channel_cllr requires >= 4 samples and both classes")

    folds, cv_audit = _build_cv_folds(
        y.shape[0],
        y,
        speaker_groups=speaker_groups,
        speaker_pairs=speaker_pairs,
        n_splits=n_splits,
        seed=seed,
    )
    eval_idx = cv_audit["evaluated_indices"]
    cv_llr = np.full(y.shape[0], np.nan, dtype=np.float64)
    empty_vocab_folds = 0

    for train_idx, test_idx in folds:
        y_tr = y[train_idx]
        if np.unique(y_tr).size < 2:
            cv_llr[test_idx] = 0.0
            continue
        train_texts = [texts[int(i)] for i in train_idx]
        test_texts = [texts[int(i)] for i in test_idx]
        if not any(t.strip() for t in train_texts):
            cv_llr[test_idx] = 0.0
            empty_vocab_folds += 1
            continue
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=int(max_features),
            min_df=1,
            token_pattern=r"(?u)\b\w+\b",
        )
        try:
            x_tr = vec.fit_transform(train_texts)
        except ValueError as exc:
            if "empty vocabulary" in str(exc).lower():
                cv_llr[test_idx] = 0.0
                empty_vocab_folds += 1
                continue
            raise
        if len(set(train_texts)) < 2:
            cv_llr[test_idx] = 0.0
            continue
        x_te = vec.transform(test_texts)
        clf = LogisticRegression(C=float(c_reg), max_iter=1000, solver="lbfgs", class_weight="balanced")
        clf.fit(x_tr, y_tr)
        cv_llr[test_idx] = clf.decision_function(x_te).astype(np.float64)

    eval_llr = cv_llr[eval_idx]
    eval_y = y[eval_idx]
    if np.any(~np.isfinite(eval_llr)):
        raise ValueError("explanation_channel_cllr produced non-finite out-of-fold predictions")
    mb = metric_block(eval_llr, eval_y, scores_are_loglr=True)
    cllr_pav = float(mb["cllr_min_pav"])
    cllr_act = float(mb["cllr_actual"]) if mb["cllr_actual"] is not None else float("nan")
    cv_summary = {k: v for k, v in cv_audit.items() if k != "evaluated_indices"}
    return {
        "schema": "spkreasoner.csl2.pillar1.explanation_channel_cllr.v1",
        "num_samples": int(eval_y.shape[0]),
        "empty_vocabulary_folds": int(empty_vocab_folds),
        **cv_summary,
        "channel_eer": float(mb["eer"]),
        "channel_auc": float(mb["auc"]),
        "channel_cllr_min_pav": cllr_pav,
        "channel_cllr_actual_cv": cllr_act,
        "channel_calibration_loss_cv": float(cllr_act - cllr_pav) if math.isfinite(cllr_act) and math.isfinite(cllr_pav) else float("nan"),
        "channel_info_bits": max(0.0, 1.0 - cllr_pav) if math.isfinite(cllr_pav) else float("nan"),
    }


@dataclass(frozen=True)
class ClaimLink:
    """Explicit tool-provenance link for a single statement in an evidence-traceable report."""

    claim_id: str
    tool_name: str
    field: str
    value: Any
    statement: str


@dataclass(frozen=True)
class NarrationPacket:
    narrator_kind: str
    report: str
    claim_links: tuple[ClaimLink, ...] = ()
    evidence_coverage_keys: frozenset[str] = field(default_factory=frozenset)
    conflict_present: bool = False
    residual_disclosure_present: bool = False
    trial_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _extract_trial_id(trace: Mapping[str, Any]) -> str | None:
    claim = trace.get("claim") or {}
    if claim.get("trial_id") is not None:
        return str(claim["trial_id"])
    if claim.get("trial_index") is not None:
        return str(claim["trial_index"])
    enroll = claim.get("enroll_utt")
    test = claim.get("test_utt")
    if enroll is not None and test is not None:
        return f"{enroll}::{test}"
    return None


class Narrator(Protocol):
    kind: str

    def narrate(
        self,
        row: Mapping[str, Any],
        trace: Mapping[str, Any],
        step_fusions: list[dict[str, Any]],
        *,
        calibration: CalibrationBundle | None = None,
    ) -> NarrationPacket:
        ...


class DeterministicTemplateNarrator:
    """Baseline deterministic template NLG (matched-coverage comparator for Pillar 1)."""

    kind: str = "deterministic_template"

    def narrate(
        self,
        row: Mapping[str, Any],
        trace: Mapping[str, Any],
        step_fusions: list[dict[str, Any]],
        *,
        calibration: CalibrationBundle | None = None,
    ) -> NarrationPacket:
        plan = trace.get("plan") or {}
        actions = list(plan.get("actions") or [])
        text = rendered_report(row, trace, actions, step_fusions, "", calibration=calibration)
        ev = list(trace.get("evidence") or [])
        conflict = conflict_flag(ev, calibration=calibration) if len(ev) == 3 else bool(plan.get("conflict_flag"))
        coverage = frozenset(
            {f"tier:{item['tier']}:score" for item in ev}
            | {f"tier:{item['tier']}:log_lr" for item in ev}
            | {"decision:label", "decision:log_lr", "decision:decisive_tier"}
        )
        lowered = text.lower()
        disclosed = bool(conflict and ("conflict" in lowered or "opposite" in lowered) and "residual" in lowered)
        return NarrationPacket(
            narrator_kind=self.kind,
            report=text,
            claim_links=(),
            evidence_coverage_keys=coverage,
            conflict_present=conflict,
            residual_disclosure_present=disclosed,
            trial_id=_extract_trial_id(trace),
        )


class ReferenceTraceableNarrator:
    """Pillar-1 empirical evidence-traceable reference system relative to the supplied tool inventory.

    Every factual claim carries an explicit `ClaimLink` to tool outputs. When named traits (T1+T2)
    oppose calibrated T3 evidence, the report renders the exact calibrated quantities used to detect
    conflict and attributes the fused verdict according to the actual decisive tier without
    unsupported causal extrapolation or subjective perceptual claims.
    """

    kind: str = "reference_traceable"

    def narrate(
        self,
        row: Mapping[str, Any],
        trace: Mapping[str, Any],
        step_fusions: list[dict[str, Any]],
        *,
        calibration: CalibrationBundle | None = None,
    ) -> NarrationPacket:
        del row
        decision = trace.get("decision") or {}
        ev = list(trace.get("evidence") or [])
        revealed = [str(item["tier"]) for item in ev]
        by_tier = evidence_by_tier(trace)
        all_three_revealed = all(tier in by_tier for tier in TIERS)
        conflict = conflict_flag(ev, calibration=calibration) if all_three_revealed else False
        decisive = calibrated_decisive_tier(trace, calibration)
        fused_llr = float(decision.get("log_lr", 0.0))
        label = str(decision.get("label") or binary_label(fused_llr))
        enfsi = enfsi_strength_label(fused_llr)

        links: list[ClaimLink] = []
        sentences: list[str] = []
        coverage: set[str] = set()

        for item in ev:
            tier = str(item["tier"])
            tool = str(item.get("tool_name") or f"compare_{tier}")
            score_val = float(item["score"])
            llr_val = float(item["log_lr"])
            stmt = f"[{tier}:{tool}] score={format_float(score_val)}, log-LR={format_float(llr_val)}."
            sentences.append(stmt)
            links.append(ClaimLink(f"{tier}_score", tool, "score", score_val, stmt))
            links.append(ClaimLink(f"{tier}_log_lr", tool, "log_lr", llr_val, stmt))
            coverage.add(f"tier:{tier}:score")
            coverage.add(f"tier:{tier}:log_lr")

        residual_disclosed = False
        if conflict and all_three_revealed:
            has_cal_cmp = (
                calibration is not None
                and "T1+T2" in calibration.fusion_heads
                and "T3" in calibration.fusion_heads
            )
            if has_cal_cmp:
                assert calibration is not None
                named_llr = fuse_evidence(calibration, [by_tier["T1"], by_tier["T2"]], ["T1", "T2"])
                t3_cmp_llr = fuse_evidence(calibration, [by_tier["T3"]], ["T3"])
                t3_desc = f"calibrated T3 fusion log-LR {format_float(t3_cmp_llr)}"
            else:
                named_llr = float(by_tier["T1"]["log_lr"]) + float(by_tier["T2"]["log_lr"])
                t3_cmp_llr = float(by_tier["T3"]["log_lr"])
                t3_desc = f"T3 log-LR {format_float(t3_cmp_llr)}"
            if decisive == "T3":
                driver_desc = (
                    "under the calibrated fusion head, the decisive contribution comes from the T3 "
                    "residual beyond the measured attribute inventory"
                )
            else:
                driver_desc = (
                    f"under the calibrated fusion head, the decisive contribution comes from measured "
                    f"named tier {decisive} rather than the T3 residual"
                )
            conflict_stmt = (
                f"Evidence conflict: calibrated named tiers (T1+T2 fused log-LR {format_float(named_llr)}) "
                f"oppose {t3_desc}; {driver_desc} (decisive tier {decisive}, final verdict {label})."
            )
            sentences.append(conflict_stmt)
            links.append(
                ClaimLink(
                    "conflict_resolution",
                    "calibrated_fusion_head",
                    "conflict_pair_log_lrs",
                    {"named_log_lr": named_llr, "t3_log_lr": t3_cmp_llr, "decisive_tier": decisive},
                    conflict_stmt,
                )
            )
            coverage.add("conflict:residual_disclosure")
            residual_disclosed = True
        elif "T3" in revealed and decisive == "T3":
            resid_stmt = (
                "Primary calibrated support comes from the T3 residual beyond the measured attribute inventory; "
                "no subjective listening impressions are claimed."
            )
            sentences.append(resid_stmt)
            residual_disclosed = True

        verdict_stmt = (
            f"Calibrated fusion over {mask_id(tuple(revealed))} yields {label} "
            f"(fused log-LR {format_float(fused_llr)}, ENFSI strength {enfsi}); "
            f"decisive tier is {decisive}."
        )
        sentences.append(verdict_stmt)
        links.append(ClaimLink("decision_verdict", "calibrated_fusion_head", "label", label, verdict_stmt))
        links.append(ClaimLink("decision_log_lr", "calibrated_fusion_head", "log_lr", fused_llr, verdict_stmt))
        coverage.update({"decision:label", "decision:log_lr", "decision:decisive_tier"})

        return NarrationPacket(
            narrator_kind=self.kind,
            report=" ".join(sentences),
            claim_links=tuple(links),
            evidence_coverage_keys=frozenset(coverage),
            conflict_present=conflict,
            residual_disclosure_present=residual_disclosed,
            trial_id=_extract_trial_id(trace),
            metadata={"enfsi_strength": enfsi, "decisive_tier": decisive, "step_count": len(step_fusions)},
        )


def _verified_coverage_keys(packet: NarrationPacket) -> frozenset[str]:
    """Verify claimed coverage keys are backed by structured numeric/label evidence in packet.report."""
    import re as _re

    text = str(packet.report or "").strip()
    if not text:
        return frozenset()
    lowered = text.lower()
    verified: set[str] = set()
    for key in packet.evidence_coverage_keys:
        if key.startswith("tier:"):
            parts = key.split(":")
            tier = parts[1].lower() if len(parts) > 1 else ""
            field_name = parts[2].lower() if len(parts) > 2 else ""
            if tier and field_name == "score":
                if _re.search(rf"\b{_re.escape(tier)}\b[^.\n]*?\bscore\s*[=:]?\s*[-+]?\d", lowered):
                    verified.add(key)
            elif tier and field_name == "log_lr":
                if _re.search(rf"\b{_re.escape(tier)}\b[^.\n]*?\blog[-_\s]?lr\s*[=:]?\s*[-+]?\d", lowered):
                    verified.add(key)
            elif tier and _re.search(rf"\b{_re.escape(tier)}\b", lowered):
                verified.add(key)
        elif key == "decision:label":
            if _re.search(r"\b(?:yields|gives|verdict|decision|final)\b[^.\n]*?\b(?:accept|reject)\b", lowered):
                verified.add(key)
        elif key == "decision:log_lr":
            if _re.search(r"\bfused\s+log[-_\s]?lr\s*[=:]?\s*[-+]?\d", lowered):
                verified.add(key)
        elif key == "decision:decisive_tier":
            if _re.search(r"\bdecisive\s+tier\b[^.\n]*?\b(?:t1|t2|t3)\b", lowered):
                verified.add(key)
        elif key == "conflict:residual_disclosure":
            if ("conflict" in lowered or "oppose" in lowered or "opposite" in lowered) and "residual" in lowered:
                verified.add(key)
        else:
            verified.add(key)
    return frozenset(verified)


def compare_narrators_matched_coverage(
    packets_by_narrator: Mapping[str, Sequence[NarrationPacket]],
    required_coverage_keys: Sequence[str],
    *,
    require_matched_trials: bool = True,
) -> dict[str, Any]:
    """Compare narrators side-by-side over matched trials with content-verified evidence coverage."""
    req = frozenset(required_coverage_keys)
    if require_matched_trials and len(packets_by_narrator) >= 2:
        counts = {name: len(pkts) for name, pkts in sorted(packets_by_narrator.items())}
        if len(set(counts.values())) > 1:
            raise ValueError(f"narrator packet counts do not match: {counts}")
        ref_name: str | None = None
        ref_ids: list[str] | None = None
        for name, packets in sorted(packets_by_narrator.items()):
            ids = [p.trial_id for p in packets]
            if all(tid is not None for tid in ids):
                sorted_ids = sorted(str(tid) for tid in ids)
                if ref_ids is None:
                    ref_name = name
                    ref_ids = sorted_ids
                elif sorted_ids != ref_ids:
                    raise ValueError(
                        f"narrator trial sets do not match: {ref_name!r} ({len(ref_ids)}) vs {name!r} ({len(sorted_ids)})"
                    )
            elif any(tid is not None for tid in ids):
                raise ValueError(f"narrator {name!r} has partially missing trial_id values")

    summary: dict[str, Any] = {}
    for name, packets in sorted(packets_by_narrator.items()):
        n = len(packets)
        if n == 0:
            summary[name] = {"count": 0}
            continue
        cov_ratios = [
            len(_verified_coverage_keys(pkt) & req) / float(len(req)) if req else (1.0 if pkt.report.strip() else 0.0)
            for pkt in packets
        ]
        perceptual_hits = [bool(detect_perceptual_claim(pkt.report)) for pkt in packets]
        link_counts = [len(pkt.claim_links) for pkt in packets]
        conflict_pkts = [pkt for pkt in packets if pkt.conflict_present]
        conflict_disclosed = [
            bool(
                pkt.residual_disclosure_present
                and ("conflict" in pkt.report.lower() or "oppose" in pkt.report.lower() or "opposite" in pkt.report.lower())
                and "residual" in pkt.report.lower()
            )
            for pkt in conflict_pkts
        ]
        summary[name] = {
            "count": n,
            "mean_evidence_coverage": float(np.mean(cov_ratios)),
            "full_coverage_rate": float(np.mean([r >= 1.0 - 1e-12 for r in cov_ratios])),
            "mean_claim_links": float(np.mean(link_counts)),
            "perceptual_fabrication_rate": float(np.mean(perceptual_hits)),
            "conflict_trials": len(conflict_pkts),
            "conflict_residual_disclosure_rate": (
                float(np.mean(conflict_disclosed)) if conflict_pkts else None
            ),
        }
    return {
        "schema": "spkreasoner.csl2.pillar1.narrator_comparison.v2",
        "required_coverage_keys": sorted(req),
        "matched_trials_enforced": bool(require_matched_trials),
        "narrators": summary,
    }
