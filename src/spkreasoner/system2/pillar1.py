from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from spkreasoner.core.metrics import cllr_from_loglr, eer, metric_block, min_cllr_pav, min_dcf, pav_isotonic_loglr

from .calibration import CalibrationBundle, LogisticHead, fit_logistic_head
from .core import TIERS, binary_label, enfsi_strength_label, mask_id
from .trace_ops import (
    PERCEPTUAL_CLAIM_RE,
    calibrated_decisive_tier,
    conflict_flag,
    evidence_by_tier,
    format_float,
    fuse_evidence,
    rendered_report,
)


def _speaker_disjoint_folds(
    n_samples: int,
    labels: np.ndarray,
    speaker_groups: Sequence[str] | None,
    n_splits: int = 5,
    seed: int = 606060,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic K-fold split; keeps speakers disjoint across train/test when groups are provided."""
    k = max(2, int(n_splits))
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples, dtype=int)
    if speaker_groups is None:
        # Stratified trial split fallback
        pos = indices[labels == 1].copy()
        neg = indices[labels == 0].copy()
        rng.shuffle(pos)
        rng.shuffle(neg)
        pos_folds = np.array_split(pos, k)
        neg_folds = np.array_split(neg, k)
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for fold_idx in range(k):
            test_idx = np.sort(np.concatenate([pos_folds[fold_idx], neg_folds[fold_idx]]))
            train_mask = np.ones(n_samples, dtype=bool)
            train_mask[test_idx] = False
            folds.append((indices[train_mask], test_idx))
        return folds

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
            # Map each score to nearest bin edge (step-function interpolation over discrete grid)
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
) -> RawT1Calibrator:
    """Fit bounded raw-T1 calibrator (affine logistic or Dirichlet-smoothed PAV monotone table)."""
    s = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=int).reshape(-1)
    if s.shape[0] != y.shape[0]:
        raise ValueError("raw_scores and labels length mismatch")
    if np.any(~np.isfinite(s)):
        raise ValueError("raw_scores must be finite")
    if mode == "affine":
        head = fit_logistic_head(head_id, ("T1",), s, y)
        return RawT1Calibrator(mode="affine", head=head)
    if mode == "pav_table":
        if dirichlet_alpha <= 0.0:
            raise ValueError("dirichlet_alpha must be > 0 for smoothed PAV table")
        unique_s, inv = np.unique(s, return_inverse=True)
        n_tar = int(np.sum(y == 1))
        n_non = int(np.sum(y == 0))
        if n_tar == 0 or n_non == 0:
            return RawT1Calibrator(
                mode="pav_table",
                bin_edges=tuple(float(v) for v in unique_s),
                bin_llrs=tuple(0.0 for _ in unique_s),
                bin_support=tuple(int(np.sum(inv == i)) for i in range(len(unique_s))),
                dirichlet_alpha=float(dirichlet_alpha),
            )
        # Compute monotone PAV scores then apply Dirichlet smoothing per pooled bin to guarantee finite LLRs
        pav_llrs = pav_isotonic_loglr(s, y)
        # Unique scores retain monotonicity after PAV; smooth counts per unique PAV block
        tar_counts = np.bincount(inv, weights=(y == 1).astype(np.float64), minlength=len(unique_s))
        non_counts = np.bincount(inv, weights=(y == 0).astype(np.float64), minlength=len(unique_s))
        support = (tar_counts + non_counts).astype(int)
        # Pool identical PAV LLR levels so smoothing preserves exact monotonicity
        group_pav = np.asarray([float(pav_llrs[np.flatnonzero(inv == i)[0]]) for i in range(len(unique_s))])
        smoothed_llrs = np.empty(len(unique_s), dtype=np.float64)
        idx = 0
        while idx < len(unique_s):
            end = idx + 1
            while end < len(unique_s) and group_pav[end] == group_pav[idx]:
                end += 1
            bt = float(np.sum(tar_counts[idx:end]))
            bn = float(np.sum(non_counts[idx:end]))
            # Equal-prior Dirichlet-smoothed log-LR
            p_tar_sm = (bt + float(dirichlet_alpha)) / (float(n_tar) + 2.0 * float(dirichlet_alpha))
            p_non_sm = (bn + float(dirichlet_alpha)) / (float(n_non) + 2.0 * float(dirichlet_alpha))
            llr_val = float(math.log(p_tar_sm / p_non_sm))
            smoothed_llrs[idx:end] = llr_val
            idx = end
        # Enforce non-decreasing monotonicity after smoothing
        smoothed_llrs = np.maximum.accumulate(smoothed_llrs)
        return RawT1Calibrator(
            mode="pav_table",
            bin_edges=tuple(float(v) for v in unique_s),
            bin_llrs=tuple(float(v) for v in smoothed_llrs),
            bin_support=tuple(int(v) for v in support),
            dirichlet_alpha=float(dirichlet_alpha),
        )
    raise ValueError(f"unsupported mode: {mode!r}")


def _fit_predict_fold_llr(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    backend: str = "logistic",
    seed: int = 606060,
) -> np.ndarray:
    """Fit a linear or nonlinear fusion backend on a training fold and emit prior-adjusted held-out log-LRs."""
    if np.unique(y_train).size < 2:
        return np.zeros(x_test.shape[0], dtype=np.float64)
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    prior_log_odds = math.log(n_pos / n_neg)

    if backend == "logistic":
        head = fit_logistic_head("cv_logistic", tuple(f"f{i}" for i in range(x_train.shape[1])), x_train, y_train)
        return head.transform(x_test).astype(np.float64) - prior_log_odds

    if backend == "mlp":
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_train)
        x_te_s = scaler.transform(x_test)
        clf = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            alpha=1e-2,
            max_iter=300,
            random_state=int(seed),
            early_stopping=False,
        )
        clf.fit(x_tr_s, y_train)
        probs = np.clip(clf.predict_proba(x_te_s)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(probs / (1.0 - probs)) - prior_log_odds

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
        return np.log(probs / (1.0 - probs)) - prior_log_odds

    raise ValueError(f"unsupported backend {backend!r}; expected one of 'logistic', 'mlp', 'hist_gbdt'")


def operational_verbalizability_gap(
    scores_by_scorer: Mapping[str, np.ndarray],
    labels: np.ndarray,
    *,
    backend: str = "logistic",
    attribute_inventory: Sequence[str] | None = None,
    speaker_groups: Sequence[str] | None = None,
    n_splits: int = 5,
    seed: int = 606060,
    named_key: str = "named_only",
    residual_key: str = "residual_only",
    full_key: str = "full_only",
) -> dict[str, Any]:
    """Empirical operational verbalizability gap relative to an explicit attribute inventory & backend family.

    Note on scientific interpretation (CSL 2.0): C_llr = C_llr^{min} + C_llr^{cal} decomposes
    discrimination vs calibration loss — NOT an information-theoretic upper bound over all possible
    human descriptions. The gap reported here is strictly empirical and conditional on the supplied
    `attribute_inventory`, feature extractors, and `backend` family ('logistic', 'mlp', 'hist_gbdt'),
    evaluated via held-out speaker-disjoint cross-validation.
    """
    y = np.asarray(labels, dtype=int).reshape(-1)
    folds = _speaker_disjoint_folds(y.shape[0], y, speaker_groups, n_splits=n_splits, seed=seed)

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

        cv_llr = np.full(y.shape[0], np.nan, dtype=np.float64)
        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            cv_llr[test_idx] = _fit_predict_fold_llr(
                x[train_idx],
                y[train_idx],
                x[test_idx],
                backend=backend,
                seed=int(seed) + fold_idx,
            )

        valid_mask = np.isfinite(cv_llr)
        eval_llr = cv_llr[valid_mask]
        eval_y = y[valid_mask]
        mb = metric_block(eval_llr, eval_y, scores_are_loglr=True)
        cv_pav = float(mb["cllr_min_pav"])
        raw_pav = float(min_cllr_pav(arr.reshape(-1), y)) if arr.ndim == 1 else None
        cllr_act = float(mb["cllr_actual"]) if mb["cllr_actual"] is not None else float("nan")
        per_scorer[name] = {
            "backend": backend,
            "eer": float(mb["eer"]),
            "min_dcf_0p01": float(mb["min_dcf_0p01"]),
            "auc": float(mb["auc"]),
            "cllr_min_pav": cv_pav,
            "cllr_min_pav_raw_1d": raw_pav,
            "cllr_actual_cv": cllr_act,
            "calibration_loss_cv": float(cllr_act - cv_pav) if math.isfinite(cllr_act) and math.isfinite(cv_pav) else float("nan"),
            "operational_info_bits": max(0.0, 1.0 - cv_pav) if math.isfinite(cv_pav) else float("nan"),
            "info_bits_bound": max(0.0, 1.0 - cv_pav) if math.isfinite(cv_pav) else float("nan"),
        }

    gap: dict[str, Any] = {
        "speaker_disjoint_cv": speaker_groups is not None,
        "num_folds": len(folds),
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
    n_splits: int = 5,
    seed: int = 606060,
) -> dict[str, Any]:
    """Incremental attribute-block saturation curve under a chosen linear or nonlinear fusion backend."""
    if not ordered_blocks:
        raise ValueError("ordered_blocks must be non-empty")
    y = np.asarray(labels, dtype=int).reshape(-1)
    folds = _speaker_disjoint_folds(y.shape[0], y, speaker_groups, n_splits=n_splits, seed=seed)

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
        stacked_cols.append(arr)
        cumulative_names.append(str(block_name))
        x_cum = np.concatenate(stacked_cols, axis=1)

        cv_llr = np.full(y.shape[0], np.nan, dtype=np.float64)
        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            cv_llr[test_idx] = _fit_predict_fold_llr(
                x_cum[train_idx],
                y[train_idx],
                x_cum[test_idx],
                backend=backend,
                seed=int(seed) + fold_idx,
            )
        mb = metric_block(cv_llr, y, scores_are_loglr=True)
        cllr_act = float(mb["cllr_actual"]) if mb["cllr_actual"] is not None else float("nan")
        delta = (cllr_act - prev_cllr) if (prev_cllr is not None and math.isfinite(cllr_act)) else None
        steps.append(
            {
                "step": len(steps) + 1,
                "added_block": str(block_name),
                "active_blocks": list(cumulative_names),
                "num_features": int(x_cum.shape[1]),
                "eer": float(mb["eer"]),
                "cllr_min_pav": float(mb["cllr_min_pav"]),
                "cllr_actual_cv": cllr_act,
                "delta_cllr_actual_cv": delta,
            }
        )
        prev_cllr = cllr_act

    return {
        "schema": "spkreasoner.csl2.pillar1.attribute_saturation_curve.v1",
        "backend": backend,
        "speaker_disjoint_cv": speaker_groups is not None,
        "steps": steps,
    }


def explanation_channel_cllr(
    explanations: Sequence[str],
    labels: np.ndarray,
    *,
    speaker_groups: Sequence[str] | None = None,
    n_splits: int = 5,
    max_features: int = 4000,
    c_reg: float = 1.0,
    seed: int = 606060,
) -> dict[str, Any]:
    """Non-circular explanation-channel C_llr metric (CSL 2.0 Pillar 1).

    Treats generated natural-language explanations themselves as an information channel:
    trains an external out-of-fold TF-IDF + logistic predictor strictly on training-fold
    explanations to recover held-out prior-adjusted log-LRs, then evaluates held-out C_llr.
    """
    texts = [str(t or "") for t in explanations]
    y = np.asarray(labels, dtype=int).reshape(-1)
    if len(texts) != y.shape[0]:
        raise ValueError(f"explanations length {len(texts)} != labels {y.shape[0]}")
    if y.shape[0] < 4 or np.unique(y).size < 2:
        raise ValueError("explanation_channel_cllr requires >= 4 samples and both classes")

    folds = _speaker_disjoint_folds(y.shape[0], y, speaker_groups, n_splits=n_splits, seed=seed)
    cv_llr = np.full(y.shape[0], np.nan, dtype=np.float64)

    for train_idx, test_idx in folds:
        y_tr = y[train_idx]
        if np.unique(y_tr).size < 2:
            cv_llr[test_idx] = 0.0
            continue
        train_texts = [texts[int(i)] for i in train_idx]
        test_texts = [texts[int(i)] for i in test_idx]
        if not any(t.strip() for t in train_texts):
            cv_llr[test_idx] = 0.0
            continue
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=int(max_features),
            min_df=1,
            token_pattern=r"(?u)\b\w+\b",
        )
        try:
            x_tr = vec.fit_transform(train_texts)
        except ValueError:
            cv_llr[test_idx] = 0.0
            continue
        x_te = vec.transform(test_texts)
        clf = LogisticRegression(C=float(c_reg), max_iter=1000, solver="lbfgs")
        clf.fit(x_tr, y_tr)
        n_pos = float(np.sum(y_tr == 1))
        n_neg = float(np.sum(y_tr == 0))
        prior_log_odds = math.log(n_pos / n_neg)
        cv_llr[test_idx] = clf.decision_function(x_te).astype(np.float64) - prior_log_odds

    mb = metric_block(cv_llr, y, scores_are_loglr=True)
    cllr_pav = float(mb["cllr_min_pav"])
    cllr_act = float(mb["cllr_actual"]) if mb["cllr_actual"] is not None else float("nan")
    return {
        "schema": "spkreasoner.csl2.pillar1.explanation_channel_cllr.v1",
        "num_samples": int(y.shape[0]),
        "speaker_disjoint_cv": speaker_groups is not None,
        "num_folds": len(folds),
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
    metadata: dict[str, Any] = field(default_factory=dict)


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
        return NarrationPacket(
            narrator_kind=self.kind,
            report=text,
            claim_links=(),
            evidence_coverage_keys=coverage,
            conflict_present=conflict,
            residual_disclosure_present=conflict and ("residual" in text.lower()),
        )


class ReferenceTraceableNarrator:
    """Pillar-1 empirical evidence-traceable reference system relative to the supplied tool inventory.

    Every factual claim carries an explicit `ClaimLink` to tool outputs. When named traits (T1+T2)
    conflict with the speaker-embedding carrier / residual (T3), the report explicitly states that
    the decision stems from the un-nameable residual signature rather than verbalizable traits.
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
        plan = trace.get("plan") or {}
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
            named_llr = (
                fuse_evidence(calibration, [by_tier["T1"], by_tier["T2"]], ["T1", "T2"])
                if calibration is not None and "T1+T2" in calibration.fusion_heads
                else float(by_tier["T1"]["log_lr"]) + float(by_tier["T2"]["log_lr"])
            )
            t3_llr = float(by_tier["T3"]["log_lr"])
            conflict_stmt = (
                f"Evidence conflict: named tiers (T1+T2 fused log-LR {format_float(named_llr)}) "
                f"oppose T3 (log-LR {format_float(t3_llr)}). Because named categorical and phonetic cues "
                f"cannot account for this discrepancy, the final {label} verdict stems from the "
                f"un-nameable residual signature (decisive tier {decisive}) rather than verbalizable voice traits."
            )
            sentences.append(conflict_stmt)
            links.append(ClaimLink("conflict_resolution", "calibrated_fusion_head", "conflict_flag", True, conflict_stmt))
            coverage.add("conflict:residual_disclosure")
            residual_disclosed = True
        elif "T3" in revealed and decisive == "T3":
            resid_stmt = (
                "Primary support comes from the un-nameable residual speaker signature (T3); "
                "no auditory impression beyond tool outputs is asserted."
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
            metadata={"enfsi_strength": enfsi, "decisive_tier": decisive, "step_count": len(step_fusions)},
        )


def compare_narrators_matched_coverage(
    packets_by_narrator: Mapping[str, Sequence[NarrationPacket]],
    required_coverage_keys: Sequence[str],
) -> dict[str, Any]:
    """Compare narrators side-by-side while tracking evidence coverage (blocks 'silence = faithful')."""
    req = frozenset(required_coverage_keys)
    summary: dict[str, Any] = {}
    for name, packets in sorted(packets_by_narrator.items()):
        n = len(packets)
        if n == 0:
            summary[name] = {"count": 0}
            continue
        cov_ratios = [
            len(pkt.evidence_coverage_keys & req) / float(len(req)) if req else 1.0
            for pkt in packets
        ]
        perceptual_hits = [bool(PERCEPTUAL_CLAIM_RE.search(pkt.report)) for pkt in packets]
        link_counts = [len(pkt.claim_links) for pkt in packets]
        conflict_pkts = [pkt for pkt in packets if pkt.conflict_present]
        conflict_disclosed = [pkt.residual_disclosure_present for pkt in conflict_pkts]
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
        "schema": "spkreasoner.csl2.pillar1.narrator_comparison.v1",
        "required_coverage_keys": sorted(req),
        "narrators": summary,
    }
