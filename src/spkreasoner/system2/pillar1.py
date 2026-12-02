from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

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


def cllr_verbalizability_decomposition(
    scores_by_scorer: Mapping[str, np.ndarray],
    labels: np.ndarray,
    *,
    speaker_groups: Sequence[str] | None = None,
    n_splits: int = 5,
    seed: int = 606060,
    named_key: str = "named_only",
    residual_key: str = "residual_only",
    full_key: str = "full_only",
) -> dict[str, Any]:
    """Formal C_llr information decomposition & speaker-disjoint CV verbalizability bound.

    Computes for each scorer (e.g. named_only, residual_only, full_only, named_plus_residual,
    named_plus_full) both discrimination (EER, minDCF, AUC, exact PAV C_llr^{min}) and
    cross-validated actual C_llr, then derives the theoretical upper bound on bits recoverable
    by any faithful named-attribute explanation:
        I_named_bits = max(0, 1 - C_llr^{min,PAV}(named_only))
        I_full_bits  = max(0, 1 - C_llr^{min,PAV}(full_only))
        verbalizable_fraction = I_named_bits / I_full_bits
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
        for train_idx, test_idx in folds:
            head = fit_logistic_head(f"cv_{name}", tuple(f"f{i}" for i in range(x.shape[1])), x[train_idx], y[train_idx])
            cv_llr[test_idx] = head.transform(x[test_idx])

        valid_mask = np.isfinite(cv_llr)
        eval_llr = cv_llr[valid_mask]
        eval_y = y[valid_mask]
        mb = metric_block(eval_llr, eval_y, scores_are_loglr=True)
        # Use uniform CV-LLR PAV estimator across both 1D and 2D scorers so all ratios are apples-to-apples;
        # keep raw-score PAV as a separate diagnostic for 1D inputs.
        cv_pav = float(mb["cllr_min_pav"])
        raw_pav = float(min_cllr_pav(arr.reshape(-1), y)) if arr.ndim == 1 else None
        cllr_act = float(mb["cllr_actual"]) if mb["cllr_actual"] is not None else float("nan")
        per_scorer[name] = {
            "eer": float(mb["eer"]),
            "min_dcf_0p01": float(mb["min_dcf_0p01"]),
            "auc": float(mb["auc"]),
            "cllr_min_pav": cv_pav,
            "cllr_min_pav_raw_1d": raw_pav,
            "cllr_actual_cv": cllr_act,
            "calibration_loss_cv": float(cllr_act - cv_pav) if math.isfinite(cllr_act) and math.isfinite(cv_pav) else float("nan"),
            "info_bits_bound": max(0.0, 1.0 - cv_pav) if math.isfinite(cv_pav) else float("nan"),
        }

    bound: dict[str, Any] = {
        "speaker_disjoint_cv": speaker_groups is not None,
        "num_folds": len(folds),
        "named_key": named_key,
        "residual_key": residual_key,
        "full_key": full_key,
    }
    if named_key in per_scorer and full_key in per_scorer:
        i_named = float(per_scorer[named_key]["info_bits_bound"])
        i_full = float(per_scorer[full_key]["info_bits_bound"])
        i_resid = float(per_scorer[residual_key]["info_bits_bound"]) if residual_key in per_scorer else None
        raw_ratio = (i_named / i_full) if i_full > 1e-12 else float("nan")
        clamped_ratio = min(max(raw_ratio, 0.0), 1.0) if math.isfinite(raw_ratio) else float("nan")
        bound.update(
            {
                "I_named_bits": i_named,
                "I_full_bits": i_full,
                "I_residual_bits": i_resid,
                "verbalizable_fraction": clamped_ratio,
                "verbalizable_fraction_unclamped": raw_ratio,
                "named_exceeds_full": bool(math.isfinite(raw_ratio) and raw_ratio > 1.0),
                "unverbalizable_gap_bits": max(0.0, i_full - i_named),
            }
        )
    return {
        "schema": "spkreasoner.csl2.pillar1.verbalizability_bound.v1",
        "scorers": per_scorer,
        "bound": bound,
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
    """Pillar-1 reference evidence-traceable system achieving the theoretical verbalizability bound.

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
