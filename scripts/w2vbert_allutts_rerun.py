from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import kaldiio
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from w2vbert_robustness import (  # noqa: E402
    PRE_VOX1_SCP,
    PRE_VOX2_SCP,
    TASKA_CACHE,
    WAVLM_CACHE,
    asnorm_from_side_scores,
    centered_cosine_asnorm,
    fit_named_basis,
    l2_normalize,
    load_embeddings_from_scp,
    load_jsonl,
    metric_block,
    norm_extract_key,
    residualize,
    safe_cos,
    trial_scores_from_matrix,
    write_json,
    write_jsonl,
)


OUT_DIR = ROOT / "outputs/verbalizability_w2vbert/allutts"
CACHE_DIR = OUT_DIR / "cache"
CAL_DIR = OUT_DIR / "calibration"
BASE_W2V_CACHE = ROOT / "outputs/verbalizability_w2vbert/cache"
A5_DIR = ROOT / "outputs/verbalizability_vox1o"
K10_DIR = ROOT / "outputs/verbalizability_vox1o_asnorm_k10_sv"
PITCHFIX_DIR = ROOT / "outputs/verbalizability_vox1o_pitchfix"
LTF_DIR = ROOT / "outputs/verbalizability_vox1o_ltf_ltas"
SYS2_DIR = ROOT
SYS2_PAIR_PATH = SYS2_DIR / "outputs/system2/calibration/vox2_k10_pair_scores.npz"
SPK_ARK = ROOT / "third_party/w2vbert_sv/mhfa_W2VB_ft_v5/embeddings/vox2_dev/spk_xvector.ark"
TOP_N = 300
SEED = 606060
TIERS = ("T1", "T2", "T3")
TAU_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]

LTF_STATS = ["mean_hz", "std_hz", "median_hz", "p10_hz", "p90_hz", "iqr_hz"]
LTF_KEYS = [f"ltf_f{formant}_{stat}" for formant in range(1, 5) for stat in LTF_STATS]
LTAS_KEYS = [
    "ltas_slope_db_per_oct",
    "ltas_alpha_ratio_db",
    "ltas_hammarberg_index_db",
    "ltas_centroid_hz",
    "ltas_rolloff85_hz",
    "ltas_flatness",
    "ltas_entropy",
    "ltas_band_0_1k_db",
    "ltas_band_1_2k_db",
    "ltas_band_2_4k_db",
    "ltas_band_4_8k_db",
    "ltas_band_0_2k_to_2_8k_db",
]


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def write_json_local(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=json_default) + "\n", encoding="utf-8")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def mask_id(tiers: Iterable[str]) -> str:
    selected = tuple(tier for tier in TIERS if tier in set(tiers))
    if not selected:
        raise ValueError("at least one tier is required")
    return "+".join(selected)


def binary_label(log_lr: float) -> str:
    return "accept" if float(log_lr) >= 0.0 else "reject"


def strength_label(log_lr: float) -> str:
    mag = abs(float(log_lr))
    if mag < 1.0:
        return "inconclusive"
    if mag < 2.0:
        return "weak"
    if mag < 4.0:
        return "moderate"
    if mag < 8.0:
        return "strong"
    return "very_strong"


def decision_payload(log_lr: float, fusion_head_id: str) -> dict[str, Any]:
    return {
        "label": binary_label(log_lr),
        "log_lr": float(log_lr),
        "strength": strength_label(log_lr),
        "fusion_head_id": str(fusion_head_id),
        "rule": "calibrated_lr_fusion_head",
    }


def cllr_from_loglr(loglr: np.ndarray, labels: np.ndarray) -> float:
    labels_bool = labels.astype(bool)
    tar = loglr[labels_bool]
    non = loglr[~labels_bool]
    if tar.size == 0 or non.size == 0:
        return float("nan")
    c_tar = np.mean(np.logaddexp(0.0, -tar) / np.log(2.0))
    c_non = np.mean(np.logaddexp(0.0, non) / np.log(2.0))
    return float(0.5 * (c_tar + c_non))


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


def min_cllr_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    x = scores.astype(np.float64).reshape(-1, 1)
    y = labels.astype(int)
    if np.unique(scores).size < 2 or np.unique(y).size < 2:
        return cllr_from_loglr(np.zeros(len(y), dtype=np.float64), y)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(x, y)
    return cllr_from_loglr(model.decision_function(x).astype(np.float64), y)


def loglr_metric_block(loglr: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    values = loglr.astype(np.float64)
    labels = labels.astype(int)
    return {
        "eer": eer(values, labels),
        "min_dcf_0p01": min_dcf(values, labels, 0.01),
        "auc": float(roc_auc_score(labels, values)),
        "cllr_min": min_cllr_from_scores(values, labels),
        "cllr_actual": cllr_from_loglr(values, labels),
    }


@dataclass(frozen=True)
class LogisticHead:
    head_id: str
    tiers: tuple[str, ...]
    coef: tuple[float, ...]
    intercept: float
    train_count: int

    def transform(self, values: np.ndarray) -> np.ndarray:
        x = values.astype(np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        return x @ np.asarray(self.coef, dtype=np.float64) + float(self.intercept)

    def to_json(self) -> dict[str, Any]:
        return {
            "head_id": self.head_id,
            "tiers": list(self.tiers),
            "coef": [float(value) for value in self.coef],
            "intercept": float(self.intercept),
            "train_count": int(self.train_count),
        }


@dataclass(frozen=True)
class CalibrationBundle:
    schema: str
    seed: int
    tier_heads: dict[str, LogisticHead]
    fusion_heads: dict[str, LogisticHead]
    pair_score_path: str

    def tier_llrs(self, scores_by_tier: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {tier: self.tier_heads[tier].transform(scores_by_tier[tier]).astype(np.float64) for tier in TIERS}

    def fuse(self, llrs_by_tier: dict[str, np.ndarray], tiers: Iterable[str]) -> np.ndarray:
        ordered = tuple(tier for tier in TIERS if tier in set(tiers))
        x = np.stack([llrs_by_tier[tier] for tier in ordered], axis=1)
        return self.fusion_heads[mask_id(ordered)].transform(x).astype(np.float64)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seed": int(self.seed),
            "tier_heads": {key: value.to_json() for key, value in sorted(self.tier_heads.items())},
            "fusion_heads": {key: value.to_json() for key, value in sorted(self.fusion_heads.items())},
            "pair_score_path": self.pair_score_path,
        }


def fit_logistic_head(head_id: str, tiers: tuple[str, ...], x: np.ndarray, labels: np.ndarray) -> LogisticHead:
    x = x.astype(np.float64)
    labels = labels.astype(int)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if np.unique(labels).size < 2 or np.unique(x, axis=0).shape[0] < 2:
        return LogisticHead(head_id, tiers, tuple(0.0 for _ in range(x.shape[1])), 0.0, int(len(labels)))
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(x, labels)
    return LogisticHead(
        head_id=head_id,
        tiers=tiers,
        coef=tuple(float(value) for value in model.coef_[0]),
        intercept=float(model.intercept_[0]),
        train_count=int(len(labels)),
    )


def fit_bundle(pair_scores: dict[str, np.ndarray], labels: np.ndarray, pair_score_path: Path) -> CalibrationBundle:
    tier_heads = {
        tier: fit_logistic_head(f"vox2_k10_named_allutts_{tier}_score_to_llr", (tier,), pair_scores[tier], labels)
        for tier in TIERS
    }
    tier_llrs = {tier: tier_heads[tier].transform(pair_scores[tier]).astype(np.float64) for tier in TIERS}
    fusion_heads: dict[str, LogisticHead] = {}
    for mask_bits in range(1, 1 << len(TIERS)):
        tiers = tuple(tier for idx, tier in enumerate(TIERS) if mask_bits & (1 << idx))
        key = mask_id(tiers)
        x = np.stack([tier_llrs[tier] for tier in tiers], axis=1)
        fusion_heads[key] = fit_logistic_head(f"vox2_k10_named_allutts_fusion_{key}", tiers, x, labels)
    return CalibrationBundle(
        schema="spkreasoner.system2.calibration.w2vbert_allutts.v1",
        seed=SEED,
        tier_heads=tier_heads,
        fusion_heads=fusion_heads,
        pair_score_path=str(pair_score_path),
    )


def load_allutts_cohort() -> tuple[list[str], np.ndarray]:
    if not SPK_ARK.exists():
        raise FileNotFoundError(f"missing all-utts speaker ark: {SPK_ARK}")
    cache_path = CACHE_DIR / "voxceleb2_allutts_w2vbert_cohort.npz"
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=True)
        return [str(item) for item in payload["speaker_ids"].tolist()], payload["speaker_embeddings"].astype(np.float64)
    speaker_ids: list[str] = []
    vectors: list[np.ndarray] = []
    for speaker, vector in kaldiio.load_ark(str(SPK_ARK)):
        speaker_ids.append(str(speaker))
        vectors.append(vector.astype(np.float32))
    matrix = np.stack(vectors, axis=0)
    np.savez_compressed(
        cache_path,
        speaker_ids=np.asarray(speaker_ids, dtype=object),
        speaker_embeddings=matrix.astype(np.float32),
        source=np.asarray([str(SPK_ARK)], dtype=object),
    )
    return speaker_ids, matrix.astype(np.float64)


def cohort_counts_and_verification(speaker_ids: list[str], speaker_emb: np.ndarray, sample_n: int = 5) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    sample_ids = speaker_ids[:sample_n]
    sample_specs: dict[str, list[str]] = {speaker: [] for speaker in sample_ids}
    with PRE_VOX2_SCP.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            key, spec = line.strip().split(maxsplit=1)
            speaker = key.split("/", 1)[0]
            counts[speaker] += 1
            if speaker in sample_specs:
                sample_specs[speaker].append(spec)
    speaker_set = set(speaker_ids)
    count_set = set(counts)
    spk_vec = {speaker: speaker_emb[idx] for idx, speaker in enumerate(speaker_ids)}
    sample_checks = []
    for speaker in sample_ids:
        mat = np.stack([kaldiio.load_mat(spec).astype(np.float64) for spec in sample_specs[speaker]], axis=0)
        mean = mat.mean(axis=0)
        vector = spk_vec[speaker]
        sample_checks.append(
            {
                "speaker": speaker,
                "utterances_counted": int(len(sample_specs[speaker])),
                "max_abs_diff_to_spk_ark_mean": float(np.max(np.abs(mean - vector))),
                "cosine_to_spk_ark_mean": safe_cos(mean, vector),
            }
        )
    values = np.asarray([counts[speaker] for speaker in sorted(counts)], dtype=np.float64)
    return {
        "spk_ark": str(SPK_ARK),
        "per_utt_scp": str(PRE_VOX2_SCP),
        "spk_ark_speakers": int(len(speaker_ids)),
        "per_utt_speakers": int(len(counts)),
        "per_utt_utterances": int(np.sum(values)),
        "mean_utterances_per_speaker": float(np.mean(values)),
        "median_utterances_per_speaker": float(np.median(values)),
        "min_utterances_per_speaker": int(np.min(values)),
        "max_utterances_per_speaker": int(np.max(values)),
        "missing_in_spk_ark": sorted(count_set - speaker_set)[:20],
        "missing_in_per_utt_scp": sorted(speaker_set - count_set)[:20],
        "sample_mean_checks": sample_checks,
        "verified_allutts_mean": bool(
            speaker_set == count_set
            and np.mean(values) > 10.0
            and all(item["cosine_to_spk_ark_mean"] > 0.999999 for item in sample_checks)
        ),
    }


def load_w2vbert_trial_fit() -> dict[str, Any]:
    trial_payload = np.load(BASE_W2V_CACHE / "vox1o_trial_w2vbert_embeddings.npz", allow_pickle=True)
    fit_payload = np.load(BASE_W2V_CACHE / "taska_disjoint_w2vbert_embeddings.npz", allow_pickle=True)
    fit_records = load_jsonl(TASKA_CACHE / "utterances.jsonl")
    return {
        "trial_keys": [str(item) for item in trial_payload["utt_ids"].tolist()],
        "trial_emb": trial_payload["embeddings"].astype(np.float64),
        "fit_utt_ids": [str(item) for item in fit_payload["utt_ids"].tolist()],
        "fit_extract_keys": [str(item) for item in fit_payload["extract_keys"].tolist()],
        "fit_emb": fit_payload["embeddings"].astype(np.float64),
        "fit_records": fit_records,
    }


def load_named_trial_scores(trials: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], dict[str, Any], list[dict[str, Any]]]:
    named_path = LTF_DIR / "trial_scores_full_ladder.jsonl"
    if not named_path.exists():
        named_path = PITCHFIX_DIR / "trial_scores_full_ladder.jsonl"
    if not named_path.exists():
        named_path = K10_DIR / "trial_scores_full_ladder.jsonl"
    rows = load_jsonl(named_path)
    if len(rows) != len(trials):
        raise RuntimeError(f"named trial score count mismatch: {named_path} has {len(rows)} rows; trials={len(trials)}")
    for idx, (row, trial) in enumerate(zip(rows, trials, strict=True)):
        if int(row["trial_index"]) != int(trial["trial_index"]):
            raise RuntimeError(f"named row order mismatch at {idx}")
    scores = {
        "S_T1": np.asarray([float(row["S_T1_asnorm"]) for row in rows], dtype=np.float64),
        "S_T2": np.asarray([float(row["S_T2_asnorm"]) for row in rows], dtype=np.float64),
        "S_T12": np.asarray([float(row["S_T12_asnorm"]) for row in rows], dtype=np.float64),
    }
    if "S_T2_plus_LTF_asnorm" in rows[0]:
        scores["S_T2_system2"] = np.asarray([float(row["S_T2_plus_LTF_asnorm"]) for row in rows], dtype=np.float64)
        scores["S_T12_system2"] = np.asarray([float(row["S_T12_plus_LTF_asnorm"]) for row in rows], dtype=np.float64)
        system2_t2 = "S_T2_plus_LTF_asnorm"
    else:
        scores["S_T2_system2"] = scores["S_T2"].copy()
        scores["S_T12_system2"] = scores["S_T12"].copy()
        system2_t2 = "S_T2_asnorm"
    source = {
        "trial_scores_path": str(named_path),
        "budget_table_t2_score": "S_T2_asnorm",
        "system2_t2_score": system2_t2,
        "named_asnorm_cohort": "existing VoxCeleb2 K=10 named-feature cohort",
        "choice": "all-utterance named cohort was not rebuilt because all VoxCeleb2 trait/VQ/F0/LTF features are not locally cached and extraction is out of scope; trial-side named features are reused.",
    }
    return scores, source, rows


def topn_side_stats_chunked(
    normed: np.ndarray,
    cohort_normed: np.ndarray,
    *,
    top_n: int = TOP_N,
    chunk_size: int = 1024,
    label: str = "side",
) -> tuple[np.ndarray, np.ndarray]:
    means = np.empty(normed.shape[0], dtype=np.float32)
    stds = np.empty(normed.shape[0], dtype=np.float32)
    k = min(int(top_n), cohort_normed.shape[0])
    kth = cohort_normed.shape[0] - k
    for start in range(0, normed.shape[0], chunk_size):
        end = min(start + chunk_size, normed.shape[0])
        scores = normed[start:end].astype(np.float32) @ cohort_normed.T.astype(np.float32)
        top = np.partition(scores, kth=kth, axis=1)[:, -k:]
        means[start:end] = top.mean(axis=1)
        stds[start:end] = np.maximum(top.std(axis=1), 1e-6)
        if end == normed.shape[0] or end % (chunk_size * 20) == 0:
            print(f"[allutts] {label} side stats {end}/{normed.shape[0]}", flush=True)
    return means.astype(np.float64), stds.astype(np.float64)


def row_cosine(normed: np.ndarray, left_idx: np.ndarray, right_idx: np.ndarray) -> np.ndarray:
    return np.sum(normed[left_idx] * normed[right_idx], axis=1).astype(np.float64)


def load_k10_utt_embeddings(records: list[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
    cache_path = CACHE_DIR / "voxceleb2_k10_w2vbert_utt_embeddings.npz"
    if cache_path.exists():
        payload = np.load(cache_path, allow_pickle=True)
        return [str(item) for item in payload["utt_ids"].tolist()], payload["embeddings"].astype(np.float64)
    keys = [norm_extract_key(str(row["utt_id"])) for row in records]
    emb = load_embeddings_from_scp(PRE_VOX2_SCP, keys).astype(np.float32)
    np.savez_compressed(cache_path, utt_ids=np.asarray(keys, dtype=object), embeddings=emb)
    return keys, emb.astype(np.float64)


def build_vox2_pair_scores(
    k10_records: list[dict[str, Any]],
    cohort_emb: np.ndarray,
    cohort_mean: np.ndarray,
) -> tuple[Path, dict[str, Any]]:
    pair_path = CAL_DIR / "vox2_k10_named_w2vbert_allutts_pair_scores.npz"
    if pair_path.exists():
        payload = np.load(pair_path)
        return pair_path, {
            "left": payload["left"].astype(np.int32),
            "right": payload["right"].astype(np.int32),
            "labels": payload["labels"].astype(int),
            "T1": payload["T1"].astype(np.float64),
            "T2": payload["T2"].astype(np.float64),
            "T3": payload["T3"].astype(np.float64),
            "source": str(pair_path),
        }
    if not SYS2_PAIR_PATH.exists():
        raise FileNotFoundError(f"missing reusable System2 T1/T2 pair scores: {SYS2_PAIR_PATH}")
    base = np.load(SYS2_PAIR_PATH)
    left = base["left"].astype(np.int32)
    right = base["right"].astype(np.int32)
    labels = base["labels"].astype(int)
    _keys, k10_emb = load_k10_utt_embeddings(k10_records)
    utt_norm = l2_normalize(k10_emb - cohort_mean)
    cohort_norm = l2_normalize(cohort_emb - cohort_mean)
    t3_base = row_cosine(utt_norm, left, right)
    t3_mean, t3_std = topn_side_stats_chunked(utt_norm, cohort_norm, label="W2V-BERT allutts T3")
    t3_norm = asnorm_from_side_scores(
        [{"enroll": int(l), "test": int(r)} for l, r in zip(left.tolist(), right.tolist(), strict=True)],
        {str(idx): idx for idx in range(k10_emb.shape[0])},
        t3_base,
        np.empty((0, 0)),
        TOP_N,
    )[0] if False else (0.5 * ((t3_base - t3_mean[left]) / t3_std[left] + (t3_base - t3_mean[right]) / t3_std[right]))
    np.savez_compressed(
        pair_path,
        left=left,
        right=right,
        labels=labels.astype(np.int8),
        T1=base["T1"].astype(np.float32),
        T2=base["T2"].astype(np.float32),
        T3=t3_norm.astype(np.float32),
        top_n=np.asarray([TOP_N], dtype=np.int32),
        seed=np.asarray([SEED], dtype=np.int64),
        t1_t2_source=np.asarray([str(SYS2_PAIR_PATH)], dtype=object),
        t3_source=np.asarray(["W2V-BERT full score, all-utts spk_xvector.ark AS-Norm cohort"], dtype=object),
    )
    return pair_path, {
        "left": left,
        "right": right,
        "labels": labels,
        "T1": base["T1"].astype(np.float64),
        "T2": base["T2"].astype(np.float64),
        "T3": t3_norm.astype(np.float64),
        "source": str(pair_path),
    }


def verify_trace_local(trace: dict[str, Any], bundle: CalibrationBundle, atol: float = 1e-5) -> dict[str, Any]:
    try:
        tiers = tuple(str(item) for item in trace["plan"]["revealed_tiers"])
        evidence_tiers = tuple(str(item["tier"]) for item in trace["evidence"])
        if tiers != evidence_tiers:
            raise ValueError("evidence tier order must match plan")
        key = mask_id(tiers)
        observed = float(trace["decision"]["log_lr"])
        llrs = {str(item["tier"]): np.asarray([float(item["log_lr"])], dtype=np.float64) for item in trace["evidence"]}
        expected = float(bundle.fuse(llrs, tiers)[0])
        ok = abs(observed - expected) <= atol and trace["decision"]["label"] == binary_label(observed)
        return {
            "accepted": bool(ok),
            "expected_log_lr": expected,
            "observed_log_lr": observed,
            "expected_decision": binary_label(expected),
            "observed_decision": str(trace["decision"]["label"]),
            "error": None if ok else "decision_inconsistent_with_fusion_head",
        }
    except Exception as exc:  # pragma: no cover - diagnostic path
        return {
            "accepted": False,
            "expected_log_lr": None,
            "observed_log_lr": None,
            "expected_decision": None,
            "observed_decision": None,
            "error": str(exc),
        }


def residual_exemplars(trial_keys: list[str], trial_resid: np.ndarray, speaker_ids: list[str], cohort_resid: np.ndarray) -> dict[str, dict[str, Any]]:
    cache_path = CACHE_DIR / "residual_nearest_exemplars.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    trial_norm = l2_normalize(trial_resid)
    cohort_norm = l2_normalize(cohort_resid)
    sims = trial_norm @ cohort_norm.T
    best = np.argmax(sims, axis=1)
    out = {
        utt_id: {
            "nearest_speaker": speaker_ids[int(best[idx])],
            "nearest_residual_cosine": float(sims[idx, int(best[idx])]),
        }
        for idx, utt_id in enumerate(trial_keys)
    }
    write_json_local(cache_path, out)
    return out


def run_e3_e7(
    trials: list[dict[str, Any]],
    labels: np.ndarray,
    named_scores: dict[str, np.ndarray],
    full_scores: np.ndarray,
    resid_scores: np.ndarray,
    exemplars: dict[str, dict[str, Any]],
    cohort_emb: np.ndarray,
    cohort_mean: np.ndarray,
) -> dict[str, Any]:
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    k10_records = load_jsonl(K10_DIR / "cache/voxceleb2_k10_svfull_records.jsonl")
    pair_path, pair_payload = build_vox2_pair_scores(k10_records, cohort_emb, cohort_mean)
    pair_scores = {tier: pair_payload[tier] for tier in TIERS}
    pair_labels = pair_payload["labels"].astype(int)
    bundle = fit_bundle(pair_scores, pair_labels, pair_path)
    write_json_local(CAL_DIR / "calibration_allutts.json", bundle.to_json())
    cal_metrics = {
        "tier_metrics": {
            tier: loglr_metric_block(bundle.tier_heads[tier].transform(pair_scores[tier]), pair_labels)
            for tier in TIERS
        },
        "fusion_metrics": {},
    }
    train_llrs = bundle.tier_llrs(pair_scores)
    for mask_bits in range(1, 1 << len(TIERS)):
        tiers = tuple(tier for idx, tier in enumerate(TIERS) if mask_bits & (1 << idx))
        cal_metrics["fusion_metrics"][mask_id(tiers)] = loglr_metric_block(bundle.fuse(train_llrs, tiers), pair_labels)
    write_json_local(CAL_DIR / "calibration_metrics_allutts.json", cal_metrics)

    scores = {
        "T1": named_scores["S_T1"],
        "T2": named_scores["S_T2_system2"],
        "T3": full_scores,
    }
    llrs = bundle.tier_llrs(scores)
    scores_by_mask = {}
    for mask_bits in range(1, 1 << len(TIERS)):
        tiers = tuple(tier for idx, tier in enumerate(TIERS) if mask_bits & (1 << idx))
        scores_by_mask[mask_id(tiers)] = bundle.fuse(llrs, tiers)
    system2_metrics = {key: loglr_metric_block(value, labels) for key, value in sorted(scores_by_mask.items())}

    full_key = "T1+T2+T3"
    full_head = bundle.fusion_heads[full_key]
    coef = np.asarray(full_head.coef, dtype=np.float64)
    denom = float(np.sum(np.abs(coef))) or 1.0
    fusion_weights = {
        "head_id": full_head.head_id,
        "tiers": list(full_head.tiers),
        "coef": [float(value) for value in coef],
        "intercept": float(full_head.intercept),
        "normalized_abs": {tier: float(abs(coef[idx]) / denom) for idx, tier in enumerate(full_head.tiers)},
    }

    trace_path = OUT_DIR / "b1_traces_allutts.jsonl"
    lr_path = OUT_DIR / "b1_trial_lrs_allutts.jsonl"
    verify_pass = 0
    rows_out = []
    trace_count = 0
    with trace_path.open("w", encoding="utf-8") as trace_handle:
        for idx, row in enumerate(trials):
            evidence = []
            for tier in TIERS:
                values: dict[str, Any] = {
                    "score_name": {"T1": "S_T1_asnorm", "T2": "S_T2_plus_LTF_asnorm", "T3": "S_full_asnorm"}[tier]
                }
                if tier == "T3":
                    values.update(
                        {
                            "residual_score": float(resid_scores[idx]),
                            "enroll_exemplar": exemplars.get(str(row["enroll"]), {}),
                            "test_exemplar": exemplars.get(str(row["test"]), {}),
                        }
                    )
                evidence.append(
                    {
                        "tier": tier,
                        "tool_name": f"compare_{tier}",
                        "score": float(scores[tier][idx]),
                        "log_lr": float(llrs[tier][idx]),
                        "values": values,
                        "provenance": {
                            "calibration": f"vox2_k10_named_allutts_{tier}_score_to_llr",
                            "source": {
                                "T1": "cached trial-side categorical traits with K=10 named AS-Norm cohort",
                                "T2": "cached VQ25/F0/LTF named tier with K=10 named AS-Norm cohort",
                                "T3": "W2V-BERT Full AS-Norm with all-utts speaker cohort plus residual exemplar",
                            }[tier],
                        },
                    }
                )
            trace = {
                "claim": {
                    "schema_version": "speaker_reasoner.verification_trace.v2",
                    "trial_id": str(row["trial_index"]),
                    "claim": "same speaker?",
                    "enroll_utt": str(row["enroll"]),
                    "test_utt": str(row["test"]),
                    "label": int(row["label"]),
                },
                "plan": {"planner": "system0_fixed_policy", "revealed_tiers": list(TIERS), "budget": len(TIERS)},
                "evidence": evidence,
                "decision": decision_payload(float(scores_by_mask[full_key][idx]), full_head.head_id),
                "verify": {"checked_by": "spkreasoner.system2.verifier"},
            }
            trace["verify"].update(verify_trace_local(trace, bundle))
            verify_pass += int(bool(trace["verify"]["accepted"]))
            trace_count += 1
            trace_handle.write(json.dumps(trace, sort_keys=True, default=json_default) + "\n")
            rows_out.append(
                {
                    "trial_index": int(row["trial_index"]),
                    "enroll": str(row["enroll"]),
                    "test": str(row["test"]),
                    "label": int(row["label"]),
                    "score_T1": float(scores["T1"][idx]),
                    "score_T2": float(scores["T2"][idx]),
                    "score_T3": float(scores["T3"][idx]),
                    "score_T3_residual": float(resid_scores[idx]),
                    "lr_T1": float(llrs["T1"][idx]),
                    "lr_T2": float(llrs["T2"][idx]),
                    "lr_T3": float(llrs["T3"][idx]),
                    "fused_log_lr_full": float(scores_by_mask[full_key][idx]),
                }
            )
    write_jsonl(lr_path, rows_out)

    system0 = run_system0(labels, llrs, bundle, scores_by_mask)
    return {
        "calibration": bundle.to_json(),
        "calibration_metrics": cal_metrics,
        "pair_scores": {
            "path": str(pair_path),
            "train_count": int(len(pair_labels)),
            "targets": int(np.sum(pair_labels == 1)),
            "nontargets": int(np.sum(pair_labels == 0)),
            "T1_T2_source": str(SYS2_PAIR_PATH),
            "T3_source": "W2V-BERT Full AS-Norm, all-utts spk_xvector.ark cohort",
        },
        "system2_metrics": system2_metrics,
        "fusion_weights": fusion_weights,
        "verify_trace": {"pass": int(verify_pass), "total": int(trace_count), "pass_rate": float(verify_pass / max(1, trace_count))},
        "system0": system0,
        "artifacts": {"trial_lrs": str(lr_path), "traces": str(trace_path)},
    }


def run_system0(
    labels: np.ndarray,
    llrs: dict[str, np.ndarray],
    bundle: CalibrationBundle,
    scores_by_mask: dict[str, np.ndarray],
) -> dict[str, Any]:
    arms: dict[str, Any] = {}

    def summarize(name: str, fused: np.ndarray, tiers_count: np.ndarray, t3_revealed: np.ndarray) -> dict[str, Any]:
        return {
            "policy": name,
            "metrics": loglr_metric_block(fused, labels),
            "avg_tiers_revealed": float(np.mean(tiers_count)),
            "t3_reveal_rate": float(np.mean(t3_revealed)),
        }

    n = len(labels)
    arms["system0_reveal_all"] = summarize(
        "system0_reveal_all",
        scores_by_mask["T1+T2+T3"],
        np.full(n, 3.0, dtype=np.float64),
        np.ones(n, dtype=bool),
    )
    arms["system0_t3_only"] = summarize(
        "system0_t3_only",
        bundle.fuse(llrs, ("T3",)),
        np.ones(n, dtype=np.float64),
        np.ones(n, dtype=bool),
    )

    cascade_points = []
    for tau in TAU_GRID:
        fused = np.empty(n, dtype=np.float64)
        counts = np.empty(n, dtype=np.float64)
        t3_revealed = np.zeros(n, dtype=bool)
        for idx in range(n):
            revealed: list[str] = []
            current = 0.0
            for tier in TIERS:
                revealed.append(tier)
                current = float(bundle.fuse({key: value[idx : idx + 1] for key, value in llrs.items()}, tuple(revealed))[0])
                if tier == "T3":
                    t3_revealed[idx] = True
                if abs(current) > float(tau):
                    break
            fused[idx] = current
            counts[idx] = float(len(revealed))
        summary = summarize(f"system0_confidence_cascade_tau_{tau:g}", fused, counts, t3_revealed)
        point = {
            "policy": summary["policy"],
            "tau": float(tau),
            "eer": summary["metrics"]["eer"],
            "min_dcf_0p01": summary["metrics"]["min_dcf_0p01"],
            "cllr_actual": summary["metrics"]["cllr_actual"],
            "auc": summary["metrics"]["auc"],
            "avg_tiers_revealed": summary["avg_tiers_revealed"],
            "t3_reveal_rate": summary["t3_reveal_rate"],
        }
        cascade_points.append(point)
        arms[summary["policy"]] = summary

    t3_eer = arms["system0_t3_only"]["metrics"]["eer"]
    t3_cost = arms["system0_t3_only"]["avg_tiers_revealed"]
    dominated = all(point["eer"] > t3_eer or point["avg_tiers_revealed"] > t3_cost for point in cascade_points)
    reveal_all_dominated = (
        arms["system0_reveal_all"]["metrics"]["eer"] >= t3_eer
        and arms["system0_reveal_all"]["avg_tiers_revealed"] > t3_cost
    )
    return {
        "arms": arms,
        "cost_accuracy_curve": {
            "fixed_points": [
                {
                    "policy": "system0_reveal_all",
                    "avg_tiers_revealed": arms["system0_reveal_all"]["avg_tiers_revealed"],
                    "eer": arms["system0_reveal_all"]["metrics"]["eer"],
                    "cllr_actual": arms["system0_reveal_all"]["metrics"]["cllr_actual"],
                },
                {
                    "policy": "system0_t3_only",
                    "avg_tiers_revealed": arms["system0_t3_only"]["avg_tiers_revealed"],
                    "eer": arms["system0_t3_only"]["metrics"]["eer"],
                    "cllr_actual": arms["system0_t3_only"]["metrics"]["cllr_actual"],
                },
            ],
            "cascade": cascade_points,
        },
        "null_holds": bool(dominated and reveal_all_dominated),
        "dominance": {
            "cascade_strictly_dominated_by_t3_only": bool(dominated),
            "reveal_all_dominated_by_t3_only": bool(reveal_all_dominated),
        },
    }


def finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def load_feature_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["utt_id"]): dict(row) for row in iter_jsonl(path)}


def raw_feature_matrix(
    rows_by_utt: dict[str, dict[str, Any]],
    utt_ids: list[str],
    keys: list[str],
    fill_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mat = np.empty((len(utt_ids), len(keys)), dtype=np.float64)
    mat[:] = np.nan
    present = 0
    for row_idx, utt_id in enumerate(utt_ids):
        row = rows_by_utt.get(utt_id)
        if row is None:
            continue
        present += 1
        features = row.get("features") or {}
        for col_idx, key in enumerate(keys):
            value = finite(features.get(key))
            if value is not None:
                mat[row_idx, col_idx] = value
    if fill_values is None:
        with np.errstate(all="ignore"):
            fill_values = np.nanmedian(mat, axis=0)
        fill_values = np.where(np.isfinite(fill_values), fill_values, 0.0)
    missing = np.where(~np.isfinite(mat))
    if missing[0].size:
        mat[missing] = np.take(fill_values, missing[1])
    return mat, fill_values, {
        "present_rows": int(present),
        "total_rows": int(len(utt_ids)),
        "finite_counts_after_fill": np.sum(np.isfinite(mat), axis=0).astype(int).tolist(),
    }


def ridge_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float) -> np.ndarray:
    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0) + 1e-8
    y_mean = y_train.mean(axis=0)
    xtr = (x_train - x_mean) / x_std
    xte = (x_test - x_mean) / x_std
    ytr = y_train - y_mean
    xtx = xtr.T @ xtr
    coef = np.linalg.solve(xtx + float(alpha) * np.eye(xtx.shape[0]), xtr.T @ ytr)
    return xte @ coef + y_mean


def variance_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2))
    if denom <= 1e-12:
        return float("nan")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)


def residual_r2_block(
    keys: list[str],
    feature_rows: dict[str, dict[str, Any]],
    fit_utt_ids: list[str],
    trial_keys: list[str],
    taska_resid: np.ndarray,
    trial_resid: np.ndarray,
) -> dict[str, Any]:
    task_x, fill, task_avail = raw_feature_matrix(feature_rows, fit_utt_ids, keys)
    trial_x, _fill2, trial_avail = raw_feature_matrix(feature_rows, trial_keys, keys, fill_values=fill)
    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    alpha_scores: dict[str, float] = {}
    for alpha in alphas:
        pred = np.empty_like(taska_resid)
        for train_idx, test_idx in folds.split(task_x):
            pred[test_idx] = ridge_fit_predict(task_x[train_idx], taska_resid[train_idx], task_x[test_idx], alpha)
        alpha_scores[str(alpha)] = variance_r2(taska_resid, pred)
    best_alpha = max(alphas, key=lambda item: alpha_scores[str(item)])
    task_pred = np.empty_like(taska_resid)
    for train_idx, test_idx in folds.split(task_x):
        task_pred[test_idx] = ridge_fit_predict(task_x[train_idx], taska_resid[train_idx], task_x[test_idx], best_alpha)
    trial_pred = ridge_fit_predict(task_x, taska_resid, trial_x, best_alpha)
    return {
        "num_features": int(len(keys)),
        "best_alpha": float(best_alpha),
        "cv_taska_r2": variance_r2(taska_resid, task_pred),
        "cv_taska_alpha_scores": alpha_scores,
        "vox1o_r2_train_taska": variance_r2(trial_resid, trial_pred),
        "availability": {"taska": task_avail, "vox1o": trial_avail},
    }


def run_e2(
    fit_utt_ids: list[str],
    trial_keys: list[str],
    taska_resid: np.ndarray,
    trial_resid: np.ndarray,
) -> dict[str, Any]:
    feature_path = LTF_DIR / "cache/ltf_ltas.jsonl"
    if not feature_path.exists():
        raise FileNotFoundError(f"missing LTF/LTAS feature file: {feature_path}")
    feature_rows = load_feature_rows(feature_path)
    return {
        "feature_path": str(feature_path),
        "ltf": residual_r2_block(LTF_KEYS, feature_rows, fit_utt_ids, trial_keys, taska_resid, trial_resid),
        "ltas": residual_r2_block(LTAS_KEYS, feature_rows, fit_utt_ids, trial_keys, taska_resid, trial_resid),
        "ltf_ltas": residual_r2_block(LTF_KEYS + LTAS_KEYS, feature_rows, fit_utt_ids, trial_keys, taska_resid, trial_resid),
    }


def fmt_metric(m: dict[str, float]) -> str:
    return f"{100.0*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f}"


def write_summary_tables(payload: dict[str, Any]) -> None:
    metrics = payload["e1"]["score_metrics_asnorm"]
    ratios = payload["e1"]["verbalizability"]
    gap = payload["e1"]["gaps"]["S_T12_minus_S_full_eer_points"]
    fusion = payload["e3"]["fusion_weights"]
    system0 = payload["e7"]["cost_accuracy_curve"]
    r2 = payload["e2"]["ltf_ltas"]["cv_taska_r2"]
    lines = [
        "# W2V-BERT All-Utterance AS-Norm Summary",
        "",
        "## Table 1 W2V-BERT Column",
        "",
        "| Scorer | EER % | minDCF(0.01) | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]:
        lines.append(f"| {name} | {fmt_metric(metrics[name])} |")
    lines += [
        "",
        "## Verbalizability",
        "",
        "| Quantity | Value |",
        "| --- | ---: |",
        f"| Named-Full EER gap | {gap:.3f} pp |",
        f"| 1-Cllr named share | {100.0*ratios['one_minus_cllr_actual']:.2f}% |",
        f"| EER-reduction named share | {100.0*ratios['eer_reduction_from_chance']:.2f}% |",
        f"| AUC-excess named share | {100.0*ratios['auc_excess']:.2f}% |",
        "",
        "## Fusion Weights",
        "",
        "| Tier | Coefficient | Normalized abs weight |",
        "| --- | ---: | ---: |",
    ]
    for idx, tier in enumerate(fusion["tiers"]):
        lines.append(f"| {tier} | {fusion['coef'][idx]:.6f} | {fusion['normalized_abs'][tier]:.6f} |")
    lines += [
        "",
        "## System0 Cost-Accuracy",
        "",
        "| Policy | Avg tiers | EER % | Cllr actual |",
        "| --- | ---: | ---: | ---: |",
    ]
    for point in system0["fixed_points"]:
        lines.append(
            f"| {point['policy']} | {point['avg_tiers_revealed']:.3f} | {100.0*point['eer']:.3f} | {point['cllr_actual']:.6f} |"
        )
    for point in system0["cascade"]:
        lines.append(
            f"| cascade tau={point['tau']:g} | {point['avg_tiers_revealed']:.3f} | {100.0*point['eer']:.3f} | {point['cllr_actual']:.6f} |"
        )
    lines += [
        "",
        "## Residual Explanation",
        "",
        f"- LTF+LTAS Task-A CV residual R2: {r2:.6f} ({100.0*r2:.2f}%).",
        "",
    ]
    (OUT_DIR / "summary_table_allutts.md").write_text("\n".join(lines), encoding="utf-8")


def write_report(payload: dict[str, Any]) -> None:
    metrics = payload["e1"]["score_metrics_asnorm"]
    base = payload["e1"]["score_metrics_mean_norm_base"]
    cohort = payload["cohort"]
    e3 = payload["e3"]
    e7 = payload["e7"]
    e2 = payload["e2"]
    lines = [
        "# W2V-BERT All-Utterance AS-Norm Re-run",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Cohort",
        "",
        f"- Embedding AS-Norm cohort: W2V-BERT VoxCeleb2-dev `spk_xvector.ark` all-utterance speaker means.",
        f"- Cohort speakers: {cohort['spk_ark_speakers']}; per-utt rows counted: {cohort['per_utt_utterances']}.",
        f"- Mean utterances/speaker: {cohort['mean_utterances_per_speaker']:.2f} (min {cohort['min_utterances_per_speaker']}, max {cohort['max_utterances_per_speaker']}).",
        f"- Sample mean-vector verification cosine min: {min(item['cosine_to_spk_ark_mean'] for item in cohort['sample_mean_checks']):.12f}.",
        f"- Named AS-Norm cohort: {payload['named_cohort']['named_asnorm_cohort']}.",
        f"- Named cohort note: {payload['named_cohort']['choice']}",
        "",
        "## Sanity",
        "",
        f"- Full raw cosine EER: {100.0*base['S_full_raw_cosine']['eer']:.3f}%.",
        f"- Full all-utts AS-Norm EER: {100.0*metrics['S_full']['eer']:.3f}%.",
        f"- Full sanity passed: {payload['gates']['full_sanity']}.",
        "",
        "## E1 Table",
        "",
        "| Scorer | EER % | minDCF(0.01) | Cllr min | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]:
        m = metrics[name]
        lines.append(f"| {name} | {100*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | {m['cllr_min']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f} |")
    lines += [
        "",
        "## E3 Reasoner",
        "",
        f"- Fused T1+T2+T3 EER: {100.0*e3['system2_metrics']['T1+T2+T3']['eer']:.3f}%; Cllr actual {e3['system2_metrics']['T1+T2+T3']['cllr_actual']:.6f}.",
        f"- Fusion coefficients (T1,T2,T3): {e3['fusion_weights']['coef']}.",
        f"- Normalized abs T3 weight: {e3['fusion_weights']['normalized_abs']['T3']:.6f}.",
        f"- verify_trace pass rate: {100.0*e3['verify_trace']['pass_rate']:.2f}% ({e3['verify_trace']['pass']}/{e3['verify_trace']['total']}).",
        "",
        "## E7 System0",
        "",
        f"- T3-only EER: {100.0*e7['arms']['system0_t3_only']['metrics']['eer']:.3f}% at {e7['arms']['system0_t3_only']['avg_tiers_revealed']:.1f} tier.",
        f"- Reveal-all EER: {100.0*e7['arms']['system0_reveal_all']['metrics']['eer']:.3f}% at {e7['arms']['system0_reveal_all']['avg_tiers_revealed']:.1f} tiers.",
        f"- Null holds: {e7['null_holds']}; cascade dominated by T3-only: {e7['dominance']['cascade_strictly_dominated_by_t3_only']}.",
        "",
        "## E2 Residual R2",
        "",
        f"- LTF Task-A CV R2: {e2['ltf']['cv_taska_r2']:.6f}.",
        f"- LTAS Task-A CV R2: {e2['ltas']['cv_taska_r2']:.6f}.",
        f"- LTF+LTAS Task-A CV R2: {e2['ltf_ltas']['cv_taska_r2']:.6f}.",
        "",
        "## Artifacts",
        "",
        "- `outputs/verbalizability_w2vbert/allutts/metrics_allutts.json`",
        "- `outputs/verbalizability_w2vbert/allutts/summary_table_allutts.md`",
        "- `outputs/verbalizability_w2vbert/allutts/trial_scores_allutts.jsonl`",
        "- `outputs/verbalizability_w2vbert/allutts/b1_trial_lrs_allutts.jsonl`",
        "- `outputs/verbalizability_w2vbert/allutts/b1_traces_allutts.jsonl`",
    ]
    (OUT_DIR / "report_allutts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(stop_on_sanity: bool = True) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CAL_DIR.mkdir(parents=True, exist_ok=True)

    trials = load_jsonl(A5_DIR / "cache/trials.jsonl")
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    data = load_w2vbert_trial_fit()
    speaker_ids, cohort_emb = load_allutts_cohort()
    cohort_mean = cohort_emb.mean(axis=0)
    cohort_report = cohort_counts_and_verification(speaker_ids, cohort_emb)
    if not cohort_report["verified_allutts_mean"]:
        raise RuntimeError("spk_xvector.ark did not verify as all-utterance speaker means")

    trial_keys = data["trial_keys"]
    trial_emb = data["trial_emb"]
    utt_index = {utt_id: idx for idx, utt_id in enumerate(trial_keys)}
    raw_full_scores = trial_scores_from_matrix(trials, utt_index, trial_emb)
    full = centered_cosine_asnorm(trials, utt_index, trial_emb, cohort_emb, cohort_mean, TOP_N)
    named_fit = fit_named_basis(CACHE_DIR, data["fit_emb"], data["fit_records"])
    trial_resid = residualize(trial_emb, named_fit)
    cohort_resid = residualize(cohort_emb, named_fit)
    taska_resid = residualize(data["fit_emb"], named_fit)
    resid_mean = residualize(cohort_mean.reshape(1, -1), named_fit)[0]
    resid = centered_cosine_asnorm(trials, utt_index, trial_resid, cohort_resid, resid_mean, TOP_N)

    named_scores, named_source, _named_rows = load_named_trial_scores(trials)
    metrics = {
        "S_T1": metric_block(named_scores["S_T1"], labels),
        "S_T2": metric_block(named_scores["S_T2"], labels),
        "S_T12": metric_block(named_scores["S_T12"], labels),
        "S_full": metric_block(full["norm"], labels),
        "S_resid": metric_block(resid["norm"], labels),
    }
    base_metrics = {
        "S_full_raw_cosine": metric_block(raw_full_scores, labels),
        "S_full": metric_block(full["base"], labels),
        "S_resid": metric_block(resid["base"], labels),
    }
    ratios = {
        "one_minus_cllr_actual": float((1.0 - metrics["S_T12"]["cllr_actual"]) / max(1e-12, 1.0 - metrics["S_full"]["cllr_actual"])),
        "auc_excess": float((metrics["S_T12"]["auc"] - 0.5) / max(1e-12, metrics["S_full"]["auc"] - 0.5)),
        "eer_reduction_from_chance": float((0.5 - metrics["S_T12"]["eer"]) / max(1e-12, 0.5 - metrics["S_full"]["eer"])),
    }
    gaps = {
        "S_T12_minus_S_full_eer_abs": float(metrics["S_T12"]["eer"] - metrics["S_full"]["eer"]),
        "S_T12_minus_S_full_eer_points": float(100.0 * (metrics["S_T12"]["eer"] - metrics["S_full"]["eer"])),
        "S_resid_minus_S_full_eer_abs": float(metrics["S_resid"]["eer"] - metrics["S_full"]["eer"]),
    }
    full_sanity = bool(base_metrics["S_full_raw_cosine"]["eer"] <= 0.005 and metrics["S_full"]["eer"] <= 0.005)

    rows = []
    for idx, trial in enumerate(trials):
        row = dict(trial)
        row["S_T1_asnorm"] = float(named_scores["S_T1"][idx])
        row["S_T2_asnorm"] = float(named_scores["S_T2"][idx])
        row["S_T12_asnorm"] = float(named_scores["S_T12"][idx])
        row["S_T2_system2_asnorm"] = float(named_scores["S_T2_system2"][idx])
        row["S_full_raw_cosine"] = float(raw_full_scores[idx])
        row["S_full_mean_norm_base"] = float(full["base"][idx])
        row["S_full_asnorm"] = float(full["norm"][idx])
        row["S_resid_mean_norm_base"] = float(resid["base"][idx])
        row["S_resid_asnorm"] = float(resid["norm"][idx])
        rows.append(row)
    write_jsonl(OUT_DIR / "trial_scores_allutts.jsonl", rows)

    partial = {
        "schema": "spkreasoner.verbalizability_w2vbert.allutts.v1",
        "status": "RED" if not full_sanity else "RUNNING",
        "environment": {"node": socket.gethostname(), "sif": os.environ.get("SIF"), "python": sys.version},
        "cohort": cohort_report,
        "named_cohort": named_source,
        "sv_protocol": {
            "backbone": "W2V-BERT-2.0 + MHFA",
            "embedding_asnorm_cohort": "VoxCeleb2-dev all-utterance speaker means from spk_xvector.ark",
            "named_asnorm_cohort": named_source["named_asnorm_cohort"],
            "top_n": TOP_N,
        },
        "trial_count": len(trials),
        "trial_utterances": len(trial_keys),
        "cohort_speakers": len(speaker_ids),
        "embedding_dim": int(trial_emb.shape[1]),
        "named_direction_rank": int(named_fit["rank"]),
        "e1": {
            "score_metrics_asnorm": metrics,
            "score_metrics_mean_norm_base": base_metrics,
            "verbalizability": ratios,
            "gaps": gaps,
        },
        "gates": {"full_sanity": full_sanity},
    }
    if not full_sanity and stop_on_sanity:
        write_json_local(OUT_DIR / "metrics_allutts.json", partial)
        write_report({**partial, "e3": {}, "e7": {}, "e2": {"ltf": {"cv_taska_r2": float("nan")}, "ltas": {"cv_taska_r2": float("nan")}, "ltf_ltas": {"cv_taska_r2": float("nan")}}})
        return 2

    exemplars = residual_exemplars(trial_keys, trial_resid, speaker_ids, cohort_resid)
    e3_e7 = run_e3_e7(trials, labels, named_scores, full["norm"], resid["norm"], exemplars, cohort_emb, cohort_mean)
    e2 = run_e2(data["fit_utt_ids"], trial_keys, taska_resid, trial_resid)

    fusion_coef = np.asarray(e3_e7["fusion_weights"]["coef"], dtype=np.float64)
    t3_coef = float(fusion_coef[2])
    t3_is_largest = bool(abs(t3_coef) >= float(np.max(np.abs(fusion_coef[:2]))))
    named_weak = bool(metrics["S_T12"]["eer"] > 0.10)
    residual_carries = bool(metrics["S_resid"]["eer"] < metrics["S_T12"]["eer"])
    fusion_concentrates = bool(t3_coef >= 0.90 and t3_is_largest)
    verify_ok = bool(e3_e7["verify_trace"]["pass_rate"] == 1.0)
    system0_null = bool(e3_e7["system0"]["null_holds"])
    green = full_sanity and named_weak and residual_carries and fusion_concentrates and verify_ok and system0_null
    payload = {
        **partial,
        "status": "GREEN" if green else "YELLOW",
        "e3": {key: value for key, value in e3_e7.items() if key != "system0"},
        "e7": e3_e7["system0"],
        "e2": e2,
        "gates": {
            "full_sanity": full_sanity,
            "named_near_chance": named_weak,
            "residual_beats_named": residual_carries,
            "fusion_t3_coef_ge_0p90_and_largest": fusion_concentrates,
            "verify_trace_100pct": verify_ok,
            "system0_null_holds": system0_null,
            "green": green,
        },
    }
    write_json_local(OUT_DIR / "metrics_allutts.json", payload)
    write_summary_tables(payload)
    write_report(payload)
    print((OUT_DIR / "report_allutts.md").read_text(encoding="utf-8"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-stop-on-sanity", action="store_true")
    args = parser.parse_args()
    return run(stop_on_sanity=not args.no_stop_on_sanity)


if __name__ == "__main__":
    raise SystemExit(main())
