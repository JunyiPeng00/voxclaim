from __future__ import annotations

import json
import math
import os
import socket
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import kaldiio
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from w2vbert_allutts_rerun import (  # noqa: E402
    CalibrationBundle,
    LogisticHead,
    cllr_from_loglr,
    fit_logistic_head,
    json_default,
    loglr_metric_block,
    mask_id,
    run_system0,
    topn_side_stats_chunked,
)
from w2vbert_robustness import l2_normalize, norm_extract_key  # noqa: E402


OUT_DIR = ROOT / "outputs/verbalizability_w2vbert/k10_fusion_refit"
CACHE_DIR = OUT_DIR / "cache"
CAL_DIR = OUT_DIR / "calibration"

W2V_CACHE = ROOT / "outputs/verbalizability_w2vbert/cache"
W2V_TRIAL_SCORES = ROOT / "outputs/verbalizability_w2vbert/trial_scores_full_ladder_w2vbert.jsonl"
NAMED_TRIAL_SCORES = ROOT / "outputs/verbalizability_vox1o_pitchfix/trial_scores_full_ladder.jsonl"
PITCHFIX_T1 = ROOT / "outputs/verbalizability_vox1o_pitchfix/cache/t1.jsonl"
A5_TRIALS = ROOT / "outputs/verbalizability_vox1o/cache/trials.jsonl"
K10_DIR = ROOT / "outputs/verbalizability_vox1o_asnorm_k10_sv"
K10_CACHE = K10_DIR / "cache"
K10_RECORDS = K10_CACHE / "voxceleb2_k10_svfull_records.jsonl"
ALLUTTS_CAL_DIR = ROOT / "outputs/verbalizability_w2vbert/allutts/calibration"
ALLUTTS_BUNDLE_CANDIDATES = (
    ALLUTTS_CAL_DIR / "calibration_allutts.json",
    ROOT / "outputs/verbalizability_w2vbert/allutts/cache/calibration_allutts.json",
)
ALLUTTS_PAIR_PATH = ALLUTTS_CAL_DIR / "vox2_k10_named_w2vbert_allutts_pair_scores.npz"
W2V_UTT_CACHE = ROOT / "outputs/verbalizability_w2vbert/allutts/cache/voxceleb2_k10_w2vbert_utt_embeddings.npz"
PRE_VOX2_SCP = ROOT / "third_party/w2vbert_sv/mhfa_W2VB_ft_v5/embeddings/vox2_dev/xvector.scp"

SEED = 606060
TOP_N = 300
BOOTSTRAP_REPS = 1000
TIERS = ("T1", "T2", "T3")
REPORT_TAUS = {0.0, 0.5, 1.0, 2.0, 4.0, 8.0}
TRAITS = ("gender", "age_range", "accent", "pitch_level")
AGE_ORDER = {
    "child": 0,
    "under_18": 0,
    "18-24": 1,
    "18-25": 1,
    "25-35": 2,
    "36-45": 3,
    "35-45": 3,
    "45-60": 4,
    "46-60": 4,
    "60+": 5,
}
PITCH_ORDER = {"very_low": 0, "low": 1, "mid": 2, "high": 3, "very_high": 4}


REQUIRED_INPUTS = [
    ROOT / "scripts/w2vbert_allutts_rerun.py",
    W2V_CACHE / "voxceleb2_k10_w2vbert_cohort.npz",
    W2V_CACHE / "vox1o_trial_w2vbert_embeddings.npz",
    W2V_CACHE / "named_direction_fit_w2vbert.npz",
    W2V_TRIAL_SCORES,
    NAMED_TRIAL_SCORES,
    PITCHFIX_T1,
    A5_TRIALS,
    K10_RECORDS,
    ALLUTTS_PAIR_PATH,
]


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=json_default) + "\n", encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=json_default) + "\n")


def red_payload(reason: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema": "spkreasoner.w2vbert.k10_fusion_refit",
        "status": "RED",
        "stop_reason": reason,
        "details": details or {},
        "environment": environment_block(),
    }


def environment_block() -> dict[str, Any]:
    return {
        "node": socket.gethostname(),
        "sif": os.environ.get("SIF"),
        "python": sys.version,
        "seed": SEED,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "top_n": TOP_N,
    }


def write_red(reason: str, details: dict[str, Any] | None = None) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = red_payload(reason, details)
    write_json(OUT_DIR / "metrics_k10_refit.json", payload)
    lines = [
        "# K=10 W2V-BERT Fusion Refit Dispatch",
        "",
        "STATUS: RED",
        "",
        reason,
        "",
        "## Details",
        "",
        "```json",
        json.dumps(details or {}, indent=2, sort_keys=True, default=json_default),
        "```",
    ]
    (OUT_DIR / "report_k10_refit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 2


def verify_inputs() -> None:
    missing = [str(path) for path in REQUIRED_INPUTS if not path.exists()]
    if missing:
        raise FileNotFoundError("missing required inputs: " + ", ".join(missing))
    find_allutts_bundle_path()


def find_allutts_bundle_path() -> Path:
    searched = [str(path) for path in ALLUTTS_BUNDLE_CANDIDATES]
    for path in ALLUTTS_BUNDLE_CANDIDATES:
        if not path.exists():
            continue
        payload = load_json(path)
        if payload.get("schema") == "spkreasoner.system2.calibration.w2vbert_allutts.v1":
            return path
    raise FileNotFoundError(
        "missing all-utts calibration bundle with schema "
        "spkreasoner.system2.calibration.w2vbert_allutts.v1; searched: "
        + ", ".join(searched)
    )


def logistic_head_from_json(payload: dict[str, Any]) -> LogisticHead:
    return LogisticHead(
        head_id=str(payload["head_id"]),
        tiers=tuple(str(tier) for tier in payload["tiers"]),
        coef=tuple(float(value) for value in payload["coef"]),
        intercept=float(payload["intercept"]),
        train_count=int(payload["train_count"]),
    )


def load_allutts_tier_heads() -> tuple[Path, dict[str, LogisticHead]]:
    path = find_allutts_bundle_path()
    payload = load_json(path)
    return path, {
        "T1": logistic_head_from_json(payload["tier_heads"]["T1"]),
        "T2": logistic_head_from_json(payload["tier_heads"]["T2"]),
    }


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


def metric_block(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    values = scores.astype(np.float64)
    y = labels.astype(int)
    return {
        "eer": eer(values, y),
        "min_dcf_0p01": min_dcf(values, y, 0.01),
        "auc": float(roc_auc_score(y, values)),
        "cllr_min": min_cllr_from_scores(values, y),
    }


def row_cosine(normed: np.ndarray, left_idx: np.ndarray, right_idx: np.ndarray) -> np.ndarray:
    return np.sum(normed[left_idx] * normed[right_idx], axis=1).astype(np.float64)


def load_w2v_k10_cohort() -> tuple[list[str], np.ndarray, np.ndarray]:
    payload = np.load(W2V_CACHE / "voxceleb2_k10_w2vbert_cohort.npz", allow_pickle=True)
    speaker_ids = [str(item) for item in payload["speaker_ids"].tolist()]
    speaker_emb = payload["speaker_embeddings"].astype(np.float64)
    mean_vec = payload["mean_vec"].astype(np.float64) if "mean_vec" in payload.files else speaker_emb.mean(axis=0)
    return speaker_ids, speaker_emb, mean_vec


def load_w2v_k10_utt_embeddings(records: list[dict[str, Any]]) -> tuple[list[str], np.ndarray, str]:
    expected_keys = [norm_extract_key(str(row["utt_id"])) for row in records]
    if W2V_UTT_CACHE.exists():
        payload = np.load(W2V_UTT_CACHE, allow_pickle=True)
        keys = [str(item) for item in payload["utt_ids"].tolist()]
        if keys != expected_keys:
            raise RuntimeError(f"W2V K10 utterance cache order mismatch: {W2V_UTT_CACHE}")
        return keys, payload["embeddings"].astype(np.float64), str(W2V_UTT_CACHE)

    if not PRE_VOX2_SCP.exists():
        raise FileNotFoundError(f"missing W2V-BERT VoxCeleb2 xvector.scp fallback: {PRE_VOX2_SCP}")

    wanted = set(expected_keys)
    found: dict[str, np.ndarray] = {}
    for key, spec in (line.strip().split(maxsplit=1) for line in PRE_VOX2_SCP.open("r", encoding="utf-8") if line.strip()):
        if key in wanted:
            found[key] = kaldiio.load_mat(spec).astype(np.float32)
            if len(found) == len(wanted):
                break
    missing = [key for key in expected_keys if key not in found]
    if missing:
        raise RuntimeError(f"missing {len(missing)} W2V K10 utterance embeddings from {PRE_VOX2_SCP}; first={missing[:5]}")
    emb = np.stack([found[key] for key in expected_keys], axis=0)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "voxceleb2_k10_w2vbert_utt_embeddings.npz"
    np.savez_compressed(cache_path, utt_ids=np.asarray(expected_keys, dtype=object), embeddings=emb.astype(np.float32))
    return expected_keys, emb.astype(np.float64), str(cache_path)


def build_pair_scores() -> tuple[Path, dict[str, np.ndarray], dict[str, Any]]:
    pair_path = CAL_DIR / "vox2_k10_named_w2vbert_k10_pair_scores_addendum_v2.npz"
    if pair_path.exists():
        payload = np.load(pair_path, allow_pickle=True)
        pair_scores = {
            "left": payload["left"].astype(np.int32),
            "right": payload["right"].astype(np.int32),
            "labels": payload["labels"].astype(int),
            "T1": payload["T1"].astype(np.float64),
            "T2": payload["T2"].astype(np.float64),
            "T3": payload["T3"].astype(np.float64),
        }
        meta = {
            "source": str(pair_path),
            "cache_hit": True,
            "T1_T2_pair_score_source": str(payload["t1_t2_source"][0]) if "t1_t2_source" in payload.files else "",
            "T1_T2_tier_head_source": str(payload["t1_t2_tier_head_source"][0]) if "t1_t2_tier_head_source" in payload.files else "",
        }
        return pair_path, pair_scores, meta

    CAL_DIR.mkdir(parents=True, exist_ok=True)
    allutts_bundle_path = find_allutts_bundle_path()
    base = np.load(ALLUTTS_PAIR_PATH, allow_pickle=True)
    left = base["left"].astype(np.int32)
    right = base["right"].astype(np.int32)
    labels = base["labels"].astype(int)

    k10_records = load_jsonl(K10_RECORDS)
    speaker_ids, cohort_emb, cohort_mean = load_w2v_k10_cohort()
    utt_keys, k10_emb, utt_source = load_w2v_k10_utt_embeddings(k10_records)
    if len(k10_records) != k10_emb.shape[0] or int(max(left.max(), right.max())) >= k10_emb.shape[0]:
        raise RuntimeError("calibration pair indexes do not match K10 utterance embeddings")
    record_speakers = sorted({str(row["speaker_id"]) for row in k10_records})
    if sorted(speaker_ids) != record_speakers:
        raise RuntimeError("W2V K10 speaker cohort ids do not match K10 record speakers")

    utt_norm = l2_normalize(k10_emb - cohort_mean)
    cohort_norm = l2_normalize(cohort_emb - cohort_mean)
    t3_base = row_cosine(utt_norm, left, right)
    t3_mean, t3_std = topn_side_stats_chunked(utt_norm, cohort_norm, top_n=TOP_N, label="W2V-BERT K10 T3")
    t3_norm = 0.5 * ((t3_base - t3_mean[left]) / t3_std[left] + (t3_base - t3_mean[right]) / t3_std[right])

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
        t1_t2_source=np.asarray([str(ALLUTTS_PAIR_PATH)], dtype=object),
        t1_t2_tier_head_source=np.asarray([str(allutts_bundle_path)], dtype=object),
        t3_source=np.asarray(["W2V-BERT full score, VoxCeleb2 K=10 W2V-BERT speaker-mean AS-Norm cohort"], dtype=object),
        utt_embedding_source=np.asarray([utt_source], dtype=object),
    )
    pair_scores = {
        "left": left,
        "right": right,
        "labels": labels,
        "T1": base["T1"].astype(np.float64),
        "T2": base["T2"].astype(np.float64),
        "T3": t3_norm.astype(np.float64),
    }
    meta = {
        "source": str(pair_path),
        "cache_hit": False,
        "train_count": int(len(labels)),
        "targets": int(np.sum(labels == 1)),
        "nontargets": int(np.sum(labels == 0)),
        "speaker_count": int(len(speaker_ids)),
        "utt_count": int(k10_emb.shape[0]),
        "utt_embedding_source": utt_source,
        "T1_T2_pair_score_source": str(ALLUTTS_PAIR_PATH),
        "T1_T2_tier_head_source": str(allutts_bundle_path),
    }
    return pair_path, pair_scores, meta


def fit_k10_bundle(pair_scores: dict[str, np.ndarray], labels: np.ndarray, pair_score_path: Path) -> CalibrationBundle:
    allutts_bundle_path, reused_heads = load_allutts_tier_heads()
    tier_heads = {
        "T1": reused_heads["T1"],
        "T2": reused_heads["T2"],
        "T3": fit_logistic_head("vox2_k10_named_w2vbert_k10_T3_score_to_llr", ("T3",), pair_scores["T3"], labels),
    }
    tier_llrs = {tier: tier_heads[tier].transform(pair_scores[tier]).astype(np.float64) for tier in TIERS}
    fusion_heads: dict[str, LogisticHead] = {}
    for mask_bits in range(1, 1 << len(TIERS)):
        tiers = tuple(tier for idx, tier in enumerate(TIERS) if mask_bits & (1 << idx))
        key = mask_id(tiers)
        x = np.stack([tier_llrs[tier] for tier in tiers], axis=1)
        fusion_heads[key] = fit_logistic_head(f"vox2_k10_named_w2vbert_k10_fusion_{key}", tiers, x, labels)
    return CalibrationBundle(
        schema="spkreasoner.system2.calibration.w2vbert_k10_refit.v1",
        seed=SEED,
        tier_heads=tier_heads,
        fusion_heads=fusion_heads,
        pair_score_path=str(pair_score_path),
    )


def rows_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
    keys = ("trial_index", "enroll", "test", "label")
    return all(left.get(key) == right.get(key) for key in keys)


def load_trial_scores() -> tuple[list[dict[str, Any]], np.ndarray, dict[str, np.ndarray]]:
    named_rows = load_jsonl(NAMED_TRIAL_SCORES)
    w2v_rows = load_jsonl(W2V_TRIAL_SCORES)
    if len(named_rows) != len(w2v_rows):
        raise RuntimeError(f"trial score row count mismatch: named={len(named_rows)} w2v={len(w2v_rows)}")
    mismatches = [idx for idx, (a, b) in enumerate(zip(named_rows, w2v_rows, strict=True)) if not rows_match(a, b)]
    if mismatches:
        raise RuntimeError(f"trial score row order mismatch at rows {mismatches[:5]}")
    labels = np.asarray([int(row["label"]) for row in named_rows], dtype=int)
    scores = {
        "T1": np.asarray([float(row["S_T1_asnorm"]) for row in named_rows], dtype=np.float64),
        "T2": np.asarray([float(row["S_T2_asnorm"]) for row in named_rows], dtype=np.float64),
        "T12": np.asarray([float(row["S_T12_asnorm"]) for row in named_rows], dtype=np.float64),
        "WavLM_full": np.asarray([float(row["S_full_asnorm"]) for row in named_rows], dtype=np.float64),
        "WavLM_resid": np.asarray([float(row["S_resid_asnorm"]) for row in named_rows], dtype=np.float64),
        "W2V_full": np.asarray([float(row["S_full_asnorm"]) for row in w2v_rows], dtype=np.float64),
        "W2V_resid": np.asarray([float(row["S_resid_asnorm"]) for row in w2v_rows], dtype=np.float64),
    }
    return named_rows, labels, scores


def run_task_a(labels: np.ndarray, trial_scores: dict[str, np.ndarray]) -> dict[str, Any]:
    pair_path, pair_payload, pair_meta = build_pair_scores()
    pair_scores = {tier: pair_payload[tier] for tier in TIERS}
    pair_labels = pair_payload["labels"].astype(int)
    bundle = fit_k10_bundle(pair_scores, pair_labels, pair_path)
    write_json(CAL_DIR / "calibration_k10_refit.json", bundle.to_json())

    train_llrs = bundle.tier_llrs(pair_scores)
    calibration_metrics = {
        "tier_metrics": {
            tier: loglr_metric_block(bundle.tier_heads[tier].transform(pair_scores[tier]), pair_labels)
            for tier in TIERS
        },
        "fusion_metrics": {},
    }
    for mask_bits in range(1, 1 << len(TIERS)):
        tiers = tuple(tier for idx, tier in enumerate(TIERS) if mask_bits & (1 << idx))
        calibration_metrics["fusion_metrics"][mask_id(tiers)] = loglr_metric_block(bundle.fuse(train_llrs, tiers), pair_labels)
    write_json(CAL_DIR / "calibration_metrics_k10_refit.json", calibration_metrics)

    scores_by_tier = {
        "T1": trial_scores["T1"],
        "T2": trial_scores["T2"],
        "T3": trial_scores["W2V_full"],
    }
    llrs = bundle.tier_llrs(scores_by_tier)
    scores_by_mask = {}
    for mask_bits in range(1, 1 << len(TIERS)):
        tiers = tuple(tier for idx, tier in enumerate(TIERS) if mask_bits & (1 << idx))
        scores_by_mask[mask_id(tiers)] = bundle.fuse(llrs, tiers)
    system2_metrics = {key: loglr_metric_block(value, labels) for key, value in sorted(scores_by_mask.items())}

    t3_input_eer = eer(trial_scores["W2V_full"], labels)
    t3_only_eer = system2_metrics["T3"]["eer"]
    expected_t3_eer = 0.0022865651798399875
    sanity_pass = bool(abs(t3_only_eer - t3_input_eer) <= 1e-12 and abs(t3_input_eer - expected_t3_eer) <= 1e-12)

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

    system0 = run_system0(labels, llrs, bundle, scores_by_mask)
    lr_rows = (
        {
            "trial_index": int(idx),
            "label": int(labels[idx]),
            "lr_T1": float(llrs["T1"][idx]),
            "lr_T2": float(llrs["T2"][idx]),
            "lr_T3": float(llrs["T3"][idx]),
            "fused_log_lr_T1_T2_T3": float(scores_by_mask[full_key][idx]),
        }
        for idx in range(len(labels))
    )
    write_jsonl(OUT_DIR / "trial_lrs_k10_refit.jsonl", lr_rows)

    return {
        "pair_scores": pair_meta | {
            "path": str(pair_path),
            "train_count": int(len(pair_labels)),
            "targets": int(np.sum(pair_labels == 1)),
            "nontargets": int(np.sum(pair_labels == 0)),
            "T1_T2_pair_score_source": str(ALLUTTS_PAIR_PATH),
            "T1_T2_tier_head_source": str(find_allutts_bundle_path()),
        },
        "calibration": bundle.to_json(),
        "calibration_metrics": calibration_metrics,
        "system2_metrics": system2_metrics,
        "fusion_weights": fusion_weights,
        "system0": system0,
        "sanity": {
            "t3_input_eer": float(t3_input_eer),
            "t3_only_eer": float(t3_only_eer),
            "t3_input_eer_percent": float(100.0 * t3_input_eer),
            "t3_only_eer_percent": float(100.0 * t3_only_eer),
            "expected_k10_s_full_eer": expected_t3_eer,
            "expected_k10_s_full_eer_percent": float(100.0 * expected_t3_eer),
            "pass": sanity_pass,
        },
        "scores_by_mask": scores_by_mask,
    }


def bootstrap_ci(scores_by_name: dict[str, np.ndarray], labels: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(SEED)
    n = len(labels)
    names = list(scores_by_name)
    reps = {name: np.empty(BOOTSTRAP_REPS, dtype=np.float64) for name in names}
    for rep_idx in range(BOOTSTRAP_REPS):
        idx = rng.integers(0, n, size=n)
        y = labels[idx]
        for name in names:
            reps[name][rep_idx] = eer(scores_by_name[name][idx], y)
        if (rep_idx + 1) % 100 == 0:
            print(f"[k10_refit] bootstrap {rep_idx + 1}/{BOOTSTRAP_REPS}", flush=True)
    rows = []
    widths_pp = []
    for name in names:
        low, high = np.percentile(reps[name], [2.5, 97.5])
        base = eer(scores_by_name[name], labels)
        width_pp = float(100.0 * (high - low))
        widths_pp.append(width_pp)
        rows.append(
            {
                "scorer": name,
                "eer": float(base),
                "ci_low": float(low),
                "ci_high": float(high),
                "eer_percent": float(100.0 * base),
                "ci_low_percent": float(100.0 * low),
                "ci_high_percent": float(100.0 * high),
                "ci_width_points": width_pp,
            }
        )
    diagnostics = {
        "seed": SEED,
        "replicates": BOOTSTRAP_REPS,
        "paired_indices": True,
        "min_width_points": float(np.min(widths_pp)),
        "max_width_points": float(np.max(widths_pp)),
        "stop_red_pass": bool(min(widths_pp) >= 0.01 and max(widths_pp) <= 5.0),
    }
    return rows, diagnostics


def normalize_trait(value: Any) -> str:
    return str(value or "").strip().lower()


def trait_component(left: dict[str, str], right: dict[str, str], name: str, order: dict[str, int] | None = None) -> float:
    lv = normalize_trait(left.get(name))
    rv = normalize_trait(right.get(name))
    if order is None:
        return 1.0 if lv == rv else 0.0
    li = order.get(lv)
    ri = order.get(rv)
    if li is None or ri is None:
        return float(lv == rv)
    max_dist = 5 if name == "age_range" else 4
    return float(1.0 - min(abs(li - ri), max_dist) / max_dist)


def t1_equal_score(left: dict[str, str], right: dict[str, str]) -> float:
    return t1_weighted_score(left, right, (1.0, 1.0, 1.0, 1.0))


def t1_weighted_score(left: dict[str, str], right: dict[str, str], weights: tuple[float, float, float, float]) -> float:
    values = np.asarray(
        (
            trait_component(left, right, "gender", None),
            trait_component(left, right, "age_range", AGE_ORDER),
            trait_component(left, right, "accent", None),
            trait_component(left, right, "pitch_level", PITCH_ORDER),
        ),
        dtype=np.float64,
    )
    w = np.asarray(weights, dtype=np.float64)
    return float(np.dot(w, values) / np.sum(w))


def t1_weighted_trial_scores(
    trials: list[dict[str, Any]],
    traits_by_utt: dict[str, dict[str, str]],
    weights: tuple[float, float, float, float],
) -> np.ndarray:
    out = np.empty(len(trials), dtype=np.float64)
    for idx, trial in enumerate(trials):
        out[idx] = t1_weighted_score(traits_by_utt[str(trial["enroll"])], traits_by_utt[str(trial["test"])], weights)
    return out


def t1_equal_trial_scores(trials: list[dict[str, Any]], traits_by_utt: dict[str, dict[str, str]]) -> np.ndarray:
    return t1_weighted_trial_scores(trials, traits_by_utt, (1.0, 1.0, 1.0, 1.0))


def t1_equal_score_components(left: dict[str, str], right: dict[str, str]) -> tuple[float, float, float, float]:
    return (
        trait_component(left, right, "gender", None),
        trait_component(left, right, "age_range", AGE_ORDER),
        trait_component(left, right, "accent", None),
        trait_component(left, right, "pitch_level", PITCH_ORDER),
    )


def load_t1(path: Path) -> dict[str, dict[str, str]]:
    rows = {}
    for row in iter_jsonl(path):
        rows[str(row["utt_id"])] = {name: normalize_trait(row["traits"].get(name)) for name in TRAITS}
    return rows


def majority(values: list[str]) -> str:
    if not values:
        return ""
    counts = Counter(values)
    best = max(counts.values())
    return sorted([value for value, count in counts.items() if count == best])[0]


def speaker_majority_t1(records: list[dict[str, Any]], rows_by_utt: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    buckets: dict[str, dict[str, list[str]]] = defaultdict(lambda: {name: [] for name in TRAITS})
    for record in records:
        utt_id = str(record["utt_id"])
        speaker = str(record["speaker_id"])
        traits = rows_by_utt[utt_id]
        for name in TRAITS:
            buckets[speaker][name].append(traits.get(name, ""))
    return {speaker: {name: majority(values[name]) for name in TRAITS} for speaker, values in buckets.items()}


def t1_equal_trial_scores(trials: list[dict[str, Any]], traits_by_utt: dict[str, dict[str, str]]) -> np.ndarray:
    out = np.empty(len(trials), dtype=np.float64)
    for idx, trial in enumerate(trials):
        out[idx] = t1_equal_score(traits_by_utt[str(trial["enroll"])], traits_by_utt[str(trial["test"])])
    return out


def encode_order(values: list[str], order: dict[str, int]) -> np.ndarray:
    return np.asarray([order.get(normalize_trait(value), -1) for value in values], dtype=np.int16)


def equal_side_scores(
    utt_ids: list[str],
    trial_traits: dict[str, dict[str, str]],
    cohort_traits: list[dict[str, str]],
    chunk_size: int = 512,
) -> np.ndarray:
    n = len(utt_ids)
    m = len(cohort_traits)
    side = np.empty((n, m), dtype=np.float32)

    trial_gender = np.asarray([trial_traits[utt]["gender"] for utt in utt_ids], dtype=object)
    trial_accent = np.asarray([trial_traits[utt]["accent"] for utt in utt_ids], dtype=object)
    trial_age_text = [trial_traits[utt]["age_range"] for utt in utt_ids]
    trial_pitch_text = [trial_traits[utt]["pitch_level"] for utt in utt_ids]
    trial_age = encode_order(trial_age_text, AGE_ORDER)
    trial_pitch = encode_order(trial_pitch_text, PITCH_ORDER)

    cohort_gender = np.asarray([row["gender"] for row in cohort_traits], dtype=object)
    cohort_accent = np.asarray([row["accent"] for row in cohort_traits], dtype=object)
    cohort_age_text = [row["age_range"] for row in cohort_traits]
    cohort_pitch_text = [row["pitch_level"] for row in cohort_traits]
    cohort_age = encode_order(cohort_age_text, AGE_ORDER)
    cohort_pitch = encode_order(cohort_pitch_text, PITCH_ORDER)
    cohort_age_text_arr = np.asarray(cohort_age_text, dtype=object)
    cohort_pitch_text_arr = np.asarray(cohort_pitch_text, dtype=object)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = np.zeros((end - start, m), dtype=np.float32)
        block += (trial_gender[start:end, None] == cohort_gender[None, :]).astype(np.float32)
        block += (trial_accent[start:end, None] == cohort_accent[None, :]).astype(np.float32)

        age_known = (trial_age[start:end, None] >= 0) & (cohort_age[None, :] >= 0)
        age_score = 1.0 - np.minimum(np.abs(trial_age[start:end, None] - cohort_age[None, :]), 5).astype(np.float32) / 5.0
        age_fallback = (np.asarray(trial_age_text[start:end], dtype=object)[:, None] == cohort_age_text_arr[None, :]).astype(np.float32)
        block += np.where(age_known, age_score, age_fallback)

        pitch_known = (trial_pitch[start:end, None] >= 0) & (cohort_pitch[None, :] >= 0)
        pitch_score = 1.0 - np.minimum(np.abs(trial_pitch[start:end, None] - cohort_pitch[None, :]), 4).astype(np.float32) / 4.0
        pitch_fallback = (np.asarray(trial_pitch_text[start:end], dtype=object)[:, None] == cohort_pitch_text_arr[None, :]).astype(np.float32)
        block += np.where(pitch_known, pitch_score, pitch_fallback)

        side[start:end] = block / 4.0
        if end == n or end % (chunk_size * 5) == 0:
            print(f"[k10_refit] T1 equal side scores {end}/{n}", flush=True)
    return side.astype(np.float64)


def asnorm_from_side_scores(
    trials: list[dict[str, Any]],
    utt_index: dict[str, int],
    base_scores: np.ndarray,
    side_scores: np.ndarray,
    top_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    top_n = min(int(top_n), side_scores.shape[1])
    top = np.partition(side_scores, kth=side_scores.shape[1] - top_n, axis=1)[:, -top_n:]
    means = top.mean(axis=1)
    stds = top.std(axis=1).clip(min=1e-6)
    normed = np.empty(len(trials), dtype=np.float64)
    for idx, trial in enumerate(trials):
        enroll_idx = utt_index[str(trial["enroll"])]
        test_idx = utt_index[str(trial["test"])]
        score = float(base_scores[idx])
        normed[idx] = 0.5 * ((score - means[enroll_idx]) / stds[enroll_idx] + (score - means[test_idx]) / stds[test_idx])
    return normed, means, stds


def run_task_c(labels: np.ndarray) -> dict[str, Any]:
    trials = load_jsonl(A5_TRIALS)
    if not np.array_equal(np.asarray([int(row["label"]) for row in trials], dtype=int), labels):
        raise RuntimeError("Task C trial labels do not match loaded trial-score labels")

    trial_t1 = load_t1(PITCHFIX_T1)
    needed_utts = sorted({str(row["enroll"]) for row in trials} | {str(row["test"]) for row in trials})
    missing_utts = [utt for utt in needed_utts if utt not in trial_t1]
    if missing_utts:
        raise RuntimeError(f"Task C missing {len(missing_utts)} trial-side T1 labels; first={missing_utts[:5]}")

    fixed_weights = (1.2, 1.0, 1.2, 0.8)
    equal_weights = (1.0, 1.0, 1.0, 1.0)
    fixed_raw = t1_weighted_trial_scores(trials, trial_t1, fixed_weights)
    equal_raw = t1_weighted_trial_scores(trials, trial_t1, equal_weights)
    fixed_metrics = metric_block(fixed_raw, labels)
    equal_metrics = metric_block(equal_raw, labels)
    delta_points = float(100.0 * (equal_metrics["eer"] - fixed_metrics["eer"]))
    return {
        "protocol": "raw",
        "fixed_weights": list(fixed_weights),
        "equal_weights": list(equal_weights),
        "fixed_weights_raw": fixed_metrics,
        "equal_weights_raw": equal_metrics,
        "equal_minus_fixed_raw_eer_delta_points": delta_points,
        "conclusion_insensitive": bool(abs(delta_points) < 1.5),
        "asnorm_status": "blocked",
        "asnorm_blocker": "The K=10 cohort T1 labels were not retained; outputs/verbalizability_vox1o_asnorm_k10_sv/cache/voxceleb2_k10_raw/t1.jsonl is not required by ADDENDUM v2.",
        "trial_t1_source": str(PITCHFIX_T1),
        "trial_count": int(len(trials)),
        "unique_trial_utts": int(len(needed_utts)),
    }


def format_pct(value: float, digits: int = 3) -> str:
    return f"{100.0 * float(value):.{digits}f}"


def format_float(value: float, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def write_report(payload: dict[str, Any]) -> None:
    task_a = payload["task_a"]
    task_b = payload["task_b"]
    task_c = payload["task_c"]
    fusion_metrics = task_a["system2_metrics"]["T1+T2+T3"]
    weights = task_a["fusion_weights"]
    system0 = task_a["system0"]["cost_accuracy_curve"]

    lines = [
        "# K=10 W2V-BERT Fusion Refit Dispatch",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Config",
        "",
        f"- Seed: {SEED}",
        f"- Bootstrap replicates: {BOOTSTRAP_REPS}",
        f"- AS-Norm top_n: {TOP_N}",
        "- Device: CPU-only; no torch used by this dispatch script.",
        f"- Node: `{payload['environment']['node']}`",
        f"- SIF: `{payload['environment'].get('sif')}`",
        "",
        "## Task A: W2V-BERT K=10 Fusion Refit",
        "",
        f"- T3 sanity: input K=10 S_full EER {task_a['sanity']['t3_input_eer_percent']:.6f}% vs T3-only calibrated EER {task_a['sanity']['t3_only_eer_percent']:.6f}% (`pass={task_a['sanity']['pass']}`).",
        f"- Fused T1+T2+T3 EER: {format_pct(fusion_metrics['eer'])}%; Cllr actual: {fusion_metrics['cllr_actual']:.6f}.",
        "",
        "| Tier | Coefficient | Normalized abs weight |",
        "| --- | ---: | ---: |",
    ]
    for idx, tier in enumerate(weights["tiers"]):
        lines.append(f"| {tier} | {weights['coef'][idx]:.12f} | {weights['normalized_abs'][tier]:.12f} |")
    lines += [
        "",
        "| Fusion mask | EER % | Cllr actual |",
        "| --- | ---: | ---: |",
    ]
    for key in ["T1", "T2", "T3", "T1+T2", "T1+T3", "T2+T3", "T1+T2+T3"]:
        m = task_a["system2_metrics"][key]
        lines.append(f"| {key} | {format_pct(m['eer'])} | {m['cllr_actual']:.6f} |")
    lines += [
        "",
        "### System0",
        "",
        "| Policy | Avg tiers revealed | EER % | Cllr actual |",
        "| --- | ---: | ---: | ---: |",
    ]
    fixed_by_policy = {point["policy"]: point for point in system0["fixed_points"]}
    for policy in ["system0_t3_only", "system0_reveal_all"]:
        point = fixed_by_policy[policy]
        lines.append(f"| {policy} | {point['avg_tiers_revealed']:.6f} | {format_pct(point['eer'])} | {point['cllr_actual']:.6f} |")
    for point in system0["cascade"]:
        if float(point["tau"]) in REPORT_TAUS:
            lines.append(
                f"| cascade tau={point['tau']:g} | {point['avg_tiers_revealed']:.6f} | {format_pct(point['eer'])} | {point['cllr_actual']:.6f} |"
            )

    lines += [
        "",
        "## Task B: Bootstrap 95% CIs",
        "",
        "| Scorer | EER % | CI low % | CI high % |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in task_b["rows"]:
        lines.append(f"| {row['scorer']} | {row['eer_percent']:.6f} | {row['ci_low_percent']:.6f} | {row['ci_high_percent']:.6f} |")
    lines += [
        "",
        f"Paired bootstrap with shared resample indices: seed {SEED}, {BOOTSTRAP_REPS} replicates. CI widths range from {task_b['diagnostics']['min_width_points']:.6f} to {task_b['diagnostics']['max_width_points']:.6f} percentage points.",
        "",
        "## Task C: T1 Equal-Weights Sensitivity",
        "",
        f"Protocol: {task_c['protocol']} only. AS-Norm variant blocked because the K=10 cohort T1 labels were not retained.",
        "",
        "| Variant | Weights | EER % | minDCF(0.01) | AUC |",
        "| --- | --- | ---: | ---: | ---: |",
        f"| Fixed weights raw | {task_c['fixed_weights']} | {format_pct(task_c['fixed_weights_raw']['eer'])} | {task_c['fixed_weights_raw']['min_dcf_0p01']:.6f} | {task_c['fixed_weights_raw']['auc']:.6f} |",
        f"| Equal weights raw | {task_c['equal_weights']} | {format_pct(task_c['equal_weights_raw']['eer'])} | {task_c['equal_weights_raw']['min_dcf_0p01']:.6f} | {task_c['equal_weights_raw']['auc']:.6f} |",
        "",
        f"Equal-minus-fixed raw EER delta: {task_c['equal_minus_fixed_raw_eer_delta_points']:.6f} percentage points. Verdict: conclusion {'insensitive' if task_c['conclusion_insensitive'] else 'sensitive'} under the 1.5 pp rule.",
        "",
        "## Paper Hooks",
        "",
        f"- Sec 5.3 W2V-BERT K=10 fitted fusion: EER {format_pct(fusion_metrics['eer'])}% / Cllr actual {fusion_metrics['cllr_actual']:.6f}; coefficients {weights['coef']}; normalized abs weights {weights['normalized_abs']}.",
        f"- Sec 4 CI phrase: bootstrap 95% CIs are within +/-{0.5 * task_b['diagnostics']['max_width_points']:.2f} percentage points for all EERs in the CI table.",
        "",
        "## Artifacts",
        "",
        "- `outputs/verbalizability_w2vbert/k10_fusion_refit/metrics_k10_refit.json`",
        "- `outputs/verbalizability_w2vbert/k10_fusion_refit/report_k10_refit.md`",
        "- `outputs/verbalizability_w2vbert/k10_fusion_refit/trial_lrs_k10_refit.jsonl`",
        "- `outputs/verbalizability_w2vbert/k10_fusion_refit/calibration/calibration_k10_refit.json`",
        "- `outputs/verbalizability_w2vbert/k10_fusion_refit/calibration/calibration_metrics_k10_refit.json`",
    ]
    (OUT_DIR / "report_k10_refit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    try:
        verify_inputs()
    except FileNotFoundError as exc:
        return write_red("STOP RED: missing input", {"error": str(exc)})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CAL_DIR.mkdir(parents=True, exist_ok=True)

    try:
        trials, labels, trial_scores = load_trial_scores()
        task_a = run_task_a(labels, trial_scores)
        if not task_a["sanity"]["pass"]:
            details = {
                "t3_input_eer_percent": task_a["sanity"]["t3_input_eer_percent"],
                "t3_only_eer_percent": task_a["sanity"]["t3_only_eer_percent"],
                "expected_k10_s_full_eer_percent": task_a["sanity"]["expected_k10_s_full_eer_percent"],
            }
            return write_red("STOP RED: Task-A T3-only sanity failure", details)

        bootstrap_scores = {
            "T1": trial_scores["T1"],
            "T2": trial_scores["T2"],
            "T1+T2": trial_scores["T12"],
            "W2V full": trial_scores["W2V_full"],
            "W2V resid": trial_scores["W2V_resid"],
            "WavLM full": trial_scores["WavLM_full"],
            "WavLM resid": trial_scores["WavLM_resid"],
            "Task-A fusion": task_a["scores_by_mask"]["T1+T2+T3"],
        }
        ci_rows, ci_diagnostics = bootstrap_ci(bootstrap_scores, labels)
        task_b = {"rows": ci_rows, "diagnostics": ci_diagnostics}
        if not ci_diagnostics["stop_red_pass"]:
            return write_red("STOP RED: bootstrap CI width outside allowed range", ci_diagnostics)

        task_c = run_task_c(labels)

        payload = {
            "schema": "spkreasoner.w2vbert.k10_fusion_refit",
            "status": "GREEN",
            "environment": environment_block(),
            "inputs": {path.name: str(path) for path in REQUIRED_INPUTS},
            "trial_count": int(len(labels)),
            "target_count": int(np.sum(labels == 1)),
            "nontarget_count": int(np.sum(labels == 0)),
            "task_a": {key: value for key, value in task_a.items() if key != "scores_by_mask"},
            "task_b": task_b,
            "task_c": task_c,
        }
        write_json(OUT_DIR / "metrics_k10_refit.json", payload)
        write_report(payload)
        print((OUT_DIR / "report_k10_refit.md").read_text(encoding="utf-8"))
        return 0
    except Exception as exc:
        return write_red("STOP RED: dispatch execution failed", {"error": repr(exc)})


if __name__ == "__main__":
    raise SystemExit(main())
