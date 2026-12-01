from __future__ import annotations

import json
import socket
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from spkreasoner.core.residual import residualize

from .calibration import CalibrationBundle, fit_bundle
from .core import TIERS, mask_id
from .data import (
    AGE_ORDER,
    PITCH_ORDER,
    SEED,
    T1_WEIGHTS,
    TOP_N,
    SubstratePaths,
    asnorm_pair_scores,
    load_feature_rows,
    load_jsonl,
    load_t1,
    load_vox1_scores,
    load_vq_rows,
    raw_ltf_matrix,
    raw_vq_f0_matrix,
    read_memmap_embeddings,
    require_files,
    row_cosine,
    safe_l2_normalize,
    topn_side_stats,
    write_json,
    write_jsonl,
)
from .metrics import metric_block
from .schema import TRACE_SCHEMA_VERSION, decision_payload
from .verifier import verify_trace


def _majority(values: list[str]) -> str:
    counts = Counter(values)
    best = max(counts.values())
    return sorted(value for value, count in counts.items() if count == best)[0]


def _speaker_majority_traits(records: list[dict[str, Any]], traits_by_utt: dict[str, dict[str, str]]) -> tuple[list[str], list[dict[str, str]]]:
    buckets: dict[str, dict[str, list[str]]] = defaultdict(lambda: {key: [] for key in ("gender", "age_range", "accent", "pitch_level")})
    for record in records:
        speaker = str(record["speaker_id"])
        traits = traits_by_utt[str(record["utt_id"])]
        for key in buckets[speaker]:
            buckets[speaker][key].append(str(traits.get(key, "")))
    speakers = sorted(buckets)
    return speakers, [{key: _majority(values) for key, values in buckets[speaker].items()} for speaker in speakers]


def _vox2_pairs(records: list[dict[str, Any]], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    by_speaker: dict[str, list[int]] = defaultdict(list)
    for idx, record in enumerate(records):
        by_speaker[str(record["speaker_id"])].append(idx)
    same_pairs: list[tuple[int, int]] = []
    for speaker in sorted(by_speaker):
        same_pairs.extend(combinations(sorted(by_speaker[speaker]), 2))
    rng = np.random.default_rng(seed)
    speakers = np.asarray(sorted(by_speaker), dtype=object)
    diff_pairs: list[tuple[int, int]] = []
    while len(diff_pairs) < len(same_pairs):
        left = rng.integers(0, len(speakers), size=min(65536, len(same_pairs) - len(diff_pairs)))
        right = rng.integers(0, len(speakers), size=left.size)
        keep = left != right
        for s_left, s_right in zip(left[keep], right[keep], strict=False):
            a = int(rng.choice(by_speaker[str(speakers[int(s_left)])]))
            b = int(rng.choice(by_speaker[str(speakers[int(s_right)])]))
            diff_pairs.append((a, b))
            if len(diff_pairs) >= len(same_pairs):
                break
    pairs = np.asarray(same_pairs + diff_pairs, dtype=np.int32)
    labels = np.asarray([1] * len(same_pairs) + [0] * len(diff_pairs), dtype=np.int8)
    order = rng.permutation(len(labels))
    return pairs[order, 0], pairs[order, 1], labels[order]


def _categorical_map(values: list[str]) -> dict[str, int]:
    return {value: idx for idx, value in enumerate(sorted({str(value) for value in values if str(value)}))}


def _encode_t1(
    utt_ids: list[str],
    traits_by_utt: dict[str, dict[str, str]],
    speaker_traits: list[dict[str, str]],
) -> tuple[np.ndarray, np.ndarray]:
    all_gender = [traits_by_utt[utt_id].get("gender", "") for utt_id in utt_ids] + [row.get("gender", "") for row in speaker_traits]
    all_accent = [traits_by_utt[utt_id].get("accent", "") for utt_id in utt_ids] + [row.get("accent", "") for row in speaker_traits]
    gender_map = _categorical_map(all_gender)
    accent_map = _categorical_map(all_accent)

    def encode(row: dict[str, str]) -> list[int]:
        return [
            gender_map.get(str(row.get("gender", "")), -1),
            AGE_ORDER.get(str(row.get("age_range", "")), -1),
            accent_map.get(str(row.get("accent", "")), -1),
            PITCH_ORDER.get(str(row.get("pitch_level", "")), -1),
        ]

    utt = np.asarray([encode(traits_by_utt[utt_id]) for utt_id in utt_ids], dtype=np.int16)
    spk = np.asarray([encode(row) for row in speaker_traits], dtype=np.int16)
    return utt, spk


def _t1_score_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    gender = (left[..., 0] == right[..., 0]) & (left[..., 0] >= 0) & (right[..., 0] >= 0)
    accent = (left[..., 2] == right[..., 2]) & (left[..., 2] >= 0) & (right[..., 2] >= 0)
    age_known = (left[..., 1] >= 0) & (right[..., 1] >= 0)
    age = np.where(age_known, 1.0 - np.minimum(np.abs(left[..., 1] - right[..., 1]), 5) / 5.0, left[..., 1] == right[..., 1])
    pitch_known = (left[..., 3] >= 0) & (right[..., 3] >= 0)
    pitch = np.where(pitch_known, 1.0 - np.minimum(np.abs(left[..., 3] - right[..., 3]), 4) / 4.0, left[..., 3] == right[..., 3])
    values = np.stack([gender.astype(np.float32), age.astype(np.float32), accent.astype(np.float32), pitch.astype(np.float32)], axis=-1)
    return ((values * T1_WEIGHTS).sum(axis=-1) / T1_WEIGHTS.sum()).astype(np.float32)


def _t1_pair_scores(utt_traits: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return _t1_score_matrix(utt_traits[left], utt_traits[right]).astype(np.float32)


def _t1_side_stats(utt_traits: np.ndarray, speaker_traits: np.ndarray, top_n: int = TOP_N, chunk_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    means = np.empty(len(utt_traits), dtype=np.float32)
    stds = np.empty(len(utt_traits), dtype=np.float32)
    k = min(int(top_n), len(speaker_traits))
    kth = len(speaker_traits) - k
    right = speaker_traits[None, :, :]
    for start in range(0, len(utt_traits), chunk_size):
        end = min(start + chunk_size, len(utt_traits))
        scores = _t1_score_matrix(utt_traits[start:end, None, :], right)
        top = np.partition(scores, kth=kth, axis=1)[:, -k:]
        means[start:end] = top.mean(axis=1)
        stds[start:end] = np.maximum(top.std(axis=1), 1e-6)
        if end == len(utt_traits) or end % (chunk_size * 20) == 0:
            print(f"[system2] T1 side stats {end}/{len(utt_traits)}", flush=True)
    return means, stds


def _speaker_mean_matrix(records: list[dict[str, Any]], speakers: list[str], matrix: np.ndarray) -> np.ndarray:
    sums = {speaker: None for speaker in speakers}
    counts = {speaker: 0 for speaker in speakers}
    for idx, record in enumerate(records):
        speaker = str(record["speaker_id"])
        if sums[speaker] is None:
            sums[speaker] = np.zeros(matrix.shape[1], dtype=np.float32)
        sums[speaker] += matrix[idx]
        counts[speaker] += 1
    return np.stack([sums[speaker] / float(counts[speaker]) for speaker in speakers], axis=0).astype(np.float32)


def _standardized_normed_pair_space(utt_matrix: np.ndarray, cohort_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.concatenate([utt_matrix, cohort_matrix], axis=0).astype(np.float32)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0) + 1e-8
    return safe_l2_normalize((utt_matrix - mean) / std), safe_l2_normalize((cohort_matrix - mean) / std)


def build_vox2_pair_scores(paths: SubstratePaths, out_dir: Path, seed: int = SEED) -> Path:
    pair_path = out_dir / "calibration" / "vox2_k10_pair_scores.npz"
    if pair_path.exists():
        return pair_path
    cache = paths.k10 / "cache"
    require_files(
        [
            cache / "voxceleb2_k10_svfull_records.jsonl",
            cache / "voxceleb2_k10_raw/t1.jsonl",
            cache / "voxceleb2_k10_raw/vq25.jsonl",
            cache / "voxceleb2_k10_raw/f0dyn.jsonl",
            cache / "voxceleb2_k10_svfull_utt_embeddings.json",
            cache / "voxceleb2_k10_svfull_cohort.npz",
            paths.ltf_ltas / "cache/ltf_ltas_cohort.jsonl",
        ]
    )
    out_dir.joinpath("calibration").mkdir(parents=True, exist_ok=True)
    records = load_jsonl(cache / "voxceleb2_k10_svfull_records.jsonl")
    utt_ids = [str(row["utt_id"]) for row in records]
    speakers, speaker_traits = _speaker_majority_traits(records, load_t1(cache / "voxceleb2_k10_raw/t1.jsonl"))
    left, right, labels = _vox2_pairs(records, seed)

    traits_by_utt = load_t1(cache / "voxceleb2_k10_raw/t1.jsonl")
    utt_traits, speaker_trait_matrix = _encode_t1(utt_ids, traits_by_utt, speaker_traits)
    t1_base = _t1_pair_scores(utt_traits, left, right)
    t1_mean, t1_std = _t1_side_stats(utt_traits, speaker_trait_matrix)
    t1_norm = asnorm_pair_scores(t1_base, left, right, t1_mean, t1_std)

    vq, _labels = load_vq_rows(cache / "voxceleb2_k10_raw/vq25.jsonl")
    f0_rows = {str(row["utt_id"]): dict(row["features"]) for row in load_jsonl(cache / "voxceleb2_k10_raw/f0dyn.jsonl")}
    vq_f0, _f0_fill = raw_vq_f0_matrix(utt_ids, vq, f0_rows)
    ltf_rows = load_feature_rows(paths.ltf_ltas / "cache/ltf_ltas_cohort.jsonl")
    ltf, _ltf_fill = raw_ltf_matrix(ltf_rows, utt_ids)
    t2_raw = np.concatenate([vq_f0, ltf], axis=1).astype(np.float32)
    t2_cohort = _speaker_mean_matrix(records, speakers, t2_raw)
    t2_normed, t2_cohort_normed = _standardized_normed_pair_space(t2_raw, t2_cohort)
    t2_base = row_cosine(t2_normed, left, right)
    t2_mean, t2_std = topn_side_stats(t2_normed, t2_cohort_normed, label="T2")
    t2_norm = asnorm_pair_scores(t2_base, left, right, t2_mean, t2_std)

    emb = np.asarray(read_memmap_embeddings(cache / "voxceleb2_k10_svfull_utt_embeddings.json"), dtype=np.float32)
    cohort_payload = np.load(cache / "voxceleb2_k10_svfull_cohort.npz", allow_pickle=True)
    cohort_emb = cohort_payload["speaker_embeddings"].astype(np.float32)
    mean_vec = cohort_payload["mean_vec"].astype(np.float32)
    emb_norm = safe_l2_normalize(emb - mean_vec)
    cohort_norm = safe_l2_normalize(cohort_emb - mean_vec)
    t3_base = row_cosine(emb_norm, left, right)
    t3_mean, t3_std = topn_side_stats(emb_norm, cohort_norm, label="T3")
    t3_norm = asnorm_pair_scores(t3_base, left, right, t3_mean, t3_std)

    np.savez_compressed(
        pair_path,
        left=left,
        right=right,
        labels=labels,
        T1=t1_norm.astype(np.float32),
        T2=t2_norm.astype(np.float32),
        T3=t3_norm.astype(np.float32),
        seed=np.asarray([seed], dtype=np.int64),
        top_n=np.asarray([TOP_N], dtype=np.int32),
    )
    return pair_path


def load_or_fit_calibration(paths: SubstratePaths, out_dir: Path, seed: int = SEED) -> CalibrationBundle:
    cal_path = out_dir / "calibration" / "calibration.json"
    if cal_path.exists():
        return CalibrationBundle.from_json(json.loads(cal_path.read_text(encoding="utf-8")))
    pair_path = build_vox2_pair_scores(paths, out_dir, seed)
    payload = np.load(pair_path)
    labels = payload["labels"].astype(int)
    pair_scores = {tier: payload[tier].astype(np.float64) for tier in TIERS}
    bundle = fit_bundle(pair_scores, labels, seed=seed, pair_score_path=str(pair_path))
    write_json(cal_path, bundle.to_json())
    metrics = {tier: metric_block(bundle.tier_heads[tier].transform(pair_scores[tier]), labels) for tier in TIERS}
    fusion_metrics = {}
    tier_llrs = {tier: bundle.tier_heads[tier].transform(pair_scores[tier]) for tier in TIERS}
    for key, head in bundle.fusion_heads.items():
        tiers = tuple(head.tiers)
        fusion_metrics[key] = metric_block(bundle.fuse(tier_llrs, tiers), labels)
    write_json(out_dir / "calibration" / "calibration_metrics.json", {"tier_metrics": metrics, "fusion_metrics": fusion_metrics})
    return bundle


def _load_named_fit(path: Path) -> dict[str, Any]:
    payload = np.load(path, allow_pickle=True)
    return {
        "embedding_mean": payload["embedding_mean"].astype(np.float64),
        "basis": payload["basis"].astype(np.float64),
        "rank": int(payload["rank"][0]),
    }


def residual_exemplars(paths: SubstratePaths) -> dict[str, dict[str, Any]]:
    cache = paths.k10 / "cache"
    trial_payload = np.load(cache / "vox1o_trial_svfull_embeddings.npz", allow_pickle=True)
    utt_ids = [str(item) for item in trial_payload["utt_ids"].tolist()]
    trial_emb = trial_payload["embeddings"].astype(np.float64)
    cohort_payload = np.load(cache / "voxceleb2_k10_svfull_cohort.npz", allow_pickle=True)
    speaker_ids = [str(item) for item in cohort_payload["speaker_ids"].tolist()]
    cohort_emb = cohort_payload["speaker_embeddings"].astype(np.float64)
    fit = _load_named_fit(paths.pitchfix / "cache/named_direction_fit_svfull.npz")
    trial_resid = residualize(trial_emb, fit)
    cohort_resid = residualize(cohort_emb, fit)
    trial_norm = trial_resid / np.maximum(np.linalg.norm(trial_resid, axis=1, keepdims=True), 1e-12)
    cohort_norm = cohort_resid / np.maximum(np.linalg.norm(cohort_resid, axis=1, keepdims=True), 1e-12)
    sims = trial_norm @ cohort_norm.T
    best = np.argmax(sims, axis=1)
    return {
        utt_id: {
            "nearest_speaker": speaker_ids[int(best[idx])],
            "nearest_residual_cosine": float(sims[idx, int(best[idx])]),
        }
        for idx, utt_id in enumerate(utt_ids)
    }


def _evidence_for_row(row: dict[str, Any], idx: int, scores: dict[str, np.ndarray], llrs: dict[str, np.ndarray], aux: dict[str, np.ndarray], exemplars: dict[str, dict[str, Any]], tiers: tuple[str, ...]) -> list[dict[str, Any]]:
    out = []
    for tier in tiers:
        values: dict[str, Any] = {"score_name": {"T1": "S_T1_asnorm", "T2": "S_T2_plus_LTF_asnorm", "T3": "S_full_asnorm"}[tier]}
        provenance = {
            "calibration": f"vox2_k10_{tier}_score_to_llr",
            "source": {
                "T1": "R8 multitool pitchfix categorical traits",
                "T2": "VQ25 + robust corrected F0 + LTF",
                "T3": "SV-full AS-Norm carrier with residual exemplar trace",
            }[tier],
        }
        if tier == "T3":
            values.update(
                {
                    "residual_score": float(aux["T3_residual"][idx]),
                    "enroll_exemplar": exemplars.get(str(row["enroll"]), {}),
                    "test_exemplar": exemplars.get(str(row["test"]), {}),
                }
            )
            provenance["residual_evidence_type"] = "continuous_lr_plus_nearest_exemplar"
        out.append(
            {
                "tier": tier,
                "tool_name": f"compare_{tier}",
                "score": float(scores[tier][idx]),
                "log_lr": float(llrs[tier][idx]),
                "values": values,
                "provenance": provenance,
            }
        )
    return out


def render_trace(row: dict[str, Any], idx: int, scores: dict[str, np.ndarray], llrs: dict[str, np.ndarray], fused: np.ndarray, bundle: CalibrationBundle, aux: dict[str, np.ndarray], exemplars: dict[str, dict[str, Any]], tiers: tuple[str, ...]) -> dict[str, Any]:
    key = mask_id(tiers)
    decision = decision_payload(float(fused[idx]), bundle.fusion_heads[key].head_id)
    trace = {
        "claim": {
            "schema_version": TRACE_SCHEMA_VERSION,
            "trial_id": str(row["trial_index"]),
            "claim": "same speaker?",
            "enroll_utt": str(row["enroll"]),
            "test_utt": str(row["test"]),
            "label": int(row["label"]),
        },
        "plan": {
            "planner": "system0_fixed_policy",
            "revealed_tiers": list(tiers),
            "budget": len(tiers),
        },
        "evidence": _evidence_for_row(row, idx, scores, llrs, aux, exemplars, tiers),
        "decision": decision,
        "verify": {"checked_by": "spkreasoner.system2.verifier"},
    }
    trace["verify"].update(verify_trace(trace, bundle))
    return trace


def _select_demo_indices(rows: list[dict[str, Any]], llrs: dict[str, np.ndarray], traits: dict[str, dict[str, str]]) -> list[int]:
    strict: list[int] = []
    relaxed: list[int] = []
    for idx, row in enumerate(rows):
        if int(row["label"]) != 0:
            continue
        left = traits.get(str(row["enroll"]), {})
        right = traits.get(str(row["test"]), {})
        lg, rg = str(left.get("gender") or "").strip(), str(right.get("gender") or "").strip()
        la, ra = str(left.get("accent") or "").strip(), str(right.get("accent") or "").strip()
        same_gender_accent = bool(lg and rg and la and ra and lg == rg and la == ra)
        if not same_gender_accent:
            continue
        if float(llrs["T3"][idx]) < 0.0:
            relaxed.append(idx)
        if float(llrs["T1"][idx]) > 0.0 and float(llrs["T2"][idx]) > 0.0 and float(llrs["T3"][idx]) < 0.0:
            strict.append(idx)
    source = strict if len(strict) >= 3 else relaxed
    source = sorted(source, key=lambda item: float(llrs["T3"][item]))
    return source[:3]


def run_b1(paths: SubstratePaths, out_dir: Path, *, limit: int | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_or_fit_calibration(paths, out_dir)
    rows, labels, scores, aux = load_vox1_scores(paths)
    if limit is not None:
        rows = rows[:limit]
        labels = labels[:limit]
        scores = {key: value[:limit] for key, value in scores.items()}
        aux = {key: value[:limit] for key, value in aux.items()}
    llrs = bundle.tier_llrs(scores)
    scores_by_mask = {}
    for mask_bits in range(1, 1 << len(TIERS)):
        tiers = tuple(tier for idx, tier in enumerate(TIERS) if mask_bits & (1 << idx))
        scores_by_mask[mask_id(tiers)] = bundle.fuse(llrs, tiers)
    full_key = "T1+T2+T3"
    metrics = {key: metric_block(value, labels) for key, value in sorted(scores_by_mask.items())}
    exemplars = residual_exemplars(paths)
    full_tiers = ("T1", "T2", "T3")
    traits = load_t1(paths.pitchfix / "cache/t1.jsonl")
    demo_indices = _select_demo_indices(rows, llrs, traits)
    demo_traces = [render_trace(rows[idx], idx, scores, llrs, scores_by_mask[full_key], bundle, aux, exemplars, full_tiers) for idx in demo_indices]
    trace_path = out_dir / "b1_traces_full.jsonl"
    verify_pass = 0
    trace_count = 0
    with trace_path.open("w", encoding="utf-8") as handle:
        for idx, row in enumerate(rows):
            trace = render_trace(row, idx, scores, llrs, scores_by_mask[full_key], bundle, aux, exemplars, full_tiers)
            verify_pass += int(bool(trace["verify"].get("accepted")))
            trace_count += 1
            handle.write(json.dumps(trace, ensure_ascii=False, sort_keys=True) + "\n")
    trial_rows = []
    for idx, row in enumerate(rows):
        trial_rows.append(
            {
                "trial_index": int(row["trial_index"]),
                "enroll": str(row["enroll"]),
                "test": str(row["test"]),
                "label": int(row["label"]),
                "score_T1": float(scores["T1"][idx]),
                "score_T2": float(scores["T2"][idx]),
                "score_T3": float(scores["T3"][idx]),
                "score_T3_residual": float(aux["T3_residual"][idx]),
                "lr_T1": float(llrs["T1"][idx]),
                "lr_T2": float(llrs["T2"][idx]),
                "lr_T3": float(llrs["T3"][idx]),
                "fused_log_lr_full": float(scores_by_mask[full_key][idx]),
            }
        )
    write_jsonl(out_dir / "b1_trial_lrs.jsonl", trial_rows)
    write_jsonl(out_dir / "demo_traces_b1.jsonl", demo_traces)
    full_eer = float(metrics[full_key]["eer"])
    pass_rate = verify_pass / max(1, trace_count)
    b1_green = (0.011 <= full_eer <= 0.013) and pass_rate == 1.0 and len(demo_traces) == 3
    payload = {
        "schema": "spkreasoner.system2.b1.v1",
        "status": "GREEN" if b1_green else "RED",
        "environment": {"node": socket.gethostname()},
        "trial_count": int(len(rows)),
        "calibration": bundle.to_json(),
        "system0_metrics": metrics,
        "verify_trace": {"pass": verify_pass, "total": trace_count, "pass_rate": pass_rate},
        "demo_trace_count": len(demo_traces),
        "gate": {
            "green": b1_green,
            "condition": "full three-tier System-0 EER in [1.1,1.3]%, verify pass rate 100%, 3 demos",
            "full_eer": full_eer,
        },
        "artifacts": {
            "trial_lrs": str(out_dir / "b1_trial_lrs.jsonl"),
            "traces": str(trace_path),
            "demo_traces": str(out_dir / "demo_traces_b1.jsonl"),
        },
    }
    write_json(out_dir / "metrics_b1.json", payload)
    write_b1_report(out_dir / "report_b1.md", payload)
    return payload


def write_b1_report(path: Path, payload: dict[str, Any]) -> None:
    metrics = payload["system0_metrics"]
    lines = [
        "# System 2 B1 Deterministic Verification Reasoner",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Gate",
        "",
        f"- Full T1+T2+T3 EER: {100.0 * payload['gate']['full_eer']:.3f}%",
        f"- Trace verification pass rate: {100.0 * payload['verify_trace']['pass_rate']:.2f}%",
        f"- Demo traces: {payload['demo_trace_count']}",
        "",
        "## System-0 Metrics",
        "",
        "| Revealed tiers | EER % | minDCF(0.01) | Cllr min | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ["T1", "T2", "T3", "T1+T2", "T1+T3", "T2+T3", "T1+T2+T3"]:
        m = metrics[key]
        lines.append(f"| {key} | {100*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | {m['cllr_min']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f} |")
    lines += [
        "",
        "## Artifacts",
        "",
        f"- `{payload['artifacts']['trial_lrs']}`",
        f"- `{payload['artifacts']['traces']}`",
        f"- `{payload['artifacts']['demo_traces']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
