from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .paths import load_paths
from .vox1o_asnorm import (
    add_voxprofile_to_path,
    asnorm_from_side_scores,
    centered_cosine_asnorm,
    l2_normalize_np,
)
from .vox1o_verbalizability import (
    BALANCED_CKPT,
    BALANCED_CONFIG,
    F0_KEYS,
    TRAITS,
    extract_t1,
    extract_vq25,
    f0_features,
    metric_block,
    residualize,
    safe_cos,
    t1_score,
    trial_scores_from_matrix,
)


OUT_DIR = Path("outputs/verbalizability_vox1o_asnorm_k10_sv")
A5_DIR = Path("outputs/verbalizability_vox1o")
TASKA_CACHE = Path("outputs/cache")
TOP_N = 300
K_COHORT = 10


def trait_card(traits: dict[str, str]) -> dict[str, Any]:
    return {"traits": {name: {"value": str(traits.get(name, ""))} for name in TRAITS}}


def load_t1(path: Path) -> dict[str, dict[str, str]]:
    return {str(row["utt_id"]): {k: str(v) for k, v in row["traits"].items()} for row in iter_jsonl(path)}


def majority(values: list[str]) -> str:
    if not values:
        return ""
    counts = Counter(values)
    best_count = max(counts.values())
    return sorted([value for value, count in counts.items() if count == best_count])[0]


def speaker_majority_t1(records: list[dict[str, Any]], rows_by_utt: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    buckets: dict[str, dict[str, list[str]]] = defaultdict(lambda: {name: [] for name in TRAITS})
    for record in records:
        utt_id = str(record["utt_id"])
        speaker_id = str(record["speaker_id"])
        traits = rows_by_utt[utt_id]
        for name in TRAITS:
            buckets[speaker_id][name].append(str(traits.get(name, "")))
    return {speaker: {name: majority(values[name]) for name in TRAITS} for speaker, values in buckets.items()}


def t1_trial_scores(trials: list[dict[str, Any]], traits_by_utt: dict[str, dict[str, str]]) -> np.ndarray:
    scores = np.empty(len(trials), dtype=np.float64)
    for idx, trial in enumerate(trials):
        scores[idx] = t1_score(trait_card(traits_by_utt[str(trial["enroll"])]), trait_card(traits_by_utt[str(trial["test"])]))
    return scores


def t1_side_scores(utt_ids: list[str], trial_traits: dict[str, dict[str, str]], cohort_traits: list[dict[str, str]]) -> np.ndarray:
    side = np.empty((len(utt_ids), len(cohort_traits)), dtype=np.float32)
    cohort_cards = [trait_card(row) for row in cohort_traits]
    for row_idx, utt_id in enumerate(utt_ids):
        left = trait_card(trial_traits[utt_id])
        side[row_idx, :] = [t1_score(left, right) for right in cohort_cards]
    return side.astype(np.float64)


def load_vq_rows(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    rows = {}
    labels: list[str] | None = None
    for row in iter_jsonl(path):
        if labels is None:
            labels = [str(item) for item in row["labels"]]
        rows[str(row["utt_id"])] = np.asarray(row["values"], dtype=np.float64)
    if labels is None:
        raise ValueError(f"No VQ rows in {path}")
    return rows, labels


def load_f0_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["utt_id"]): dict(row["features"]) for row in iter_jsonl(path)}


def raw_t2_matrix(
    utt_ids: list[str],
    vq_by_utt: dict[str, np.ndarray],
    f0_by_utt: dict[str, dict[str, Any]],
    f0_fill: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    vq = np.stack([vq_by_utt[utt_id] for utt_id in utt_ids], axis=0).astype(np.float64)
    f0 = np.empty((len(utt_ids), len(F0_KEYS)), dtype=np.float64)
    f0[:] = np.nan
    for row_idx, utt_id in enumerate(utt_ids):
        feats = f0_by_utt[utt_id]
        for col_idx, key in enumerate(F0_KEYS):
            value = feats.get(key)
            if value is not None and np.isfinite(float(value)):
                f0[row_idx, col_idx] = float(value)
    if f0_fill is None:
        f0_fill = np.nanmedian(f0, axis=0)
    inds = np.where(~np.isfinite(f0))
    f0[inds] = np.take(f0_fill, inds[1])
    return np.concatenate([vq, f0], axis=1), f0_fill


def speaker_mean_matrix(records: list[dict[str, Any]], speaker_ids: list[str], utt_matrix_by_utt: dict[str, np.ndarray]) -> np.ndarray:
    sums = {speaker: None for speaker in speaker_ids}
    counts = {speaker: 0 for speaker in speaker_ids}
    for record in records:
        speaker = str(record["speaker_id"])
        vector = utt_matrix_by_utt[str(record["utt_id"])]
        if sums[speaker] is None:
            sums[speaker] = np.zeros_like(vector, dtype=np.float64)
        sums[speaker] += vector
        counts[speaker] += 1
    return np.stack([sums[speaker] / float(counts[speaker]) for speaker in speaker_ids], axis=0)


def cosine_sides(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return l2_normalize_np(left) @ l2_normalize_np(right).T


def score_from_matrix(trials: list[dict[str, Any]], utt_index: dict[str, int], matrix: np.ndarray) -> np.ndarray:
    scores = np.empty(len(trials), dtype=np.float64)
    for idx, trial in enumerate(trials):
        scores[idx] = safe_cos(matrix[utt_index[str(trial["enroll"])]], matrix[utt_index[str(trial["test"])]])
    return scores


def ensure_taska_t1(paths: dict[str, Any], cache_dir: Path, records: list[dict[str, Any]]) -> None:
    t1_path = cache_dir / "t1.jsonl"
    if t1_path.exists() and sum(1 for _ in t1_path.open()) == len(records):
        return
    extract_t1(paths, cache_dir, records)


def ensure_k10_t1_vq(paths: dict[str, Any], cache_dir: Path, records: list[dict[str, Any]]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    t1_path = cache_dir / "t1.jsonl"
    vq_path = cache_dir / "vq25.jsonl"
    if not (t1_path.exists() and sum(1 for _ in t1_path.open()) == len(records)):
        extract_t1(paths, cache_dir, records)
    if not (vq_path.exists() and sum(1 for _ in vq_path.open()) == len(records)):
        extract_vq25(paths, cache_dir, records)


_F0_RESOLVER = None
_F0_CONFIG = None


def _init_f0_worker() -> None:
    global _F0_RESOLVER, _F0_CONFIG
    add_voxprofile_to_path()
    from benchmark.config import load_config
    from probes.audio_io import LmdbAudioResolver

    _F0_CONFIG = load_config(BALANCED_CONFIG)
    _F0_RESOLVER = LmdbAudioResolver(_F0_CONFIG.audio_sources)


def _compute_f0_row(record: dict[str, Any]) -> dict[str, Any]:
    if _F0_RESOLVER is None:
        _init_f0_worker()
    sample = _F0_RESOLVER.load(record)
    return {
        "utt_id": str(record["utt_id"]),
        "voxprofile_utt_id": str(record.get("voxprofile_utt_id", record["utt_id"])),
        "features": f0_features(sample.waveform, sample.sample_rate),
        "source": "parselmouth.Sound.to_pitch",
    }


def ensure_k10_f0(cache_dir: Path, records: list[dict[str, Any]], workers: int) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    f0_path = cache_dir / "f0dyn.jsonl"
    done: set[str] = set()
    if f0_path.exists():
        for row in iter_jsonl(f0_path):
            done.add(str(row["utt_id"]))
    if len(done) == len(records):
        return
    todo = [record for record in records if str(record["utt_id"]) not in done]
    mode = "a" if f0_path.exists() else "w"
    with f0_path.open(mode, encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_f0_worker) as pool:
            futures = [pool.submit(_compute_f0_row, record) for record in todo]
            for idx, future in enumerate(as_completed(futures), start=1):
                row = future.result()
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                if idx % 256 == 0 or idx == len(todo):
                    handle.flush()
                    print(f"[k10-ladder] f0 {len(done) + idx}/{len(records)}", flush=True)


def ensure_taska_full_embeddings(out_cache: Path, records: list[dict[str, Any]], device: str, batch_size: int) -> np.ndarray:
    npz_path = out_cache / "taska_disjoint_svfull_embeddings.npz"
    if npz_path.exists():
        payload = np.load(npz_path, allow_pickle=True)
        return payload["embeddings"].astype(np.float64)
    add_voxprofile_to_path()
    import torch
    from benchmark.config import load_config
    from benchmark.dataset import prepare_waveform
    from benchmark.eval.retrieval import load_checkpoint_if_available
    from benchmark.eval.sv_trials import sv_max_audio_seconds
    from benchmark.train import build_hf_helpers, build_model, move_to_device
    from probes.audio_io import LmdbAudioResolver

    cfg = load_config(BALANCED_CONFIG)
    max_audio_seconds = sv_max_audio_seconds(cfg)
    torch_device = torch.device(device)
    model = build_model(cfg, mock=False).to(torch_device)
    load_checkpoint_if_available(model, BALANCED_CKPT, torch_device)
    _tokenizer, feature_extractor = build_hf_helpers(cfg, mock=False)
    resolver = LmdbAudioResolver(cfg.audio_sources)
    embeddings = []
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(records), batch_size):
                batch = records[start : start + batch_size]
                waveforms = []
                for record in batch:
                    sample = resolver.load(record)
                    waveforms.append(
                        prepare_waveform(
                            sample.waveform,
                            sample.sample_rate,
                            int(cfg.training.get("sample_rate", 16000)),
                            max_audio_seconds,
                        ).numpy()
                    )
                audio_inputs = dict(
                    feature_extractor(
                        waveforms,
                        sampling_rate=int(cfg.training.get("sample_rate", 16000)),
                        return_tensors="pt",
                        padding=True,
                    )
                )
                audio_inputs = move_to_device(audio_inputs, torch_device)
                embeddings.append(model.encode_audio(audio_inputs).detach().cpu().numpy().astype(np.float32))
                done = min(start + batch_size, len(records))
                if done % 256 == 0 or done == len(records):
                    print(f"[k10-ladder] taska full emb {done}/{len(records)}", flush=True)
    finally:
        resolver.close()
    emb = np.concatenate(embeddings, axis=0).astype(np.float32)
    np.savez_compressed(
        npz_path,
        utt_ids=np.asarray([str(row["utt_id"]) for row in records], dtype=object),
        embeddings=emb,
        max_audio_seconds=np.asarray(["None"], dtype=object),
    )
    return emb.astype(np.float64)


def onehot_traits(traits_for_utts: list[dict[str, str]]) -> tuple[np.ndarray, list[str]]:
    cats = {name: sorted({str(row.get(name, "")) or "<missing>" for row in traits_for_utts}) for name in TRAITS}
    names = [f"t1:{name}={value}" for name in TRAITS for value in cats[name]]
    matrix = np.zeros((len(traits_for_utts), len(names)), dtype=np.float64)
    offset = 0
    for name in TRAITS:
        mapping = {value: idx for idx, value in enumerate(cats[name])}
        for row_idx, row in enumerate(traits_for_utts):
            matrix[row_idx, offset + mapping[str(row.get(name, "")) or "<missing>"]] = 1.0
        offset += len(mapping)
    return matrix, names


def fit_named_basis(
    out_cache: Path,
    taska_emb: np.ndarray,
    taska_records: list[dict[str, Any]],
    taska_t1: dict[str, dict[str, str]],
) -> dict[str, Any]:
    fit_path = out_cache / "named_direction_fit_svfull.npz"
    if fit_path.exists():
        payload = np.load(fit_path, allow_pickle=True)
        return {
            "embedding_mean": payload["embedding_mean"].astype(np.float64),
            "basis": payload["basis"].astype(np.float64),
            "rank": int(payload["rank"][0]),
        }
    utt_ids = [str(row["utt_id"]) for row in taska_records]
    t1, t1_names = onehot_traits([taska_t1[utt_id] for utt_id in utt_ids])
    taska_vq, _labels = load_vq_rows(TASKA_CACHE / "vq25.jsonl")
    taska_f0 = load_f0_rows(TASKA_CACHE / "f0dyn.jsonl")
    t2_raw, _fill = raw_t2_matrix(utt_ids, taska_vq, taska_f0)
    t2 = (t2_raw - t2_raw.mean(axis=0)) / (t2_raw.std(axis=0) + 1e-8)
    concept = np.concatenate([t1, t2], axis=1)
    concept = (concept - concept.mean(axis=0)) / (concept.std(axis=0) + 1e-8)
    emb_mean = taska_emb.mean(axis=0)
    centered = taska_emb - emb_mean
    ridge = 1e-3
    coef = np.linalg.solve(concept.T @ concept + ridge * np.eye(concept.shape[1]), concept.T @ centered)
    u, singular, _vt = np.linalg.svd(coef.T, full_matrices=False)
    rank = int(max(1, np.sum(singular >= singular[0] * 1e-3))) if singular.size else 1
    rank = min(rank, taska_emb.shape[1], concept.shape[1])
    basis = u[:, :rank]
    np.savez_compressed(
        fit_path,
        embedding_mean=emb_mean.astype(np.float32),
        basis=basis.astype(np.float32),
        singular_values=singular.astype(np.float32),
        feature_names=np.asarray(t1_names + [f"t2:{idx}" for idx in range(t2.shape[1])], dtype=object),
        rank=np.asarray([rank], dtype=np.int32),
    )
    write_json(
        out_cache / "named_direction_fit_svfull.json",
        {
            "fit_source": "Task A disjoint utterances, SV-full embeddings, T1 probe traits, VQ25+parselmouth-F0",
            "num_utts": len(utt_ids),
            "rank": rank,
            "top_singular_values": [float(value) for value in singular[:20]],
        },
    )
    return {"embedding_mean": emb_mean, "basis": basis, "rank": rank}


def run(args: argparse.Namespace) -> int:
    paths = load_paths(args.paths)
    out_dir = args.out_dir
    out_cache = out_dir / "cache"
    out_cache.mkdir(parents=True, exist_ok=True)

    trials = load_jsonl(A5_DIR / "cache/trials.jsonl")
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    trial_payload = np.load(out_cache / "vox1o_trial_svfull_embeddings.npz", allow_pickle=True)
    utt_ids = [str(item) for item in trial_payload["utt_ids"].tolist()]
    utt_index = {utt_id: idx for idx, utt_id in enumerate(utt_ids)}
    trial_emb = trial_payload["embeddings"].astype(np.float64)
    cohort_payload = np.load(out_cache / "voxceleb2_k10_svfull_cohort.npz", allow_pickle=True)
    speaker_ids = [str(item) for item in cohort_payload["speaker_ids"].tolist()]
    cohort_emb = cohort_payload["speaker_embeddings"].astype(np.float64)
    cohort_mean_vec = cohort_payload["mean_vec"].astype(np.float64)
    k10_records = load_jsonl(out_cache / "voxceleb2_k10_svfull_records.jsonl")

    taska_records = load_jsonl(TASKA_CACHE / "utterances.jsonl")
    taska_records = [{**row, "voxprofile_utt_id": str(row["utt_id"])} for row in taska_records]
    taska_feature_cache = out_cache / "taska_disjoint_raw"
    taska_feature_cache.mkdir(parents=True, exist_ok=True)
    ensure_taska_t1(paths, taska_feature_cache, taska_records)
    taska_emb = ensure_taska_full_embeddings(out_cache, taska_records, args.device, args.embedding_batch_size)
    taska_t1 = load_t1(taska_feature_cache / "t1.jsonl")
    named_fit = fit_named_basis(out_cache, taska_emb, taska_records, taska_t1)

    k10_raw_cache = out_cache / "voxceleb2_k10_raw"
    ensure_k10_t1_vq(paths, k10_raw_cache, k10_records)
    ensure_k10_f0(k10_raw_cache, k10_records, args.f0_workers)

    trial_t1 = load_t1(A5_DIR / "cache/t1.jsonl")
    cohort_t1_utt = load_t1(k10_raw_cache / "t1.jsonl")
    cohort_t1_by_speaker = speaker_majority_t1(k10_records, cohort_t1_utt)
    cohort_t1 = [cohort_t1_by_speaker[speaker] for speaker in speaker_ids]
    s_t1_base = t1_trial_scores(trials, trial_t1)
    s_t1_side = t1_side_scores(utt_ids, trial_t1, cohort_t1)
    s_t1_norm, _t1_means, _t1_stds = asnorm_from_side_scores(trials, utt_index, s_t1_base, s_t1_side, TOP_N)

    trial_vq, trial_vq_labels = load_vq_rows(A5_DIR / "cache/vq25.jsonl")
    trial_f0 = load_f0_rows(A5_DIR / "cache/f0dyn.jsonl")
    k10_vq, k10_vq_labels = load_vq_rows(k10_raw_cache / "vq25.jsonl")
    if trial_vq_labels != k10_vq_labels:
        raise ValueError("VQ25 label order mismatch between trial and K10 cohort")
    k10_f0 = load_f0_rows(k10_raw_cache / "f0dyn.jsonl")
    trial_t2_raw, f0_fill = raw_t2_matrix(utt_ids, trial_vq, trial_f0)
    k10_utt_ids = [str(row["utt_id"]) for row in k10_records]
    k10_t2_utt_raw, _ = raw_t2_matrix(k10_utt_ids, k10_vq, k10_f0, f0_fill=f0_fill)
    k10_t2_by_utt = {utt_id: k10_t2_utt_raw[idx] for idx, utt_id in enumerate(k10_utt_ids)}
    k10_t2_raw = speaker_mean_matrix(k10_records, speaker_ids, k10_t2_by_utt)
    scaler_mean = np.concatenate([trial_t2_raw, k10_t2_raw], axis=0).mean(axis=0)
    scaler_std = np.concatenate([trial_t2_raw, k10_t2_raw], axis=0).std(axis=0) + 1e-8
    trial_t2 = (trial_t2_raw - scaler_mean) / scaler_std
    k10_t2 = (k10_t2_raw - scaler_mean) / scaler_std
    s_t2_base = score_from_matrix(trials, utt_index, trial_t2)
    s_t2_side = cosine_sides(trial_t2, k10_t2)
    s_t2_norm, _t2_means, _t2_stds = asnorm_from_side_scores(trials, utt_index, s_t2_base, s_t2_side, TOP_N)

    t1_mu, t1_sigma = float(s_t1_base.mean()), float(s_t1_base.std() + 1e-8)
    t2_mu, t2_sigma = float(s_t2_base.mean()), float(s_t2_base.std() + 1e-8)
    s_t12_base = (s_t1_base - t1_mu) / t1_sigma + (s_t2_base - t2_mu) / t2_sigma
    s_t12_side = (s_t1_side - t1_mu) / t1_sigma + (s_t2_side - t2_mu) / t2_sigma
    s_t12_norm, _t12_means, _t12_stds = asnorm_from_side_scores(trials, utt_index, s_t12_base, s_t12_side, TOP_N)

    s_full = centered_cosine_asnorm(trials, utt_index, trial_emb, cohort_emb, cohort_mean_vec, TOP_N)
    trial_resid = residualize(trial_emb, named_fit)
    cohort_resid = residualize(cohort_emb, named_fit)
    resid_mean_vec = residualize(cohort_mean_vec.reshape(1, -1), named_fit)[0]
    s_resid = centered_cosine_asnorm(trials, utt_index, trial_resid, cohort_resid, resid_mean_vec, TOP_N)

    score_blocks = {
        "S_T1": {"base": s_t1_base, "norm": s_t1_norm},
        "S_T2": {"base": s_t2_base, "norm": s_t2_norm},
        "S_T12": {"base": s_t12_base, "norm": s_t12_norm},
        "S_full": {"base": s_full["base"], "norm": s_full["norm"]},
        "S_resid": {"base": s_resid["base"], "norm": s_resid["norm"]},
    }
    metrics = {name: metric_block(block["norm"], labels) for name, block in score_blocks.items()}
    base_metrics = {name: metric_block(score_blocks[name]["base"], labels) for name in ["S_full", "S_resid"]}
    ratios = {
        "one_minus_cllr_actual": float((1.0 - metrics["S_T12"]["cllr_actual"]) / max(1e-12, 1.0 - metrics["S_full"]["cllr_actual"])),
        "auc_excess": float((metrics["S_T12"]["auc"] - 0.5) / max(1e-12, metrics["S_full"]["auc"] - 0.5)),
        "eer_reduction_from_chance": float((0.5 - metrics["S_T12"]["eer"]) / max(1e-12, 0.5 - metrics["S_full"]["eer"])),
    }
    t2_delta = {
        "eer_delta_T12_minus_T1": float(metrics["S_T12"]["eer"] - metrics["S_T1"]["eer"]),
        "cllr_actual_delta_T12_minus_T1": float(metrics["S_T12"]["cllr_actual"] - metrics["S_T1"]["cllr_actual"]),
        "auc_delta_T12_minus_T1": float(metrics["S_T12"]["auc"] - metrics["S_T1"]["auc"]),
    }
    full_ok = 0.0097 <= metrics["S_full"]["eer"] <= 0.0117
    named_weak = metrics["S_T1"]["eer"] > 0.10 and metrics["S_T1"]["min_dcf_0p01"] > 0.85
    t2_ok = t2_delta["eer_delta_T12_minus_T1"] < 0 and t2_delta["cllr_actual_delta_T12_minus_T1"] < 0
    operational = metrics["S_T12"]["eer"] > metrics["S_resid"]["eer"] and metrics["S_T12"]["min_dcf_0p01"] > metrics["S_resid"]["min_dcf_0p01"]
    status = "GREEN" if full_ok and named_weak and t2_ok and operational else "YELLOW"
    gate = (
        "GREEN: S_full anchor is within fuse, named-only is non-saturated/weak, T2 improves T1, and residual remains the operational carrier."
        if status == "GREEN"
        else "YELLOW: at least one operational condition is weak; inspect metrics before final headline."
    )
    headline = (
        f"On VoxCeleb1-O with SV-full K=10 AS-Norm, full embeddings reach {100.0 * metrics['S_full']['eer']:.2f}% EER, "
        f"raw named+phonetic evidence reaches {100.0 * metrics['S_T12']['eer']:.2f}% EER "
        f"(minDCF {metrics['S_T12']['min_dcf_0p01']:.3f}, Cllr {metrics['S_T12']['cllr_actual']:.3f}), "
        f"while residual embeddings reach {100.0 * metrics['S_resid']['eer']:.2f}% EER; "
        f"T2 changes T1 by {100.0 * t2_delta['eer_delta_T12_minus_T1']:.2f} EER points."
    )

    rows = []
    for idx, trial in enumerate(trials):
        row = dict(trial)
        for name, block in score_blocks.items():
            row[f"{name}_mean_norm_base"] = float(block["base"][idx])
            row[f"{name}_asnorm"] = float(block["norm"][idx])
        rows.append(row)
    write_jsonl(out_dir / "trial_scores_full_ladder.jsonl", rows)
    payload = {
        "schema": "spkreasoner.verbalizability_vox1o_asnorm_k10_sv.full_ladder",
        "status": status,
        "environment": {
            "node": socket.gethostname(),
            "sif": os.environ.get("SIF"),
            "pythonpath": os.environ.get("PYTHONPATH"),
        },
        "sv_protocol": {
            "max_audio_seconds": None,
            "cohort": "voxceleb2",
            "cohort_utterances_per_speaker": K_COHORT,
            "top_n": TOP_N,
            "checkpoint": str(BALANCED_CKPT),
            "config": str(BALANCED_CONFIG),
        },
        "trial_count": len(trials),
        "trial_utterances": len(utt_ids),
        "cohort_speakers": len(speaker_ids),
        "named_direction_rank": int(named_fit["rank"]),
        "score_metrics_asnorm": metrics,
        "score_metrics_mean_norm_base": base_metrics,
        "verbalizability": ratios,
        "t2_delta": t2_delta,
        "headline": headline,
        "gate_decision": gate,
        "notes": [
            "All embedding scores use SV-full/full-utterance embeddings; the earlier A.5 8s ladder is superseded.",
            "Named directions were refit on Task A disjoint utterances with SV-full embeddings and T1+VQ25+parselmouth-F0 targets.",
            "Raw AS-Norm uses the same K=10 VoxCeleb2 cohort. T1 cohort traits are majority labels over K utterances; T2 cohort vectors are speaker means of VQ25+parselmouth-F0.",
            "AUC ratios are reported for sensitivity only; AUC overstates weak scorers near the saturated end.",
        ],
    }
    write_json(out_dir / "metrics_full_ladder.json", payload)
    write_report(out_dir / "report.md", payload)
    print((out_dir / "report.md").read_text(encoding="utf-8"), flush=True)
    return 0


def write_report(path: Path, payload: dict[str, Any]) -> None:
    metrics = payload["score_metrics_asnorm"]
    base_metrics = payload.get("score_metrics_mean_norm_base", {})
    ratios = payload["verbalizability"]
    lines = [
        "# Vox1-O SV-Full K=10 AS-Norm Verbalizability Ladder",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Environment + Sanity",
        "",
        f"- Node: `{payload['environment']['node']}`",
        f"- SIF: `{payload['environment'].get('sif')}`",
        "- Embedding protocol: SV-full/full utterance (`sv_trials.max_audio_seconds = null`)",
        f"- Cohort: VoxCeleb2 K={payload['sv_protocol']['cohort_utterances_per_speaker']} speaker mean; top_n={payload['sv_protocol']['top_n']}",
        f"- S_full AS-Norm EER: {100.0 * metrics['S_full']['eer']:.3f}%",
        f"- Named direction rank: {payload['named_direction_rank']}",
        "",
        "## Main Table",
        "",
        "| Scorer | EER % | minDCF(0.01) | Cllr min | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]:
        m = metrics[name]
        lines.append(f"| {name} | {100.0*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | {m['cllr_min']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f} |")
    if base_metrics:
        lines += [
            "",
            "## Mean-Norm Base vs AS-Norm",
            "",
            "| Scorer | Version | EER % | minDCF(0.01) | Cllr actual | AUC |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for name in ["S_full", "S_resid"]:
            for label, table in [("mean-norm base", base_metrics), ("AS-Norm", metrics)]:
                m = table[name]
                lines.append(f"| {name} | {label} | {100.0*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f} |")
    lines += [
        "",
        "## Verbalizability Ratios",
        "",
        "| Definition | Named+phonetic % | Residual/Gap % |",
        "| --- | ---: | ---: |",
    ]
    for key, value in ratios.items():
        lines.append(f"| {key} | {100.0*value:.2f} | {100.0*(1.0-value):.2f} |")
    d = payload["t2_delta"]
    lines += [
        "",
        "## T2 Delta",
        "",
        f"- EER delta T12-T1: {100.0*d['eer_delta_T12_minus_T1']:.3f} percentage points",
        f"- Cllr actual delta T12-T1: {d['cllr_actual_delta_T12_minus_T1']:.6f}",
        f"- AUC delta T12-T1: {d['auc_delta_T12_minus_T1']:.6f}",
        "",
        "## Operational Headline",
        "",
        payload["headline"],
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {note}" for note in payload["notes"])
    lines += [
        "",
        "## Artifacts",
        "",
        "- `outputs/verbalizability_vox1o_asnorm_k10_sv/cache/vox1o_trial_svfull_embeddings.npz`",
        "- `outputs/verbalizability_vox1o_asnorm_k10_sv/cache/voxceleb2_k10_svfull_cohort.npz`",
        "- `outputs/verbalizability_vox1o_asnorm_k10_sv/cache/taska_disjoint_svfull_embeddings.npz`",
        "- `outputs/verbalizability_vox1o_asnorm_k10_sv/trial_scores_full_ladder.jsonl`",
        "- `outputs/verbalizability_vox1o_asnorm_k10_sv/metrics_full_ladder.json`",
        "- `outputs/verbalizability_vox1o_asnorm_k10_sv/report.md`",
        "",
        "## Gate Decision",
        "",
        payload["gate_decision"],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.yaml"))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--embedding-batch-size", type=int, default=1)
    parser.add_argument("--f0-workers", type=int, default=8)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
