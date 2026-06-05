from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .paths import load_paths
from .vox1o_verbalizability import (
    BALANCED_CKPT,
    BALANCED_CONFIG,
    F0_KEYS,
    TRAITS,
    VOXPROFILE_ROOT,
    extract_f0,
    extract_t1,
    extract_vq25,
    load_embedding_cache,
    metric_block,
    residualize,
    safe_cos,
    t1_score,
    trial_to_vox_utt,
    trial_scores_from_matrix,
    z,
)


DEFAULT_A5_DIR = Path("outputs/verbalizability_vox1o")
DEFAULT_OUT_DIR = Path("outputs/verbalizability_vox1o_asnorm")
TOP_N = 300


def l2_normalize_np(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def topn_stats_from_scores(scores: np.ndarray, top_n: int) -> tuple[np.ndarray, np.ndarray]:
    top_n = min(int(top_n), scores.shape[1])
    if top_n <= 0:
        raise ValueError("AS-Norm requires at least one cohort score")
    partition = np.partition(scores, kth=scores.shape[1] - top_n, axis=1)[:, -top_n:]
    return np.mean(partition, axis=1), np.std(partition, axis=1).clip(min=1e-6)


def asnorm_from_side_scores(
    trials: list[dict[str, Any]],
    utt_index: dict[str, int],
    base_scores: np.ndarray,
    side_scores: np.ndarray,
    top_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means, stds = topn_stats_from_scores(side_scores, top_n)
    normed = np.empty(len(trials), dtype=np.float64)
    for idx, trial in enumerate(trials):
        enroll_idx = utt_index[str(trial["enroll"])]
        test_idx = utt_index[str(trial["test"])]
        score = float(base_scores[idx])
        normed[idx] = 0.5 * (
            (score - means[enroll_idx]) / stds[enroll_idx]
            + (score - means[test_idx]) / stds[test_idx]
        )
    return normed, means, stds


def centered_cosine_asnorm(
    trials: list[dict[str, Any]],
    utt_index: dict[str, int],
    trial_matrix: np.ndarray,
    cohort_matrix: np.ndarray,
    mean_vec: np.ndarray,
    top_n: int,
) -> dict[str, np.ndarray]:
    trial_centered = trial_matrix - mean_vec
    cohort_centered = cohort_matrix - mean_vec
    base = trial_scores_from_matrix(trials, utt_index, trial_centered)
    side = l2_normalize_np(trial_centered) @ l2_normalize_np(cohort_centered).T
    normed, means, stds = asnorm_from_side_scores(trials, utt_index, base, side, top_n)
    return {"base": base, "norm": normed, "side_means": means, "side_stds": stds}


def raw_cosine_scores(
    trials: list[dict[str, Any]],
    utt_index: dict[str, int],
    trial_matrix: np.ndarray,
) -> np.ndarray:
    return trial_scores_from_matrix(trials, utt_index, trial_matrix)


def speaker_id_for_vox_utt(utt_id: str) -> str:
    parts = str(utt_id).split("/")
    if len(parts) < 2:
        raise ValueError(f"Cannot infer speaker from utt_id={utt_id}")
    return "/".join(parts[:2])


def add_voxprofile_to_path() -> None:
    src = VOXPROFILE_ROOT / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def select_vox2_first_utt_records(config: Any, max_speakers: int | None = None) -> list[dict[str, Any]]:
    add_voxprofile_to_path()
    from benchmark.dataset import load_stage6_indexes

    indexes = load_stage6_indexes(
        config.raw_manifest_path,
        config.clean_speaker_cards_path,
        config.triplets_train_path,
        config.triplets_val_path,
        config.triplets_test_path,
    )
    first: dict[str, dict[str, Any]] = {}
    for record in indexes.raw_by_utt.values():
        if str(record.get("corpus")) != "voxceleb2":
            continue
        speaker = str(record["speaker_id"])
        if speaker not in first or str(record["utt_id"]) < str(first[speaker]["utt_id"]):
            first[speaker] = dict(record)
    speaker_ids = sorted(first)
    if max_speakers is not None:
        speaker_ids = speaker_ids[: int(max_speakers)]
    records: list[dict[str, Any]] = []
    for speaker in speaker_ids:
        record = dict(first[speaker])
        record["voxprofile_utt_id"] = str(record["utt_id"])
        records.append(record)
    return records


def select_vox2_k_records(config: Any, utterances_per_speaker: int, max_speakers: int | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    add_voxprofile_to_path()
    from benchmark.dataset import load_stage6_indexes

    indexes = load_stage6_indexes(
        config.raw_manifest_path,
        config.clean_speaker_cards_path,
        config.triplets_train_path,
        config.triplets_val_path,
        config.triplets_test_path,
    )
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in indexes.raw_by_utt.values():
        if str(record.get("corpus")) == "voxceleb2":
            by_speaker[str(record["speaker_id"])].append(dict(record))
    speaker_ids = sorted(by_speaker)
    if max_speakers is not None:
        speaker_ids = speaker_ids[: int(max_speakers)]
    records: list[dict[str, Any]] = []
    for speaker in speaker_ids:
        keep = sorted(by_speaker[speaker], key=lambda row: str(row["utt_id"]))[: int(utterances_per_speaker)]
        for record in keep:
            record["voxprofile_utt_id"] = str(record["utt_id"])
            records.append(record)
    return records, speaker_ids


def vox1o_sv_records(config: Any, trial_utt_ids: list[str]) -> list[dict[str, Any]]:
    add_voxprofile_to_path()
    from benchmark.dataset import load_stage6_indexes

    indexes = load_stage6_indexes(
        config.raw_manifest_path,
        config.clean_speaker_cards_path,
        config.triplets_train_path,
        config.triplets_val_path,
        config.triplets_test_path,
    )
    records = []
    missing = []
    for utt_id in trial_utt_ids:
        vox_utt = trial_to_vox_utt(utt_id)
        record = indexes.raw_by_utt.get(vox_utt)
        if record is None:
            missing.append(vox_utt)
            continue
        records.append(dict(record))
    if missing:
        raise KeyError(f"Missing {len(missing)} Vox1-O trial records from raw manifest; first={missing[:5]}")
    return records


def encode_records_with_sv_model(
    records: list[dict[str, Any]],
    batch_size: int,
    device_name: str,
    max_audio_seconds: float | None,
) -> np.ndarray:
    add_voxprofile_to_path()
    import torch
    from benchmark.config import load_config
    from benchmark.dataset import prepare_waveform
    from benchmark.eval.retrieval import load_checkpoint_if_available
    from benchmark.train import build_hf_helpers, build_model, move_to_device
    from probes.audio_io import LmdbAudioResolver

    cfg = load_config(BALANCED_CONFIG)
    device = torch.device(device_name)
    model = build_model(cfg, mock=False).to(device)
    load_checkpoint_if_available(model, BALANCED_CKPT, device)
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
                audio_inputs = move_to_device(audio_inputs, device)
                embeddings.append(model.encode_audio(audio_inputs).detach().cpu())
                done = min(start + batch_size, len(records))
                if done % 512 == 0 or done == len(records):
                    print(f"[a5b-sv] emb {done}/{len(records)}", flush=True)
    finally:
        resolver.close()
    return torch.cat(embeddings, dim=0).numpy().astype(np.float32)


def encode_records_with_balanced_model(
    records: list[dict[str, Any]],
    batch_size: int,
    device_name: str,
    max_audio_seconds: float,
) -> np.ndarray:
    add_voxprofile_to_path()
    import torch
    from benchmark.config import load_config
    from benchmark.dataset import build_speaker_label_map, load_triplets, prepare_waveform
    from benchmark.train import build_hf_helpers, build_model, load_init_checkpoint, move_to_device
    from probes.audio_io import LmdbAudioResolver

    cfg = load_config(BALANCED_CONFIG)
    num_speakers = len(build_speaker_label_map(load_triplets(cfg.triplets_train_path)))
    device = torch.device(device_name)
    model = build_model(cfg, mock=False, num_speakers=num_speakers).to(device)
    report = load_init_checkpoint(model, BALANCED_CKPT, device)
    if report["missing_keys"] or report["unexpected_keys"]:
        raise RuntimeError(f"checkpoint load mismatch: {report}")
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
                    wav = prepare_waveform(
                        sample.waveform,
                        sample.sample_rate,
                        int(cfg.training.get("sample_rate", 16000)),
                        max_audio_seconds,
                    ).numpy()
                    waveforms.append(wav)
                audio_inputs = dict(
                    feature_extractor(
                        waveforms,
                        sampling_rate=int(cfg.training.get("sample_rate", 16000)),
                        return_tensors="pt",
                        padding=True,
                    )
                )
                audio_inputs = move_to_device(audio_inputs, device)
                embeddings.append(model.encode_audio(audio_inputs).detach().cpu())
                done = min(start + batch_size, len(records))
                if done % 512 == 0 or done == len(records):
                    print(f"[a5b] cohort emb {done}/{len(records)}", flush=True)
    finally:
        resolver.close()
    return torch.cat(embeddings, dim=0).numpy().astype(np.float32)


def save_npz_cohort(
    out_dir: Path,
    records: list[dict[str, Any]],
    speaker_embeddings: np.ndarray,
    mean_vec: np.ndarray,
    meta: dict[str, Any],
) -> None:
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    speaker_ids = [str(record["speaker_id"]) for record in records]
    utt_ids = [str(record["utt_id"]) for record in records]
    np.savez_compressed(
        cache_dir / "voxceleb2_firstutt_cohort.npz",
        speaker_ids=np.asarray(speaker_ids, dtype=object),
        utt_ids=np.asarray(utt_ids, dtype=object),
        speaker_embeddings=speaker_embeddings.astype(np.float32),
        mean_vec=mean_vec.astype(np.float32),
    )
    write_jsonl(cache_dir / "voxceleb2_firstutt_records.jsonl", records)
    write_json(cache_dir / "voxceleb2_firstutt_cohort.json", meta)


def load_npz_cohort(path: Path) -> dict[str, Any]:
    payload = np.load(path, allow_pickle=True)
    return {
        "source": str(path),
        "speaker_ids": [str(x) for x in payload["speaker_ids"].tolist()],
        "utt_ids": [str(x) for x in payload["utt_ids"].tolist()],
        "speaker_embeddings": payload["speaker_embeddings"].astype(np.float64),
        "mean_vec": payload["mean_vec"].astype(np.float64),
    }


def load_torch_cohort(path: Path) -> dict[str, Any]:
    import torch

    payload = torch.load(path, map_location="cpu")
    return {
        "source": str(path),
        "fingerprint": payload.get("fingerprint"),
        "speaker_ids": [str(x) for x in payload["speaker_ids"]],
        "utt_ids": [str(x) for x in payload.get("utt_ids", payload["speaker_ids"])],
        "speaker_embeddings": payload["speaker_embeddings"].numpy().astype(np.float64),
        "mean_vec": payload["mean_vec"].numpy().astype(np.float64),
    }


def load_taska_diagnostic_cohort() -> dict[str, Any]:
    records = load_jsonl(Path("outputs/cache/utterances.jsonl"))
    emb = np.load(Path("outputs/cache/emb.npy")).astype(np.float64)
    speaker_sums: dict[str, np.ndarray] = {}
    speaker_counts: dict[str, int] = defaultdict(int)
    for record, vector in zip(records, emb, strict=True):
        speaker = str(record["speaker_id"])
        if speaker not in speaker_sums:
            speaker_sums[speaker] = np.zeros_like(vector, dtype=np.float64)
        speaker_sums[speaker] += vector
        speaker_counts[speaker] += 1
    speaker_ids = sorted(speaker_sums)
    speaker_embeddings = np.stack(
        [speaker_sums[speaker] / float(speaker_counts[speaker]) for speaker in speaker_ids],
        axis=0,
    )
    return {
        "source": "outputs/cache TaskA diagnostic cohort (voxceleb1, not final VoxCeleb2)",
        "speaker_ids": speaker_ids,
        "utt_ids": [speaker for speaker in speaker_ids],
        "speaker_embeddings": speaker_embeddings,
        "mean_vec": emb.mean(axis=0),
    }


def ensure_vox2_firstutt_cohort(
    out_dir: Path,
    batch_size: int,
    device: str,
    max_audio_seconds: float,
    max_speakers: int | None,
    force: bool,
) -> dict[str, Any]:
    cache_path = out_dir / "cache" / "voxceleb2_firstutt_cohort.npz"
    if cache_path.exists() and not force:
        return load_npz_cohort(cache_path)
    add_voxprofile_to_path()
    from benchmark.config import load_config

    cfg = load_config(BALANCED_CONFIG)
    records = select_vox2_first_utt_records(cfg, max_speakers=max_speakers)
    embeddings = encode_records_with_balanced_model(records, batch_size, device, max_audio_seconds)
    mean_vec = embeddings.mean(axis=0)
    meta = {
        "source": "voxceleb2 first utterance per speaker encoded by balanced checkpoint",
        "num_speakers": len(records),
        "num_utterances": len(records),
        "checkpoint": str(BALANCED_CKPT),
        "config": str(BALANCED_CONFIG),
        "max_audio_seconds": max_audio_seconds,
        "max_speakers": max_speakers,
        "note": "Deviation from sv_trials.py full recipe: this is one utterance per VoxCeleb2 speaker, not all-utterance speaker means.",
    }
    save_npz_cohort(out_dir, records, embeddings, mean_vec, meta)
    return load_npz_cohort(cache_path)


def load_or_prepare_cohort(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    if args.cohort_pt:
        return load_torch_cohort(args.cohort_pt)
    if args.cohort_npz:
        return load_npz_cohort(args.cohort_npz)
    if args.cohort_source == "taska_diagnostic":
        return load_taska_diagnostic_cohort()
    if args.cohort_source == "vox2_firstutt":
        return ensure_vox2_firstutt_cohort(
            out_dir,
            args.batch_size,
            args.device,
            args.max_audio_seconds,
            args.max_cohort_speakers,
            args.force_cohort,
        )
    raise ValueError(f"Unsupported cohort_source={args.cohort_source}")


def t1_traits_to_card(traits: dict[str, Any]) -> dict[str, Any]:
    return {"traits": {name: {"value": str(traits.get(name, ""))} for name in TRAITS}}


def t1_pair_scores(
    left_traits: list[dict[str, Any]],
    right_traits: list[dict[str, Any]],
) -> np.ndarray:
    return np.asarray(
        [t1_score(t1_traits_to_card(left), t1_traits_to_card(right)) for left, right in zip(left_traits, right_traits, strict=True)],
        dtype=np.float64,
    )


def t1_trial_and_side_scores(
    trials: list[dict[str, Any]],
    utt_ids: list[str],
    utt_index: dict[str, int],
    trial_traits_by_utt: dict[str, dict[str, Any]],
    cohort_traits: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    base = np.empty(len(trials), dtype=np.float64)
    trial_traits = [trial_traits_by_utt[utt_id] for utt_id in utt_ids]
    for idx, trial in enumerate(trials):
        base[idx] = t1_score(
            t1_traits_to_card(trial_traits_by_utt[str(trial["enroll"])]),
            t1_traits_to_card(trial_traits_by_utt[str(trial["test"])]),
        )
    side = np.empty((len(utt_ids), len(cohort_traits)), dtype=np.float32)
    for i, traits in enumerate(trial_traits):
        left = t1_traits_to_card(traits)
        side[i, :] = [t1_score(left, t1_traits_to_card(cohort)) for cohort in cohort_traits]
    return base, side.astype(np.float64)


def load_t1_traits(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["utt_id"]): dict(row["traits"]) for row in iter_jsonl(path)}


def f0_matrix_from_rows(
    rows_by_utt: dict[str, dict[str, Any]],
    utt_ids: list[str],
    fill_values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    f0 = np.empty((len(utt_ids), len(F0_KEYS)), dtype=np.float64)
    f0[:] = np.nan
    for i, utt_id in enumerate(utt_ids):
        feats = rows_by_utt[utt_id]["features"]
        for j, key in enumerate(F0_KEYS):
            value = feats.get(key)
            if value is not None:
                f0[i, j] = float(value)
    if fill_values is None:
        fill_values = np.nanmedian(f0, axis=0)
    inds = np.where(~np.isfinite(f0))
    f0[inds] = np.take(fill_values, inds[1])
    return f0, fill_values


def t2_fit_transform(cache_dir: Path, utt_ids: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    vq_rows = {str(row["utt_id"]): row for row in iter_jsonl(cache_dir / "vq25.jsonl")}
    f0_rows = {str(row["utt_id"]): row for row in iter_jsonl(cache_dir / "f0dyn.jsonl")}
    labels = list(next(iter(vq_rows.values()))["labels"])
    vq = np.asarray([vq_rows[utt_id]["values"] for utt_id in utt_ids], dtype=np.float64)
    f0, f0_fill = f0_matrix_from_rows(f0_rows, utt_ids)
    raw = np.concatenate([vq, f0], axis=1)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0) + 1e-8
    return (raw - mean) / std, {"labels": labels, "f0_fill": f0_fill, "mean": mean, "std": std}


def t2_transform(cache_dir: Path, utt_ids: list[str], fit: dict[str, Any]) -> np.ndarray:
    vq_rows = {str(row["utt_id"]): row for row in iter_jsonl(cache_dir / "vq25.jsonl")}
    f0_rows = {str(row["utt_id"]): row for row in iter_jsonl(cache_dir / "f0dyn.jsonl")}
    labels = list(next(iter(vq_rows.values()))["labels"])
    if labels != fit["labels"]:
        raise ValueError("VQ25 label order mismatch between trial and cohort caches")
    vq = np.asarray([vq_rows[utt_id]["values"] for utt_id in utt_ids], dtype=np.float64)
    f0, _fill = f0_matrix_from_rows(f0_rows, utt_ids, fill_values=fit["f0_fill"])
    raw = np.concatenate([vq, f0], axis=1)
    return (raw - fit["mean"]) / fit["std"]


def ensure_raw_cohort_features(
    paths: dict[str, Any],
    out_dir: Path,
    cohort: dict[str, Any],
    force: bool,
) -> Path:
    cache_dir = out_dir / "cache" / "voxceleb2_firstutt_raw"
    t1_path = cache_dir / "t1.jsonl"
    vq_path = cache_dir / "vq25.jsonl"
    f0_path = cache_dir / "f0dyn.jsonl"
    if t1_path.exists() and vq_path.exists() and f0_path.exists() and not force:
        return cache_dir
    records_path = out_dir / "cache" / "voxceleb2_firstutt_records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError("Raw cohort feature extraction currently requires voxceleb2_firstutt_records.jsonl")
    records = load_jsonl(records_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if force or not vq_path.exists():
        extract_vq25(paths, cache_dir, records)
    if force or not t1_path.exists():
        extract_t1(paths, cache_dir, records)
    if force or not f0_path.exists():
        extract_f0(cache_dir, records)
    return cache_dir


def load_named_fit(a5_dir: Path) -> dict[str, Any]:
    payload = np.load(a5_dir / "named_direction_fit.npz", allow_pickle=True)
    return {
        "embedding_mean": payload["embedding_mean"].astype(np.float64),
        "basis": payload["basis"].astype(np.float64),
        "rank": int(payload["rank"][0]),
    }


def score_embedding_family(
    trials: list[dict[str, Any]],
    utt_index: dict[str, int],
    trial_emb: np.ndarray,
    cohort_emb: np.ndarray,
    cohort_mean_vec: np.ndarray,
    named_fit: dict[str, Any],
    top_n: int,
) -> dict[str, dict[str, np.ndarray]]:
    full = centered_cosine_asnorm(trials, utt_index, trial_emb, cohort_emb, cohort_mean_vec, top_n)
    trial_resid = residualize(trial_emb, named_fit)
    cohort_resid = residualize(cohort_emb, named_fit)
    resid_mean = cohort_resid.mean(axis=0)
    resid = centered_cosine_asnorm(trials, utt_index, trial_resid, cohort_resid, resid_mean, top_n)
    return {"S_full": full, "S_resid": resid}


def score_raw_family(
    paths: dict[str, Any],
    a5_cache_dir: Path,
    out_dir: Path,
    cohort: dict[str, Any],
    trials: list[dict[str, Any]],
    utt_ids: list[str],
    utt_index: dict[str, int],
    top_n: int,
    force_raw_cohort: bool,
) -> dict[str, dict[str, np.ndarray]]:
    if "firstutt" not in str(cohort["source"]):
        raise ValueError("Raw-feature AS-Norm currently requires the VoxCeleb2 first-utterance cohort")
    raw_cache = ensure_raw_cohort_features(paths, out_dir, cohort, force=force_raw_cohort)
    cohort_utt_ids = cohort["utt_ids"]
    trial_t1 = load_t1_traits(a5_cache_dir / "t1.jsonl")
    cohort_t1 = load_t1_traits(raw_cache / "t1.jsonl")
    cohort_traits = [cohort_t1[utt_id] for utt_id in cohort_utt_ids]
    t1_base, t1_side = t1_trial_and_side_scores(trials, utt_ids, utt_index, trial_t1, cohort_traits)
    t1_norm, _t1_means, _t1_stds = asnorm_from_side_scores(trials, utt_index, t1_base, t1_side, top_n)

    t2_trial, t2_fit = t2_fit_transform(a5_cache_dir, utt_ids)
    t2_cohort = t2_transform(raw_cache, cohort_utt_ids, t2_fit)
    t2_base = raw_cosine_scores(trials, utt_index, t2_trial)
    t2_side = l2_normalize_np(t2_trial) @ l2_normalize_np(t2_cohort).T
    t2_norm, _t2_means, _t2_stds = asnorm_from_side_scores(trials, utt_index, t2_base, t2_side, top_n)

    t1_mu, t1_sigma = float(np.mean(t1_base)), float(np.std(t1_base) + 1e-8)
    t2_mu, t2_sigma = float(np.mean(t2_base)), float(np.std(t2_base) + 1e-8)
    t12_base = (t1_base - t1_mu) / t1_sigma + (t2_base - t2_mu) / t2_sigma
    t12_side = (t1_side - t1_mu) / t1_sigma + (t2_side - t2_mu) / t2_sigma
    t12_norm, _t12_means, _t12_stds = asnorm_from_side_scores(trials, utt_index, t12_base, t12_side, top_n)

    return {
        "S_T1": {"base": t1_base, "norm": t1_norm},
        "S_T2": {"base": t2_base, "norm": t2_norm},
        "S_T12": {"base": t12_base, "norm": t12_norm},
    }


def raw_a5_scores(a5_dir: Path) -> dict[str, np.ndarray]:
    rows = load_jsonl(a5_dir / "trial_scores.jsonl")
    names = ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]
    return {name: np.asarray([float(row[name]) for row in rows], dtype=np.float64) for name in names}


def compute_ratios(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    full = metrics["S_full"]
    t12 = metrics["S_T12"]
    return {
        "one_minus_cllr_actual": float((1.0 - t12["cllr_actual"]) / max(1e-12, 1.0 - full["cllr_actual"])),
        "eer_reduction_from_chance": float((0.5 - t12["eer"]) / max(1e-12, 0.5 - full["eer"])),
        "auc_excess": float((t12["auc"] - 0.5) / max(1e-12, full["auc"] - 0.5)),
    }


def write_scores(
    out_dir: Path,
    trials: list[dict[str, Any]],
    scores: dict[str, dict[str, np.ndarray]],
) -> None:
    rows = []
    for idx, trial in enumerate(trials):
        row = dict(trial)
        for name, values in scores.items():
            row[f"{name}_mean_norm_base"] = float(values["base"][idx])
            row[f"{name}_asnorm"] = float(values["norm"][idx])
        rows.append(row)
    write_jsonl(out_dir / "trial_scores_asnorm.jsonl", rows)


def write_report(out_dir: Path, payload: dict[str, Any]) -> None:
    metrics = payload["score_metrics_asnorm"]
    raw = payload.get("score_metrics_raw", {})
    lines = [
        "# Vox1-O AS-Norm Verbalizability Report",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Environment + Sanity",
        "",
        f"- Node: `{payload['environment']['node']}`",
        f"- SIF: `{payload['environment'].get('sif')}`",
        f"- Torch: `{payload['environment'].get('torch_version')}`; CUDA available: `{payload['environment'].get('cuda_available')}`",
        f"- Cohort source: {payload['cohort']['source']}",
        f"- Cohort speakers: {payload['cohort']['num_speakers']}; top_n: {payload['cohort']['top_n']}",
        f"- S_full AS-Norm EER: {100.0 * metrics['S_full']['eer']:.3f}%",
        "",
        "## Main Table",
        "",
        "| Scorer | EER % | minDCF(0.01) | Cllr min | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]:
        if name not in metrics:
            continue
        m = metrics[name]
        lines.append(
            f"| {name} | {100.0*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | "
            f"{m['cllr_min']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f} |"
        )
    if raw:
        lines += [
            "",
            "## Raw vs AS-Norm",
            "",
            "| Scorer | Raw EER % | AS-Norm EER % | Raw minDCF | AS-Norm minDCF | Raw Cllr actual | AS-Norm Cllr actual |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in ["S_full", "S_resid"]:
            if name in raw and name in metrics:
                r, m = raw[name], metrics[name]
                lines.append(
                    f"| {name} | {100.0*r['eer']:.3f} | {100.0*m['eer']:.3f} | "
                    f"{r['min_dcf_0p01']:.6f} | {m['min_dcf_0p01']:.6f} | "
                    f"{r['cllr_actual']:.6f} | {m['cllr_actual']:.6f} |"
                )
    lines += [
        "",
        "## Verbalizability Ratios",
        "",
        "| Definition | Named+phonetic % | Residual % |",
        "| --- | ---: | ---: |",
    ]
    for key, value in payload.get("verbalizability", {}).items():
        lines.append(f"| {key} | {100.0*value:.2f} | {100.0*(1.0-value):.2f} |")
    d = payload.get("t2_delta", {})
    if d:
        lines += [
            "",
            "## T2 Delta",
            "",
            f"- EER delta T12-T1: {100.0*d['eer_delta_T12_minus_T1']:.3f} percentage points",
            f"- actual Cllr delta T12-T1: {d['cllr_actual_delta_T12_minus_T1']:.6f}",
            f"- AUC delta T12-T1: {d['auc_delta_T12_minus_T1']:.6f}",
        ]
    lines += [
        "",
        "## Headline Candidate",
        "",
        payload.get("headline", ""),
        "",
        "## Notes / Deviations",
        "",
    ]
    lines.extend(f"- {note}" for note in payload.get("notes", []))
    lines += [
        "",
        "## Artifacts",
        "",
        "- `outputs/verbalizability_vox1o_asnorm/cache/`",
        "- `outputs/verbalizability_vox1o_asnorm/trial_scores_asnorm.jsonl`",
        "- `outputs/verbalizability_vox1o_asnorm/metrics.json`",
        "- `outputs/verbalizability_vox1o_asnorm/report.md`",
        "",
        "## Gate Decision",
        "",
        payload.get("gate_decision", ""),
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def stop_payload(
    status: str,
    reason: str,
    env: dict[str, Any],
    cohort: dict[str, Any],
    full_metric: dict[str, float] | None,
) -> dict[str, Any]:
    payload = {
        "schema": "spkreasoner.verbalizability_vox1o_asnorm",
        "status": status,
        "stop_reason": reason,
        "environment": env,
        "cohort": cohort,
        "score_metrics_asnorm": {"S_full": full_metric} if full_metric else {},
        "notes": [reason],
        "headline": "",
        "gate_decision": f"{status}: {reason}",
    }
    return payload


def run(args: argparse.Namespace) -> int:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_paths(args.paths)
    a5_cache_dir = args.a5_dir / "cache"
    trials = load_jsonl(a5_cache_dir / "trials.jsonl")
    utt_ids, utt_index, emb = load_embedding_cache(a5_cache_dir)
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    if len(trials) != 37611 or emb.shape[0] != 4708:
        raise RuntimeError(f"A.5 cache gate failed: trials={len(trials)} emb_shape={emb.shape}")

    try:
        import torch

        env = {
            "node": socket.gethostname(),
            "sif": os.environ.get("SIF"),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "balanced_ckpt": str(BALANCED_CKPT),
        }
    except Exception as exc:
        env = {
            "node": socket.gethostname(),
            "sif": os.environ.get("SIF"),
            "torch_error": repr(exc),
            "balanced_ckpt": str(BALANCED_CKPT),
        }

    cohort = load_or_prepare_cohort(args, out_dir)
    full_scores = centered_cosine_asnorm(
        trials,
        utt_index,
        emb,
        cohort["speaker_embeddings"],
        cohort["mean_vec"],
        args.top_n,
    )
    full_metric = metric_block(full_scores["norm"], labels)
    cohort_meta = {
        "source": cohort["source"],
        "num_speakers": int(len(cohort["speaker_ids"])),
        "top_n": int(args.top_n),
        "mean_vec_dim": int(cohort["mean_vec"].shape[0]),
    }
    write_json(
        out_dir / "step0_sanity.json",
        {
            "a5_cache_trials": len(trials),
            "a5_cache_utterances": int(emb.shape[0]),
            "cohort": cohort_meta,
            "S_full_asnorm": full_metric,
            "passed_1p07_tolerance": bool(0.0097 <= full_metric["eer"] <= 0.0117),
        },
    )
    print(f"[a5b] S_full AS-Norm EER {100.0 * full_metric['eer']:.3f}%", flush=True)
    if args.step0_only or not (0.0097 <= full_metric["eer"] <= 0.0117):
        status = "GREEN" if 0.0097 <= full_metric["eer"] <= 0.0117 else "RED"
        reason = (
            "STEP-0 passed: S_full AS-Norm is within 1.07% +/- 0.10."
            if status == "GREEN"
            else "STEP-0 failed: S_full AS-Norm is outside 1.07% +/- 0.10; stop before normalizing all scorers."
        )
        payload = stop_payload(status, reason, env, cohort_meta, full_metric)
        write_json(out_dir / "metrics.json", payload)
        write_report(out_dir, payload)
        return 0 if status == "GREEN" else 2

    named_fit = load_named_fit(args.a5_dir)
    scores = score_embedding_family(
        trials,
        utt_index,
        emb,
        cohort["speaker_embeddings"],
        cohort["mean_vec"],
        named_fit,
        args.top_n,
    )
    scores["S_full"] = full_scores
    raw_feature_scores = score_raw_family(
        paths,
        a5_cache_dir,
        out_dir,
        cohort,
        trials,
        utt_ids,
        utt_index,
        args.top_n,
        args.force_raw_cohort,
    )
    scores.update(raw_feature_scores)
    metrics = {name: metric_block(scores[name]["norm"], labels) for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]}
    raw_scores = raw_a5_scores(args.a5_dir)
    raw_metrics = {name: metric_block(values, labels) for name, values in raw_scores.items()}
    ratios = compute_ratios(metrics)
    t2_delta = {
        "eer_delta_T12_minus_T1": float(metrics["S_T12"]["eer"] - metrics["S_T1"]["eer"]),
        "cllr_actual_delta_T12_minus_T1": float(metrics["S_T12"]["cllr_actual"] - metrics["S_T1"]["cllr_actual"]),
        "auc_delta_T12_minus_T1": float(metrics["S_T12"]["auc"] - metrics["S_T1"]["auc"]),
    }
    notes = [
        "A.5 cache reused: 37,611 VoxCeleb1-O trials and 4,708 trial utterance embeddings.",
        "AS-Norm formula matches sv_trials.py: mean-subtracted cosine, top-N cohort means/stds, symmetric enroll/test normalization.",
        "Operational ratios are reported with 1-Cllr, EER reduction, and AUC excess; AUC is not used as the single headline because it overestimates weak scorers near the saturated end.",
    ]
    if "firstutt" in str(cohort["source"]):
        notes.append(
            "Deviation: no verified paper voxceleb2_cohort.pt was present; cohort is one utterance per VoxCeleb2 speaker, not full all-utterance speaker means."
        )
    if "TaskA" in str(cohort["source"]):
        notes.append("Deviation: TaskA diagnostic cohort is VoxCeleb1, not the requested VoxCeleb2 cohort.")
    full_ok = 0.0097 <= metrics["S_full"]["eer"] <= 0.0117
    t2_ok = t2_delta["eer_delta_T12_minus_T1"] < 0 and t2_delta["cllr_actual_delta_T12_minus_T1"] < 0
    operational_ok = metrics["S_T1"]["min_dcf_0p01"] >= 0.9 and metrics["S_resid"]["eer"] < metrics["S_T12"]["eer"]
    exact_cohort = "firstutt" not in str(cohort["source"]) and "TaskA" not in str(cohort["source"])
    if full_ok and t2_ok and operational_ok and exact_cohort:
        status = "GREEN"
        gate = "GREEN: S_full AS-Norm reproduces the paper anchor, all scorer norms were rerun, operational headline holds, and T2 gain remains positive."
    elif full_ok and t2_ok and operational_ok:
        status = "YELLOW"
        gate = "YELLOW: S_full AS-Norm hits the anchor and the operational pattern holds, but cohort construction has the noted deviation."
    else:
        status = "YELLOW" if full_ok else "RED"
        gate = "YELLOW: at least one operational condition is weak; keep the artifacts but do not finalise the headline without Principal review."
    headline = (
        f"With AS-Norm on VoxCeleb1-O, full identity reaches {100.0 * metrics['S_full']['eer']:.2f}% EER, "
        f"while raw named+phonetic evidence reaches {100.0 * metrics['S_T12']['eer']:.2f}% EER "
        f"and residual embeddings remain much stronger at {100.0 * metrics['S_resid']['eer']:.2f}% EER; "
        f"T2 changes T1 by {100.0 * t2_delta['eer_delta_T12_minus_T1']:.2f} EER points."
    )
    payload = {
        "schema": "spkreasoner.verbalizability_vox1o_asnorm",
        "status": status,
        "environment": env,
        "cohort": cohort_meta,
        "trial_count": len(trials),
        "utterance_count": int(emb.shape[0]),
        "score_metrics_asnorm": metrics,
        "score_metrics_raw": raw_metrics,
        "verbalizability": ratios,
        "t2_delta": t2_delta,
        "headline": headline,
        "notes": notes,
        "gate_decision": gate,
    }
    write_scores(out_dir, trials, scores)
    write_json(out_dir / "metrics.json", payload)
    write_report(out_dir, payload)
    print(status, headline, flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.yaml"))
    parser.add_argument("--a5-dir", type=Path, default=DEFAULT_A5_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cohort-source", choices=["vox2_firstutt", "taska_diagnostic"], default="vox2_firstutt")
    parser.add_argument("--cohort-pt", type=Path, default=None)
    parser.add_argument("--cohort-npz", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--max-audio-seconds", type=float, default=8.0)
    parser.add_argument("--max-cohort-speakers", type=int, default=None)
    parser.add_argument("--force-cohort", action="store_true")
    parser.add_argument("--force-raw-cohort", action="store_true")
    parser.add_argument("--step0-only", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
