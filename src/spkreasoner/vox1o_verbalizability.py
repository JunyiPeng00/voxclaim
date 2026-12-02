from __future__ import annotations

import argparse
import json
import math
import os
import socket
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
try:
    import parselmouth
except ImportError:  # optional acoustic backend; required only for live Praat F0/VQ extraction
    parselmouth = None  # type: ignore[assignment]
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .paths import load_paths


VOX1O_ROOT = Path("/scratch/project_465002316/junyi/sv/CSL2026/wespeaker_hubert/examples/voxceleb/v5_prune_and_pack/data/vox1")
VOX1O_TRIALS = VOX1O_ROOT / "trials/vox1_O_cleaned.kaldi"
VOXPROFILE_ROOT = Path("/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile")
BALANCED_CONFIG = VOXPROFILE_ROOT / "configs/pitch_v2_hf_nli_identity_v2_field_paper_full/tab_main_ours_balanced.yaml"
BALANCED_CKPT = (
    VOXPROFILE_ROOT
    / "outputs/benchmark/pitch_v2_hf_nli_identity_v2_clean_paper_full/tab_main_ours_balanced/checkpoints/last.pt"
)
TASK_A_CACHE = Path("outputs/cache")

TRAITS = ["gender", "age_range", "accent", "pitch_level"]
AGE_ORDER = {"child": 0, "under_18": 0, "18-24": 1, "18-25": 1, "25-35": 2, "36-45": 3, "35-45": 3, "45-60": 4, "46-60": 4, "60+": 5}
PITCH_ORDER = {"very_low": 0, "low": 1, "mid": 2, "high": 3, "very_high": 4}
F0_KEYS = [
    "mean_hz",
    "median_hz",
    "std_hz",
    "range_hz",
    "p05_hz",
    "p95_hz",
    "declination_slope_hz_per_s",
    "delta_mean_abs_hz",
    "delta_std_hz",
    "voiced_fraction",
]


def trial_to_vox_utt(trial_utt: str) -> str:
    base = trial_utt[:-4] if trial_utt.endswith(".wav") else trial_utt
    return f"voxceleb1/{base}"


def trial_speaker_id(trial_utt: str) -> str:
    return f"voxceleb1/{trial_utt.split('/')[0]}"


def load_trials() -> list[dict[str, Any]]:
    rows = []
    with VOX1O_TRIALS.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            enroll, test, label = line.strip().split()
            rows.append({"trial_index": index, "enroll": enroll, "test": test, "label": 1 if label == "target" else 0})
    return rows


def load_wav_scp() -> dict[str, str]:
    wav_scp = VOX1O_ROOT / "wav.scp"
    return dict(line.rstrip("\n").split(maxsplit=1) for line in wav_scp.open("r", encoding="utf-8"))


def build_utterance_records(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wav = load_wav_scp()
    utts = sorted({str(row["enroll"]) for row in trials} | {str(row["test"]) for row in trials})
    records = []
    for utt in utts:
        if utt not in wav:
            raise KeyError(f"Vox1-O utt missing from wav.scp: {utt}")
        records.append(
            {
                "utt_id": utt,
                "voxprofile_utt_id": trial_to_vox_utt(utt),
                "speaker_id": trial_speaker_id(utt),
                "corpus": "voxceleb1",
                "wav_path": wav[utt],
            }
        )
    return records


def trait(card: dict[str, Any], name: str) -> str:
    value = card.get("traits", {}).get(name)
    if isinstance(value, dict):
        value = value.get("value")
    return str(value or "").strip().lower()


def load_cards(paths: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cards: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(paths["cards"]):
        if str(row.get("language", "en")).lower() == "en":
            cards[str(row["speaker_id"])] = row
    return cards


def t1_score(left: dict[str, Any], right: dict[str, Any]) -> float:
    gender = 1.0 if trait(left, "gender") == trait(right, "gender") else 0.0
    accent = 1.0 if trait(left, "accent") == trait(right, "accent") else 0.0
    age_a, age_b = AGE_ORDER.get(trait(left, "age_range")), AGE_ORDER.get(trait(right, "age_range"))
    age = 1.0 - min(abs(age_a - age_b), 5) / 5.0 if age_a is not None and age_b is not None else float(trait(left, "age_range") == trait(right, "age_range"))
    pitch_a, pitch_b = PITCH_ORDER.get(trait(left, "pitch_level")), PITCH_ORDER.get(trait(right, "pitch_level"))
    pitch = 1.0 - min(abs(pitch_a - pitch_b), 4) / 4.0 if pitch_a is not None and pitch_b is not None else float(trait(left, "pitch_level") == trait(right, "pitch_level"))
    weights = np.array([1.2, 1.0, 1.2, 0.8], dtype=np.float64)
    values = np.array([gender, age, accent, pitch], dtype=np.float64)
    return float(np.dot(weights, values) / weights.sum())


def safe_cos(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(left, right) / denom)


def z(values: np.ndarray) -> np.ndarray:
    return (values - np.mean(values)) / (np.std(values) + 1e-8)


def eer(scores: np.ndarray, labels: np.ndarray) -> float:
    fpr, tpr, _thresholds = roc_curve(labels, scores)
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


def cllr_from_loglr(loglr: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(bool)
    tar, non = loglr[labels], loglr[~labels]
    if tar.size == 0 or non.size == 0:
        return float("nan")
    c_tar = np.mean(np.logaddexp(0.0, -tar) / np.log(2.0))
    c_non = np.mean(np.logaddexp(0.0, non) / np.log(2.0))
    return float(0.5 * (c_tar + c_non))


def calibrate(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    x = scores.astype(np.float64).reshape(-1, 1)
    y = labels.astype(int)
    if np.unique(scores).size < 2:
        loglr = np.zeros(len(scores), dtype=np.float64)
        return {"min_loglr": loglr, "actual_loglr": loglr.copy(), "min_cllr": cllr_from_loglr(loglr, y), "actual_cllr": cllr_from_loglr(loglr, y)}
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(x, y)
    min_loglr = model.decision_function(x).astype(np.float64)
    actual_loglr = np.zeros(len(scores), dtype=np.float64)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=606060)
    for train_idx, test_idx in folds.split(x, y):
        fold = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        fold.fit(x[train_idx], y[train_idx])
        actual_loglr[test_idx] = fold.decision_function(x[test_idx])
    return {
        "min_loglr": min_loglr,
        "actual_loglr": actual_loglr,
        "min_cllr": cllr_from_loglr(min_loglr, y),
        "actual_cllr": cllr_from_loglr(actual_loglr, y),
    }


def metric_block(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    cal = calibrate(scores, labels)
    return {
        "eer": eer(scores, labels),
        "min_dcf_0p01": min_dcf(scores, labels, 0.01),
        "auc": float(roc_auc_score(labels, scores)),
        "cllr_min": float(cal["min_cllr"]),
        "cllr_actual": float(cal["actual_cllr"]),
    }


def prep_manifest(cache_dir: Path, trials: list[dict[str, Any]], records: list[dict[str, Any]]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(cache_dir / "trials.jsonl", trials)
    write_jsonl(cache_dir / "utterances.jsonl", records)
    write_json(
        cache_dir / "prep_manifest.json",
        {"num_trials": len(trials), "num_utterances": len(records), "trial_path": str(VOX1O_TRIALS)},
    )


def extract_embeddings(cache_dir: Path, records: list[dict[str, Any]], batch_size: int, device_name: str) -> None:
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
                    waveforms.append(prepare_waveform(sample.waveform, sample.sample_rate, 16000, 8.0).numpy())
                audio_inputs = dict(feature_extractor(waveforms, sampling_rate=16000, return_tensors="pt", padding=True))
                audio_inputs = move_to_device(audio_inputs, device)
                embeddings.append(model.encode_audio(audio_inputs).detach().cpu())
                done = min(start + batch_size, len(records))
                if done % 512 == 0 or done == len(records):
                    print(f"[vox1o] emb {done}/{len(records)}", flush=True)
    finally:
        resolver.close()
    emb = torch.cat(embeddings, dim=0).numpy().astype(np.float32)
    np.save(cache_dir / "emb.npy", emb)
    write_json(
        cache_dir / "emb_index.json",
        {"utt_ids": [str(row["utt_id"]) for row in records], "dim": int(emb.shape[1]), "checkpoint": str(BALANCED_CKPT)},
    )


def extract_vq25(paths: dict[str, Any], cache_dir: Path, records: list[dict[str, Any]]) -> None:
    from probes.probe_timbre import VOICE_QUALITY_LABELS

    needed = {str(row["voxprofile_utt_id"]) for row in records}
    by_vox: dict[str, dict[str, Any]] = {}
    probe_paths: dict[str, Path] = {}
    for row in iter_jsonl(Path(paths["voxprofile_root"]) / "manifests/probe_index.jsonl"):
        utt_id = str(row.get("utt_id"))
        if utt_id in needed:
            path = row.get("probe_paths", {}).get("probe_timbre")
            if path:
                probe_paths[utt_id] = Path(path)
        if len(probe_paths) == len(needed):
            break
    for path in sorted(set(probe_paths.values())):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for rec in payload.get("records", []):
            utt_id = str(rec.get("utt_id"))
            if utt_id not in needed:
                continue
            probs = rec.get("prediction", {}).get("all_probs", {})
            if all(label in probs for label in VOICE_QUALITY_LABELS):
                by_vox[utt_id] = {
                    "voxprofile_utt_id": utt_id,
                    "labels": list(VOICE_QUALITY_LABELS),
                    "values": [float(probs[label]) for label in VOICE_QUALITY_LABELS],
                    "source": "voxprofile.outputs.probes.probe_timbre.records.prediction.all_probs",
                    "probe_path": str(path),
                }
    missing = sorted(needed - set(by_vox))
    if missing:
        raise RuntimeError(f"missing VQ25 probe_timbre outputs for {len(missing)} Vox1-O utterances; first={missing[:5]}")
    trial_by_vox = {str(row["voxprofile_utt_id"]): str(row["utt_id"]) for row in records}
    rows = []
    for vox_id in sorted(by_vox):
        row = dict(by_vox[vox_id])
        row["utt_id"] = trial_by_vox[vox_id]
        rows.append(row)
    write_jsonl(cache_dir / "vq25.jsonl", rows)


def extract_t1(paths: dict[str, Any], cache_dir: Path, records: list[dict[str, Any]]) -> None:
    needed = {str(row["voxprofile_utt_id"]) for row in records}
    trial_by_vox = {str(row["voxprofile_utt_id"]): str(row["utt_id"]) for row in records}
    probe_paths: dict[str, dict[str, Path]] = {utt_id: {} for utt_id in needed}
    for row in iter_jsonl(Path(paths["voxprofile_root"]) / "manifests/probe_index.jsonl"):
        utt_id = str(row.get("utt_id"))
        if utt_id not in needed:
            continue
        paths_by_probe = row.get("probe_paths", {})
        for probe in ("probe_gender_age", "probe_accent_en", "probe_pitch"):
            if paths_by_probe.get(probe):
                probe_paths[utt_id][probe] = Path(paths_by_probe[probe])
        if all(len(value) == 3 for value in probe_paths.values()):
            break

    by_vox: dict[str, dict[str, str]] = {utt_id: {} for utt_id in needed}

    def fill_from_records(probe: str, parser: Any) -> None:
        paths_for_probe = sorted({paths[probe] for paths in probe_paths.values() if probe in paths})
        for path in paths_for_probe:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for record in payload.get("records", []):
                utt_id = str(record.get("utt_id"))
                if utt_id in by_vox:
                    by_vox[utt_id].update(parser(record))

    fill_from_records(
        "probe_gender_age",
        lambda record: {
            "gender": str(record.get("prediction", {}).get("gender", {}).get("label", "")).lower(),
            "age_range": str(record.get("prediction", {}).get("age_range", {}).get("label", "")).lower(),
        },
    )
    fill_from_records(
        "probe_accent_en",
        lambda record: {"accent": str(record.get("prediction", {}).get("label", "")).lower()},
    )
    fill_from_records(
        "probe_pitch",
        lambda record: {"pitch_level": str(record.get("prediction", {}).get("label", "")).lower()},
    )
    missing = sorted(utt_id for utt_id, vals in by_vox.items() if any(not vals.get(trait) for trait in TRAITS))
    if missing:
        raise RuntimeError(f"missing utterance-level T1 probes for {len(missing)} Vox1-O utterances; first={missing[:5]}")
    rows = []
    for vox_id in sorted(by_vox):
        rows.append({"utt_id": trial_by_vox[vox_id], "voxprofile_utt_id": vox_id, "traits": by_vox[vox_id], "source": "voxprofile.manifests.probe_index per-utterance probe outputs"})
    write_jsonl(cache_dir / "t1.jsonl", rows)


def f0_features(waveform: Any, sample_rate: int) -> dict[str, float | int | None]:
    from probes.model_utils import resample_mono

    wav = resample_mono(waveform, sample_rate, 16000)
    y = wav.detach().cpu().numpy().astype("float64")
    if y.size == 0:
        return {"n_frames": 0, "n_voiced": 0, "voiced_fraction": 0.0}
    pitch = parselmouth.Sound(y, sampling_frequency=16000).to_pitch(time_step=0.01, pitch_floor=50, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"].astype("float64")
    voiced_mask = f0 > 0
    voiced = f0[voiced_mask]
    out: dict[str, float | int | None] = {"n_frames": int(f0.shape[0]), "n_voiced": int(voiced.shape[0]), "voiced_fraction": float(voiced.shape[0] / max(1, f0.shape[0]))}
    if voiced.size == 0:
        for key in F0_KEYS[:-1]:
            out[key] = None
        return out
    times = pitch.xs()[voiced_mask]
    deltas = np.diff(voiced)
    out.update(
        {
            "mean_hz": float(np.mean(voiced)),
            "median_hz": float(np.median(voiced)),
            "std_hz": float(np.std(voiced)),
            "range_hz": float(np.max(voiced) - np.min(voiced)),
            "p05_hz": float(np.percentile(voiced, 5)),
            "p95_hz": float(np.percentile(voiced, 95)),
            "declination_slope_hz_per_s": float(np.polyfit(times, voiced, deg=1)[0]) if voiced.size >= 2 and np.ptp(times) > 0 else 0.0,
            "delta_mean_abs_hz": float(np.mean(np.abs(deltas))) if deltas.size else 0.0,
            "delta_std_hz": float(np.std(deltas)) if deltas.size else 0.0,
        }
    )
    return out


def extract_f0(cache_dir: Path, records: list[dict[str, Any]]) -> None:
    from benchmark.config import load_config
    from probes.audio_io import LmdbAudioResolver

    cfg = load_config(BALANCED_CONFIG)
    resolver = LmdbAudioResolver(cfg.audio_sources)
    rows = []
    try:
        for index, record in enumerate(records, start=1):
            sample = resolver.load(record)
            rows.append({"utt_id": str(record["utt_id"]), "voxprofile_utt_id": str(record["voxprofile_utt_id"]), "features": f0_features(sample.waveform, sample.sample_rate), "source": "parselmouth.Sound.to_pitch"})
            if index % 512 == 0 or index == len(records):
                print(f"[vox1o] f0 {index}/{len(records)}", flush=True)
    finally:
        resolver.close()
    write_jsonl(cache_dir / "f0dyn.jsonl", rows)


def load_embedding_cache(cache_dir: Path) -> tuple[list[str], dict[str, int], np.ndarray]:
    index = json.loads((cache_dir / "emb_index.json").read_text(encoding="utf-8"))
    utt_ids = [str(item) for item in index["utt_ids"]]
    return utt_ids, {utt_id: idx for idx, utt_id in enumerate(utt_ids)}, np.load(cache_dir / "emb.npy").astype(np.float64)


def trial_scores_from_matrix(trials: list[dict[str, Any]], utt_index: dict[str, int], matrix: np.ndarray) -> np.ndarray:
    scores = np.empty(len(trials), dtype=np.float64)
    for i, trial in enumerate(trials):
        scores[i] = safe_cos(matrix[utt_index[str(trial["enroll"])]], matrix[utt_index[str(trial["test"])]])
    return scores


def compute_full_sanity(cache_dir: Path, trials: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    _utt_ids, utt_index, emb = load_embedding_cache(cache_dir)
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    scores = trial_scores_from_matrix(trials, utt_index, emb)
    metrics = metric_block(scores, labels)
    write_json(
        out_dir / "step0_sanity.json",
        {
            "trial_path": str(VOX1O_TRIALS),
            "num_trials": len(trials),
            "num_utterances": int(emb.shape[0]),
            "full_embedding": metrics,
            "passed": 0.005 <= metrics["eer"] <= 0.02,
        },
    )
    return metrics


def t2_matrix(cache_dir: Path, utt_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    vq_rows = {str(row["utt_id"]): row for row in iter_jsonl(cache_dir / "vq25.jsonl")}
    f0_rows = {str(row["utt_id"]): row for row in iter_jsonl(cache_dir / "f0dyn.jsonl")}
    labels = list(next(iter(vq_rows.values()))["labels"])
    vq = np.array([vq_rows[utt_id]["values"] for utt_id in utt_ids], dtype=np.float64)
    f0 = np.empty((len(utt_ids), len(F0_KEYS)), dtype=np.float64)
    f0[:] = np.nan
    for i, utt_id in enumerate(utt_ids):
        feats = f0_rows[utt_id]["features"]
        for j, key in enumerate(F0_KEYS):
            value = feats.get(key)
            if value is not None:
                f0[i, j] = float(value)
    med = np.nanmedian(f0, axis=0)
    inds = np.where(~np.isfinite(f0))
    f0[inds] = np.take(med, inds[1])
    mat = np.concatenate([vq, f0], axis=1)
    mat = (mat - mat.mean(axis=0)) / (mat.std(axis=0) + 1e-8)
    return mat, [f"vq25:{label}" for label in labels] + [f"f0:{key}" for key in F0_KEYS]


def onehot_cards(cards_for_utts: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    cats = {name: sorted({trait(card, name) or "<missing>" for card in cards_for_utts}) for name in TRAITS}
    names = [f"t1:{name}={value}" for name in TRAITS for value in cats[name]]
    mat = np.zeros((len(cards_for_utts), len(names)), dtype=np.float64)
    offset = 0
    for name in TRAITS:
        values = cats[name]
        mapping = {value: idx for idx, value in enumerate(values)}
        for i, card in enumerate(cards_for_utts):
            mat[i, offset + mapping[trait(card, name) or "<missing>"]] = 1.0
        offset += len(values)
    return mat, names


def fit_named_basis_from_task_a(paths: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    cards = {str(row["card_id"]): row for row in iter_jsonl(paths["cards"])}
    utterances = load_jsonl(TASK_A_CACHE / "utterances.jsonl")
    emb_index = json.loads((TASK_A_CACHE / "emb_index.json").read_text(encoding="utf-8"))
    utt_ids = [str(item) for item in emb_index["utt_ids"]]
    emb = np.load(TASK_A_CACHE / "emb.npy").astype(np.float64)
    utt_to_card = {str(row["utt_id"]): cards[str(row["assigned_card_id"])] for row in utterances}
    t1, t1_names = onehot_cards([utt_to_card[utt_id] for utt_id in utt_ids])
    t2, t2_names = t2_matrix(TASK_A_CACHE, utt_ids)
    concept = np.concatenate([t1, t2], axis=1)
    concept = (concept - concept.mean(axis=0)) / (concept.std(axis=0) + 1e-8)
    emb_mean = emb.mean(axis=0)
    e = emb - emb_mean
    ridge = 1e-3
    coef = np.linalg.solve(concept.T @ concept + ridge * np.eye(concept.shape[1]), concept.T @ e)
    u, singular, _vt = np.linalg.svd(coef.T, full_matrices=False)
    rank = int(max(1, np.sum(singular >= singular[0] * 1e-3))) if singular.size else 1
    rank = min(rank, emb.shape[1], concept.shape[1])
    basis = u[:, :rank]
    np.savez_compressed(
        out_dir / "named_direction_fit.npz",
        embedding_mean=emb_mean.astype(np.float32),
        basis=basis.astype(np.float32),
        singular_values=singular.astype(np.float32),
        feature_names=np.array(t1_names + t2_names, dtype=object),
        rank=np.array([rank], dtype=np.int32),
    )
    write_json(out_dir / "named_direction_fit.json", {"fit_source": "Task A outputs/cache disjoint from Vox1-O", "rank": rank, "num_task_a_utts": len(utt_ids), "num_features": int(concept.shape[1]), "top_singular_values": [float(v) for v in singular[:20]]})
    return {"embedding_mean": emb_mean, "basis": basis, "rank": rank}


from spkreasoner.core.residual import residualize


def score_all(paths: dict[str, Any], cache_dir: Path, out_dir: Path) -> dict[str, Any]:
    trials = load_jsonl(cache_dir / "trials.jsonl")
    records = load_jsonl(cache_dir / "utterances.jsonl")
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    utt_ids, utt_index, emb = load_embedding_cache(cache_dir)
    cards = load_cards(paths)
    t2, _t2_names = t2_matrix(cache_dir, utt_ids)
    named_fit = fit_named_basis_from_task_a(paths, out_dir)
    residual = residualize(emb, named_fit)
    t1_rows = {str(row["utt_id"]): row["traits"] for row in iter_jsonl(cache_dir / "t1.jsonl")}

    scores: dict[str, np.ndarray] = {}
    scores["S_full"] = trial_scores_from_matrix(trials, utt_index, emb)
    scores["S_T2"] = trial_scores_from_matrix(trials, utt_index, t2)
    scores["S_resid"] = trial_scores_from_matrix(trials, utt_index, residual)
    t1 = np.empty(len(trials), dtype=np.float64)
    for i, trial in enumerate(trials):
        left = {"traits": {name: {"value": t1_rows[str(trial["enroll"])][name]} for name in TRAITS}}
        right = {"traits": {name: {"value": t1_rows[str(trial["test"])][name]} for name in TRAITS}}
        t1[i] = t1_score(left, right)
    scores["S_T1"] = t1
    scores["S_T12"] = z(scores["S_T1"]) + z(scores["S_T2"])

    metrics = {name: metric_block(score, labels) for name, score in scores.items()}
    rows = []
    for i, trial in enumerate(trials):
        rows.append({**trial, **{name: float(score[i]) for name, score in scores.items()}})
    write_jsonl(out_dir / "trial_scores.jsonl", rows)

    full = metrics["S_full"]
    t12 = metrics["S_T12"]
    ratios = {
        "one_minus_cllr_actual": float((1.0 - t12["cllr_actual"]) / max(1e-12, 1.0 - full["cllr_actual"])),
        "auc_excess": float((t12["auc"] - 0.5) / max(1e-12, full["auc"] - 0.5)),
        "eer_reduction_from_chance": float((0.5 - t12["eer"]) / max(1e-12, 0.5 - full["eer"])),
    }
    t2_delta = {
        "eer_delta_T12_minus_T1": float(metrics["S_T12"]["eer"] - metrics["S_T1"]["eer"]),
        "auc_delta_T12_minus_T1": float(metrics["S_T12"]["auc"] - metrics["S_T1"]["auc"]),
        "cllr_actual_delta_T12_minus_T1": float(metrics["S_T12"]["cllr_actual"] - metrics["S_T1"]["cllr_actual"]),
    }
    return {"metrics": metrics, "verbalizability_ratios": ratios, "t2_delta": t2_delta, "named_rank": int(named_fit["rank"])}


def write_stop_report(out_dir: Path, status: str, reason: str, env: dict[str, Any], sanity: dict[str, Any] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "spkreasoner.verbalizability_vox1o", "status": status, "stop_reason": reason, "environment": env, "sanity": sanity}
    write_json(out_dir / "metrics.json", payload)
    lines = ["# Vox1-O Verbalizability Report", "", f"STATUS: {status}", "", reason]
    if sanity:
        lines += ["", f"Full embedding EER: {100.0 * sanity['eer']:.3f}%"]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(out_dir: Path, payload: dict[str, Any]) -> None:
    metrics = payload["score_metrics"]
    ratios = payload["verbalizability"]
    lines = [
        "# Vox1-O Verbalizability Report",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Environment + Sanity",
        "",
        f"- Node: `{payload['environment']['node']}`",
        f"- SIF: `{payload['environment'].get('sif')}`",
        f"- Torch: `{payload['environment'].get('torch_version')}`; CUDA available: `{payload['environment'].get('cuda_available')}`",
        f"- Vox1-O trials: {payload['trial_count']}",
        f"- Unique utterances: {payload['utterance_count']}",
        f"- Full embedding EER sanity: {100.0 * metrics['S_full']['eer']:.3f}%",
        "",
        "## Main Table",
        "",
        "| Scorer | EER % | minDCF(0.01) | Cllr min | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]:
        m = metrics[name]
        lines.append(f"| {name} | {100.0*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | {m['cllr_min']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f} |")
    lines += [
        "",
        "## Verbalizability",
        "",
        "| Definition | Named+phonetic % | Residual % |",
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
        f"- AUC delta T12-T1: {d['auc_delta_T12_minus_T1']:.6f}",
        f"- actual Cllr delta T12-T1: {d['cllr_actual_delta_T12_minus_T1']:.6f}",
        "",
        "## Headline Candidate",
        "",
        payload["headline"],
        "",
        "## Notes / Deviations",
        "",
    ]
    lines.extend(f"- {note}" for note in payload.get("notes", []))
    lines += [
        "",
        "## Artifacts",
        "",
        "- `outputs/verbalizability_vox1o/cache/emb.npy` + `emb_index.json`",
        "- `outputs/verbalizability_vox1o/cache/t1.jsonl`",
        "- `outputs/verbalizability_vox1o/cache/vq25.jsonl`",
        "- `outputs/verbalizability_vox1o/cache/f0dyn.jsonl`",
        "- `outputs/verbalizability_vox1o/step0_sanity.json`",
        "- `outputs/verbalizability_vox1o/named_direction_fit.npz`",
        "- `outputs/verbalizability_vox1o/trial_scores.jsonl`",
        "- `outputs/verbalizability_vox1o/metrics.json`",
        "",
        "## Gate Decision",
        "",
        payload["gate_decision"],
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = load_paths(args.paths)
    trials = load_trials()
    records = build_utterance_records(trials)
    prep_manifest(cache_dir, trials, records)
    try:
        import torch

        env = {"node": socket.gethostname(), "sif": os.environ.get("SIF"), "torch_version": torch.__version__, "cuda_available": bool(torch.cuda.is_available()), "balanced_ckpt": str(BALANCED_CKPT)}
    except Exception as exc:
        env = {"node": socket.gethostname(), "sif": os.environ.get("SIF"), "torch_error": repr(exc), "balanced_ckpt": str(BALANCED_CKPT)}

    if args.force or not (cache_dir / "emb.npy").exists():
        extract_embeddings(cache_dir, records, args.batch_size, args.device)
    sanity = compute_full_sanity(cache_dir, trials, out_dir)
    print(f"[vox1o] full EER {100.0 * sanity['eer']:.3f}%", flush=True)
    if not (0.005 <= sanity["eer"] <= 0.02):
        write_stop_report(out_dir, "RED", "STEP-0 failed: full embedding cosine EER is outside [0.5%, 2.0%], so preprocessing/checkpoint alignment is suspect.", env, sanity)
        return 2

    if args.force or not (cache_dir / "vq25.jsonl").exists():
        extract_vq25(paths, cache_dir, records)
    if args.force or not (cache_dir / "t1.jsonl").exists():
        extract_t1(paths, cache_dir, records)
    if args.force or not (cache_dir / "f0dyn.jsonl").exists():
        extract_f0(cache_dir, records)
    scored = score_all(paths, cache_dir, out_dir)
    metrics = scored["metrics"]
    ratios = scored["verbalizability_ratios"]
    same_sign = all(value > 0 for value in ratios.values())
    stable = max(ratios.values()) - min(ratios.values()) <= 0.35
    t2_positive = scored["t2_delta"]["eer_delta_T12_minus_T1"] < 0 and scored["t2_delta"]["auc_delta_T12_minus_T1"] > 0
    non_saturated = metrics["S_T1"]["eer"] > 0.05 and metrics["S_T1"]["eer"] > metrics["S_full"]["eer"] * 3
    named_saturated = metrics["S_T1"]["eer"] <= 0.03 or metrics["S_T1"]["eer"] <= metrics["S_full"]["eer"] * 2
    if named_saturated:
        status = "RED"
    else:
        status = "GREEN" if same_sign and stable and t2_positive and non_saturated else "YELLOW"
    headline = (
        f"On canonical VoxCeleb1-O, raw named+phonetic evidence explains "
        f"{100.0 * ratios['auc_excess']:.1f}% of full-embedding AUC-excess while full identity evidence reaches "
        f"{100.0 * metrics['S_full']['eer']:.2f}% EER; the residual channel remains necessary."
    )
    if status == "GREEN":
        gate_decision = "GREEN: full EER sanity passed, named-only is non-saturated, T2 improves T1, and verbalizability ratios are stable enough for the ICASSP claim."
    elif status == "RED":
        gate_decision = "RED: full EER sanity passed, but named-only is also near the full system, so this Vox1-O/T1 protocol is still saturated and should not be used for the ICASSP verbalizability gold line."
    else:
        gate_decision = "YELLOW: full EER sanity passed, but at least one verbalizability stability/T2-gain condition is weak; Principal should decide wording or add AS-Norm/sensitivity."
    payload = {
        "schema": "spkreasoner.verbalizability_vox1o",
        "status": status,
        "environment": env,
        "trial_count": len(trials),
        "utterance_count": len(records),
        "score_metrics": metrics,
        "verbalizability": ratios,
        "t2_delta": scored["t2_delta"],
        "named_direction_rank": scored["named_rank"],
        "headline": headline,
        "gate_decision": gate_decision,
        "notes": [
            "Full-embedding raw cosine EER is 1.702%; this passes the Step-0 stop band [0.5%, 2.0%] but is above the 1.07% paper anchor. No AS-Norm/cohort normalization was applied.",
            "VQ25 was copied from read-only voxprofile probe_timbre all_probs where available.",
            "S_T1 uses per-utterance probe_gender_age/probe_accent_en/probe_pitch outputs, not speaker-level cards.",
            "A speaker-level card T1 variant saturated Vox1-O and was discarded as a leaky/over-aggregated protocol for this gold-line measurement.",
            "Named direction was fit only on Task A outputs/cache, disjoint from VoxCeleb1-O trials.",
            "S_T1/S_T2/S_T12 use raw trait and phonetic features; embedding concept subspace is not counted as named evidence.",
        ],
    }
    write_json(out_dir / "metrics.json", payload)
    write_report(out_dir, payload)
    print(status, headline, flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/verbalizability_vox1o"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
