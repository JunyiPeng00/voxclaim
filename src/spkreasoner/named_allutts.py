from __future__ import annotations

import argparse
import io
import json
import math
import os
import socket
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

try:
    import lmdb
except ImportError:  # optional archive backend; required only for live LMDB shard reads
    lmdb = None  # type: ignore[assignment]
import numpy as np
try:
    import soundfile as sf
except ImportError:  # optional audio decoder
    sf = None  # type: ignore[assignment]
import torch

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .ltf_ltas import LTF_KEYS, availability_summary, ltf_ltas_features, raw_feature_matrix
from .pitch_f0_fix import (
    PITCH_LABELS,
    add_voxprofile_to_path,
    configure_pitch_runtime,
    label_distribution,
    robust_crepe_f0_features,
)
from .vox1o_asnorm import asnorm_from_side_scores
from .vox1o_k10_full_ladder import (
    TOP_N,
    cosine_sides,
    load_f0_rows,
    load_t1,
    load_vq_rows,
    raw_t2_matrix,
    score_from_matrix,
    speaker_mean_matrix,
    t1_side_scores,
    t1_trial_scores,
)
from .vox1o_verbalizability import F0_KEYS, TRAITS, metric_block


ROOT = Path(__file__).resolve().parents[2]
W2V_ALLUTTS_DIR = ROOT / "outputs/verbalizability_w2vbert/allutts"
OUT_DIR = W2V_ALLUTTS_DIR / "named_cohort_allutts"
CACHE_DIR = OUT_DIR / "cache"
VOXPROFILE_ROOT = Path("/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile")
VOX2_LMDB = Path("/scratch/project_465002055/junyi/data/lmdb/wespeaker_vox2_dev.lmdb")
VOX2_LMDB_KEY_ROOT = "/scratch/project_465000885/oplchot/tmp/raw_data/voxceleb2_wav/dev/aac"
PRE_VOX2_SCP = ROOT / "third_party/w2vbert_sv/mhfa_W2VB_ft_v5/embeddings/vox2_dev/xvector.scp"
ALLUTTS_COHORT_NPZ = W2V_ALLUTTS_DIR / "cache/voxceleb2_allutts_w2vbert_cohort.npz"
PITCHFIX_DIR = ROOT / "outputs/verbalizability_vox1o_pitchfix"
A5_DIR = ROOT / "outputs/verbalizability_vox1o"
LTF_DIR = ROOT / "outputs/verbalizability_vox1o_ltf_ltas"
K10_LTF_METRICS = LTF_DIR / "metrics_full_ladder.json"
NUM_TASKS_DEFAULT = 64


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def write_json_np(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=json_default) + "\n", encoding="utf-8")
    tmp.replace(path)


def short_speaker_id(speaker: str) -> str:
    text = str(speaker)
    return text.split("/", 1)[1] if text.startswith("voxceleb2/") else text


def full_speaker_id(speaker: str) -> str:
    text = str(speaker)
    return text if text.startswith("voxceleb2/") else f"voxceleb2/{text}"


def scp_key_to_utt_id(key: str) -> str:
    text = str(key).strip()
    if text.endswith(".wav"):
        text = text[:-4]
    return text if text.startswith("voxceleb2/") else f"voxceleb2/{text}"


def utt_id_to_scp_key(utt_id: str) -> str:
    text = str(utt_id)
    if text.startswith("voxceleb2/"):
        text = text[len("voxceleb2/") :]
    return text if text.endswith(".wav") else f"{text}.wav"


def _strip_audio_suffix(text: str) -> str:
    for suffix in (".wav", ".flac", ".m4a", ".mp3"):
        if text.endswith(suffix):
            return text[: -len(suffix)]
    return text


def lmdb_key_to_record_key(key: str, speaker_set: set[str]) -> tuple[str, str] | None:
    text = str(key).strip()
    if not text or "/" not in text:
        return None
    parts = [part for part in text.split("/") if part]
    start = None
    for idx, part in enumerate(parts):
        if part in speaker_set:
            start = idx
            break
    if start is None:
        return None
    rel = "/".join(parts[start:])
    rel_no_ext = _strip_audio_suffix(rel)
    rel_parts = rel_no_ext.split("/")
    if len(rel_parts) < 3:
        return None
    speaker = rel_parts[0]
    if speaker not in speaker_set:
        return None
    return speaker, rel_no_ext


def load_allutts_speaker_ids() -> list[str]:
    payload = np.load(ALLUTTS_COHORT_NPZ, allow_pickle=True)
    return [short_speaker_id(str(item)) for item in payload["speaker_ids"].tolist()]


def shard_dir(out_dir: Path, task_id: int) -> Path:
    return out_dir / "cache" / f"shard{task_id}"


def all_records_path(out_dir: Path = OUT_DIR) -> Path:
    return out_dir / "cache/voxceleb2_allutts_named_records.jsonl"


def manifest_summary_path(out_dir: Path = OUT_DIR) -> Path:
    return out_dir / "cache/manifest_summary.json"


def compact_probe_paths(paths_by_probe: dict[str, Any]) -> dict[str, str]:
    keep = {}
    for probe in ("probe_gender_age", "probe_accent_en", "probe_timbre", "probe_pitch_multitool"):
        value = paths_by_probe.get(probe)
        if value:
            keep[probe] = str(value)
    return keep


def build_manifest(out_dir: Path = OUT_DIR, num_tasks: int = NUM_TASKS_DEFAULT) -> dict[str, Any]:
    if not ALLUTTS_COHORT_NPZ.exists():
        raise FileNotFoundError(f"missing all-utts cohort npz: {ALLUTTS_COHORT_NPZ}")
    if not VOX2_LMDB.exists():
        raise FileNotFoundError(f"missing Vox2-dev LMDB: {VOX2_LMDB}")

    out_cache = out_dir / "cache"
    out_cache.mkdir(parents=True, exist_ok=True)
    speaker_ids = load_allutts_speaker_ids()
    speaker_set = set(speaker_ids)
    print(f"[named-allutts-manifest] cohort speakers={len(speaker_ids)}", flush=True)

    records: dict[str, dict[str, Any]] = {}
    speaker_counts: Counter[str] = Counter()
    lmdb_keys_scanned = 0
    duplicate_utt_ids = 0
    print(f"[named-allutts-manifest] open LMDB {VOX2_LMDB}", flush=True)
    env = lmdb.open(str(VOX2_LMDB), readonly=True, lock=False, readahead=False, max_readers=2048, meminit=False)
    try:
        with env.begin(buffers=True) as txn:
            cursor = txn.cursor()
            for speaker_idx, speaker_prefix in enumerate(sorted(speaker_ids), start=1):
                prefix = f"{VOX2_LMDB_KEY_ROOT}/{speaker_prefix}/".encode("utf-8")
                if cursor.set_range(prefix):
                    for raw_key in cursor.iternext(keys=True, values=False):
                        key_bytes = bytes(raw_key)
                        if not key_bytes.startswith(prefix):
                            break
                        lmdb_keys_scanned += 1
                        key = key_bytes.decode("utf-8", "replace")
                        parsed = lmdb_key_to_record_key(key, speaker_set)
                        if parsed is None:
                            continue
                        speaker, rel_no_ext = parsed
                        utt_id = f"voxceleb2/{rel_no_ext}"
                        if utt_id in records:
                            duplicate_utt_ids += 1
                            continue
                        record = {
                            "utt_id": utt_id,
                            "voxprofile_utt_id": utt_id,
                            "speaker_id": full_speaker_id(speaker),
                            "speaker_short_id": speaker,
                            "corpus": "voxceleb2",
                            "lmdb_path": str(VOX2_LMDB),
                            "lmdb_key": key,
                            "sample_rate": 16000,
                            "language_prior": "en",
                        }
                        records[utt_id] = record
                        speaker_counts[speaker] += 1
                if speaker_idx % 500 == 0 or speaker_idx == len(speaker_ids):
                    print(
                        f"[named-allutts-manifest] LMDB speaker prefixes {speaker_idx}/{len(speaker_ids)} "
                        f"records={len(records)} keys={lmdb_keys_scanned}",
                        flush=True,
                    )
    finally:
        env.close()
    if not records:
        raise RuntimeError(f"no cohort speaker utterances found in LMDB: {VOX2_LMDB}")
    missing_speakers = sorted(speaker for speaker in speaker_ids if speaker_counts[speaker] == 0)
    if missing_speakers:
        print(
            f"[named-allutts-manifest] WARNING: LMDB has no utterances for "
            f"{len(missing_speakers)} cohort speakers; first={missing_speakers[:5]}",
            flush=True,
        )

    if PRE_VOX2_SCP.exists():
        scp_seen = 0
        with PRE_VOX2_SCP.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                key = line.split(maxsplit=1)[0]
                if scp_key_to_utt_id(key) in records:
                    scp_seen += 1
    else:
        scp_seen = 0

    raw_path = VOXPROFILE_ROOT / "manifests/raw_utterances.jsonl"
    raw_seen = 0
    if raw_path.exists():
        print(f"[named-allutts-manifest] scan raw manifest {raw_path}", flush=True)
        for row in iter_jsonl(raw_path):
            utt_id = str(row.get("utt_id") or "")
            record = records.get(utt_id)
            if record is None:
                continue
            raw_seen += 1
            for key in ("wav_path", "duration_sec", "sample_rate", "language_prior"):
                if row.get(key) is not None:
                    record[key] = row[key]

    probe_index = VOXPROFILE_ROOT / "manifests/probe_index.jsonl"
    probe_seen = 0
    if probe_index.exists():
        print(f"[named-allutts-manifest] scan probe index {probe_index}", flush=True)
        for row in iter_jsonl(probe_index):
            utt_id = str(row.get("utt_id") or "")
            record = records.get(utt_id)
            if record is None:
                continue
            record["probe_paths"] = compact_probe_paths(row.get("probe_paths", {}))
            probe_seen += 1

    missing_probe = sorted(utt_id for utt_id, row in records.items() if not row.get("probe_paths"))
    missing_raw = sorted(utt_id for utt_id, row in records.items() if not row.get("wav_path"))
    if missing_probe:
        raise RuntimeError(f"missing compact probe_index rows for {len(missing_probe)} all-utts records; first={missing_probe[:5]}")

    ordered_records = [records[utt_id] for utt_id in sorted(records)]
    print(f"[named-allutts-manifest] write records rows={len(ordered_records)}", flush=True)
    write_jsonl(all_records_path(out_dir), ordered_records)
    for task_id in range(num_tasks):
        rows = [row for idx, row in enumerate(ordered_records) if idx % num_tasks == task_id]
        write_jsonl(shard_dir(out_dir, task_id) / "records.jsonl", rows)
    static_summary = materialize_static_shards(ordered_records, out_dir, num_tasks)

    counts = np.asarray([speaker_counts[speaker] for speaker in speaker_ids], dtype=np.int64)
    summary = {
        "schema": "spkreasoner.named_allutts.manifest.v1",
        "status": "GREEN",
        "speaker_count": len(speaker_ids),
        "speaker_count_with_lmdb": int(sum(1 for speaker in speaker_ids if speaker_counts[speaker] > 0)),
        "missing_lmdb_speaker_count": len(missing_speakers),
        "missing_lmdb_speakers": missing_speakers,
        "utterance_count": len(ordered_records),
        "num_tasks": int(num_tasks),
        "raw_rows_matched": int(raw_seen),
        "probe_rows_matched": int(probe_seen),
        "missing_raw_wav_path": len(missing_raw),
        "missing_raw_wav_path_first": missing_raw[:5],
        "mean_utterances_per_speaker": float(np.mean(counts)),
        "median_utterances_per_speaker": float(np.median(counts)),
        "min_utterances_per_speaker": int(np.min(counts)),
        "max_utterances_per_speaker": int(np.max(counts)),
        "manifest_source": "lmdb_keys",
        "lmdb_keys_scanned": int(lmdb_keys_scanned),
        "lmdb_key_root": VOX2_LMDB_KEY_ROOT,
        "duplicate_lmdb_utt_ids": int(duplicate_utt_ids),
        "lmdb": str(VOX2_LMDB),
        "scp_reference": str(PRE_VOX2_SCP),
        "scp_rows_matched_lmdb_records": int(scp_seen),
        "cohort_npz": str(ALLUTTS_COHORT_NPZ),
        "static_features": static_summary,
    }
    write_json_np(manifest_summary_path(out_dir), summary)
    return summary


def _read_records_payload(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", payload if isinstance(payload, list) else [])
    if not isinstance(rows, list):
        raise ValueError(f"{path} does not contain a records list")
    return [row for row in rows if isinstance(row, dict)]


def _prediction_for_needed(path: Path, needed: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for row in _read_records_payload(path):
        utt_id = str(row.get("utt_id") or "")
        if utt_id in needed:
            found[utt_id] = row
    return found


def _load_probe_rows(records: list[dict[str, Any]], probe_name: str) -> dict[str, dict[str, Any]]:
    by_path: dict[Path, set[str]] = defaultdict(set)
    for record in records:
        path = (record.get("probe_paths") or {}).get(probe_name)
        if path:
            by_path[Path(path)].add(str(record["voxprofile_utt_id"]))
    out: dict[str, dict[str, Any]] = {}
    for path, needed in sorted(by_path.items(), key=lambda item: str(item[0])):
        if not path.exists():
            raise FileNotFoundError(f"missing {probe_name} probe file: {path}")
        out.update(_prediction_for_needed(path, needed))
    return out


def load_static_named_rows(records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]]]:
    add_voxprofile_to_path()
    from probes.probe_timbre import VOICE_QUALITY_LABELS

    gender_age = _load_probe_rows(records, "probe_gender_age")
    accent = _load_probe_rows(records, "probe_accent_en")
    timbre = _load_probe_rows(records, "probe_timbre")
    labels = list(VOICE_QUALITY_LABELS)

    traits: dict[str, dict[str, str]] = {}
    vq: dict[str, dict[str, Any]] = {}
    for record in records:
        utt_id = str(record["utt_id"])
        vox_id = str(record["voxprofile_utt_id"])
        ga_pred = gender_age.get(vox_id, {}).get("prediction", {})
        accent_pred = accent.get(vox_id, {}).get("prediction", {})
        timbre_pred = timbre.get(vox_id, {}).get("prediction", {})
        probs = timbre_pred.get("all_probs", {})
        row_traits = {
            "gender": str(ga_pred.get("gender", {}).get("label", "")).lower(),
            "age_range": str(ga_pred.get("age_range", {}).get("label", "")).lower(),
            "accent": str(accent_pred.get("label", "")).lower(),
            "pitch_level": "",
        }
        missing_traits = [name for name, value in row_traits.items() if name != "pitch_level" and not value]
        if missing_traits:
            raise RuntimeError(f"missing T1 static traits for {utt_id}: {missing_traits}")
        if not all(label in probs for label in labels):
            raise RuntimeError(f"missing VQ25 all_probs for {utt_id}")
        traits[utt_id] = row_traits
        vq[utt_id] = {
            "utt_id": utt_id,
            "voxprofile_utt_id": vox_id,
            "labels": labels,
            "values": [float(probs[label]) for label in labels],
            "source": "voxprofile.outputs.probes.probe_timbre.records.prediction.all_probs",
            "probe_path": str((record.get("probe_paths") or {}).get("probe_timbre", "")),
        }
    return traits, vq


def materialize_static_shards(records: list[dict[str, Any]], out_dir: Path = OUT_DIR, num_tasks: int = NUM_TASKS_DEFAULT) -> dict[str, Any]:
    started = time.time()
    add_voxprofile_to_path()
    from probes.probe_timbre import VOICE_QUALITY_LABELS

    labels = list(VOICE_QUALITY_LABELS)
    needed = {str(row["utt_id"]) for row in records}
    utt_to_task = {str(row["utt_id"]): idx % num_tasks for idx, row in enumerate(records)}
    utt_to_vox = {str(row["utt_id"]): str(row["voxprofile_utt_id"]) for row in records}
    traits: dict[str, dict[str, str]] = {
        str(row["utt_id"]): {"gender": "", "age_range": "", "accent": "", "pitch_level": ""} for row in records
    }

    def unique_paths(probe: str) -> list[Path]:
        return sorted({Path((row.get("probe_paths") or {})[probe]) for row in records if (row.get("probe_paths") or {}).get(probe)})

    gender_paths = unique_paths("probe_gender_age")
    for path_idx, path in enumerate(gender_paths, start=1):
        for rec in _read_records_payload(path):
            utt_id = str(rec.get("utt_id") or "")
            if utt_id not in needed:
                continue
            pred = rec.get("prediction", {})
            traits[utt_id]["gender"] = str(pred.get("gender", {}).get("label", "")).lower()
            traits[utt_id]["age_range"] = str(pred.get("age_range", {}).get("label", "")).lower()
        if path_idx % 1000 == 0 or path_idx == len(gender_paths):
            print(f"[named-allutts-static] gender_age files {path_idx}/{len(gender_paths)}", flush=True)

    accent_paths = unique_paths("probe_accent_en")
    for path_idx, path in enumerate(accent_paths, start=1):
        for rec in _read_records_payload(path):
            utt_id = str(rec.get("utt_id") or "")
            if utt_id not in needed:
                continue
            traits[utt_id]["accent"] = str(rec.get("prediction", {}).get("label", "")).lower()
        if path_idx % 1000 == 0 or path_idx == len(accent_paths):
            print(f"[named-allutts-static] accent files {path_idx}/{len(accent_paths)}", flush=True)

    missing_traits = sorted(utt_id for utt_id, vals in traits.items() if any(not vals.get(name) for name in ("gender", "age_range", "accent")))
    if missing_traits:
        raise RuntimeError(f"bad static trait coverage missing={len(missing_traits)} first={missing_traits[:5]}")

    shard_counts: dict[str, int] = {}
    for task_id in range(num_tasks):
        rows = [row for idx, row in enumerate(records) if idx % num_tasks == task_id]
        sdir = shard_dir(out_dir, task_id)
        write_jsonl(
            sdir / "static_traits.jsonl",
            (
                {
                    "utt_id": str(row["utt_id"]),
                    "voxprofile_utt_id": str(row["voxprofile_utt_id"]),
                    "traits": traits[str(row["utt_id"])],
                    "source": "voxprofile probe_index gender/age/accent; pitch filled during canonical extraction",
                }
                for row in rows
            ),
        )
        shard_counts[str(task_id)] = len(rows)

    tmp_handles: dict[int, Any] = {}
    tmp_paths: dict[int, Path] = {}
    for task_id in range(num_tasks):
        out_path = shard_dir(out_dir, task_id) / "static_vq25.jsonl"
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_handles[task_id] = tmp_path.open("w", encoding="utf-8")
        tmp_paths[task_id] = tmp_path
    vq_seen: set[str] = set()
    timbre_paths = unique_paths("probe_timbre")
    try:
        for path_idx, path in enumerate(timbre_paths, start=1):
            for rec in _read_records_payload(path):
                utt_id = str(rec.get("utt_id") or "")
                if utt_id not in needed:
                    continue
                probs = (rec.get("prediction") or {}).get("all_probs", {})
                if not all(label in probs for label in labels):
                    raise RuntimeError(f"missing VQ25 all_probs for {utt_id}")
                row = {
                    "utt_id": utt_id,
                    "voxprofile_utt_id": utt_to_vox[utt_id],
                    "labels": labels,
                    "values": [float(probs[label]) for label in labels],
                    "source": "voxprofile.outputs.probes.probe_timbre.records.prediction.all_probs",
                    "probe_path": str(path),
                }
                append_jsonl(tmp_handles[utt_to_task[utt_id]], row)
                vq_seen.add(utt_id)
            if path_idx % 1000 == 0 or path_idx == len(timbre_paths):
                print(f"[named-allutts-static] timbre files {path_idx}/{len(timbre_paths)} seen={len(vq_seen)}", flush=True)
    finally:
        for handle in tmp_handles.values():
            handle.close()
    missing_vq = sorted(needed - vq_seen)
    if missing_vq:
        raise RuntimeError(f"bad static VQ coverage missing={len(missing_vq)} first={missing_vq[:5]}")
    for task_id, tmp_path in tmp_paths.items():
        tmp_path.replace(shard_dir(out_dir, task_id) / "static_vq25.jsonl")
    return {
        "schema": "spkreasoner.named_allutts.static_features.v1",
        "rows": len(records),
        "num_tasks": int(num_tasks),
        "shard_counts": shard_counts,
        "elapsed_sec": time.time() - started,
    }


def load_static_rows_from_shard(sdir: Path, pending: list[dict[str, Any]]) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]]] | None:
    traits_path = sdir / "static_traits.jsonl"
    vq_path = sdir / "static_vq25.jsonl"
    if not traits_path.exists() or not vq_path.exists():
        return None
    pending_ids = {str(row["utt_id"]) for row in pending}
    traits = {
        str(row["utt_id"]): {name: str(row["traits"].get(name, "")).lower() for name in TRAITS}
        for row in iter_jsonl(traits_path)
        if str(row.get("utt_id")) in pending_ids
    }
    vq = {str(row["utt_id"]): row for row in iter_jsonl(vq_path) if str(row.get("utt_id")) in pending_ids}
    missing_traits = sorted(pending_ids - set(traits))
    missing_vq = sorted(pending_ids - set(vq))
    if missing_traits or missing_vq:
        raise RuntimeError(
            f"static shard files are incomplete in {sdir}: traits_missing={len(missing_traits)} "
            f"vq_missing={len(missing_vq)} first_traits={missing_traits[:5]} first_vq={missing_vq[:5]}"
        )
    return traits, vq


class NamedAlluttsAudio:
    def __init__(self, lmdb_path: Path = VOX2_LMDB) -> None:
        self.lmdb_path = lmdb_path
        self.env = lmdb.open(str(lmdb_path), readonly=True, lock=False, readahead=False, max_readers=1, meminit=False)

    def close(self) -> None:
        self.env.close()

    def key_candidates(self, record: dict[str, Any]) -> list[str]:
        keys: list[str] = []
        for value in (
            record.get("wav_path"),
            record.get("lmdb_key"),
            utt_id_to_scp_key(str(record.get("utt_id", ""))),
            str(record.get("utt_id", "")),
            str(record.get("voxprofile_utt_id", "")),
        ):
            if not value:
                continue
            text = str(value)
            for candidate in (text, text[:-4] if text.endswith(".wav") else f"{text}.wav"):
                if candidate and candidate not in keys:
                    keys.append(candidate)
            if text.startswith("voxceleb2/"):
                short = text[len("voxceleb2/") :]
                for candidate in (short, short[:-4] if short.endswith(".wav") else f"{short}.wav"):
                    if candidate and candidate not in keys:
                        keys.append(candidate)
        return keys

    def load(self, record: dict[str, Any]) -> Any:
        with self.env.begin() as txn:
            for key in self.key_candidates(record):
                data = txn.get(key.encode("utf-8"))
                if data is None:
                    continue
                audio, sample_rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
                waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32).T.copy())
                if waveform.numel() == 0:
                    raise ValueError(f"decoded empty waveform for {record.get('utt_id')} key={key}")
                sample = type("AudioSample", (), {})()
                sample.manifest = record
                sample.waveform = waveform
                sample.sample_rate = int(sample_rate)
                sample.utt_id = str(record["utt_id"])
                sample.duration_sec = float(record.get("duration_sec") or (waveform.shape[-1] / max(1, int(sample_rate))))
                sample.lmdb_key_used = key
                return sample
        raise KeyError(f"audio not found for utt_id={record.get('utt_id')} in {self.lmdb_path}")


class NamedAlluttsWorker:
    def __init__(self, min_tools: int = 2) -> None:
        print("[named-allutts-worker] configure pitch runtime", flush=True)
        self.runtime = configure_pitch_runtime()
        add_voxprofile_to_path()
        print("[named-allutts-worker] import multitool pitch probe", flush=True)
        from probes.probe_pitch_multitool import MultiToolPitchProbe

        print("[named-allutts-worker] open LMDB", flush=True)
        self.audio = NamedAlluttsAudio()
        print("[named-allutts-worker] prepare multitool pitch probe", flush=True)
        self.pitch = MultiToolPitchProbe()
        self.pitch.prepare()
        print("[named-allutts-worker] ready", flush=True)
        self.min_tools = int(min_tools)

    def close(self) -> None:
        self.audio.close()

    def compute_audio_rows(self, record: dict[str, Any], base_traits: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        sample = self.audio.load(record)
        pred = self.pitch.predict_batch([sample])[0]
        pitch = dict(pred.prediction)
        valid_tools = int(pitch.get("n_tools_valid") or 0)
        if not pitch.get("label") or valid_tools < self.min_tools:
            raise RuntimeError(
                f"canonical pitch invalid for {record['utt_id']}: label={pitch.get('label')} "
                f"n_tools_valid={valid_tools} errors={pitch.get('tool_errors')}"
            )
        f0 = robust_crepe_f0_features(sample)
        y = sample.waveform.detach().cpu().float()
        if y.ndim == 2:
            y = y.mean(dim=0)
        ltf_features, ltf_availability = ltf_ltas_features(y.numpy(), int(sample.sample_rate))
        traits = dict(base_traits)
        traits["pitch_level"] = str(pitch.get("label") or "").lower()
        t1_row = {
            "utt_id": str(record["utt_id"]),
            "voxprofile_utt_id": str(record["voxprofile_utt_id"]),
            "traits": traits,
            "source": "gender/age+accent from probe_index; pitch_level canonical multitool pitch",
            "pitch_source": "voxprofile.MultiToolPitchProbe",
            "pitch": pitch,
            "pitch_confidence": float(pred.confidence),
        }
        f0_row = {
            "utt_id": str(record["utt_id"]),
            "voxprofile_utt_id": str(record["voxprofile_utt_id"]),
            "features": f0["features"],
            "source": f0["source"],
        }
        ltf_row = {
            "utt_id": str(record["utt_id"]),
            "voxprofile_utt_id": str(record["voxprofile_utt_id"]),
            "corpus": "voxceleb2",
            "speaker_id": str(record.get("speaker_id", "")),
            "features": {key: ltf_features.get(key) for key in LTF_KEYS},
            "availability": ltf_availability,
            "source": {"ltf": "parselmouth.Sound.to_formant_burg over voiced pitch frames"},
            "lmdb_key_used": str(getattr(sample, "lmdb_key_used", "")),
        }
        return t1_row, f0_row, ltf_row


def existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row.get("utt_id")) for row in iter_jsonl(path) if row.get("utt_id")}


def append_jsonl(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=json_default) + "\n")


def extract_shard(
    task_id: int,
    num_tasks: int = NUM_TASKS_DEFAULT,
    out_dir: Path = OUT_DIR,
    min_tools: int = 2,
    limit: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    if not (0 <= task_id < num_tasks):
        raise ValueError(f"task_id={task_id} must be in [0,{num_tasks})")
    sdir = shard_dir(out_dir, task_id)
    records_path = sdir / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"missing shard records: {records_path}; run build-manifest first")
    print(f"[named-allutts {task_id}/{num_tasks}] load shard records", flush=True)
    records = load_jsonl(records_path)
    if limit:
        records = records[: int(limit)]
    sdir.mkdir(parents=True, exist_ok=True)

    t1_path = sdir / "t1.jsonl"
    vq_path = sdir / "vq25.jsonl"
    f0_path = sdir / "f0dyn.jsonl"
    ltf_path = sdir / "ltf_ltas.jsonl"
    if force:
        for path in (t1_path, vq_path, f0_path, ltf_path):
            if path.exists():
                path.unlink()

    done = existing_ids(t1_path) & existing_ids(vq_path) & existing_ids(f0_path) & existing_ids(ltf_path)
    pending = [row for row in records if str(row["utt_id"]) not in done]
    print(f"[named-allutts {task_id}/{num_tasks}] records={len(records)} done={len(done)} pending={len(pending)}", flush=True)
    if pending:
        print(f"[named-allutts {task_id}/{num_tasks}] load static rows", flush=True)
        static_cached = load_static_rows_from_shard(sdir, pending)
        static_traits, static_vq = static_cached if static_cached is not None else load_static_named_rows(pending)
        print(f"[named-allutts {task_id}/{num_tasks}] static rows ready", flush=True)
    else:
        static_traits, static_vq = {}, {}

    started = time.time()
    print(f"[named-allutts {task_id}/{num_tasks}] initialize worker", flush=True)
    worker = NamedAlluttsWorker(min_tools=min_tools) if pending else None
    print(f"[named-allutts {task_id}/{num_tasks}] worker initialized", flush=True)
    written = 0
    try:
        with t1_path.open("a", encoding="utf-8") as t1_h, vq_path.open("a", encoding="utf-8") as vq_h, f0_path.open(
            "a", encoding="utf-8"
        ) as f0_h, ltf_path.open("a", encoding="utf-8") as ltf_h:
            for index, record in enumerate(pending, start=1):
                utt_id = str(record["utt_id"])
                t1_row, f0_row, ltf_row = worker.compute_audio_rows(record, static_traits[utt_id])  # type: ignore[union-attr]
                append_jsonl(t1_h, t1_row)
                append_jsonl(vq_h, static_vq[utt_id])
                append_jsonl(f0_h, f0_row)
                append_jsonl(ltf_h, ltf_row)
                written += 1
                if written % 25 == 0 or index == len(pending):
                    for handle in (t1_h, vq_h, f0_h, ltf_h):
                        handle.flush()
                    print(f"[named-allutts {task_id}/{num_tasks}] {len(done) + written}/{len(records)}", flush=True)
    finally:
        if worker is not None:
            worker.close()

    summary = {
        "schema": "spkreasoner.named_allutts.extract_shard.v1",
        "status": "GREEN",
        "task_id": int(task_id),
        "num_tasks": int(num_tasks),
        "records": len(records),
        "already_done": len(done),
        "written": written,
        "elapsed_sec": time.time() - started,
        "node": socket.gethostname(),
        "sif": os.environ.get("SIF"),
        "runtime": worker.runtime if worker is not None else {},
    }
    write_json_np(sdir / "shard_summary.json", summary)
    return summary


def validate_feature_rows(path: Path, expected: set[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    for row in iter_jsonl(path):
        utt_id = str(row["utt_id"])
        if utt_id in rows:
            duplicates.append(utt_id)
        rows[utt_id] = row
    missing = sorted(expected - set(rows))
    extra = sorted(set(rows) - expected)
    if duplicates or missing or extra:
        raise RuntimeError(
            f"bad coverage for {path}: duplicates={len(duplicates)} missing={len(missing)} extra={len(extra)} "
            f"first_missing={missing[:5]} first_extra={extra[:5]}"
        )
    return rows, {"rows": len(rows), "duplicates": len(duplicates), "missing": len(missing), "extra": len(extra)}


def merge_shards(out_dir: Path = OUT_DIR, num_tasks: int = NUM_TASKS_DEFAULT) -> dict[str, Any]:
    records = load_jsonl(all_records_path(out_dir))
    expected = {str(row["utt_id"]) for row in records}
    merged: dict[str, list[dict[str, Any]]] = {"t1": [], "vq25": [], "f0dyn": [], "ltf_ltas": []}
    shard_counts: dict[str, dict[str, int]] = {}
    missing_shards: list[int] = []
    for task_id in range(num_tasks):
        sdir = shard_dir(out_dir, task_id)
        if not sdir.exists():
            missing_shards.append(task_id)
            continue
        shard_expected = {str(row["utt_id"]) for row in load_jsonl(sdir / "records.jsonl")}
        shard_counts[str(task_id)] = {}
        for stem, filename in [("t1", "t1.jsonl"), ("vq25", "vq25.jsonl"), ("f0dyn", "f0dyn.jsonl"), ("ltf_ltas", "ltf_ltas.jsonl")]:
            path = sdir / filename
            if not path.exists():
                raise FileNotFoundError(f"missing shard feature file: {path}")
            rows, coverage = validate_feature_rows(path, shard_expected)
            shard_counts[str(task_id)][stem] = int(coverage["rows"])
            merged[stem].extend(rows[utt_id] for utt_id in sorted(rows))
    if missing_shards:
        raise FileNotFoundError(f"missing shard directories: {missing_shards}")

    out_cache = out_dir / "cache"
    paths = {
        "t1": out_cache / "t1.jsonl",
        "vq25": out_cache / "vq25.jsonl",
        "f0dyn": out_cache / "f0dyn.jsonl",
        "ltf_ltas": out_cache / "ltf_ltas.jsonl",
    }
    for stem, rows in merged.items():
        by_utt = {str(row["utt_id"]): row for row in rows}
        if len(by_utt) != len(rows):
            raise RuntimeError(f"duplicate rows while merging {stem}: rows={len(rows)} unique={len(by_utt)}")
        missing = sorted(expected - set(by_utt))
        if missing:
            raise RuntimeError(f"missing merged {stem} rows: {len(missing)} first={missing[:5]}")
        write_jsonl(paths[stem], (by_utt[utt_id] for utt_id in sorted(by_utt)))

    t1_rows = [row for row in iter_jsonl(paths["t1"])]
    ltf_rows = [row for row in iter_jsonl(paths["ltf_ltas"])]
    pitch_dist = label_distribution(row.get("traits", {}).get("pitch_level", "") for row in t1_rows)
    highish = pitch_dist["fractions"].get("high", 0.0) + pitch_dist["fractions"].get("very_high", 0.0)
    summary = {
        "schema": "spkreasoner.named_allutts.merge.v1",
        "status": "GREEN" if 0.10 <= highish <= 0.40 and pitch_dist["fractions"].get("<missing>", 0.0) == 0.0 else "RED",
        "num_tasks": int(num_tasks),
        "expected_utterances": len(expected),
        "merged_utterances": len(t1_rows),
        "shard_counts": shard_counts,
        "pitch_distribution": pitch_dist,
        "canonical_pitch_high_plus_very_high": float(highish),
        "ltf_availability": availability_summary(ltf_rows),
        "paths": {key: str(value) for key, value in paths.items()},
    }
    write_json_np(out_cache / "merge_summary.json", summary)
    if summary["status"] != "GREEN":
        raise RuntimeError(f"canonical pitch distribution failed sanity: high+very_high={highish:.4f}")
    return summary


def majority(values: Iterable[str]) -> str:
    counts = Counter(str(value) for value in values)
    if not counts:
        return ""
    best = max(counts.values())
    return sorted(value for value, count in counts.items() if count == best)[0]


def allutts_speaker_majority(records: list[dict[str, Any]], rows_by_utt: dict[str, dict[str, str]], speaker_ids: list[str]) -> list[dict[str, str]]:
    buckets: dict[str, dict[str, list[str]]] = {speaker: {name: [] for name in TRAITS} for speaker in speaker_ids}
    for record in records:
        speaker = short_speaker_id(str(record["speaker_id"]))
        traits = rows_by_utt[str(record["utt_id"])]
        for name in TRAITS:
            buckets[speaker][name].append(str(traits.get(name, "")))
    missing = [speaker for speaker, values in buckets.items() if not values["gender"]]
    if missing:
        raise RuntimeError(f"missing T1 buckets for {len(missing)} speakers; first={missing[:5]}")
    return [{name: majority(values[name]) for name in TRAITS} for speaker, values in buckets.items()]


def score_named_allutts(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    out_cache = out_dir / "cache"
    records = load_jsonl(all_records_path(out_dir))
    requested_speaker_ids = load_allutts_speaker_ids()
    speaker_ids = sorted({short_speaker_id(str(row["speaker_id"])) for row in records})
    missing_lmdb_speakers = sorted(set(requested_speaker_ids) - set(speaker_ids))
    manifest = json.loads(manifest_summary_path(out_dir).read_text(encoding="utf-8"))
    merge_summary = json.loads((out_cache / "merge_summary.json").read_text(encoding="utf-8"))

    trials = load_jsonl(A5_DIR / "cache/trials.jsonl")
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    trial_payload = np.load(ROOT / "outputs/verbalizability_vox1o_asnorm_k10_sv/cache/vox1o_trial_svfull_embeddings.npz", allow_pickle=True)
    utt_ids = [str(item) for item in trial_payload["utt_ids"].tolist()]
    utt_index = {utt_id: idx for idx, utt_id in enumerate(utt_ids)}

    trial_t1 = load_t1(PITCHFIX_DIR / "cache/t1.jsonl")
    cohort_t1_utt = load_t1(out_cache / "t1.jsonl")
    cohort_t1 = allutts_speaker_majority(records, cohort_t1_utt, speaker_ids)
    s_t1_base = t1_trial_scores(trials, trial_t1)
    s_t1_side = t1_side_scores(utt_ids, trial_t1, cohort_t1)
    s_t1_norm, _t1_means, _t1_stds = asnorm_from_side_scores(trials, utt_index, s_t1_base, s_t1_side, TOP_N)

    trial_vq, trial_vq_labels = load_vq_rows(A5_DIR / "cache/vq25.jsonl")
    cohort_vq, cohort_vq_labels = load_vq_rows(out_cache / "vq25.jsonl")
    if trial_vq_labels != cohort_vq_labels:
        raise ValueError("VQ25 label order mismatch between trial and all-utts named cohort")
    trial_f0 = load_f0_rows(PITCHFIX_DIR / "cache/f0dyn.jsonl")
    cohort_f0 = load_f0_rows(out_cache / "f0dyn.jsonl")
    trial_t2_vqf0, f0_fill = raw_t2_matrix(utt_ids, trial_vq, trial_f0)
    cohort_utt_ids = [str(row["utt_id"]) for row in records]
    cohort_t2_vqf0_utt, _ = raw_t2_matrix(cohort_utt_ids, cohort_vq, cohort_f0, f0_fill=f0_fill)
    cohort_t2_vqf0_by_utt = {utt_id: cohort_t2_vqf0_utt[idx] for idx, utt_id in enumerate(cohort_utt_ids)}
    cohort_t2_vqf0 = speaker_mean_matrix(records, [full_speaker_id(s) for s in speaker_ids], cohort_t2_vqf0_by_utt)

    trial_ltf_rows = {str(row["utt_id"]): row for row in iter_jsonl(LTF_DIR / "cache/ltf_ltas.jsonl")}
    cohort_ltf_rows = {str(row["utt_id"]): row for row in iter_jsonl(out_cache / "ltf_ltas.jsonl")}
    trial_ltf_raw, ltf_fill, trial_ltf_avail = raw_feature_matrix(trial_ltf_rows, utt_ids, LTF_KEYS)
    cohort_ltf_utt, _ltf_fill2, cohort_ltf_avail = raw_feature_matrix(cohort_ltf_rows, cohort_utt_ids, LTF_KEYS, fill_values=ltf_fill)
    cohort_ltf_by_utt = {utt_id: cohort_ltf_utt[idx] for idx, utt_id in enumerate(cohort_utt_ids)}
    cohort_ltf = speaker_mean_matrix(records, [full_speaker_id(s) for s in speaker_ids], cohort_ltf_by_utt)

    trial_t2_raw = np.concatenate([trial_t2_vqf0, trial_ltf_raw], axis=1)
    cohort_t2_raw = np.concatenate([cohort_t2_vqf0, cohort_ltf], axis=1)
    scaler_mean = np.concatenate([trial_t2_raw, cohort_t2_raw], axis=0).mean(axis=0)
    scaler_std = np.concatenate([trial_t2_raw, cohort_t2_raw], axis=0).std(axis=0) + 1e-8
    trial_t2 = (trial_t2_raw - scaler_mean) / scaler_std
    cohort_t2 = (cohort_t2_raw - scaler_mean) / scaler_std
    s_t2_base = score_from_matrix(trials, utt_index, trial_t2)
    s_t2_side = cosine_sides(trial_t2, cohort_t2)
    s_t2_norm, _t2_means, _t2_stds = asnorm_from_side_scores(trials, utt_index, s_t2_base, s_t2_side, TOP_N)

    t1_mu, t1_sigma = float(s_t1_base.mean()), float(s_t1_base.std() + 1e-8)
    t2_mu, t2_sigma = float(s_t2_base.mean()), float(s_t2_base.std() + 1e-8)
    s_t12_base = (s_t1_base - t1_mu) / t1_sigma + (s_t2_base - t2_mu) / t2_sigma
    s_t12_side = (s_t1_side - t1_mu) / t1_sigma + (s_t2_side - t2_mu) / t2_sigma
    s_t12_norm, _t12_means, _t12_stds = asnorm_from_side_scores(trials, utt_index, s_t12_base, s_t12_side, TOP_N)

    metrics = {
        "S_T1": metric_block(s_t1_norm, labels),
        "S_T2": metric_block(s_t2_norm, labels),
        "S_T12": metric_block(s_t12_norm, labels),
    }
    k10_payload = json.loads(K10_LTF_METRICS.read_text(encoding="utf-8"))
    k10_metrics = k10_payload["score_metrics_asnorm"]
    reference = {
        "S_T1": k10_metrics["S_T1"],
        "S_T2": k10_metrics.get("S_T2_plus_LTF", k10_metrics["S_T2"]),
        "S_T12": k10_metrics.get("S_T12_plus_LTF", k10_metrics["S_T12"]),
    }
    sanity = {
        name: {
            "allutts_eer": float(metrics[name]["eer"]),
            "k10_reference_eer": float(reference[name]["eer"]),
            "delta_pp": float(100.0 * (metrics[name]["eer"] - reference[name]["eer"])),
            "within_1pp": bool(abs(metrics[name]["eer"] - reference[name]["eer"]) <= 0.01),
        }
        for name in ("S_T1", "S_T2", "S_T12")
    }
    sane_metrics = all(block["within_1pp"] for block in sanity.values())
    pitch_highish = float(merge_summary["canonical_pitch_high_plus_very_high"])
    sane_pitch = 0.10 <= pitch_highish <= 0.40
    status = "GREEN" if sane_metrics and sane_pitch else "RED"

    rows = []
    for idx, trial in enumerate(trials):
        row = dict(trial)
        row["S_T1_mean_norm_base"] = float(s_t1_base[idx])
        row["S_T1_asnorm"] = float(s_t1_norm[idx])
        row["S_T2_mean_norm_base"] = float(s_t2_base[idx])
        row["S_T2_asnorm"] = float(s_t2_norm[idx])
        row["S_T12_mean_norm_base"] = float(s_t12_base[idx])
        row["S_T12_asnorm"] = float(s_t12_norm[idx])
        row["S_T2_plus_LTF_asnorm"] = float(s_t2_norm[idx])
        row["S_T12_plus_LTF_asnorm"] = float(s_t12_norm[idx])
        rows.append(row)
    score_path = out_dir / "trial_scores_named_allutts.jsonl"
    write_jsonl(score_path, rows)

    payload = {
        "schema": "spkreasoner.named_allutts.score.v1",
        "status": status,
        "environment": {"node": socket.gethostname(), "sif": os.environ.get("SIF"), "python": sys.version},
        "trial_count": len(trials),
        "trial_utterances": len(utt_ids),
        "cohort_speakers_requested": len(requested_speaker_ids),
        "cohort_speakers": len(speaker_ids),
        "missing_lmdb_speaker_count": len(missing_lmdb_speakers),
        "missing_lmdb_speakers": missing_lmdb_speakers,
        "cohort_utterances": len(records),
        "mean_utterances_per_speaker": manifest["mean_utterances_per_speaker"],
        "top_n": TOP_N,
        "feature_schema": {
            "T1": ["gender", "age_range", "accent", "canonical_multitool_pitch_level"],
            "T2": ["VQ25", "robust_CREPE_lite_F0_floor75", "LTF"],
            "ltf_keys": LTF_KEYS,
            "f0_keys": F0_KEYS,
        },
        "score_metrics_asnorm": metrics,
        "k10_reference_metrics_asnorm": reference,
        "sanity_vs_k10": sanity,
        "pitch_distribution": merge_summary["pitch_distribution"],
        "canonical_pitch_high_plus_very_high": pitch_highish,
        "feature_availability": {"trial_ltf": trial_ltf_avail, "cohort_ltf": cohort_ltf_avail},
        "trial_scores_path": str(score_path),
        "merge_summary": merge_summary,
    }
    write_json_np(out_dir / "metrics_named_allutts.json", payload)
    write_named_report(out_dir / "report_named_allutts.md", payload)
    if status != "GREEN":
        raise RuntimeError(f"named all-utts sanity failed: status={status} sanity={sanity} pitch_highish={pitch_highish:.4f}")
    return payload


def _fmt_metric(metric: dict[str, float]) -> str:
    return (
        f"{100.0 * metric['eer']:.3f} | {metric['min_dcf_0p01']:.6f} | "
        f"{metric['cllr_min']:.6f} | {metric['cllr_actual']:.6f} | {metric['auc']:.6f}"
    )


def write_named_report(path: Path, payload: dict[str, Any]) -> None:
    metrics = payload["score_metrics_asnorm"]
    pitch = payload["pitch_distribution"]["fractions"]
    highish = payload["canonical_pitch_high_plus_very_high"]
    lines = [
        "# W2V-BERT Named All-Utterance Cohort",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Coverage",
        "",
        f"- Cohort speakers requested: {payload.get('cohort_speakers_requested', payload['cohort_speakers'])}",
        f"- Cohort speakers with LMDB named rows: {payload['cohort_speakers']}",
        f"- Missing LMDB speakers: {payload.get('missing_lmdb_speaker_count', 0)}",
        f"- Cohort utterances: {payload['cohort_utterances']}",
        f"- Mean utterances/speaker: {payload['mean_utterances_per_speaker']:.2f}",
        f"- AS-Norm top_n: {payload['top_n']}",
        "",
        "## Named Scores",
        "",
        "| Scorer | EER % | minDCF(0.01) | Cllr min | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("S_T1", "S_T2", "S_T12"):
        lines.append(f"| {name} | {_fmt_metric(metrics[name])} |")
    lines += [
        "",
        "## Pitch Sanity",
        "",
        "| very_low | low | mid | high | very_high | high+very_high |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {100*pitch['very_low']:.2f} | {100*pitch['low']:.2f} | {100*pitch['mid']:.2f} | "
            f"{100*pitch['high']:.2f} | {100*pitch['very_high']:.2f} | {100*highish:.2f} |"
        ),
        "",
        "## Sanity vs K10",
        "",
        "| Scorer | all-utts EER % | K10 ref EER % | delta pp | within 1 pp |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, block in payload["sanity_vs_k10"].items():
        lines.append(
            f"| {name} | {100*block['allutts_eer']:.3f} | {100*block['k10_reference_eer']:.3f} | "
            f"{block['delta_pp']:.3f} | {block['within_1pp']} |"
        )
    lines += [
        "",
        "## Artifacts",
        "",
        "- `outputs/verbalizability_w2vbert/allutts/named_cohort_allutts/cache/t1.jsonl`",
        "- `outputs/verbalizability_w2vbert/allutts/named_cohort_allutts/cache/vq25.jsonl`",
        "- `outputs/verbalizability_w2vbert/allutts/named_cohort_allutts/cache/f0dyn.jsonl`",
        "- `outputs/verbalizability_w2vbert/allutts/named_cohort_allutts/cache/ltf_ltas.jsonl`",
        "- `outputs/verbalizability_w2vbert/allutts/named_cohort_allutts/trial_scores_named_allutts.jsonl`",
        "- `outputs/verbalizability_w2vbert/allutts/named_cohort_allutts/metrics_named_allutts.json`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def refresh_w2vbert_allutts(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    named_payload = json.loads((out_dir / "metrics_named_allutts.json").read_text(encoding="utf-8"))
    if named_payload.get("status") != "GREEN":
        raise RuntimeError(f"refusing to refresh W2V-BERT allutts with non-GREEN named payload: {named_payload.get('status')}")
    parent_metrics_path = W2V_ALLUTTS_DIR / "metrics_allutts.json"
    parent_payload = json.loads(parent_metrics_path.read_text(encoding="utf-8"))
    labels = np.asarray([int(row["label"]) for row in load_jsonl(A5_DIR / "cache/trials.jsonl")], dtype=int)
    named_rows = load_jsonl(out_dir / "trial_scores_named_allutts.jsonl")
    parent_rows = load_jsonl(W2V_ALLUTTS_DIR / "trial_scores_allutts.jsonl")
    if len(named_rows) != len(parent_rows):
        raise RuntimeError(f"trial score row mismatch: named={len(named_rows)} parent={len(parent_rows)}")

    named_scores = {
        "S_T1": np.asarray([float(row["S_T1_asnorm"]) for row in named_rows], dtype=np.float64),
        "S_T2": np.asarray([float(row["S_T2_asnorm"]) for row in named_rows], dtype=np.float64),
        "S_T12": np.asarray([float(row["S_T12_asnorm"]) for row in named_rows], dtype=np.float64),
    }
    named_metrics = {name: metric_block(scores, labels) for name, scores in named_scores.items()}
    full_metric = parent_payload["e1"]["score_metrics_asnorm"]["S_full"]
    ratios = {
        "one_minus_cllr_actual": float(
            (1.0 - named_metrics["S_T12"]["cllr_actual"]) / max(1e-12, 1.0 - full_metric["cllr_actual"])
        ),
        "auc_excess": float((named_metrics["S_T12"]["auc"] - 0.5) / max(1e-12, full_metric["auc"] - 0.5)),
        "eer_reduction_from_chance": float((0.5 - named_metrics["S_T12"]["eer"]) / max(1e-12, 0.5 - full_metric["eer"])),
    }
    gaps = {
        "S_T12_minus_S_full_eer_abs": float(named_metrics["S_T12"]["eer"] - full_metric["eer"]),
        "S_T12_minus_S_full_eer_points": float(100.0 * (named_metrics["S_T12"]["eer"] - full_metric["eer"])),
        "S_resid_minus_S_full_eer_abs": parent_payload["e1"]["gaps"].get("S_resid_minus_S_full_eer_abs"),
    }

    updated_rows = []
    for idx, (parent_row, named_row) in enumerate(zip(parent_rows, named_rows, strict=True)):
        if int(parent_row["trial_index"]) != int(named_row["trial_index"]):
            raise RuntimeError(f"trial row order mismatch at {idx}")
        row = dict(parent_row)
        row["S_T1_asnorm"] = float(named_row["S_T1_asnorm"])
        row["S_T2_asnorm"] = float(named_row["S_T2_asnorm"])
        row["S_T12_asnorm"] = float(named_row["S_T12_asnorm"])
        row["S_T2_system2_asnorm"] = float(named_row["S_T2_plus_LTF_asnorm"])
        updated_rows.append(row)
    write_jsonl(W2V_ALLUTTS_DIR / "trial_scores_allutts.jsonl", updated_rows)

    parent_payload["e1"]["score_metrics_asnorm"].update(named_metrics)
    parent_payload["e1"]["verbalizability"] = ratios
    parent_payload["e1"]["gaps"] = gaps
    parent_payload["named_cohort"] = {
        "named_asnorm_cohort": "VoxCeleb2-dev all-utterance named-feature cohort",
        "choice": (
            "named AS-Norm cohort rebuilt over all VoxCeleb2-dev utterances for the same 5,994 speakers as the "
            "W2V-BERT all-utts embedding cohort; trial-side named features are reused unchanged."
        ),
        "trial_scores_path": str(out_dir / "trial_scores_named_allutts.jsonl"),
        "budget_table_t2_score": "S_T2_asnorm",
        "system2_t2_score": "S_T2_plus_LTF_asnorm",
        "mean_utterances_per_speaker": float(named_payload["mean_utterances_per_speaker"]),
        "cohort_utterances": int(named_payload["cohort_utterances"]),
        "canonical_pitch_high_plus_very_high": float(named_payload["canonical_pitch_high_plus_very_high"]),
        "e3_e7_note": "E3/E7 calibration and trace artifacts were left unchanged per scope guard.",
    }
    parent_payload["sv_protocol"]["named_asnorm_cohort"] = "VoxCeleb2-dev all-utterance named-feature cohort"
    parent_payload["gates"]["named_near_chance"] = bool(named_metrics["S_T12"]["eer"] > 0.10)
    parent_payload["gates"]["residual_beats_named"] = bool(
        parent_payload["e1"]["score_metrics_asnorm"]["S_resid"]["eer"] < named_metrics["S_T12"]["eer"]
    )
    parent_payload["gates"]["green"] = bool(
        parent_payload["gates"].get("full_sanity")
        and parent_payload["gates"].get("named_near_chance")
        and parent_payload["gates"].get("residual_beats_named")
        and parent_payload["gates"].get("fusion_t3_coef_ge_0p90_and_largest")
        and parent_payload["gates"].get("verify_trace_100pct")
        and parent_payload["gates"].get("system0_null_holds")
    )
    parent_payload["status"] = "GREEN" if parent_payload["gates"]["green"] else "YELLOW"
    write_json_np(parent_metrics_path, parent_payload)
    write_refreshed_summary(parent_payload)
    write_refreshed_report(parent_payload)
    return parent_payload


def write_refreshed_summary(payload: dict[str, Any]) -> None:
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
        m = metrics[name]
        lines.append(f"| {name} | {100.0*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f} |")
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
        "## Named Cohort",
        "",
        f"- Named AS-Norm cohort: {payload['named_cohort']['named_asnorm_cohort']}.",
        f"- Mean utterances/speaker: {payload['named_cohort']['mean_utterances_per_speaker']:.2f}.",
        f"- Canonical pitch high+very_high: {100.0*payload['named_cohort']['canonical_pitch_high_plus_very_high']:.2f}%.",
        f"- {payload['named_cohort']['e3_e7_note']}",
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
    lines += ["", "## Residual Explanation", "", f"- LTF+LTAS Task-A CV residual R2: {r2:.6f} ({100.0*r2:.2f}%).", ""]
    (W2V_ALLUTTS_DIR / "summary_table_allutts.md").write_text("\n".join(lines), encoding="utf-8")


def write_refreshed_report(payload: dict[str, Any]) -> None:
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
        "- Embedding AS-Norm cohort: W2V-BERT VoxCeleb2-dev `spk_xvector.ark` all-utterance speaker means.",
        f"- Cohort speakers: {cohort['spk_ark_speakers']}; per-utt rows counted: {cohort['per_utt_utterances']}.",
        f"- Mean utterances/speaker: {cohort['mean_utterances_per_speaker']:.2f} (min {cohort['min_utterances_per_speaker']}, max {cohort['max_utterances_per_speaker']}).",
        f"- Sample mean-vector verification cosine min: {min(item['cosine_to_spk_ark_mean'] for item in cohort['sample_mean_checks']):.12f}.",
        f"- Named AS-Norm cohort: {payload['named_cohort']['named_asnorm_cohort']}.",
        f"- Named cohort note: {payload['named_cohort']['choice']}",
        f"- Named cohort mean utterances/speaker: {payload['named_cohort']['mean_utterances_per_speaker']:.2f}.",
        "",
        "## Sanity",
        "",
        f"- Full raw cosine EER: {100.0*base['S_full_raw_cosine']['eer']:.3f}%.",
        f"- Full all-utts AS-Norm EER: {100.0*metrics['S_full']['eer']:.3f}%.",
        f"- Full sanity passed: {payload['gates']['full_sanity']}.",
        f"- Named canonical pitch high+very_high: {100.0*payload['named_cohort']['canonical_pitch_high_plus_very_high']:.2f}%.",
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
        f"- Scope note: {payload['named_cohort']['e3_e7_note']}",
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
        "- `outputs/verbalizability_w2vbert/allutts/named_cohort_allutts/metrics_named_allutts.json`",
        "- `outputs/verbalizability_w2vbert/allutts/named_cohort_allutts/trial_scores_named_allutts.jsonl`",
    ]
    (W2V_ALLUTTS_DIR / "report_allutts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_manifest_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--num-tasks", type=int, default=NUM_TASKS_DEFAULT)
    args = parser.parse_args(argv)
    summary = build_manifest(args.out_dir, args.num_tasks)
    print(json.dumps(summary, indent=2, sort_keys=True, default=json_default), flush=True)
    return 0


def extract_shard_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--num-tasks", type=int, default=NUM_TASKS_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--min-tools", type=int, default=2)
    parser.add_argument("--limit", type=int, default=int(os.environ.get("EXTRACT_LIMIT", "0") or "0"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    summary = extract_shard(args.task_id, args.num_tasks, args.out_dir, args.min_tools, args.limit, args.force)
    print(json.dumps(summary, indent=2, sort_keys=True, default=json_default), flush=True)
    return 0


def merge_score_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--num-tasks", type=int, default=NUM_TASKS_DEFAULT)
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--skip-refresh", action="store_true")
    args = parser.parse_args(argv)
    if not args.skip_merge:
        summary = merge_shards(args.out_dir, args.num_tasks)
        print(json.dumps(summary, indent=2, sort_keys=True, default=json_default), flush=True)
    if args.merge_only:
        return 0
    payload = score_named_allutts(args.out_dir)
    print(json.dumps(payload["score_metrics_asnorm"], indent=2, sort_keys=True, default=json_default), flush=True)
    if not args.skip_refresh:
        refresh = refresh_w2vbert_allutts(args.out_dir)
        print(f"[named-allutts] refreshed W2V allutts status={refresh['status']}", flush=True)
    return 0
