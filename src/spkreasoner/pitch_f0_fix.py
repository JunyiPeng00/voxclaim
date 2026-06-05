from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .vox1o_verbalizability import F0_KEYS, TRAITS


VOXPROFILE_ROOT = Path("/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile")
BALANCED_CONFIG = (
    VOXPROFILE_ROOT
    / "configs/pitch_v2_hf_nli_identity_v2_field_paper_full/tab_main_ours_balanced.yaml"
)
A5_DIR = Path("outputs/verbalizability_vox1o")
TASKA_CACHE = Path("outputs/cache")
A5B_DIR = Path("outputs/verbalizability_vox1o_asnorm_k10_sv")
OUT_DIR = Path("outputs/verbalizability_vox1o_pitchfix")
PITCH_LABELS = ("very_low", "low", "mid", "high", "very_high")


def add_voxprofile_to_path() -> None:
    for path in (VOXPROFILE_ROOT, VOXPROFILE_ROOT / "src"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def voxprofile_utt_id(record: dict[str, Any]) -> str:
    return str(record.get("voxprofile_utt_id") or record["utt_id"])


def load_pitchfix_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in load_jsonl(A5_DIR / "cache/utterances.jsonl"):
        records.append({**row, "pitchfix_split": "vox1o", "voxprofile_utt_id": voxprofile_utt_id(row)})
    for row in load_jsonl(TASKA_CACHE / "utterances.jsonl"):
        records.append({**row, "pitchfix_split": "taska", "voxprofile_utt_id": voxprofile_utt_id(row)})
    return records


def unique_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    by_vox: dict[str, dict[str, Any]] = {}
    for record in records:
        key = voxprofile_utt_id(record)
        if key not in by_vox:
            by_vox[key] = dict(record)
    return [by_vox[key] for key in sorted(by_vox)]


def load_old_t1(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for row in iter_jsonl(path):
        rows[str(row["utt_id"])] = {name: str(row["traits"].get(name, "")).lower() for name in TRAITS}
    return rows


def existing_multitool_pitch(needed: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    found.update(_existing_from_pitchfix_cache(needed))
    remaining = needed - set(found)
    if remaining:
        found.update(_existing_from_probe_index(remaining))
    remaining = needed - set(found)
    if remaining:
        found.update(_existing_from_reasoner_cache(remaining))
    return found


def _existing_from_pitchfix_cache(needed: set[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in [OUT_DIR / "cache/pitch_f0_by_vox.jsonl", *sorted((OUT_DIR / "cache/shards").glob("pitch_f0.shard*.jsonl"))]:
        if not path.exists():
            continue
        for row in iter_jsonl(path):
            utt = str(row.get("voxprofile_utt_id", ""))
            pitch = row.get("pitch") or {}
            if utt in needed and pitch.get("label"):
                out[utt] = {
                    "prediction": pitch,
                    "confidence": float(row.get("pitch_confidence", 0.0)),
                    "source": str(row.get("pitch_source", row.get("source", "pitchfix_cache"))),
                    "reuse_path": str(path),
                }
    return out


def _existing_from_probe_index(needed: set[str]) -> dict[str, dict[str, Any]]:
    probe_index = VOXPROFILE_ROOT / "manifests/probe_index.jsonl"
    if not probe_index.exists():
        return {}
    probe_paths: dict[str, Path] = {}
    for row in iter_jsonl(probe_index):
        utt_id = str(row.get("utt_id"))
        if utt_id not in needed:
            continue
        path = row.get("probe_paths", {}).get("probe_pitch_multitool")
        if path:
            probe_paths[utt_id] = Path(path)
        if len(probe_paths) == len(needed):
            break
    by_vox: dict[str, dict[str, Any]] = {}
    for path in sorted(set(probe_paths.values())):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for rec in payload.get("records", []):
            utt_id = str(rec.get("utt_id"))
            if utt_id not in probe_paths:
                continue
            prediction = rec.get("prediction") or {}
            if prediction.get("label"):
                by_vox[utt_id] = {
                    "prediction": prediction,
                    "confidence": float(rec.get("confidence", 0.0)),
                    "source": "voxprofile.probe_index.probe_pitch_multitool",
                    "reuse_path": str(path),
                }
    return by_vox


def _existing_from_reasoner_cache(needed: set[str]) -> dict[str, dict[str, Any]]:
    cache_dir = VOXPROFILE_ROOT / "outputs/reasoner/probe_cache"
    if not cache_dir.exists():
        return {}
    by_vox: dict[str, dict[str, Any]] = {}
    for path in cache_dir.rglob("*probe_pitch_multitool*.json*"):
        if len(by_vox) == len(needed):
            break
        try:
            rows = _read_json_or_jsonl(path)
        except Exception:
            continue
        for rec in rows:
            utt_id = str(rec.get("utt_id") or rec.get("voxprofile_utt_id") or "")
            if utt_id not in needed:
                continue
            prediction = rec.get("prediction") or rec.get("pitch") or {}
            if prediction.get("label"):
                by_vox[utt_id] = {
                    "prediction": prediction,
                    "confidence": float(rec.get("confidence", rec.get("pitch_confidence", 0.0))),
                    "source": "voxprofile.outputs.reasoner.probe_cache.probe_pitch_multitool",
                    "reuse_path": str(path),
                }
    return by_vox


def _read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return [row for row in payload["records"] if isinstance(row, dict)]
    return [payload] if isinstance(payload, dict) else []


def card_pitch_coverage(needed_records: list[dict[str, Any]]) -> dict[str, Any]:
    speaker_needed = {str(row.get("speaker_id", "")) for row in needed_records if row.get("speaker_id")}
    cards_path = VOXPROFILE_ROOT / "manifests/clean_speaker_cards_pitch_v2_hf_nli_identity_v2.jsonl"
    by_speaker: dict[str, str] = {}
    if cards_path.exists():
        for row in iter_jsonl(cards_path):
            speaker = str(row.get("speaker_id", ""))
            if speaker not in speaker_needed or speaker in by_speaker:
                continue
            if str(row.get("language", "en")).lower() != "en":
                continue
            value = row.get("traits", {}).get("pitch_level", {})
            if isinstance(value, dict):
                value = value.get("value")
            if value:
                by_speaker[speaker] = str(value).lower()
    covered = sum(1 for row in needed_records if by_speaker.get(str(row.get("speaker_id", ""))))
    return {
        "cards_path": str(cards_path),
        "speakers_needed": len(speaker_needed),
        "speakers_with_pitch_level": len(by_speaker),
        "utterances_coverable_by_speaker_card_pitch": covered,
        "distribution_if_reused": dict(Counter(by_speaker.get(str(row.get("speaker_id", "")), "<missing>") for row in needed_records)),
    }


def configure_pitch_runtime() -> dict[str, str]:
    add_voxprofile_to_path()
    import torch

    if "VOXPROFILE_CREPE_BACKEND" not in os.environ:
        os.environ["VOXPROFILE_CREPE_BACKEND"] = "lite"
    if "VOXPROFILE_CREPE_LITE_BATCH_FRAMES" not in os.environ:
        os.environ["VOXPROFILE_CREPE_LITE_BATCH_FRAMES"] = "256"
    if "VOXPROFILE_RMVPE_BACKEND" not in os.environ:
        os.environ["VOXPROFILE_RMVPE_BACKEND"] = "local"
    if torch.cuda.is_available():
        os.environ.setdefault("VOXPROFILE_CREPE_DEVICE", "cuda:0")
        os.environ.setdefault("VOXPROFILE_RMVPE_DEVICE", "cuda:0")
    else:
        os.environ.setdefault("VOXPROFILE_CREPE_DEVICE", "cpu")
        os.environ.setdefault("VOXPROFILE_RMVPE_DEVICE", "cpu")
    os.environ.setdefault("VOXPROFILE_F0_TOOL_TIMEOUT_SEC", "240")
    return {
        "crepe_backend": os.environ.get("VOXPROFILE_CREPE_BACKEND", ""),
        "crepe_device": os.environ.get("VOXPROFILE_CREPE_DEVICE", ""),
        "crepe_lite_batch_frames": os.environ.get("VOXPROFILE_CREPE_LITE_BATCH_FRAMES", ""),
        "rmvpe_backend": os.environ.get("VOXPROFILE_RMVPE_BACKEND", ""),
        "rmvpe_device": os.environ.get("VOXPROFILE_RMVPE_DEVICE", ""),
        "tool_timeout_sec": os.environ.get("VOXPROFILE_F0_TOOL_TIMEOUT_SEC", ""),
        "torch_cuda_available": str(torch.cuda.is_available()),
    }


class PitchF0Worker:
    def __init__(self) -> None:
        runtime = configure_pitch_runtime()
        add_voxprofile_to_path()
        from benchmark.config import load_config
        from probes.audio_io import LmdbAudioResolver
        from probes.probe_pitch_multitool import MultiToolPitchProbe

        cfg = load_config(BALANCED_CONFIG)
        self.resolver = LmdbAudioResolver(cfg.audio_sources)
        self.probe = MultiToolPitchProbe()
        self.probe.prepare()
        self.runtime = runtime

    def close(self) -> None:
        self.resolver.close()

    def compute(self, record: dict[str, Any], reused_pitch: dict[str, Any] | None = None, min_tools: int = 2) -> dict[str, Any]:
        sample = self.resolver.load(record)
        if reused_pitch is None:
            pred = self.probe.predict_batch([sample])[0]
            pitch = dict(pred.prediction)
            pitch_confidence = float(pred.confidence)
            pitch_source = "voxprofile.MultiToolPitchProbe"
        else:
            pitch = dict(reused_pitch["prediction"])
            pitch_confidence = float(reused_pitch.get("confidence", 0.0))
            pitch_source = str(reused_pitch.get("source", "reused_probe_pitch_multitool"))
        valid_tools = int(pitch.get("n_tools_valid") or 0)
        if reused_pitch is None and (not pitch.get("label") or valid_tools < min_tools):
            raise RuntimeError(
                f"multitool pitch invalid for {voxprofile_utt_id(record)}: "
                f"label={pitch.get('label')} n_tools_valid={valid_tools} errors={pitch.get('tool_errors')}"
            )
        f0 = robust_crepe_f0_features(sample)
        return {
            "voxprofile_utt_id": voxprofile_utt_id(record),
            "representative_utt_id": str(record.get("utt_id", "")),
            "speaker_id": str(record.get("speaker_id", "")),
            "corpus": str(record.get("corpus", "")),
            "pitch": pitch,
            "pitch_level": str(pitch.get("label") or "").lower(),
            "pitch_confidence": pitch_confidence,
            "pitch_source": pitch_source,
            "f0_features": f0["features"],
            "f0_source": f0["source"],
            "runtime": self.runtime,
            "node": socket.gethostname(),
        }


def robust_crepe_f0_features(sample: Any) -> dict[str, Any]:
    add_voxprofile_to_path()
    from probes.heuristics import mono_float

    waveform = mono_float(sample.waveform).detach().cpu().numpy().astype(np.float32)
    sample_rate = int(sample.sample_rate)
    if sample_rate != 16000:
        import librosa

        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=16000).astype(np.float32)
        sample_rate = 16000
    times, f0, confidence, source = crepe_contour(waveform, sample_rate)
    mask = np.isfinite(f0) & (f0 >= 75.0) & (f0 <= 500.0) & (confidence > 0.5)
    voiced = f0[mask].astype(np.float64)
    out: dict[str, float | int | None] = {
        "n_frames": int(f0.shape[0]),
        "n_voiced": int(voiced.shape[0]),
        "voiced_fraction": float(voiced.shape[0] / max(1, f0.shape[0])),
    }
    if voiced.size == 0:
        for key in F0_KEYS:
            if key != "voiced_fraction":
                out[key] = None
        return {"features": out, "source": source}
    voiced_times = times[mask]
    deltas = np.diff(voiced)
    out.update(
        {
            "mean_hz": float(np.mean(voiced)),
            "median_hz": float(np.median(voiced)),
            "std_hz": float(np.std(voiced)),
            "range_hz": float(np.max(voiced) - np.min(voiced)),
            "p05_hz": float(np.percentile(voiced, 5)),
            "p95_hz": float(np.percentile(voiced, 95)),
            "declination_slope_hz_per_s": float(np.polyfit(voiced_times, voiced, deg=1)[0])
            if voiced.size >= 2 and np.ptp(voiced_times) > 0
            else 0.0,
            "delta_mean_abs_hz": float(np.mean(np.abs(deltas))) if deltas.size else 0.0,
            "delta_std_hz": float(np.std(deltas)) if deltas.size else 0.0,
        }
    )
    return {"features": out, "source": source}


def crepe_contour(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    try:
        return torchcrepe_contour(audio, sample_rate)
    except ModuleNotFoundError:
        return crepe_lite_contour(audio, sample_rate)


def torchcrepe_contour(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    import torch
    import torchcrepe

    device = os.environ.get("VOXPROFILE_CREPE_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
    hop_length = max(1, int(sample_rate * 0.01))
    tensor = torch.from_numpy(np.asarray(audio, dtype=np.float32))[None].to(device)
    with torch.inference_mode():
        pitch, periodicity = torchcrepe.predict(
            tensor,
            sample_rate,
            hop_length,
            75.0,
            500.0,
            "tiny",
            return_periodicity=True,
            device=device,
            pad=True,
        )
    f0 = pitch.detach().cpu().numpy().reshape(-1).astype(np.float64)
    confidence = periodicity.detach().cpu().numpy().reshape(-1).astype(np.float64)
    times = np.arange(f0.shape[0], dtype=np.float64) * hop_length / float(sample_rate)
    return times, f0, confidence, f"torchcrepe_contour:floor75_ceil500:device={device}"


def crepe_lite_contour(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    add_voxprofile_to_path()
    import torch
    from audit_pipeline.utils.f0_extractors import (
        crepe_bins_to_frequency,
        crepe_lite_frames,
        load_crepe_lite,
        mask_crepe_bins,
    )

    device = os.environ.get("VOXPROFILE_CREPE_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_crepe_lite("tiny", device)
    tensor = torch.from_numpy(np.asarray(audio, dtype=np.float32))[None].to(device)
    hop = max(1, int(sample_rate * 0.01))
    bins_all: list[np.ndarray] = []
    conf_all: list[np.ndarray] = []
    with torch.inference_mode():
        for frames in crepe_lite_frames(tensor, hop, device):
            probs = model(frames)
            probs = mask_crepe_bins(probs, 75.0, 500.0)
            conf, bins = probs.max(dim=1)
            bins_all.append(bins.detach().cpu().numpy())
            conf_all.append(conf.detach().cpu().numpy())
    bins_np = np.concatenate(bins_all) if bins_all else np.asarray([], dtype=float)
    conf_np = np.concatenate(conf_all) if conf_all else np.asarray([], dtype=float)
    f0 = crepe_bins_to_frequency(bins_np).astype(np.float64)
    times = np.arange(f0.shape[0], dtype=np.float64) * hop / float(sample_rate)
    return times, f0, conf_np.astype(np.float64), f"crepe_lite_contour:floor75_ceil500:device={device}"


def shard_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--num-tasks", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--min-tools", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    records = unique_records(load_pitchfix_records())
    selected = [row for idx, row in enumerate(records) if idx % args.num_tasks == args.task_id]
    if args.limit:
        selected = selected[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.out_dir / "cache/shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"pitch_f0.shard{args.task_id}.jsonl"
    done: set[str] = set()
    if shard_path.exists():
        for row in iter_jsonl(shard_path):
            done.add(str(row.get("voxprofile_utt_id", "")))

    needed = {voxprofile_utt_id(row) for row in selected if voxprofile_utt_id(row) not in done}
    reused = existing_multitool_pitch(needed)
    worker = PitchF0Worker()
    try:
        with shard_path.open("a", encoding="utf-8") as handle:
            for offset, record in enumerate(selected, start=1):
                utt = voxprofile_utt_id(record)
                if utt in done:
                    continue
                row = worker.compute(record, reused_pitch=reused.get(utt), min_tools=args.min_tools)
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                if offset % 25 == 0 or offset == len(selected):
                    handle.flush()
                    print(
                        f"[pitchfix-shard {args.task_id}/{args.num_tasks}] "
                        f"{offset}/{len(selected)} done={len(done) + offset}",
                        flush=True,
                    )
    finally:
        worker.close()
    return 0


def load_pitch_rows_from_shards(out_dir: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted((out_dir / "cache/shards").glob("pitch_f0.shard*.jsonl")):
        for row in iter_jsonl(path):
            rows[str(row["voxprofile_utt_id"])] = row
    return rows


def label_distribution(labels: Iterable[str]) -> dict[str, Any]:
    counts = Counter(str(label or "<missing>").lower() for label in labels)
    total = sum(counts.values())
    return {
        "total": total,
        "counts": {label: int(counts.get(label, 0)) for label in (*PITCH_LABELS, "<missing>")},
        "fractions": {label: float(counts.get(label, 0) / total) if total else 0.0 for label in (*PITCH_LABELS, "<missing>")},
    }


def pitch_distribution_healthy(dist: dict[str, Any]) -> bool:
    frac = dist["fractions"]
    highish = float(frac.get("high", 0.0) + frac.get("very_high", 0.0))
    missing = float(frac.get("<missing>", 0.0))
    return missing <= 0.005 and highish <= 0.55 and float(frac.get("very_high", 0.0)) <= 0.35


def materialize_corrected_caches(out_dir: Path) -> dict[str, Any]:
    records_all = load_pitchfix_records()
    unique = unique_records(records_all)
    rows_by_vox = load_pitch_rows_from_shards(out_dir)
    missing = sorted(voxprofile_utt_id(row) for row in unique if voxprofile_utt_id(row) not in rows_by_vox)
    if missing:
        raise RuntimeError(f"missing pitch/F0 rows for {len(missing)} unique utterances; first={missing[:10]}")

    cache_dir = out_dir / "cache"
    write_jsonl(cache_dir / "pitch_f0_by_vox.jsonl", [rows_by_vox[voxprofile_utt_id(row)] for row in unique])

    old_vox1o_t1 = load_old_t1(A5_DIR / "cache/t1.jsonl")
    old_taska_path = A5B_DIR / "cache/taska_disjoint_raw/t1.jsonl"
    old_taska_t1 = load_old_t1(old_taska_path)
    vox1o_t1_rows: list[dict[str, Any]] = []
    taska_t1_rows: list[dict[str, Any]] = []
    vox1o_f0_rows: list[dict[str, Any]] = []
    taska_f0_rows: list[dict[str, Any]] = []

    for row in load_jsonl(A5_DIR / "cache/utterances.jsonl"):
        utt = str(row["utt_id"])
        vox = voxprofile_utt_id(row)
        pitch_row = rows_by_vox[vox]
        traits = dict(old_vox1o_t1[utt])
        old_pitch = traits.get("pitch_level", "")
        traits["pitch_level"] = str(pitch_row["pitch_level"]).lower()
        vox1o_t1_rows.append(
            {
                "utt_id": utt,
                "voxprofile_utt_id": vox,
                "traits": traits,
                "source": "A5 T1 with pitch_level replaced by canonical multitool pitch",
                "old_pitch_level": old_pitch,
                "pitch_source": pitch_row["pitch_source"],
                "pitch": pitch_row["pitch"],
            }
        )
        vox1o_f0_rows.append(
            {
                "utt_id": utt,
                "voxprofile_utt_id": vox,
                "features": pitch_row["f0_features"],
                "source": pitch_row["f0_source"],
            }
        )

    for row in load_jsonl(TASKA_CACHE / "utterances.jsonl"):
        utt = str(row["utt_id"])
        vox = voxprofile_utt_id(row)
        pitch_row = rows_by_vox[vox]
        traits = dict(old_taska_t1[utt])
        old_pitch = traits.get("pitch_level", "")
        traits["pitch_level"] = str(pitch_row["pitch_level"]).lower()
        taska_t1_rows.append(
            {
                "utt_id": utt,
                "voxprofile_utt_id": vox,
                "traits": traits,
                "source": "Task-A T1 with pitch_level replaced by canonical multitool pitch",
                "old_pitch_level": old_pitch,
                "pitch_source": pitch_row["pitch_source"],
                "pitch": pitch_row["pitch"],
            }
        )
        taska_f0_rows.append(
            {
                "utt_id": utt,
                "voxprofile_utt_id": vox,
                "features": pitch_row["f0_features"],
                "source": pitch_row["f0_source"],
            }
        )

    write_jsonl(cache_dir / "t1.jsonl", vox1o_t1_rows)
    write_jsonl(cache_dir / "f0dyn.jsonl", vox1o_f0_rows)
    write_jsonl(cache_dir / "taska_disjoint_raw/t1.jsonl", taska_t1_rows)
    write_jsonl(cache_dir / "taska_disjoint_raw/f0dyn.jsonl", taska_f0_rows)

    distributions = {
        "vox1o_new": label_distribution(row["traits"]["pitch_level"] for row in vox1o_t1_rows),
        "taska_new": label_distribution(row["traits"]["pitch_level"] for row in taska_t1_rows),
        "combined_new": label_distribution(row["traits"]["pitch_level"] for row in [*vox1o_t1_rows, *taska_t1_rows]),
        "vox1o_old": label_distribution(row["old_pitch_level"] for row in vox1o_t1_rows),
        "taska_old": label_distribution(row["old_pitch_level"] for row in taska_t1_rows),
        "combined_old": label_distribution(row["old_pitch_level"] for row in [*vox1o_t1_rows, *taska_t1_rows]),
    }
    medians = [
        float(row["f0_features"].get("median_hz"))
        for row in rows_by_vox.values()
        if row["f0_features"].get("median_hz") is not None and math.isfinite(float(row["f0_features"].get("median_hz")))
    ]
    summary = {
        "schema": "spkreasoner.pitch_f0_fix.merge",
        "status": "GREEN" if pitch_distribution_healthy(distributions["combined_new"]) else "RED",
        "num_rows_requested": len(records_all),
        "num_unique_audio": len(unique),
        "num_pitch_f0_rows": len(rows_by_vox),
        "pitch_distribution": distributions,
        "robust_f0_median_hz": float(np.median(np.asarray(medians, dtype=np.float64))) if medians else None,
        "canonical_cache_probe": {
            "probe_index_multitool_rows_reused": sum(
                1 for row in rows_by_vox.values() if "probe_index.probe_pitch_multitool" in str(row.get("pitch_source", ""))
            ),
            "reasoner_cache_rows_reused": sum(1 for row in rows_by_vox.values() if "reasoner.probe_cache" in str(row.get("pitch_source", ""))),
            "computed_multitool_rows": sum(1 for row in rows_by_vox.values() if str(row.get("pitch_source", "")) == "voxprofile.MultiToolPitchProbe"),
            "speaker_card_pitch_coverage_checked": card_pitch_coverage(unique),
        },
    }
    write_json(cache_dir / "merge_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if summary["status"] != "GREEN":
        raise RuntimeError("pitch distribution is still degenerate; stopping before ladder")
    return summary


def merge_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    materialize_corrected_caches(args.out_dir)
    return 0

