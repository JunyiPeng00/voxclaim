from __future__ import annotations

import argparse
import json
import math
import os
import socket
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
try:
    import parselmouth
except ImportError:  # optional acoustic backend; required only for live Praat LTF/LTAS extraction
    parselmouth = None  # type: ignore[assignment]
from sklearn.model_selection import KFold

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .pitch_f0_fix import A5B_DIR, A5_DIR, OUT_DIR as PITCHFIX_DIR, TASKA_CACHE, pitch_distribution_healthy
from .rhythm import LmdbAudioResolver, build_rhythm_records, shard_records
from .vox1o_asnorm import asnorm_from_side_scores, centered_cosine_asnorm
from .vox1o_k10_full_ladder import (
    K_COHORT,
    TOP_N,
    cosine_sides,
    load_f0_rows,
    load_t1,
    load_vq_rows,
    raw_t2_matrix,
    score_from_matrix,
    speaker_majority_t1,
    speaker_mean_matrix,
    t1_side_scores,
    t1_trial_scores,
)
from .vox1o_verbalizability import BALANCED_CKPT, BALANCED_CONFIG, F0_KEYS, metric_block, residualize


OUT_DIR = Path("outputs/verbalizability_vox1o_ltf_ltas")
R8_BASELINE = {
    "S_T12": 0.19077,
    "S_T1": 0.22334,
    "S_resid": 0.04586,
    "S_full": 0.01165,
}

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
LTF_LTAS_KEYS = LTF_KEYS + LTAS_KEYS

_RESOLVER: LmdbAudioResolver | None = None


def default_workers() -> int:
    return max(1, min(8, int(os.cpu_count() or 1)))


def _init_worker() -> None:
    global _RESOLVER
    _RESOLVER = LmdbAudioResolver()


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _stats(values: list[float]) -> dict[str, float | None]:
    arr = np.asarray([value for value in values if math.isfinite(value) and value > 0.0], dtype=np.float64)
    if arr.size == 0:
        return {stat: None for stat in LTF_STATS}
    p10, p25, p50, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "mean_hz": float(np.mean(arr)),
        "std_hz": float(np.std(arr)),
        "median_hz": float(p50),
        "p10_hz": float(p10),
        "p90_hz": float(p90),
        "iqr_hz": float(p75 - p25),
    }


def _empty_features() -> dict[str, float | int | None]:
    return {key: None for key in LTF_LTAS_KEYS}


def _quality(duration_sec: float, voiced_fraction: float, ltf_ok: bool, ltas_ok: bool) -> str:
    if duration_sec < 0.30:
        return "too_short"
    if voiced_fraction < 0.05:
        return "low_voicing"
    if not ltf_ok and not ltas_ok:
        return "no_features"
    if not ltf_ok:
        return "low_formant_quality"
    if not ltas_ok:
        return "low_ltas_quality"
    if duration_sec < 1.0 or voiced_fraction < 0.15:
        return "low_quality"
    return "ok"


def ltf_ltas_features(waveform: np.ndarray, sample_rate: int) -> tuple[dict[str, float | int | None], dict[str, Any]]:
    y = np.asarray(waveform, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    duration_sec = float(y.shape[0] / max(1, sample_rate))
    features = _empty_features()
    availability: dict[str, Any] = {
        "audio": True,
        "duration_sec": duration_sec,
        "pitch": False,
        "ltf": False,
        "ltas": False,
        "n_pitch_frames": 0,
        "n_voiced": 0,
        "voiced_fraction": 0.0,
        "quality": "unknown",
        "error": None,
        "ltf_error": None,
        "ltas_error": None,
    }
    if y.size == 0 or duration_sec <= 0.05:
        availability["quality"] = "too_short"
        return features, availability

    y = np.ascontiguousarray(y - float(np.mean(y)), dtype=np.float64)
    try:
        sound = parselmouth.Sound(y, sampling_frequency=sample_rate)
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=500)
        f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
        pitch_times = np.asarray(pitch.xs(), dtype=np.float64)
        voiced_mask = np.isfinite(f0) & (f0 > 0.0)
        voiced_times = pitch_times[voiced_mask] if pitch_times.size == f0.size else np.asarray([], dtype=np.float64)
        availability.update(
            {
                "pitch": True,
                "n_pitch_frames": int(f0.size),
                "n_voiced": int(np.sum(voiced_mask)),
                "voiced_fraction": float(np.mean(voiced_mask)) if f0.size else 0.0,
            }
        )
    except Exception as exc:
        pitch = None
        f0 = np.asarray([], dtype=np.float64)
        pitch_times = np.asarray([], dtype=np.float64)
        voiced_times = np.asarray([], dtype=np.float64)
        availability["error"] = repr(exc)

    try:
        if voiced_times.size:
            formant = sound.to_formant_burg(
                time_step=0.01,
                max_number_of_formants=5,
                maximum_formant=5500,
                window_length=0.025,
                pre_emphasis_from=50,
            )
            by_formant: dict[int, list[float]] = {index: [] for index in range(1, 5)}
            for time_value in voiced_times:
                for formant_index in range(1, 5):
                    value = _finite(formant.get_value_at_time(formant_index, float(time_value)))
                    if value is not None and 50.0 <= value <= 7000.0:
                        by_formant[formant_index].append(value)
            for formant_index, values in by_formant.items():
                for stat, value in _stats(values).items():
                    features[f"ltf_f{formant_index}_{stat}"] = value
            availability["ltf"] = any(len(values) >= 5 for values in by_formant.values())
            availability["ltf_value_counts"] = {f"f{key}": len(value) for key, value in by_formant.items()}
    except Exception as exc:
        availability["ltf_error"] = repr(exc)

    try:
        ltas_values = _ltas_from_voiced_stft(y, sample_rate, pitch_times, f0)
        features.update(ltas_values)
        availability["ltas"] = all(_finite(ltas_values.get(key)) is not None for key in ["ltas_slope_db_per_oct", "ltas_centroid_hz"])
    except Exception as exc:
        availability["ltas_error"] = repr(exc)

    availability["quality"] = _quality(
        duration_sec,
        float(availability.get("voiced_fraction") or 0.0),
        bool(availability.get("ltf")),
        bool(availability.get("ltas")),
    )
    return features, availability


def _frame_signal(y: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame_len = max(128, int(round(0.025 * sample_rate)))
    hop = max(1, int(round(0.010 * sample_rate)))
    if y.size < frame_len:
        y = np.pad(y, (0, frame_len - y.size))
    n_frames = 1 + (y.size - frame_len) // hop
    starts = np.arange(n_frames, dtype=np.int64) * hop
    frame_idx = starts[:, None] + np.arange(frame_len, dtype=np.int64)[None, :]
    frames = y[frame_idx]
    window = np.hanning(frame_len).astype(np.float64)
    centers = (starts + frame_len / 2.0) / float(sample_rate)
    return frames * window[None, :], centers, np.fft.rfftfreq(frame_len, d=1.0 / sample_rate)


def _band_energy(power: np.ndarray, freqs: np.ndarray, low: float, high: float) -> float:
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return 0.0
    return float(np.sum(power[mask]))


def _db(value: float, eps: float = 1e-20) -> float:
    return float(10.0 * np.log10(max(float(value), eps)))


def _ltas_from_voiced_stft(
    y: np.ndarray,
    sample_rate: int,
    pitch_times: np.ndarray,
    f0: np.ndarray,
) -> dict[str, float | None]:
    frames, centers, freqs = _frame_signal(y, sample_rate)
    if frames.size == 0:
        return {key: None for key in LTAS_KEYS}
    if pitch_times.size and f0.size and pitch_times.size == f0.size:
        interp_f0 = np.interp(centers, pitch_times, f0, left=0.0, right=0.0)
        keep = interp_f0 > 0.0
    else:
        keep = np.ones(centers.shape[0], dtype=bool)
    if int(np.sum(keep)) < 3:
        return {key: None for key in LTAS_KEYS}
    spectrum = np.abs(np.fft.rfft(frames[keep], axis=1)) ** 2
    power = np.mean(spectrum, axis=0).astype(np.float64)
    power = np.maximum(power, 1e-20)
    total = float(np.sum(power))
    if not math.isfinite(total) or total <= 0.0:
        return {key: None for key in LTAS_KEYS}

    slope_mask = (freqs >= 100.0) & (freqs <= min(8000.0, sample_rate / 2.0)) & np.isfinite(power)
    if np.sum(slope_mask) >= 2:
        x = np.log2(freqs[slope_mask] / 1000.0)
        y_db = 10.0 * np.log10(power[slope_mask])
        slope = float(np.polyfit(x, y_db, deg=1)[0])
    else:
        slope = None

    low_1 = _band_energy(power, freqs, 0.0, 1000.0)
    high_1 = _band_energy(power, freqs, 1000.0, min(8000.0, sample_rate / 2.0) + 1.0)
    low_2 = _band_energy(power, freqs, 0.0, 2000.0)
    high_2 = _band_energy(power, freqs, 2000.0, min(8000.0, sample_rate / 2.0) + 1.0)
    low_hamm = power[(freqs >= 0.0) & (freqs < 2000.0)]
    high_hamm = power[(freqs >= 2000.0) & (freqs < min(5000.0, sample_rate / 2.0) + 1.0)]
    hammarberg = _db(float(np.max(low_hamm))) - _db(float(np.max(high_hamm))) if low_hamm.size and high_hamm.size else None
    centroid = float(np.sum(freqs * power) / total)
    cdf = np.cumsum(power)
    roll_idx = int(np.searchsorted(cdf, 0.85 * total, side="left"))
    roll_idx = min(max(roll_idx, 0), freqs.size - 1)
    rolloff = float(freqs[roll_idx])
    non_dc = power[freqs > 0.0]
    flatness = float(np.exp(np.mean(np.log(non_dc))) / max(np.mean(non_dc), 1e-20)) if non_dc.size else None
    prob = power / total
    entropy = float(-np.sum(prob * np.log(np.maximum(prob, 1e-20))) / np.log(max(2, prob.size)))
    return {
        "ltas_slope_db_per_oct": slope,
        "ltas_alpha_ratio_db": _db(high_1) - _db(low_1),
        "ltas_hammarberg_index_db": hammarberg,
        "ltas_centroid_hz": centroid,
        "ltas_rolloff85_hz": rolloff,
        "ltas_flatness": flatness,
        "ltas_entropy": entropy,
        "ltas_band_0_1k_db": _db(low_1),
        "ltas_band_1_2k_db": _db(_band_energy(power, freqs, 1000.0, 2000.0)),
        "ltas_band_2_4k_db": _db(_band_energy(power, freqs, 2000.0, 4000.0)),
        "ltas_band_4_8k_db": _db(_band_energy(power, freqs, 4000.0, min(8000.0, sample_rate / 2.0) + 1.0)),
        "ltas_band_0_2k_to_2_8k_db": _db(low_2) - _db(high_2),
    }


def ltf_ltas_row(record: dict[str, Any], waveform: np.ndarray, sample_rate: int) -> dict[str, Any]:
    features, availability = ltf_ltas_features(waveform, sample_rate)
    return {
        "utt_id": str(record["utt_id"]),
        "voxprofile_utt_id": str(record.get("voxprofile_utt_id") or ""),
        "corpus": str(record.get("corpus") or ""),
        "speaker_id": str(record.get("speaker_id") or ""),
        "ltf_ltas_sources": record.get("ltf_ltas_sources", [record.get("ltf_ltas_source", "")]),
        "features": features,
        "availability": availability,
        "source": {
            "ltf": "parselmouth.Sound.to_formant_burg over voiced pitch frames",
            "ltas": "voiced-frame averaged Hann-window FFT spectrum",
        },
    }


def failed_ltf_ltas_row(record: dict[str, Any], error: Exception | str) -> dict[str, Any]:
    return {
        "utt_id": str(record["utt_id"]),
        "voxprofile_utt_id": str(record.get("voxprofile_utt_id") or ""),
        "corpus": str(record.get("corpus") or ""),
        "speaker_id": str(record.get("speaker_id") or ""),
        "ltf_ltas_sources": record.get("ltf_ltas_sources", [record.get("ltf_ltas_source", "")]),
        "features": _empty_features(),
        "availability": {
            "audio": False,
            "pitch": False,
            "ltf": False,
            "ltas": False,
            "duration_sec": None,
            "n_pitch_frames": 0,
            "n_voiced": 0,
            "voiced_fraction": 0.0,
            "quality": "audio_error",
            "error": repr(error),
        },
        "source": {
            "ltf": "parselmouth.Sound.to_formant_burg over voiced pitch frames",
            "ltas": "voiced-frame averaged Hann-window FFT spectrum",
        },
    }


def build_ltf_ltas_records(record_set: str = "main") -> list[dict[str, Any]]:
    record_set = record_set.lower().strip()
    if record_set == "main":
        rows = []
        for row in build_rhythm_records():
            sources = row.get("rhythm_sources", [row.get("rhythm_source", "")])
            rows.append({**row, "ltf_ltas_sources": sources, "ltf_ltas_source": ",".join(sources)})
        return rows
    if record_set == "cohort":
        rows = []
        for row in load_jsonl(A5B_DIR / "cache/voxceleb2_k10_svfull_records.jsonl"):
            rows.append({**row, "ltf_ltas_sources": ["voxceleb2_k10"], "ltf_ltas_source": "voxceleb2_k10"})
        return rows
    raise ValueError(f"unknown record_set={record_set!r}; expected main|cohort")


def shard_path(out_dir: Path, node_index: int, record_set: str) -> Path:
    stem = "ltf_ltas" if record_set == "main" else f"ltf_ltas_{record_set}"
    return out_dir / "cache" / f"{stem}.shard{node_index}.jsonl"


def merged_path(out_dir: Path, record_set: str) -> Path:
    name = "ltf_ltas.jsonl" if record_set == "main" else f"ltf_ltas_{record_set}.jsonl"
    return out_dir / "cache" / name


def existing_utt_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("utt_id"):
                done.add(str(row["utt_id"]))
    return done


def _extract_record(record: dict[str, Any]) -> dict[str, Any]:
    global _RESOLVER
    if _RESOLVER is None:
        _RESOLVER = LmdbAudioResolver()
    try:
        sample = _RESOLVER.load(record)
        return ltf_ltas_row(sample.record, sample.waveform, sample.sample_rate)
    except Exception as exc:
        return failed_ltf_ltas_row(record, exc)


def extract_shard(
    node_index: int,
    num_nodes: int,
    out_dir: Path = OUT_DIR,
    record_set: str = "main",
    workers: int | None = None,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    record_set = record_set.lower().strip()
    records = build_ltf_ltas_records(record_set)
    shard = shard_records(records, node_index, num_nodes)
    if limit is not None:
        shard = shard[:limit]
    out_dir.joinpath("cache").mkdir(parents=True, exist_ok=True)
    out_path = shard_path(out_dir, node_index, record_set)
    expected_ids = {str(row["utt_id"]) for row in shard}
    done = set() if force else existing_utt_ids(out_path)
    stale_existing = bool(done - expected_ids)
    if stale_existing and not force:
        print(
            f"[ltf-ltas] {out_path} has {len(done - expected_ids)} rows outside shard {node_index}/{num_nodes}; rewriting",
            flush=True,
        )
        done = set()
        force = True
    pending = [row for row in shard if str(row["utt_id"]) not in done]
    n_workers = default_workers() if workers is None or workers <= 0 else int(workers)
    started = time.time()
    written = 0
    mode = "w" if force else "a"
    with out_path.open(mode, encoding="utf-8") as handle:
        if pending:
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
                futures = [pool.submit(_extract_record, record) for record in pending]
                for index, future in enumerate(as_completed(futures), start=1):
                    row = future.result()
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    written += 1
                    done_now = len(done) + written
                    if done_now % 64 == 0 or index == len(futures):
                        handle.flush()
                        print(
                            f"[ltf-ltas] {record_set} shard {node_index}/{num_nodes} {done_now}/{len(shard)}",
                            flush=True,
                        )
    return {
        "record_set": record_set,
        "node_index": node_index,
        "num_nodes": num_nodes,
        "records_total": len(records),
        "shard_size": len(shard),
        "already_done": len(done),
        "written": written,
        "workers": n_workers,
        "out_path": str(out_path),
        "stale_existing_rewritten": stale_existing,
        "elapsed_sec": time.time() - started,
    }


def availability_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    quality_counts: dict[str, int] = {}
    audio = pitch = ltf = ltas = both = 0
    voiced_fractions: list[float] = []
    finite_by_key = {key: 0 for key in LTF_LTAS_KEYS}
    for row in rows:
        availability = row.get("availability", {})
        features = row.get("features", {})
        audio += int(bool(availability.get("audio")))
        pitch += int(bool(availability.get("pitch")))
        ltf += int(bool(availability.get("ltf")))
        ltas += int(bool(availability.get("ltas")))
        both += int(bool(availability.get("ltf")) and bool(availability.get("ltas")))
        quality = str(availability.get("quality") or "unknown")
        quality_counts[quality] = quality_counts.get(quality, 0) + 1
        vf = _finite(availability.get("voiced_fraction"))
        if vf is not None:
            voiced_fractions.append(vf)
        for key in LTF_LTAS_KEYS:
            if _finite(features.get(key)) is not None:
                finite_by_key[key] += 1
    denom = max(1, total)
    return {
        "total": total,
        "audio": {"count": audio, "fraction": audio / denom},
        "pitch": {"count": pitch, "fraction": pitch / denom},
        "ltf": {"count": ltf, "fraction": ltf / denom},
        "ltas": {"count": ltas, "fraction": ltas / denom},
        "ltf_and_ltas": {"count": both, "fraction": both / denom},
        "quality_counts": quality_counts,
        "voiced_fraction_median": float(np.median(voiced_fractions)) if voiced_fractions else None,
        "finite_feature_counts": finite_by_key,
    }


def merge_shards(out_dir: Path = OUT_DIR, num_nodes: int = 10, record_set: str = "main") -> dict[str, Any]:
    record_set = record_set.lower().strip()
    records = build_ltf_ltas_records(record_set)
    expected = {str(row["utt_id"]) for row in records}
    rows_by_utt: dict[str, dict[str, Any]] = {}
    shard_counts: dict[str, int] = {}
    duplicates: list[str] = []
    missing_shards: list[int] = []
    for node_index in range(num_nodes):
        path = shard_path(out_dir, node_index, record_set)
        if not path.exists():
            missing_shards.append(node_index)
            continue
        expected_shard = {str(row["utt_id"]) for row in shard_records(records, node_index, num_nodes)}
        seen_shard: set[str] = set()
        count = 0
        for row in iter_jsonl(path):
            count += 1
            utt_id = str(row["utt_id"])
            seen_shard.add(utt_id)
            if utt_id in rows_by_utt:
                duplicates.append(utt_id)
            rows_by_utt[utt_id] = row
        wrong_shard = sorted(seen_shard - expected_shard)
        if wrong_shard:
            raise RuntimeError(f"{path} contains {len(wrong_shard)} rows outside shard {node_index}/{num_nodes}; first={wrong_shard[:5]}")
        shard_counts[str(node_index)] = count
    if missing_shards:
        raise FileNotFoundError(f"missing {record_set} shard files: {missing_shards}")
    missing = sorted(expected - set(rows_by_utt))
    extra = sorted(set(rows_by_utt) - expected)
    if duplicates or missing or extra:
        raise RuntimeError(f"bad {record_set} coverage duplicates={len(duplicates)} missing={len(missing)} extra={len(extra)}")
    rows = [rows_by_utt[utt_id] for utt_id in sorted(rows_by_utt)]
    write_jsonl(merged_path(out_dir, record_set), rows)
    summary = {
        "schema": "spkreasoner.ltf_ltas.merge",
        "record_set": record_set,
        "num_tasks": num_nodes,
        "expected": len(expected),
        "merged": len(rows),
        "shard_counts": shard_counts,
        "duplicates": len(duplicates),
        "missing": len(missing),
        "extra": len(extra),
        "missing_shards": missing_shards,
        "availability": availability_summary(rows),
    }
    write_json(out_dir / f"merge_summary_{record_set}.json", summary)
    if record_set == "main":
        write_json(out_dir / "merge_summary.json", summary)
    return summary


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
    for row_index, utt_id in enumerate(utt_ids):
        row = rows_by_utt.get(utt_id)
        if row is None:
            continue
        present += 1
        features = row.get("features", {})
        for col_index, key in enumerate(keys):
            value = _finite(features.get(key))
            if value is not None:
                mat[row_index, col_index] = value
    if fill_values is None:
        with np.errstate(all="ignore"):
            fill_values = np.nanmedian(mat, axis=0)
        fill_values = np.where(np.isfinite(fill_values), fill_values, 0.0)
    inds = np.where(~np.isfinite(mat))
    if inds[0].size:
        mat[inds] = np.take(fill_values, inds[1])
    finite_counts = np.sum(np.isfinite(mat), axis=0)
    return mat, fill_values, {"present_rows": present, "total_rows": len(utt_ids), "finite_counts_after_fill": finite_counts.astype(int).tolist()}


def standardize_trial_and_cohort(trial_raw: np.ndarray, cohort_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stacked = np.concatenate([trial_raw, cohort_raw], axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0) + 1e-8
    return (trial_raw - mean) / std, (cohort_raw - mean) / std, mean, std


def t2_candidate_scores(
    name: str,
    trials: list[dict[str, Any]],
    utt_index: dict[str, int],
    trial_raw: np.ndarray,
    cohort_raw: np.ndarray,
    s_t1_base: np.ndarray,
    s_t1_side: np.ndarray,
) -> dict[str, Any]:
    trial_mat, cohort_mat, mean, std = standardize_trial_and_cohort(trial_raw, cohort_raw)
    base = score_from_matrix(trials, utt_index, trial_mat)
    side = cosine_sides(trial_mat, cohort_mat)
    norm, side_means, side_stds = asnorm_from_side_scores(trials, utt_index, base, side, TOP_N)
    t1_mu, t1_sigma = float(s_t1_base.mean()), float(s_t1_base.std() + 1e-8)
    t2_mu, t2_sigma = float(base.mean()), float(base.std() + 1e-8)
    t12_base = (s_t1_base - t1_mu) / t1_sigma + (base - t2_mu) / t2_sigma
    t12_side = (s_t1_side - t1_mu) / t1_sigma + (side - t2_mu) / t2_sigma
    t12_norm, _means, _stds = asnorm_from_side_scores(trials, utt_index, t12_base, t12_side, TOP_N)
    return {
        "name": name,
        "matrix_mean": mean,
        "matrix_std": std,
        "S_T2": {"base": base, "side": side, "norm": norm, "side_means": side_means, "side_stds": side_stds},
        "S_T12": {"base": t12_base, "side": t12_side, "norm": t12_norm},
    }


def metric_delta(new: dict[str, float], old: dict[str, float]) -> dict[str, float]:
    return {key: float(new[key]) - float(old[key]) for key in new if key in old}


def load_r8_metrics() -> dict[str, Any]:
    metrics_path = PITCHFIX_DIR / "metrics_full_ladder.json"
    report_path = PITCHFIX_DIR / "report.md"
    required = [
        metrics_path,
        report_path,
        PITCHFIX_DIR / "trial_scores_full_ladder.jsonl",
        PITCHFIX_DIR / "cache/t1.jsonl",
        PITCHFIX_DIR / "cache/f0dyn.jsonl",
        PITCHFIX_DIR / "cache/taska_disjoint_raw/t1.jsonl",
        PITCHFIX_DIR / "cache/taska_disjoint_raw/f0dyn.jsonl",
        PITCHFIX_DIR / "cache/named_direction_fit_svfull.npz",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"R8 pitchfix artifacts are absent; missing={missing}")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if payload.get("status") != "GREEN":
        raise RuntimeError(f"R8 pitchfix baseline is not GREEN: status={payload.get('status')}")
    pitchfix = payload.get("pitchfix") or {}
    combined_new = (pitchfix.get("pitch_distribution") or {}).get("combined_new")
    if combined_new and not pitch_distribution_healthy(combined_new):
        raise RuntimeError("R8 pitchfix pitch distribution is not healthy")
    metrics = payload.get("score_metrics_asnorm") or {}
    for key, expected in R8_BASELINE.items():
        got = float(metrics.get(key, {}).get("eer", float("nan")))
        if not math.isfinite(got) or abs(got - expected) > 0.005:
            raise RuntimeError(f"R8 baseline mismatch for {key}: got EER={got}, expected around={expected}")
    return payload


def load_named_fit(path: Path) -> dict[str, Any]:
    payload = np.load(path, allow_pickle=True)
    return {
        "embedding_mean": payload["embedding_mean"].astype(np.float64),
        "basis": payload["basis"].astype(np.float64),
        "rank": int(payload["rank"][0]),
    }


def ridge_fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float,
) -> np.ndarray:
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


def residual_explanation(
    trials: list[dict[str, Any]],
    labels: np.ndarray,
    utt_ids: list[str],
    utt_index: dict[str, int],
    trial_resid: np.ndarray,
    taska_resid: np.ndarray,
    feature_rows: dict[str, dict[str, Any]],
    cohort_rows: dict[str, dict[str, Any]],
    k10_records: list[dict[str, Any]],
    speaker_ids: list[str],
    keys: list[str],
) -> dict[str, Any]:
    taska_records = load_jsonl(TASKA_CACHE / "utterances.jsonl")
    taska_utt_ids = [str(row["utt_id"]) for row in taska_records]
    k10_utt_ids = [str(row["utt_id"]) for row in k10_records]
    task_x, fill, task_avail = raw_feature_matrix(feature_rows, taska_utt_ids, keys)
    trial_x, _fill_trial, trial_avail = raw_feature_matrix(feature_rows, utt_ids, keys, fill_values=fill)
    k10_x, _fill_k10, cohort_avail = raw_feature_matrix(cohort_rows, k10_utt_ids, keys, fill_values=fill)

    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    folds = KFold(n_splits=5, shuffle=True, random_state=606060)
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
    k10_pred_utt = ridge_fit_predict(task_x, taska_resid, k10_x, best_alpha)
    k10_pred_by_utt = {utt_id: k10_pred_utt[index] for index, utt_id in enumerate(k10_utt_ids)}
    cohort_pred = speaker_mean_matrix(k10_records, speaker_ids, k10_pred_by_utt)
    pred_mean_vec = cohort_pred.mean(axis=0)
    pred_asnorm = centered_cosine_asnorm(trials, utt_index, trial_pred, cohort_pred, pred_mean_vec, TOP_N)
    pred_raw = score_from_matrix(trials, utt_index, trial_pred)
    return {
        "num_features": len(keys),
        "best_alpha": float(best_alpha),
        "cv_taska_r2": variance_r2(taska_resid, task_pred),
        "cv_taska_alpha_scores": alpha_scores,
        "vox1o_r2_train_taska": variance_r2(trial_resid, trial_pred),
        "predicted_residual_raw_metrics": metric_block(pred_raw, labels),
        "predicted_residual_asnorm_metrics": metric_block(pred_asnorm["norm"], labels),
        "availability": {
            "taska": task_avail,
            "vox1o": trial_avail,
            "cohort": cohort_avail,
        },
    }


def score_ltf_ltas(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    r8_payload = load_r8_metrics()
    source_cache = A5B_DIR / "cache"
    feature_rows = load_feature_rows(merged_path(out_dir, "main"))
    cohort_feature_path = merged_path(out_dir, "cohort")
    if not cohort_feature_path.exists():
        raise FileNotFoundError(
            f"missing {cohort_feature_path}; AS-Norm T2' requires LTF/LTAS features for the VoxCeleb2 K10 cohort"
        )
    cohort_rows = load_feature_rows(cohort_feature_path)

    trials = load_jsonl(A5_DIR / "cache/trials.jsonl")
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    trial_payload = np.load(source_cache / "vox1o_trial_svfull_embeddings.npz", allow_pickle=True)
    utt_ids = [str(item) for item in trial_payload["utt_ids"].tolist()]
    utt_index = {utt_id: idx for idx, utt_id in enumerate(utt_ids)}
    trial_emb = trial_payload["embeddings"].astype(np.float64)
    cohort_payload = np.load(source_cache / "voxceleb2_k10_svfull_cohort.npz", allow_pickle=True)
    speaker_ids = [str(item) for item in cohort_payload["speaker_ids"].tolist()]
    cohort_emb = cohort_payload["speaker_embeddings"].astype(np.float64)
    cohort_mean_vec = cohort_payload["mean_vec"].astype(np.float64)
    k10_records = load_jsonl(source_cache / "voxceleb2_k10_svfull_records.jsonl")
    k10_utt_ids = [str(row["utt_id"]) for row in k10_records]

    k10_raw_cache = source_cache / "voxceleb2_k10_raw"
    trial_t1 = load_t1(PITCHFIX_DIR / "cache/t1.jsonl")
    cohort_t1_utt = load_t1(k10_raw_cache / "t1.jsonl")
    cohort_t1_by_speaker = speaker_majority_t1(k10_records, cohort_t1_utt)
    cohort_t1 = [cohort_t1_by_speaker[speaker] for speaker in speaker_ids]
    s_t1_base = t1_trial_scores(trials, trial_t1)
    s_t1_side = t1_side_scores(utt_ids, trial_t1, cohort_t1)
    s_t1_norm, _t1_means, _t1_stds = asnorm_from_side_scores(trials, utt_index, s_t1_base, s_t1_side, TOP_N)

    trial_vq, trial_vq_labels = load_vq_rows(A5_DIR / "cache/vq25.jsonl")
    trial_f0 = load_f0_rows(PITCHFIX_DIR / "cache/f0dyn.jsonl")
    k10_vq, k10_vq_labels = load_vq_rows(k10_raw_cache / "vq25.jsonl")
    if trial_vq_labels != k10_vq_labels:
        raise ValueError("VQ25 label order mismatch between trial and K10 cohort")
    k10_f0 = load_f0_rows(k10_raw_cache / "f0dyn.jsonl")
    trial_t2_raw, f0_fill = raw_t2_matrix(utt_ids, trial_vq, trial_f0)
    k10_t2_utt_raw, _ = raw_t2_matrix(k10_utt_ids, k10_vq, k10_f0, f0_fill=f0_fill)
    k10_t2_by_utt = {utt_id: k10_t2_utt_raw[idx] for idx, utt_id in enumerate(k10_utt_ids)}
    k10_t2_raw = speaker_mean_matrix(k10_records, speaker_ids, k10_t2_by_utt)

    ltf_trial_raw, ltf_fill, ltf_trial_avail = raw_feature_matrix(feature_rows, utt_ids, LTF_KEYS)
    ltf_k10_utt_raw, _ltf_fill2, ltf_cohort_avail = raw_feature_matrix(cohort_rows, k10_utt_ids, LTF_KEYS, fill_values=ltf_fill)
    ltf_k10_by_utt = {utt_id: ltf_k10_utt_raw[idx] for idx, utt_id in enumerate(k10_utt_ids)}
    ltf_k10_raw = speaker_mean_matrix(k10_records, speaker_ids, ltf_k10_by_utt)

    ltas_trial_raw, ltas_fill, ltas_trial_avail = raw_feature_matrix(feature_rows, utt_ids, LTAS_KEYS)
    ltas_k10_utt_raw, _ltas_fill2, ltas_cohort_avail = raw_feature_matrix(cohort_rows, k10_utt_ids, LTAS_KEYS, fill_values=ltas_fill)
    ltas_k10_by_utt = {utt_id: ltas_k10_utt_raw[idx] for idx, utt_id in enumerate(k10_utt_ids)}
    ltas_k10_raw = speaker_mean_matrix(k10_records, speaker_ids, ltas_k10_by_utt)

    candidate_raw = {
        "baseline": (trial_t2_raw, k10_t2_raw),
        "ltf_only": (ltf_trial_raw, ltf_k10_raw),
        "ltas_only": (ltas_trial_raw, ltas_k10_raw),
        "t2_plus_ltf": (np.concatenate([trial_t2_raw, ltf_trial_raw], axis=1), np.concatenate([k10_t2_raw, ltf_k10_raw], axis=1)),
        "t2_plus_ltas": (np.concatenate([trial_t2_raw, ltas_trial_raw], axis=1), np.concatenate([k10_t2_raw, ltas_k10_raw], axis=1)),
        "t2_plus_ltf_ltas": (
            np.concatenate([trial_t2_raw, ltf_trial_raw, ltas_trial_raw], axis=1),
            np.concatenate([k10_t2_raw, ltf_k10_raw, ltas_k10_raw], axis=1),
        ),
    }
    candidates = {
        name: t2_candidate_scores(name, trials, utt_index, trial_raw, cohort_raw, s_t1_base, s_t1_side)
        for name, (trial_raw, cohort_raw) in candidate_raw.items()
    }

    s_full = centered_cosine_asnorm(trials, utt_index, trial_emb, cohort_emb, cohort_mean_vec, TOP_N)
    named_fit = load_named_fit(PITCHFIX_DIR / "cache/named_direction_fit_svfull.npz")
    trial_resid = residualize(trial_emb, named_fit)
    cohort_resid = residualize(cohort_emb, named_fit)
    resid_mean_vec = residualize(cohort_mean_vec.reshape(1, -1), named_fit)[0]
    s_resid = centered_cosine_asnorm(trials, utt_index, trial_resid, cohort_resid, resid_mean_vec, TOP_N)

    score_metrics: dict[str, dict[str, float]] = {
        "S_T1": metric_block(s_t1_norm, labels),
        "S_full": metric_block(s_full["norm"], labels),
        "S_resid": metric_block(s_resid["norm"], labels),
    }
    score_metrics_base: dict[str, dict[str, float]] = {}
    for name, block in candidates.items():
        suffix = {
            "baseline": "",
            "ltf_only": "_LTF_only",
            "ltas_only": "_LTAS_only",
            "t2_plus_ltf": "_plus_LTF",
            "t2_plus_ltas": "_plus_LTAS",
            "t2_plus_ltf_ltas": "_plus_LTF_LTAS",
        }[name]
        score_metrics[f"S_T2{suffix}"] = metric_block(block["S_T2"]["norm"], labels)
        score_metrics_base[f"S_T2{suffix}"] = metric_block(block["S_T2"]["base"], labels)
        if name not in {"ltf_only", "ltas_only"}:
            score_metrics[f"S_T12{suffix}"] = metric_block(block["S_T12"]["norm"], labels)
            score_metrics_base[f"S_T12{suffix}"] = metric_block(block["S_T12"]["base"], labels)

    r8_metrics = r8_payload["score_metrics_asnorm"]
    deltas_vs_r8 = {
        "S_T2": metric_delta(score_metrics["S_T2"], r8_metrics["S_T2"]),
        "S_T12": metric_delta(score_metrics["S_T12"], r8_metrics["S_T12"]),
        "S_T2_plus_LTF_LTAS": metric_delta(score_metrics["S_T2_plus_LTF_LTAS"], r8_metrics["S_T2"]),
        "S_T12_plus_LTF_LTAS": metric_delta(score_metrics["S_T12_plus_LTF_LTAS"], r8_metrics["S_T12"]),
    }

    taska_payload = np.load(source_cache / "taska_disjoint_svfull_embeddings.npz", allow_pickle=True)
    taska_emb = taska_payload["embeddings"].astype(np.float64)
    taska_resid = residualize(taska_emb, named_fit)
    residual = {
        "ltf": residual_explanation(trials, labels, utt_ids, utt_index, trial_resid, taska_resid, feature_rows, cohort_rows, k10_records, speaker_ids, LTF_KEYS),
        "ltas": residual_explanation(trials, labels, utt_ids, utt_index, trial_resid, taska_resid, feature_rows, cohort_rows, k10_records, speaker_ids, LTAS_KEYS),
        "ltf_ltas": residual_explanation(
            trials,
            labels,
            utt_ids,
            utt_index,
            trial_resid,
            taska_resid,
            feature_rows,
            cohort_rows,
            k10_records,
            speaker_ids,
            LTF_KEYS + LTAS_KEYS,
        ),
    }

    baseline_eer = float(r8_metrics["S_T12"]["eer"])
    enriched_eer = float(score_metrics["S_T12_plus_LTF_LTAS"]["eer"])
    delta_eer = enriched_eer - baseline_eer
    if delta_eer <= -0.003:
        path_a_status = "KEEP_STRONG"
        path_a_verdict = "Path A: KEEP in T2; S_T12 improves by at least 0.3 EER pp under SV-full K10 AS-Norm."
    elif delta_eer <= 0.003:
        path_a_status = "KEEP_WEAK"
        path_a_verdict = "Path A: KEEP is defensible; S_T12 stays within the 0.3 EER pp no-dilution gate."
    else:
        path_a_status = "REJECT"
        path_a_verdict = "Path A: do not add to T2; S_T12 dilutes by more than 0.3 EER pp."
    best_r2 = float(residual["ltf_ltas"]["cv_taska_r2"])
    if best_r2 >= 0.05:
        path_b_status = "MEANINGFUL"
        path_b_verdict = "Path B: meaningful residual-explanation signal; report the cross-validated residual R^2."
    elif best_r2 > 0.0:
        path_b_status = "WEAK_POSITIVE"
        path_b_verdict = "Path B: weak positive residual-explanation signal; report as limited explanatory evidence."
    else:
        path_b_status = "NEGATIVE"
        path_b_verdict = "Path B: no positive cross-validated residual-explanation signal."
    final_recommendation = (
        "T2 := VQ25+robust-F0+LTF+LTAS; also report residual-explanation R^2."
        if path_a_status.startswith("KEEP") and path_b_status != "NEGATIVE"
        else "T2 := VQ25+robust-F0+LTF+LTAS under the no-dilution gate."
        if path_a_status.startswith("KEEP")
        else "T2 := VQ25+robust-F0; report LTF/LTAS as residual-explanation only."
        if path_b_status != "NEGATIVE"
        else "T2 := VQ25+robust-F0; record LTF/LTAS as a negative ablation alongside rhythm."
    )

    rows = []
    for idx, trial in enumerate(trials):
        row = dict(trial)
        row["S_T1_asnorm"] = float(s_t1_norm[idx])
        row["S_full_asnorm"] = float(s_full["norm"][idx])
        row["S_resid_asnorm"] = float(s_resid["norm"][idx])
        for name, block in candidates.items():
            suffix = {
                "baseline": "",
                "ltf_only": "_LTF_only",
                "ltas_only": "_LTAS_only",
                "t2_plus_ltf": "_plus_LTF",
                "t2_plus_ltas": "_plus_LTAS",
                "t2_plus_ltf_ltas": "_plus_LTF_LTAS",
            }[name]
            row[f"S_T2{suffix}_asnorm"] = float(block["S_T2"]["norm"][idx])
            row[f"S_T2{suffix}_mean_norm_base"] = float(block["S_T2"]["base"][idx])
            if name not in {"ltf_only", "ltas_only"}:
                row[f"S_T12{suffix}_asnorm"] = float(block["S_T12"]["norm"][idx])
                row[f"S_T12{suffix}_mean_norm_base"] = float(block["S_T12"]["base"][idx])
        rows.append(row)
    write_jsonl(out_dir / "trial_scores_full_ladder.jsonl", rows)

    main_summary = json.loads((out_dir / "merge_summary_main.json").read_text(encoding="utf-8")) if (out_dir / "merge_summary_main.json").exists() else None
    cohort_summary = json.loads((out_dir / "merge_summary_cohort.json").read_text(encoding="utf-8")) if (out_dir / "merge_summary_cohort.json").exists() else None
    payload = {
        "schema": "spkreasoner.verbalizability_vox1o_ltf_ltas",
        "status": "GREEN" if path_a_status.startswith("KEEP") or path_b_status != "NEGATIVE" else "YELLOW",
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
            "embedding_cache_reused_from": str(source_cache),
            "pitchfix_cache_reused_from": str(PITCHFIX_DIR / "cache"),
        },
        "trial_count": len(trials),
        "trial_utterances": len(utt_ids),
        "cohort_speakers": len(speaker_ids),
        "feature_names": {"ltf": LTF_KEYS, "ltas": LTAS_KEYS},
        "feature_availability": {
            "main": main_summary.get("availability") if isinstance(main_summary, dict) else availability_summary(list(feature_rows.values())),
            "cohort": cohort_summary.get("availability") if isinstance(cohort_summary, dict) else availability_summary(list(cohort_rows.values())),
            "matrix": {
                "ltf_trial": ltf_trial_avail,
                "ltf_cohort": ltf_cohort_avail,
                "ltas_trial": ltas_trial_avail,
                "ltas_cohort": ltas_cohort_avail,
            },
        },
        "r8_baseline_metrics_asnorm": r8_metrics,
        "score_metrics_asnorm": score_metrics,
        "score_metrics_mean_norm_base": score_metrics_base,
        "delta_vs_r8": deltas_vs_r8,
        "residual_explanation": residual,
        "path_a": {
            "status": path_a_status,
            "baseline_s_t12_eer": baseline_eer,
            "enriched_s_t12_eer": enriched_eer,
            "delta_eer": float(delta_eer),
            "delta_eer_pp": float(100.0 * delta_eer),
            "verdict": path_a_verdict,
        },
        "path_b": {
            "status": path_b_status,
            "r2_ltf_ltas": best_r2,
            "verdict": path_b_verdict,
        },
        "final_recommendation": final_recommendation,
        "notes": [
            "Baseline T1/F0 uses R8 corrected multitool pitch and CREPE-style robust F0 from outputs/verbalizability_vox1o_pitchfix.",
            "T2' AS-Norm side scores use LTF/LTAS extracted for the same VoxCeleb2 K10 cohort used by R8; no ASR or GPU is used for LTF/LTAS extraction.",
            "LTF is Praat Burg formants over voiced frames; LTAS is a voiced-frame averaged FFT spectrum with tilt and band-energy summaries.",
            "Path B fits ridge maps from Task-A LTF/LTAS to R8 residual embeddings and reports cross-validated R^2 plus predicted-residual SV discriminability.",
        ],
    }
    write_json(out_dir / "metrics_full_ladder.json", payload)
    write_report(out_dir / "report.md", payload)
    print((out_dir / "report.md").read_text(encoding="utf-8"), flush=True)
    return payload


def _fmt_metrics(metrics: dict[str, float]) -> str:
    return (
        f"{100.0 * metrics['eer']:.3f} | {metrics['min_dcf_0p01']:.6f} | "
        f"{metrics['cllr_min']:.6f} | {metrics['cllr_actual']:.6f} | {metrics['auc']:.6f}"
    )


def write_report(path: Path, payload: dict[str, Any]) -> None:
    metrics = payload["score_metrics_asnorm"]
    base = payload["score_metrics_mean_norm_base"]
    r8 = payload["r8_baseline_metrics_asnorm"]
    delta = payload["delta_vs_r8"]
    residual = payload["residual_explanation"]
    avail_main = payload["feature_availability"]["main"]
    avail_cohort = payload["feature_availability"]["cohort"]
    lines = [
        "# Vox1-O LTF/LTAS A.6 SV-Full K=10 AS-Norm",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Gate Verdicts",
        "",
        f"- {payload['path_a']['verdict']}",
        f"- {payload['path_b']['verdict']}",
        f"- Final recommendation: {payload['final_recommendation']}",
        "",
        "## Environment + Coverage",
        "",
        f"- Node: `{payload['environment']['node']}`",
        f"- SIF: `{payload['environment'].get('sif')}`",
        f"- R8 pitchfix cache: `{payload['sv_protocol']['pitchfix_cache_reused_from']}`",
        f"- Embedding/cohort cache: `{payload['sv_protocol']['embedding_cache_reused_from']}`",
        f"- Main LTF/LTAS rows: {avail_main['total']} (LTF {avail_main['ltf']['count']}/{avail_main['total']}, LTAS {avail_main['ltas']['count']}/{avail_main['total']})",
        f"- Cohort LTF/LTAS rows: {avail_cohort['total']} (LTF {avail_cohort['ltf']['count']}/{avail_cohort['total']}, LTAS {avail_cohort['ltas']['count']}/{avail_cohort['total']})",
        f"- Main quality counts: `{avail_main['quality_counts']}`",
        "",
        "## Path A: AS-Norm Ladder",
        "",
        "| Scorer | EER % | minDCF(0.01) | Cllr min | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| R8 S_T1 | {_fmt_metrics(r8['S_T1'])} |",
        f"| R8 S_T2 | {_fmt_metrics(r8['S_T2'])} |",
        f"| R8 S_T12 | {_fmt_metrics(r8['S_T12'])} |",
        f"| S_T2 + LTF | {_fmt_metrics(metrics['S_T2_plus_LTF'])} |",
        f"| S_T12 + LTF | {_fmt_metrics(metrics['S_T12_plus_LTF'])} |",
        f"| S_T2 + LTAS | {_fmt_metrics(metrics['S_T2_plus_LTAS'])} |",
        f"| S_T12 + LTAS | {_fmt_metrics(metrics['S_T12_plus_LTAS'])} |",
        f"| S_T2 + LTF + LTAS | {_fmt_metrics(metrics['S_T2_plus_LTF_LTAS'])} |",
        f"| S_T12 + LTF + LTAS | {_fmt_metrics(metrics['S_T12_plus_LTF_LTAS'])} |",
        f"| R8 S_full | {_fmt_metrics(r8['S_full'])} |",
        f"| R8 S_resid | {_fmt_metrics(r8['S_resid'])} |",
        "",
        "## Standalone Raw Discriminability",
        "",
        "| Scorer | EER % | minDCF(0.01) | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, label in [("S_T2_LTF_only", "LTF only"), ("S_T2_LTAS_only", "LTAS only")]:
        raw = base[name]
        norm = metrics[name]
        lines.append(f"| {label} raw cosine | {100.0*raw['eer']:.3f} | {raw['min_dcf_0p01']:.6f} | {raw['cllr_actual']:.6f} | {raw['auc']:.6f} |")
        lines.append(f"| {label} AS-Norm | {100.0*norm['eer']:.3f} | {norm['min_dcf_0p01']:.6f} | {norm['cllr_actual']:.6f} | {norm['auc']:.6f} |")
    lines += [
        "",
        "## Delta vs R8",
        "",
        "| Scorer | dEER pp | dminDCF | dCllr actual | dAUC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S_T2", "S_T12", "S_T2_plus_LTF_LTAS", "S_T12_plus_LTF_LTAS"]:
        d = delta[name]
        lines.append(f"| {name} | {100.0*d.get('eer', 0.0):.3f} | {d.get('min_dcf_0p01', 0.0):.6f} | {d.get('cllr_actual', 0.0):.6f} | {d.get('auc', 0.0):.6f} |")
    lines += [
        "",
        "## Path B: Residual Explanation",
        "",
        "| Feature family | Task-A CV R2 | Vox1-O R2 | Pred-resid AS-Norm EER % | Pred-resid AS-Norm AUC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in [("ltf", "LTF"), ("ltas", "LTAS"), ("ltf_ltas", "LTF+LTAS")]:
        block = residual[key]
        pm = block["predicted_residual_asnorm_metrics"]
        lines.append(f"| {label} | {block['cv_taska_r2']:.6f} | {block['vox1o_r2_train_taska']:.6f} | {100.0*pm['eer']:.3f} | {pm['auc']:.6f} |")
    lines += [
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {note}" for note in payload["notes"])
    lines += [
        "",
        "## Artifacts",
        "",
        "- `outputs/verbalizability_vox1o_ltf_ltas/cache/ltf_ltas.jsonl`",
        "- `outputs/verbalizability_vox1o_ltf_ltas/cache/ltf_ltas_cohort.jsonl`",
        "- `outputs/verbalizability_vox1o_ltf_ltas/trial_scores_full_ladder.jsonl`",
        "- `outputs/verbalizability_vox1o_ltf_ltas/metrics_full_ladder.json`",
        "- `outputs/verbalizability_vox1o_ltf_ltas/report.md`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def extract_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", "--node-index", dest="task_id", type=int, required=True)
    parser.add_argument("--num-tasks", "--num-nodes", dest="num_tasks", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--record-set", choices=["main", "cohort"], default="main")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    summary = extract_shard(
        node_index=args.task_id,
        num_nodes=args.num_tasks,
        out_dir=args.out_dir,
        record_set=args.record_set,
        workers=args.workers,
        limit=args.limit,
        force=args.force,
    )
    print(summary, flush=True)
    return 0


def merge_score_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--num-tasks", "--num-nodes", dest="num_tasks", type=int, default=10)
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--skip-cohort", action="store_true")
    args = parser.parse_args(argv)
    if not args.skip_merge:
        main = merge_shards(args.out_dir, args.num_tasks, "main")
        print(f"[ltf-ltas] merged main {main['merged']}/{main['expected']}", flush=True)
        if not args.skip_cohort:
            cohort = merge_shards(args.out_dir, args.num_tasks, "cohort")
            print(f"[ltf-ltas] merged cohort {cohort['merged']}/{cohort['expected']}", flush=True)
    if args.merge_only:
        return 0
    payload = score_ltf_ltas(args.out_dir)
    print(f"[ltf-ltas] status={payload['status']} {payload['final_recommendation']}", flush=True)
    return 0
