from __future__ import annotations

import io
import json
import math
import os
import re
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
try:
    import lmdb
except ImportError:
    lmdb = None  # type: ignore[assignment]
try:
    import parselmouth
except ImportError:
    parselmouth = None  # type: ignore[assignment]
try:
    import soundfile as sf
except ImportError:
    sf = None  # type: ignore[assignment]

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .paths import load_paths


VOX1O_CACHE = Path("outputs/verbalizability_vox1o/cache")
TASK_A_CACHE = Path("outputs/cache")
RHYTHM_OUT_DIR = Path("outputs/verbalizability_vox1o_rhythm")
WHISPER_LARGE_V3 = Path("/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile/models/hf/openai/whisper-large-v3")
QWEN3_ASR_1P7B = Path("models/qwen3_asr/Qwen3-ASR-1.7B")
QWEN3_FORCED_ALIGNER_0P6B = Path("models/qwen3_asr/Qwen3-ForcedAligner-0.6B")

LMDB_BY_CORPUS: dict[str, list[Path]] = {
    "voxceleb1": [Path("/scratch/project_465002316/junyi/spktag/dataset/lmdb/wespeaker_vox1.lmdb")],
    "voxceleb2": [Path("/scratch/project_465002316/junyi/spktag/dataset/lmdb/wespeaker_vbclean_vox2dev.lmdb")],
    "cnceleb1": [
        Path("/scratch/project_465002316/junyi/spktag/dataset/lmdb/espnet_cnceleb_cnceleb_train.lmdb"),
        Path("/scratch/project_465002316/junyi/spktag/dataset/lmdb/espnet_cnceleb_cnceleb_eval.lmdb"),
    ],
}

ASR_RHYTHM_KEYS = [
    "asr_word_count",
    "asr_words_per_sec",
    "asr_articulation_rate",
    "asr_pause_count",
    "asr_pause_per_sec",
    "asr_pause_mean_sec",
    "asr_pause_ratio",
    "asr_hesitation_count",
    "asr_hesitation_per_sec",
    "asr_hesitation_ratio",
    "asr_filler_count",
    "asr_filler_per_sec",
    "asr_filler_rate",
]

ACOUSTIC_RHYTHM_KEYS = [
    "ac_voiced_fraction",
    "ac_syllable_count",
    "ac_syllable_rate",
    "ac_syllable_articulation_rate",
    "ac_silent_pause_count",
    "ac_silent_pause_per_sec",
    "ac_silent_pause_mean_sec",
    "ac_silent_pause_ratio",
    "ac_npvi",
    "ac_rpvi",
    "ac_pulse_rate",
    "ac_filled_pause_count",
    "ac_filled_pause_rate",
    "ac_filled_pause_ratio",
]

RHYTHM_FEATURE_KEYS = ASR_RHYTHM_KEYS + ACOUSTIC_RHYTHM_KEYS
FILLER_WORDS = {"um", "uh", "umm", "uhh", "erm", "er", "hm", "hmm", "mm"}
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


@dataclass(frozen=True)
class AudioSample:
    record: dict[str, Any]
    waveform: np.ndarray
    sample_rate: int

    @property
    def duration_sec(self) -> float:
        return float(self.waveform.shape[0] / max(1, self.sample_rate))


class LmdbAudioResolver:
    def __init__(self, lmdb_by_corpus: dict[str, list[Path]] | None = None) -> None:
        self.lmdb_by_corpus = lmdb_by_corpus or LMDB_BY_CORPUS
        self._envs: dict[Path, lmdb.Environment] = {}

    def close(self) -> None:
        for env in self._envs.values():
            env.close()
        self._envs.clear()

    def _env(self, path: Path) -> lmdb.Environment:
        env = self._envs.get(path)
        if env is None:
            env = lmdb.open(str(path), readonly=True, lock=False, readahead=False, max_readers=1)
            self._envs[path] = env
        return env

    def load(self, record: dict[str, Any]) -> AudioSample:
        wav_path = str(record.get("wav_path") or "")
        if wav_path and Path(wav_path).is_file():
            y, sr = sf.read(wav_path, dtype="float32", always_2d=True)
            return AudioSample(record=record, waveform=resample_mono(y, int(sr)), sample_rate=16000)

        corpus = str(record.get("corpus") or "")
        paths = self.lmdb_by_corpus.get(corpus, [])
        if not paths:
            raise KeyError(f"no LMDB configured for corpus={corpus}")
        for db_path in paths:
            env = self._env(db_path)
            with env.begin() as txn:
                for key in audio_key_candidates(record):
                    data = txn.get(key.encode("utf-8"))
                    if data is None:
                        continue
                    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
                    return AudioSample(record=record, waveform=resample_mono(y, int(sr)), sample_rate=16000)
        raise KeyError(f"audio not found for utt_id={record.get('utt_id')} corpus={corpus}")


def audio_key_candidates(record: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    wav_path = str(record.get("wav_path") or "")
    utt_id = str(record.get("utt_id") or "")
    vox_id = str(record.get("voxprofile_utt_id") or "")
    for key in [wav_path, utt_id, vox_id]:
        if key and key not in keys:
            keys.append(key)
        if key and not key.endswith(".wav") and f"{key}.wav" not in keys:
            keys.append(f"{key}.wav")
        if key.startswith("voxceleb1/"):
            short = key[len("voxceleb1/") :]
            if short and short not in keys:
                keys.append(short)
            if short and not short.endswith(".wav") and f"{short}.wav" not in keys:
                keys.append(f"{short}.wav")
    return keys


def resample_mono(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sample_rate == 16000:
        return np.ascontiguousarray(y, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(int(sample_rate), 16000)
        y = resample_poly(y, 16000 // gcd, int(sample_rate) // gcd).astype(np.float32)
    except Exception:
        old_t = np.linspace(0.0, 1.0, num=max(1, y.shape[0]), endpoint=False)
        new_len = max(1, int(round(y.shape[0] * 16000 / max(1, sample_rate))))
        new_t = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        y = np.interp(new_t, old_t, y).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def build_rhythm_records(
    vox_cache: Path = VOX1O_CACHE,
    task_cache: Path = TASK_A_CACHE,
) -> list[dict[str, Any]]:
    by_utt: dict[str, dict[str, Any]] = {}

    def add_rows(path: Path, source: str) -> None:
        for row in iter_jsonl(path):
            utt_id = str(row["utt_id"])
            record = dict(row)
            record["rhythm_source"] = source
            existing = by_utt.get(utt_id)
            if existing is None:
                record["rhythm_sources"] = [source]
                by_utt[utt_id] = record
            else:
                sources = set(existing.get("rhythm_sources", []))
                sources.add(source)
                existing["rhythm_sources"] = sorted(sources)
                if not existing.get("wav_path") and record.get("wav_path"):
                    existing["wav_path"] = record["wav_path"]

    add_rows(vox_cache / "utterances.jsonl", "vox1o")
    add_rows(task_cache / "utterances.jsonl", "task_a")
    return [by_utt[utt_id] for utt_id in sorted(by_utt)]


def shard_records(records: list[dict[str, Any]], node_index: int, num_nodes: int) -> list[dict[str, Any]]:
    if not (0 <= node_index < num_nodes):
        raise ValueError(f"node_index must be in [0,{num_nodes}): {node_index}")
    return [row for idx, row in enumerate(records) if idx % num_nodes == node_index]


def load_qwen3_asr(
    model_path: Path = QWEN3_ASR_1P7B,
    aligner_path: Path = QWEN3_FORCED_ALIGNER_0P6B,
    device_name: str | None = None,
    batch_size: int = 4,
) -> Any:
    import torch
    from qwen_asr import Qwen3ASRModel

    if device_name is None:
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    if not device_name.startswith("cuda"):
        raise RuntimeError("Qwen3-ASR GPU inference requires CUDA/ROCm; torch.cuda.is_available() is false")
    dtype = torch.bfloat16
    attempts = [
        {"attn_implementation": "eager"},
        {"attn_implementation": "sdpa"},
        {},
    ]
    errors: list[str] = []
    for extra in attempts:
        try:
            return Qwen3ASRModel.from_pretrained(
                str(model_path),
                dtype=dtype,
                device_map=device_name,
                local_files_only=True,
                forced_aligner=str(aligner_path),
                forced_aligner_kwargs={
                    "dtype": dtype,
                    "device_map": device_name,
                    "local_files_only": True,
                    **extra,
                },
                max_inference_batch_size=max(1, int(batch_size)),
                max_new_tokens=256,
                **extra,
            )
        except Exception as exc:
            errors.append(f"{extra or {'attn_implementation': 'default'}}: {exc!r}")
    raise RuntimeError("Qwen3-ASR load failed; " + " | ".join(errors))


def qwen3_result_to_asr_dict(result: Any, error: str | None = None) -> dict[str, Any]:
    if error:
        return {"text": "", "chunks": [], "engine": "qwen3_asr", "error": error}
    text = str(getattr(result, "text", "") or "")
    language = str(getattr(result, "language", "") or "")
    chunks: list[dict[str, Any]] = []
    char_chunks: list[dict[str, Any]] = []
    stamps = getattr(result, "time_stamps", None)
    items = getattr(stamps, "items", None) if stamps is not None else None
    if items is not None:
        for item in items:
            token = str(getattr(item, "text", "") or "")
            start = float(getattr(item, "start_time", 0.0) or 0.0)
            end = max(start, float(getattr(item, "end_time", start) or start))
            chunks.append({"text": token, "timestamp": (start, end)})
            if len(token) == 1:
                char_chunks.append({"text": token, "timestamp": (start, end)})
    return {
        "text": text,
        "chunks": chunks,
        "char_chunks": char_chunks,
        "language": language,
        "engine": "qwen3_asr",
    }


def run_qwen3_batch(model: Any, samples: list[AudioSample], batch_size: int) -> list[dict[str, Any]]:
    audios = [(sample.waveform, sample.sample_rate) for sample in samples]
    languages = ["English"] * len(samples)
    try:
        results = model.transcribe(audio=audios, language=languages, return_time_stamps=True)
        return [qwen3_result_to_asr_dict(result) for result in results]
    except Exception as batch_exc:
        rows = []
        for audio in audios:
            try:
                result = model.transcribe(audio=audio, language="English", return_time_stamps=True)[0]
                rows.append(qwen3_result_to_asr_dict(result))
            except Exception as exc:
                rows.append(qwen3_result_to_asr_dict(None, error=f"{exc!r}; batch_error={batch_exc!r}"))
        return rows


def load_asr_engine(
    engine: str,
    whisper_model_path: Path = WHISPER_LARGE_V3,
    qwen_model_path: Path = QWEN3_ASR_1P7B,
    qwen_aligner_path: Path = QWEN3_FORCED_ALIGNER_0P6B,
    batch_size: int = 4,
) -> tuple[str, Any, str | None]:
    requested = engine.lower().strip()
    if requested not in {"auto", "qwen3", "whisper"}:
        raise ValueError(f"unknown ASR engine={engine!r}; expected auto|qwen3|whisper")
    qwen_error: str | None = None
    if requested in {"auto", "qwen3"}:
        try:
            return "qwen3_asr", load_qwen3_asr(qwen_model_path, qwen_aligner_path, batch_size=batch_size), None
        except Exception as exc:
            qwen_error = repr(exc)
            if requested == "qwen3":
                raise
            print(f"[rhythm] Qwen3-ASR unavailable; falling back to Whisper: {qwen_error}", flush=True)
    return "whisper_large_v3", load_whisper_pipeline(whisper_model_path), qwen_error


def run_asr_batch(engine_name: str, engine_obj: Any, samples: list[AudioSample], batch_size: int) -> list[dict[str, Any]]:
    if engine_name == "qwen3_asr":
        rows = run_qwen3_batch(engine_obj, samples, batch_size=batch_size)
        for row in rows:
            row["source"] = "Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B return_time_stamps=True"
        return rows
    if engine_name == "whisper_large_v3":
        return run_whisper_batch(engine_obj, samples, batch_size=batch_size)
    raise ValueError(f"unknown engine_name={engine_name!r}")


def load_whisper_pipeline(model_path: Path = WHISPER_LARGE_V3, device_name: str | None = None) -> Any:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    if device_name is None:
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device_id = 0 if device_name.startswith("cuda") else -1
    dtype = torch.float16 if device_id >= 0 else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(model_path),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        local_files_only=True,
    )
    if device_id >= 0:
        model.to(device_name)
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    return pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=dtype,
        device=device_id,
        chunk_length_s=30,
    )


def run_whisper_batch(pipe: Any, samples: list[AudioSample], batch_size: int) -> list[dict[str, Any]]:
    inputs = [{"array": sample.waveform, "sampling_rate": sample.sample_rate} for sample in samples]
    kwargs = {"return_timestamps": "word", "generate_kwargs": {"language": "en", "task": "transcribe"}}
    try:
        result = pipe(inputs, batch_size=batch_size, **kwargs)
        rows = list(result) if isinstance(result, list) else [result]
        for row in rows:
            if isinstance(row, dict):
                row["engine"] = "whisper_large_v3"
                row["source"] = "openai/whisper-large-v3 return_timestamps=word"
        return rows
    except Exception as batch_exc:
        rows = []
        for item in inputs:
            try:
                one = pipe(item, **kwargs)
                one["engine"] = "whisper_large_v3"
                one["source"] = "openai/whisper-large-v3 return_timestamps=word"
                rows.append(one)
            except Exception as exc:
                rows.append({"text": "", "chunks": [], "engine": "whisper_large_v3", "source": "openai/whisper-large-v3 return_timestamps=word", "error": repr(exc), "batch_error": repr(batch_exc)})
        return rows


def normalize_word(text: str) -> str:
    match = WORD_RE.search(text.lower())
    return match.group(0) if match else ""


def words_from_asr(result: dict[str, Any]) -> tuple[list[str], list[tuple[float, float, str]]]:
    words: list[str] = []
    intervals: list[tuple[float, float, str]] = []
    chunks = result.get("chunks") if isinstance(result, dict) else None
    if isinstance(chunks, list):
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            word = normalize_word(str(chunk.get("text") or ""))
            if word:
                words.append(word)
            timestamp = chunk.get("timestamp")
            if not word or not isinstance(timestamp, (tuple, list)) or len(timestamp) != 2:
                continue
            start, end = timestamp
            if start is None or end is None:
                continue
            start_f = max(0.0, float(start))
            end_f = max(start_f, float(end))
            intervals.append((start_f, end_f, word))
    if not words:
        words = [normalize_word(item.group(0)) for item in WORD_RE.finditer(str(result.get("text") or ""))]
        words = [word for word in words if word]
    intervals.sort(key=lambda item: (item[0], item[1]))
    return words, intervals


def asr_rhythm_features(result: dict[str, Any], duration_sec: float) -> tuple[dict[str, float | int | None], dict[str, Any], list[tuple[float, float, str]]]:
    features: dict[str, float | int | None] = {key: None for key in ASR_RHYTHM_KEYS}
    words, intervals = words_from_asr(result)
    has_word_ts = len(intervals) > 0
    word_count = len(words)
    filler_count = sum(1 for word in words if word in FILLER_WORDS)
    availability = {
        "asr": not bool(result.get("error")),
        "asr_engine": str(result.get("engine") or "unknown"),
        "asr_language": str(result.get("language") or ""),
        "word_timestamps": has_word_ts,
        "char_timestamps": bool(result.get("char_chunks")),
        "alignment_item_count": len(result.get("chunks") or []),
        "char_timestamp_count": len(result.get("char_chunks") or []),
        "word_count": word_count,
        "asr_error": result.get("error"),
    }
    if word_count == 0:
        return features, availability, intervals

    dur = max(duration_sec, 1e-6)
    features["asr_word_count"] = int(word_count)
    features["asr_words_per_sec"] = float(word_count / dur)
    features["asr_filler_count"] = int(filler_count)
    features["asr_filler_per_sec"] = float(filler_count / dur)
    features["asr_filler_rate"] = float(filler_count / max(1, word_count))
    if not has_word_ts:
        return features, availability, intervals

    word_durations = [max(0.0, end - start) for start, end, _word in intervals]
    speech_duration = max(1e-6, float(np.sum(word_durations)))
    gaps = [max(0.0, intervals[i + 1][0] - intervals[i][1]) for i in range(len(intervals) - 1)]
    pauses = [gap for gap in gaps if gap >= 0.20]
    hesitations = [gap for gap in gaps if gap >= 0.60]
    pause_total = float(np.sum(pauses)) if pauses else 0.0
    hes_total = float(np.sum(hesitations)) if hesitations else 0.0
    features.update(
        {
            "asr_articulation_rate": float(word_count / speech_duration),
            "asr_pause_count": int(len(pauses)),
            "asr_pause_per_sec": float(len(pauses) / dur),
            "asr_pause_mean_sec": float(np.mean(pauses)) if pauses else 0.0,
            "asr_pause_ratio": float(pause_total / dur),
            "asr_hesitation_count": int(len(hesitations)),
            "asr_hesitation_per_sec": float(len(hesitations) / dur),
            "asr_hesitation_ratio": float(hes_total / dur),
        }
    )
    return features, availability, intervals


def acoustic_rhythm_features(
    waveform: np.ndarray,
    sample_rate: int,
    word_intervals: list[tuple[float, float, str]] | None = None,
) -> tuple[dict[str, float | int | None], dict[str, Any]]:
    features: dict[str, float | int | None] = {key: None for key in ACOUSTIC_RHYTHM_KEYS}
    duration_sec = float(waveform.shape[0] / max(1, sample_rate))
    availability: dict[str, Any] = {
        "acoustic": False,
        "syllable_nuclei": False,
        "point_process": False,
        "duration_sec": duration_sec,
        "quality": "unknown",
        "acoustic_error": None,
    }
    if waveform.size == 0 or duration_sec <= 0.05:
        availability["quality"] = "too_short"
        return features, availability

    try:
        sound = parselmouth.Sound(waveform.astype(np.float64), sampling_frequency=sample_rate)
        intensity = sound.to_intensity(time_step=0.01, minimum_pitch=75)
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=50, pitch_ceiling=500)
        point_process = parselmouth.praat.call(sound, "To PointProcess (periodic, cc)", 75, 500)
        pulse_count = int(parselmouth.praat.call(point_process, "Get number of points"))
        availability["point_process"] = True
    except Exception as exc:
        availability["quality"] = "parselmouth_error"
        availability["acoustic_error"] = repr(exc)
        return features, availability

    try:
        db = np.asarray(intensity.values[0], dtype=np.float64)
        t_int = np.asarray(intensity.xs(), dtype=np.float64)
        f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
        t_pitch = np.asarray(pitch.xs(), dtype=np.float64)
        if db.size == 0 or t_int.size == 0:
            availability["quality"] = "empty_intensity"
            return features, availability
        f0_i = np.interp(t_int, t_pitch, f0, left=0.0, right=0.0) if f0.size and t_pitch.size else np.zeros_like(t_int)
        finite_db = db[np.isfinite(db)]
        if finite_db.size == 0:
            availability["quality"] = "empty_intensity"
            return features, availability
        max_db = float(np.max(finite_db))
        threshold = max_db - 25.0
        voiced = f0_i > 0.0
        active = np.isfinite(db) & (db >= threshold)
        syllable_times = syllable_nuclei(t_int, db, active & voiced)
        pause_segments = pause_segments_from_mask(t_int, active, duration_sec, min_duration=0.20)
        voiced_duration = float(np.mean(voiced) * duration_sec) if voiced.size else 0.0
        intervals = np.diff(np.asarray(syllable_times, dtype=np.float64))
        npvi, rpvi = pvi(intervals)
        filled_count, filled_total = filled_pause_candidates(t_int, db, f0_i, word_intervals or [], threshold)
        features.update(
            {
                "ac_voiced_fraction": float(np.mean(voiced)) if voiced.size else 0.0,
                "ac_syllable_count": int(len(syllable_times)),
                "ac_syllable_rate": float(len(syllable_times) / max(duration_sec, 1e-6)),
                "ac_syllable_articulation_rate": float(len(syllable_times) / max(voiced_duration, 1e-6)),
                "ac_silent_pause_count": int(len(pause_segments)),
                "ac_silent_pause_per_sec": float(len(pause_segments) / max(duration_sec, 1e-6)),
                "ac_silent_pause_mean_sec": float(np.mean([end - start for start, end in pause_segments])) if pause_segments else 0.0,
                "ac_silent_pause_ratio": float(np.sum([end - start for start, end in pause_segments]) / max(duration_sec, 1e-6)) if pause_segments else 0.0,
                "ac_npvi": npvi,
                "ac_rpvi": rpvi,
                "ac_pulse_rate": float(pulse_count / max(duration_sec, 1e-6)),
                "ac_filled_pause_count": int(filled_count) if word_intervals else None,
                "ac_filled_pause_rate": float(filled_count / max(duration_sec, 1e-6)) if word_intervals else None,
                "ac_filled_pause_ratio": float(filled_total / max(duration_sec, 1e-6)) if word_intervals else None,
            }
        )
        availability["acoustic"] = True
        availability["syllable_nuclei"] = len(syllable_times) > 0
        if duration_sec < 1.0:
            availability["quality"] = "too_short"
        elif float(features["ac_voiced_fraction"] or 0.0) < 0.10:
            availability["quality"] = "low_voicing"
        elif len(syllable_times) == 0:
            availability["quality"] = "no_syllable_nuclei"
        else:
            availability["quality"] = "ok"
        return features, availability
    except Exception as exc:
        availability["quality"] = "feature_error"
        availability["acoustic_error"] = repr(exc)
        return features, availability


def syllable_nuclei(times: np.ndarray, db: np.ndarray, candidate: np.ndarray) -> list[float]:
    if times.size < 3:
        return []
    peaks: list[int] = []
    min_gap = 0.12
    for i in range(1, len(times) - 1):
        if not candidate[i]:
            continue
        if db[i] < db[i - 1] or db[i] < db[i + 1]:
            continue
        if peaks and times[i] - times[peaks[-1]] < min_gap:
            if db[i] > db[peaks[-1]]:
                peaks[-1] = i
            continue
        peaks.append(i)
    return [float(times[i]) for i in peaks]


def pause_segments_from_mask(times: np.ndarray, active: np.ndarray, duration_sec: float, min_duration: float) -> list[tuple[float, float]]:
    if times.size == 0 or active.size == 0:
        return []
    active_idx = np.flatnonzero(active)
    if active_idx.size == 0:
        return [(0.0, duration_sec)] if duration_sec >= min_duration else []
    inner = np.zeros_like(active, dtype=bool)
    inner[active_idx[0] : active_idx[-1] + 1] = True
    pause = (~active) & inner
    dt = float(np.median(np.diff(times))) if times.size > 1 else 0.01
    segments: list[tuple[float, float]] = []
    start_idx: int | None = None
    for idx, flag in enumerate(pause):
        if flag and start_idx is None:
            start_idx = idx
        if (not flag or idx == len(pause) - 1) and start_idx is not None:
            end_idx = idx if not flag else idx + 1
            start = max(0.0, float(times[start_idx] - dt / 2.0))
            end = min(duration_sec, float(times[end_idx - 1] + dt / 2.0))
            if end - start >= min_duration:
                segments.append((start, end))
            start_idx = None
    return segments


def pvi(intervals: np.ndarray) -> tuple[float | None, float | None]:
    clean = intervals[np.isfinite(intervals) & (intervals > 0)]
    if clean.size < 2:
        return None, None
    diffs = np.abs(np.diff(clean))
    rpvi = float(np.mean(diffs))
    denom = (clean[:-1] + clean[1:]) / 2.0
    valid = denom > 1e-8
    npvi = float(100.0 * np.mean(diffs[valid] / denom[valid])) if np.any(valid) else None
    return npvi, rpvi


def filled_pause_candidates(
    times: np.ndarray,
    db: np.ndarray,
    f0: np.ndarray,
    word_intervals: list[tuple[float, float, str]],
    intensity_threshold: float,
) -> tuple[int, float]:
    count = 0
    total = 0.0
    for (_prev_start, prev_end, _prev_word), (next_start, _next_end, _next_word) in zip(word_intervals, word_intervals[1:]):
        start = float(prev_end)
        end = float(next_start)
        dur = end - start
        if dur < 0.30:
            continue
        mask = (times >= start) & (times <= end)
        if np.sum(mask) < 3:
            continue
        f0_seg = f0[mask]
        db_seg = db[mask]
        voiced = f0_seg > 0.0
        if np.mean(voiced) < 0.60:
            continue
        voiced_f0 = f0_seg[voiced]
        mean_f0 = float(np.mean(voiced_f0)) if voiced_f0.size else 0.0
        std_f0 = float(np.std(voiced_f0)) if voiced_f0.size else float("inf")
        cv_f0 = std_f0 / max(mean_f0, 1e-6)
        if (std_f0 <= 20.0 or cv_f0 <= 0.12) and float(np.nanmean(db_seg)) >= intensity_threshold - 5.0:
            count += 1
            total += dur
    return count, total


def rhythm_row(record: dict[str, Any], sample: AudioSample, asr_result: dict[str, Any]) -> dict[str, Any]:
    duration_sec = sample.duration_sec
    asr_features, asr_availability, word_intervals = asr_rhythm_features(asr_result, duration_sec)
    acoustic_features, acoustic_availability = acoustic_rhythm_features(sample.waveform, sample.sample_rate, word_intervals)
    features = {**asr_features, **acoustic_features}
    availability = {
        **asr_availability,
        **acoustic_availability,
        "audio": True,
        "duration_sec": duration_sec,
    }
    text = str(asr_result.get("text") or "")
    return {
        "utt_id": str(record["utt_id"]),
        "voxprofile_utt_id": str(record.get("voxprofile_utt_id") or ""),
        "corpus": str(record.get("corpus") or ""),
        "rhythm_sources": record.get("rhythm_sources", [record.get("rhythm_source", "")]),
        "features": features,
        "availability": availability,
        "asr_text": text,
        "source": {
            "asr": str(asr_result.get("source") or asr_result.get("engine") or "unknown"),
            "acoustic": "parselmouth Intensity/Pitch/PointProcess",
        },
    }


def failed_rhythm_row(record: dict[str, Any], error: Exception | str, asr_engine: str = "unknown") -> dict[str, Any]:
    return {
        "utt_id": str(record["utt_id"]),
        "voxprofile_utt_id": str(record.get("voxprofile_utt_id") or ""),
        "corpus": str(record.get("corpus") or ""),
        "rhythm_sources": record.get("rhythm_sources", [record.get("rhythm_source", "")]),
        "features": {key: None for key in RHYTHM_FEATURE_KEYS},
        "availability": {
            "audio": False,
            "asr": False,
            "asr_engine": asr_engine,
            "word_timestamps": False,
            "char_timestamps": False,
            "alignment_item_count": 0,
            "char_timestamp_count": 0,
            "acoustic": False,
            "syllable_nuclei": False,
            "point_process": False,
            "duration_sec": None,
            "quality": "audio_error",
            "error": repr(error),
        },
        "asr_text": "",
        "source": {
            "asr": asr_engine,
            "acoustic": "parselmouth Intensity/Pitch/PointProcess",
        },
    }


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


def existing_node_utt_ids(cache_dir: Path, node_index: int) -> set[str]:
    done: set[str] = set()
    for path in sorted(cache_dir.glob(f"rhythm.shard{node_index}*.jsonl")):
        done.update(existing_utt_ids(path))
    return done


def extract_shard(
    node_index: int,
    num_nodes: int,
    out_dir: Path = RHYTHM_OUT_DIR,
    model_path: Path = WHISPER_LARGE_V3,
    qwen_model_path: Path = QWEN3_ASR_1P7B,
    qwen_aligner_path: Path = QWEN3_FORCED_ALIGNER_0P6B,
    engine: str = "auto",
    batch_size: int = 8,
    limit: int | None = None,
    force: bool = False,
    local_worker_index: int = 0,
    local_workers: int = 1,
) -> dict[str, Any]:
    records = build_rhythm_records()
    shard = shard_records(records, node_index, num_nodes)
    if local_workers < 1:
        raise ValueError(f"local_workers must be >= 1: {local_workers}")
    if not (0 <= local_worker_index < local_workers):
        raise ValueError(f"local_worker_index must be in [0,{local_workers}): {local_worker_index}")
    if local_workers > 1:
        shard = [row for idx, row in enumerate(shard) if idx % local_workers == local_worker_index]
    if limit is not None:
        shard = shard[:limit]
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = f".worker{local_worker_index}" if local_workers > 1 else ""
    out_path = cache_dir / f"rhythm.shard{node_index}{suffix}.jsonl"
    expected_ids = {str(row["utt_id"]) for row in shard}
    done = set() if force else existing_utt_ids(out_path)
    stale_existing = bool(done - expected_ids)
    if stale_existing and not force:
        print(
            f"[rhythm] {out_path} has {len(done - expected_ids)} rows outside shard {node_index}/{num_nodes}; rewriting",
            flush=True,
        )
        done = set()
        force = True
    pending = [row for row in shard if str(row["utt_id"]) not in done]
    engine_name, asr_engine, fallback_reason = load_asr_engine(
        engine=engine,
        whisper_model_path=model_path,
        qwen_model_path=qwen_model_path,
        qwen_aligner_path=qwen_aligner_path,
        batch_size=batch_size,
    )
    resolver = LmdbAudioResolver()
    written = 0
    started = time.time()
    try:
        mode = "w" if force else "a"
        with out_path.open(mode, encoding="utf-8") as handle:
            for start in range(0, len(pending), batch_size):
                batch_records = pending[start : start + batch_size]
                samples: list[AudioSample] = []
                failed: list[dict[str, Any]] = []
                for record in batch_records:
                    try:
                        samples.append(resolver.load(record))
                    except Exception as exc:
                        failed.append(failed_rhythm_row(record, exc, asr_engine=engine_name))
                asr_results = run_asr_batch(engine_name, asr_engine, samples, batch_size=batch_size) if samples else []
                for row in failed:
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    written += 1
                for sample, result in zip(samples, asr_results):
                    row = rhythm_row(sample.record, sample, result)
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    written += 1
                handle.flush()
                done_now = len(done) + written
                if done_now % 64 == 0 or done_now >= len(shard):
                    worker = f" worker {local_worker_index}/{local_workers}" if local_workers > 1 else ""
                    print(f"[rhythm] shard {node_index}/{num_nodes}{worker} {done_now}/{len(shard)}", flush=True)
    finally:
        resolver.close()
    return {
        "node_index": node_index,
        "num_nodes": num_nodes,
        "records_total": len(records),
        "shard_size": len(shard),
        "already_done": len(done),
        "written": written,
        "out_path": str(out_path),
        "asr_engine": engine_name,
        "fallback_reason": fallback_reason,
        "stale_existing_rewritten": stale_existing,
        "local_worker_index": local_worker_index,
        "local_workers": local_workers,
        "elapsed_sec": time.time() - started,
    }


def step0_gate(
    out_dir: Path = RHYTHM_OUT_DIR,
    model_path: Path = WHISPER_LARGE_V3,
    qwen_model_path: Path = QWEN3_ASR_1P7B,
    qwen_aligner_path: Path = QWEN3_FORCED_ALIGNER_0P6B,
    engine: str = "auto",
) -> dict[str, Any]:
    import torch

    from .vox1o_verbalizability import VOX1O_TRIALS

    out_dir.mkdir(parents=True, exist_ok=True)
    records = build_rhythm_records()
    by_source = {
        "vox1o": sum(1 for row in records if "vox1o" in row.get("rhythm_sources", [])),
        "task_a": sum(1 for row in records if "task_a" in row.get("rhythm_sources", [])),
    }
    trial_count = sum(1 for _ in VOX1O_TRIALS.open("r", encoding="utf-8"))
    cache_counts = {
        "vox1o_emb": int(np.load(VOX1O_CACHE / "emb.npy", mmap_mode="r").shape[0]),
        "vox1o_vq25": sum(1 for _ in iter_jsonl(VOX1O_CACHE / "vq25.jsonl")),
        "vox1o_f0": sum(1 for _ in iter_jsonl(VOX1O_CACHE / "f0dyn.jsonl")),
        "task_a_emb": int(np.load(TASK_A_CACHE / "emb.npy", mmap_mode="r").shape[0]),
        "task_a_vq25": sum(1 for _ in iter_jsonl(TASK_A_CACHE / "vq25.jsonl")),
        "task_a_f0": sum(1 for _ in iter_jsonl(TASK_A_CACHE / "f0dyn.jsonl")),
        "vox1o_trials": trial_count,
    }
    vox_record = next(row for row in records if "vox1o" in row.get("rhythm_sources", []))
    task_record = next(row for row in records if "task_a" in row.get("rhythm_sources", []))
    resolver = LmdbAudioResolver()
    try:
        vox_sample = resolver.load(vox_record)
        task_sample = resolver.load(task_record)
    finally:
        resolver.close()
    acoustic_checks: dict[str, Any] = {}
    for name, sample in [("vox1o", vox_sample), ("task_a", task_sample)]:
        acoustic_features, acoustic_availability = acoustic_rhythm_features(sample.waveform, sample.sample_rate, [])
        acoustic_checks[name] = {
            "utt_id": str(sample.record["utt_id"]),
            "duration_sec": sample.duration_sec,
            "availability": acoustic_availability,
            "feature_head": {key: acoustic_features.get(key) for key in ACOUSTIC_RHYTHM_KEYS[:8]},
        }
    asr_engine_name = "none"
    fallback_reason: str | None = None
    asr_result: dict[str, Any] = {"text": "", "chunks": [], "error": "ASR not run"}
    try:
        asr_engine_name, asr_engine, fallback_reason = load_asr_engine(
            engine=engine,
            whisper_model_path=model_path,
            qwen_model_path=qwen_model_path,
            qwen_aligner_path=qwen_aligner_path,
            batch_size=1,
        )
        asr_result = run_asr_batch(asr_engine_name, asr_engine, [vox_sample], batch_size=1)[0]
    except Exception as exc:
        fallback_reason = fallback_reason or repr(exc)
        asr_result = {"text": "", "chunks": [], "engine": asr_engine_name, "error": repr(exc)}
    asr_features, asr_availability, word_intervals = asr_rhythm_features(asr_result, vox_sample.duration_sec)
    acoustic_ok = all(
        bool(item["availability"].get("acoustic")) and bool(item["availability"].get("point_process"))
        for item in acoustic_checks.values()
    )
    syllable_ok = any(bool(item["availability"].get("syllable_nuclei")) for item in acoustic_checks.values())
    payload = {
        "schema": "spkreasoner.rhythm.step0",
        "passed": bool(
            asr_availability.get("asr")
            and asr_availability.get("word_timestamps")
            and acoustic_ok
            and syllable_ok
            and 5000 <= len(records) <= 7800
            and cache_counts["vox1o_trials"] == 37611
        ),
        "environment": {
            "node": socket.gethostname(),
            "sif": os.environ.get("SIF"),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "requested_engine": engine,
            "asr_engine": asr_engine_name,
            "qwen_model_path": str(qwen_model_path),
            "qwen_aligner_path": str(qwen_aligner_path),
            "whisper_model_path": str(model_path),
            "fallback_reason": fallback_reason,
        },
        "unique_utterances": len(records),
        "by_source": by_source,
        "audio_resolution": {
            "vox1o": {"utt_id": str(vox_record["utt_id"]), "duration_sec": vox_sample.duration_sec, "corpus": str(vox_record.get("corpus") or "")},
            "task_a": {"utt_id": str(task_record["utt_id"]), "duration_sec": task_sample.duration_sec, "corpus": str(task_record.get("corpus") or "")},
        },
        "sample_utt_id": vox_record["utt_id"],
        "sample_duration_sec": vox_sample.duration_sec,
        "asr": {
            "availability": asr_availability,
            "word_interval_count": len(word_intervals),
            "alignment_item_count": int(asr_availability.get("alignment_item_count") or 0),
            "char_timestamp_count": int(asr_availability.get("char_timestamp_count") or 0),
            "text_head": str(asr_result.get("text") or "")[:160],
            "feature_head": {key: asr_features.get(key) for key in ASR_RHYTHM_KEYS[:6]},
        },
        "acoustic": acoustic_checks,
        "cache_counts": cache_counts,
    }
    write_json(out_dir / "step0_gate.json", payload)
    return payload


def feature_matrix(
    rows_by_utt: dict[str, dict[str, Any]],
    utt_ids: list[str],
    keys: list[str],
) -> np.ndarray:
    mat = np.empty((len(utt_ids), len(keys)), dtype=np.float64)
    mat[:] = np.nan
    for i, utt_id in enumerate(utt_ids):
        row = rows_by_utt.get(utt_id)
        if row is None:
            continue
        features = row.get("features", {})
        for j, key in enumerate(keys):
            value = features.get(key)
            if value is not None:
                try:
                    mat[i, j] = float(value)
                except (TypeError, ValueError):
                    pass
    med = np.nanmedian(mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(~np.isfinite(mat))
    mat[inds] = np.take(med, inds[1])
    std = mat.std(axis=0)
    keep = std > 1e-8
    if not np.all(keep):
        mat[:, ~keep] = 0.0
    return (mat - mat.mean(axis=0)) / (mat.std(axis=0) + 1e-8)


def t2_matrix_with_rhythm(
    cache_dir: Path,
    utt_ids: list[str],
    rhythm_by_utt: dict[str, dict[str, Any]],
    rhythm_keys: list[str] = RHYTHM_FEATURE_KEYS,
) -> tuple[np.ndarray, list[str]]:
    from .vox1o_verbalizability import F0_KEYS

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
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(~np.isfinite(f0))
    f0[inds] = np.take(med, inds[1])
    rhythm = feature_matrix(rhythm_by_utt, utt_ids, rhythm_keys)
    mat = np.concatenate([vq, f0, rhythm], axis=1)
    mat = (mat - mat.mean(axis=0)) / (mat.std(axis=0) + 1e-8)
    names = [f"vq25:{label}" for label in labels]
    names += [f"f0:{key}" for key in F0_KEYS]
    names += [f"rhythm:{key}" for key in rhythm_keys]
    return mat, names


def fit_named_basis_with_rhythm(
    paths: dict[str, Any],
    out_dir: Path,
    rhythm_by_utt: dict[str, dict[str, Any]],
    task_cache: Path = TASK_A_CACHE,
) -> dict[str, Any]:
    from .vox1o_verbalizability import onehot_cards

    cards = {str(row["card_id"]): row for row in iter_jsonl(paths["cards"])}
    utterances = load_jsonl(task_cache / "utterances.jsonl")
    emb_index = json.loads((task_cache / "emb_index.json").read_text(encoding="utf-8"))
    utt_ids = [str(item) for item in emb_index["utt_ids"]]
    emb = np.load(task_cache / "emb.npy").astype(np.float64)
    utt_to_card = {str(row["utt_id"]): cards[str(row["assigned_card_id"])] for row in utterances}
    t1, t1_names = onehot_cards([utt_to_card[utt_id] for utt_id in utt_ids])
    t2, t2_names = t2_matrix_with_rhythm(task_cache, utt_ids, rhythm_by_utt)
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
    write_json(
        out_dir / "named_direction_fit.json",
        {
            "fit_source": "Task A outputs/cache with enriched T2 rhythm, disjoint from VoxCeleb1-O",
            "rank": rank,
            "num_task_a_utts": len(utt_ids),
            "num_features": int(concept.shape[1]),
            "num_rhythm_features": len(RHYTHM_FEATURE_KEYS),
            "top_singular_values": [float(v) for v in singular[:20]],
        },
    )
    return {"embedding_mean": emb_mean, "basis": basis, "rank": rank}


def merge_shards(out_dir: Path = RHYTHM_OUT_DIR, num_nodes: int = 64) -> dict[str, Any]:
    records = build_rhythm_records()
    expected = {str(row["utt_id"]) for row in records}
    rows_by_utt: dict[str, dict[str, Any]] = {}
    shard_counts: dict[str, int] = {}
    shard_file_counts: dict[str, int] = {}
    duplicates: list[str] = []
    missing_shards: list[int] = []
    for node_index in range(num_nodes):
        canonical = out_dir / "cache" / f"rhythm.shard{node_index}.jsonl"
        worker_paths = sorted((out_dir / "cache").glob(f"rhythm.shard{node_index}.worker*.jsonl"))
        if canonical.exists():
            paths_for_node = [canonical]
        elif worker_paths:
            paths_for_node = worker_paths
        else:
            missing_shards.append(node_index)
            continue
        node_count = 0
        expected_shard = {str(row["utt_id"]) for row in shard_records(records, node_index, num_nodes)}
        seen_shard: set[str] = set()
        for path in paths_for_node:
            count = 0
            for row in iter_jsonl(path):
                count += 1
                utt_id = str(row["utt_id"])
                seen_shard.add(utt_id)
                if utt_id in rows_by_utt:
                    duplicates.append(utt_id)
                rows_by_utt[utt_id] = row
            node_count += count
            shard_file_counts[path.name] = count
        wrong_shard = sorted(seen_shard - expected_shard)
        if wrong_shard:
            raise RuntimeError(
                f"shard {node_index}/{num_nodes} contains {len(wrong_shard)} rows outside expected shard; first={wrong_shard[:5]}"
            )
        shard_counts[str(node_index)] = node_count
    if missing_shards:
        raise FileNotFoundError(f"missing canonical shard files: {missing_shards}")
    missing = sorted(expected - set(rows_by_utt))
    extra = sorted(set(rows_by_utt) - expected)
    if duplicates or missing or extra:
        raise RuntimeError(f"bad rhythm coverage duplicates={len(duplicates)} missing={len(missing)} extra={len(extra)}")
    rows = [rows_by_utt[utt_id] for utt_id in sorted(rows_by_utt)]
    write_jsonl(out_dir / "cache" / "rhythm.jsonl", rows)
    summary = {
        "num_tasks": num_nodes,
        "expected": len(expected),
        "merged": len(rows),
        "shard_counts": shard_counts,
        "shard_file_counts": shard_file_counts,
        "duplicates": len(duplicates),
        "missing": len(missing),
        "extra": len(extra),
        "missing_shards": missing_shards,
        "availability": availability_summary(rows),
    }
    write_json(out_dir / "merge_summary.json", summary)
    return summary


def availability_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    quality_counts: dict[str, int] = {}
    engine_counts: dict[str, int] = {}
    asr_count = 0
    word_ts_count = 0
    acoustic_count = 0
    syllable_count = 0
    point_count = 0
    filler_positive = 0
    for row in rows:
        availability = row.get("availability", {})
        features = row.get("features", {})
        asr_count += int(bool(availability.get("asr")))
        word_ts_count += int(bool(availability.get("word_timestamps")))
        acoustic_count += int(bool(availability.get("acoustic")))
        syllable_count += int(bool(availability.get("syllable_nuclei")))
        point_count += int(bool(availability.get("point_process")))
        filler_positive += int(float(features.get("asr_filler_count") or 0.0) > 0)
        quality = str(availability.get("quality") or "unknown")
        quality_counts[quality] = quality_counts.get(quality, 0) + 1
        engine = str(availability.get("asr_engine") or "unknown")
        engine_counts[engine] = engine_counts.get(engine, 0) + 1
    denom = max(1, total)
    return {
        "total": total,
        "asr": {"count": asr_count, "fraction": asr_count / denom},
        "word_timestamps": {"count": word_ts_count, "fraction": word_ts_count / denom},
        "acoustic": {"count": acoustic_count, "fraction": acoustic_count / denom},
        "syllable_nuclei": {"count": syllable_count, "fraction": syllable_count / denom},
        "point_process": {"count": point_count, "fraction": point_count / denom},
        "filler_positive": {"count": filler_positive, "fraction": filler_positive / denom},
        "quality_counts": quality_counts,
        "asr_engine_counts": engine_counts,
    }


def score_enriched(
    out_dir: Path = RHYTHM_OUT_DIR,
    paths_path: Path = Path("configs/paths.yaml"),
    baseline_dir: Path = Path("outputs/verbalizability_vox1o"),
    vox_cache: Path = VOX1O_CACHE,
    task_cache: Path = TASK_A_CACHE,
) -> dict[str, Any]:
    from .vox1o_verbalizability import (
        TRAITS,
        load_embedding_cache,
        metric_block,
        residualize,
        t1_score,
        trial_scores_from_matrix,
        z,
    )

    paths = load_paths(paths_path)
    rhythm_rows = load_jsonl(out_dir / "cache" / "rhythm.jsonl")
    rhythm_by_utt = {str(row["utt_id"]): row for row in rhythm_rows}
    trials = load_jsonl(vox_cache / "trials.jsonl")
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    utt_ids, utt_index, emb = load_embedding_cache(vox_cache)
    t2, t2_names = t2_matrix_with_rhythm(vox_cache, utt_ids, rhythm_by_utt)
    named_fit = fit_named_basis_with_rhythm(paths, out_dir, rhythm_by_utt, task_cache=task_cache)
    residual = residualize(emb, named_fit)
    t1_rows = {str(row["utt_id"]): row["traits"] for row in iter_jsonl(vox_cache / "t1.jsonl")}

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

    rhythm_only: dict[str, dict[str, float]] = {}
    for name, keys in {
        "S_rhythm_all": RHYTHM_FEATURE_KEYS,
        "S_rhythm_asr": ASR_RHYTHM_KEYS,
        "S_rhythm_acoustic": ACOUSTIC_RHYTHM_KEYS,
    }.items():
        mat = feature_matrix(rhythm_by_utt, utt_ids, keys)
        sc = trial_scores_from_matrix(trials, utt_index, mat)
        rhythm_only[name] = metric_block(sc, labels)

    metrics = {name: metric_block(score, labels) for name, score in scores.items()}
    rows = []
    for i, trial in enumerate(trials):
        rows.append({**trial, **{name: float(score[i]) for name, score in scores.items()}})
    write_jsonl(out_dir / "trial_scores.jsonl", rows)

    baseline = json.loads((baseline_dir / "metrics.json").read_text(encoding="utf-8"))
    baseline_metrics = baseline["score_metrics"]
    deltas = {}
    for name in ["S_T2", "S_T12"]:
        deltas[name] = {}
        for key in ["eer", "cllr_actual", "cllr_min", "auc", "min_dcf_0p01"]:
            deltas[name][key] = float(metrics[name][key] - baseline_metrics[name][key])
    availability = availability_summary(rhythm_rows)
    step0_payload = json.loads((out_dir / "step0_gate.json").read_text(encoding="utf-8")) if (out_dir / "step0_gate.json").exists() else None
    merge_payload = json.loads((out_dir / "merge_summary.json").read_text(encoding="utf-8")) if (out_dir / "merge_summary.json").exists() else None
    full = metrics["S_full"]
    t12 = metrics["S_T12"]
    ratios = {
        "one_minus_cllr_actual": float((1.0 - t12["cllr_actual"]) / max(1e-12, 1.0 - full["cllr_actual"])),
        "auc_excess": float((t12["auc"] - 0.5) / max(1e-12, full["auc"] - 0.5)),
        "eer_reduction_from_chance": float((0.5 - t12["eer"]) / max(1e-12, 0.5 - full["eer"])),
    }
    availability_ok = availability["word_timestamps"]["fraction"] >= 0.70 and availability["acoustic"]["fraction"] >= 0.85
    t12_ok = deltas["S_T12"]["eer"] <= 0.003
    if t12_ok and availability_ok:
        status = "GREEN"
        gate_decision = "GREEN: enriched S_T12 EER is improved/held within 0.3 pp and most utterances have valid ASR/acoustic rhythm."
    elif deltas["S_T12"]["eer"] > 0.003 or availability["acoustic"]["fraction"] < 0.50:
        status = "RED"
        gate_decision = "RED: rhythm enrichment is unstable under the A.5 raw-cosine gate; keep T2 as VQ25+F0 for final AS-Norm."
    else:
        status = "YELLOW"
        gate_decision = "YELLOW: rhythm is usable but either the gain is weak or availability is below the conservative threshold."

    payload = {
        "schema": "spkreasoner.verbalizability_vox1o_rhythm",
        "status": status,
        "environment": {
            "node": socket.gethostname(),
            "sif": os.environ.get("SIF"),
        },
        "trial_count": len(trials),
        "utterance_count": len(utt_ids),
        "rhythm_feature_names": RHYTHM_FEATURE_KEYS,
        "t2_feature_count": len(t2_names),
        "score_metrics": metrics,
        "rhythm_only_metrics": rhythm_only,
        "baseline_score_metrics": {name: baseline_metrics[name] for name in ["S_T2", "S_T12"]},
        "baseline_deltas": deltas,
        "availability": availability,
        "step0": step0_payload,
        "merge_summary": merge_payload,
        "verbalizability": ratios,
        "named_direction_rank": int(named_fit["rank"]),
        "gate_decision": gate_decision,
        "notes": [
            "ASR timestamps were produced by the STEP-0-selected engine, preferring Qwen3-ASR + Qwen3-ForcedAligner and falling back to Whisper-large-v3 only if Qwen3 inference failed.",
            "Phase 1 used the running standard-g interactive allocations via srun --overlap instead of submitting small-g sbatch, to avoid queue delay.",
            "An initial interactive launch was stopped before merge because overlapped tasks were all seeing GPU 0 on some nodes; all canonical shards were then rewritten with explicit ROCR_VISIBLE_DEVICES binding and qwen3-only extraction.",
            "T2 is standardize(concat(VQ25, F0dyn, rhythm)); raw cosine scoring matches A.5.",
            "Named direction fitting uses Task A outputs/cache with the same enriched T2 feature definition.",
            "No AS-Norm/cohort normalization is applied in this A.5c probe.",
        ],
    }
    write_json(out_dir / "metrics.json", payload)
    write_rhythm_report(out_dir, payload)
    return payload


def write_rhythm_report(out_dir: Path, payload: dict[str, Any]) -> None:
    metrics = payload["score_metrics"]
    deltas = payload["baseline_deltas"]
    availability = payload["availability"]
    step0 = payload.get("step0") or {}
    step0_env = step0.get("environment", {}) if isinstance(step0, dict) else {}
    merge = payload.get("merge_summary") or {}
    shard_counts = merge.get("shard_counts", {}) if isinstance(merge, dict) else {}
    engine_counts = availability.get("asr_engine_counts", {})
    lines = [
        "# Vox1-O Rhythm-Enriched Verbalizability Report",
        "",
        f"STATUS: {payload['status']}",
        "",
        payload["gate_decision"],
        "",
        "## Environment + Shards",
        "",
        f"- Node: `{payload['environment']['node']}`",
        f"- SIF: `{payload['environment'].get('sif')}`",
        f"- STEP-0 passed: `{step0.get('passed')}`; ASR engine: `{step0_env.get('asr_engine')}`; fallback reason: `{step0_env.get('fallback_reason')}`",
        f"- STEP-0 unique utterances: {step0.get('unique_utterances')}; by source: `{step0.get('by_source')}`",
        f"- STEP-0 audio resolution: `{step0.get('audio_resolution')}`",
        f"- Shards complete: {len(shard_counts)}/{merge.get('num_tasks', 64)}; merged: {merge.get('merged')}/{merge.get('expected')}",
        f"- Shard counts: `{shard_counts}`",
        f"- Vox1-O trials: {payload['trial_count']}",
        f"- Vox1-O utterances scored: {payload['utterance_count']}",
        f"- Rhythm features: {len(payload['rhythm_feature_names'])}",
        "",
        "## Availability",
        "",
        f"- ASR available: {availability['asr']['count']}/{availability['total']} ({100.0*availability['asr']['fraction']:.2f}%)",
        f"- Word timestamps: {availability['word_timestamps']['count']}/{availability['total']} ({100.0*availability['word_timestamps']['fraction']:.2f}%)",
        f"- Acoustic available: {availability['acoustic']['count']}/{availability['total']} ({100.0*availability['acoustic']['fraction']:.2f}%)",
        f"- Syllable nuclei: {availability['syllable_nuclei']['count']}/{availability['total']} ({100.0*availability['syllable_nuclei']['fraction']:.2f}%)",
        f"- PointProcess: {availability['point_process']['count']}/{availability['total']} ({100.0*availability['point_process']['fraction']:.2f}%)",
        f"- Filler-positive ASR: {availability['filler_positive']['count']}/{availability['total']} ({100.0*availability['filler_positive']['fraction']:.2f}%)",
        f"- ASR engine counts: `{engine_counts}`",
        f"- Quality counts: `{availability['quality_counts']}`",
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
        "## Rhythm-Only Checks",
        "",
        "| Scorer | EER % | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, m in payload["rhythm_only_metrics"].items():
        lines.append(f"| {name} | {100.0*m['eer']:.3f} | {m['cllr_actual']:.6f} | {m['auc']:.6f} |")
    lines += [
        "",
        "## Baseline Delta",
        "",
        "| Scorer | Delta EER pp | Delta Cllr actual | Delta AUC |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in ["S_T2", "S_T12"]:
        d = deltas[name]
        lines.append(f"| {name} | {100.0*d['eer']:.3f} | {d['cllr_actual']:.6f} | {d['auc']:.6f} |")
    lines += [
        "",
        "## Feature List",
        "",
        ", ".join(f"`{name}`" for name in payload["rhythm_feature_names"]),
        "",
        "## Notes / Deviations",
        "",
    ]
    lines.extend(f"- {note}" for note in payload.get("notes", []))
    lines += [
        "",
        "## Artifacts",
        "",
        "- `outputs/verbalizability_vox1o_rhythm/cache/rhythm.shard*.jsonl`",
        "- `outputs/verbalizability_vox1o_rhythm/cache/rhythm.jsonl`",
        "- `outputs/verbalizability_vox1o_rhythm/merge_summary.json`",
        "- `outputs/verbalizability_vox1o_rhythm/named_direction_fit.npz`",
        "- `outputs/verbalizability_vox1o_rhythm/trial_scores.jsonl`",
        "- `outputs/verbalizability_vox1o_rhythm/metrics.json`",
        "",
        "## Gate Decision",
        "",
        payload["gate_decision"],
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
