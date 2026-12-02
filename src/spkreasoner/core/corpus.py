from __future__ import annotations

import csv
import io
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from spkreasoner.io import iter_jsonl


@dataclass(frozen=True)
class UtteranceRecord:
    utt_id: str
    speaker_id: str
    audio_path: str
    corpus: str = "generic"
    is_celebrity: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    enroll_utt: str
    test_utt: str
    label: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def load_kaldi_trials(path: Path | str) -> list[TrialSpec]:
    """Parse standard 3-column (`label utt1 utt2` or `utt1 utt2 label`) Kaldi trial lists."""
    trials: list[TrialSpec] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for idx, raw_line in enumerate(handle):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"malformed trial line {idx + 1} in {path}: {line!r}")
            if len(parts) == 2:
                trials.append(TrialSpec(str(idx), parts[0], parts[1], None))
                continue
            if parts[0] in {"0", "1", "target", "nontarget"}:
                lbl = 1 if parts[0] in {"1", "target"} else 0
                trials.append(TrialSpec(str(idx), parts[1], parts[2], lbl))
            elif parts[2] in {"0", "1", "target", "nontarget"}:
                lbl = 1 if parts[2] in {"1", "target"} else 0
                trials.append(TrialSpec(str(idx), parts[0], parts[1], lbl))
            else:
                raise ValueError(f"cannot parse trial label on line {idx + 1} in {path}: {line!r}")
    return trials


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return True
    if s in {"0", "false", "no", "n", ""}:
        return False
    return bool(default)


def load_utterance_manifest(
    path: Path | str,
    *,
    corpus: str = "generic",
    is_celebrity: bool = False,
    utt2spk_path: Path | str | None = None,
) -> list[UtteranceRecord]:
    """Load utterances from JSONL, TSV/CSV, or Kaldi wav.scp (+ optional utt2spk)."""
    p = Path(path)
    records: list[UtteranceRecord] = []
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        for row in iter_jsonl(p):
            utt_id = str(row["utt_id"])
            spk_id = str(row.get("speaker_id") or row.get("spk_id") or "")
            aud = str(row.get("audio_path") or row.get("wav_path") or row.get("path") or "")
            meta = {
                k: v
                for k, v in row.items()
                if k not in {"utt_id", "speaker_id", "spk_id", "audio_path", "wav_path", "path", "corpus", "is_celebrity"}
            }
            records.append(
                UtteranceRecord(
                    utt_id=utt_id,
                    speaker_id=spk_id,
                    audio_path=aud,
                    corpus=str(row.get("corpus") or corpus),
                    is_celebrity=_parse_bool(row.get("is_celebrity"), is_celebrity),
                    metadata=meta,
                )
            )
        return records

    if suffix in {".tsv", ".csv"}:
        delim = "\t" if suffix == ".tsv" else ","
        with p.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter=delim):
                utt_id = str(row["utt_id"])
                spk_id = str(row.get("speaker_id") or row.get("spk_id") or "")
                aud = str(row.get("audio_path") or row.get("wav_path") or row.get("path") or "")
                records.append(
                    UtteranceRecord(
                        utt_id=utt_id,
                        speaker_id=spk_id,
                        audio_path=aud,
                        corpus=str(row.get("corpus") or corpus),
                        is_celebrity=_parse_bool(row.get("is_celebrity"), is_celebrity),
                    )
                )
        return records

    # Kaldi wav.scp (+ optional utt2spk)
    spk_map: dict[str, str] = {}
    if utt2spk_path is not None:
        with Path(utt2spk_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split(None, 1)
                if len(parts) == 2:
                    spk_map[parts[0]] = parts[1]
    with p.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                utt_id, aud = parts
                records.append(
                    UtteranceRecord(
                        utt_id=utt_id,
                        speaker_id=spk_map.get(utt_id, ""),
                        audio_path=aud.strip(),
                        corpus=corpus,
                        is_celebrity=is_celebrity,
                    )
                )
    return records


def _decode_wav_stdlib(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        sr = int(wf.getframerate())
        n_channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        n_frames = int(wf.getnframes())
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sampwidth} bytes")
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr.astype(np.float32), sr


def _resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or wav.size == 0:
        return wav.astype(np.float32, copy=False)
    n_out = max(1, int(round(wav.size * float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, wav.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, wav).astype(np.float32)


class AudioManifestResolver:
    """Dataset-agnostic waveform resolver supporting direct files and optional lazy LMDB archives."""

    def __init__(
        self,
        records: list[UtteranceRecord] | Mapping[str, UtteranceRecord],
        *,
        lmdb_paths: list[Path] | None = None,
        root_dir: Path | None = None,
    ) -> None:
        if isinstance(records, Mapping):
            self.records: dict[str, UtteranceRecord] = {str(k): v for k, v in records.items()}
        else:
            self.records = {rec.utt_id: rec for rec in records}
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self._lmdb_paths = [Path(p) for p in (lmdb_paths or [])]
        self._lmdb_envs: list[Any] = []

    def _ensure_lmdb(self) -> None:
        if self._lmdb_envs or not self._lmdb_paths:
            return
        try:
            import lmdb
        except ImportError as exc:
            raise ImportError("lmdb package required to read LMDB audio archives") from exc
        for path in self._lmdb_paths:
            if path.exists():
                self._lmdb_envs.append(
                    lmdb.open(str(path), readonly=True, lock=False, readahead=False, meminit=False)
                )

    def _decode_bytes(self, payload: bytes) -> tuple[np.ndarray, int]:
        try:
            import soundfile as sf

            wav, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
            arr = np.asarray(wav, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            return arr.astype(np.float32), int(sr)
        except ImportError:
            return _decode_wav_stdlib(payload)

    def load_audio(self, utt_id: str, *, target_sr: int = 16000) -> tuple[np.ndarray, int]:
        rec = self.records.get(str(utt_id))
        if rec is not None and rec.audio_path:
            p = Path(rec.audio_path)
            if not p.is_absolute() and self.root_dir is not None:
                p = self.root_dir / p
            if p.exists():
                wav, sr = self._decode_bytes(p.read_bytes())
                return _resample_linear(wav, sr, int(target_sr)), int(target_sr)
        self._ensure_lmdb()
        key_bytes = str(utt_id).encode("utf-8")
        for env in self._lmdb_envs:
            with env.begin(write=False) as txn:
                raw = txn.get(key_bytes)
                if raw is not None:
                    wav, sr = self._decode_bytes(raw)
                    return _resample_linear(wav, sr, int(target_sr)), int(target_sr)
        raise FileNotFoundError(f"audio not found for utt_id={utt_id!r}")

    def close(self) -> None:
        for env in self._lmdb_envs:
            env.close()
        self._lmdb_envs.clear()

    def __enter__(self) -> "AudioManifestResolver":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
