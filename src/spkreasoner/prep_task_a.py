from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
try:
    import parselmouth
except ImportError:  # optional acoustic backend
    parselmouth = None  # type: ignore[assignment]
import torch

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .paths import load_paths


BALANCED_CONFIG = Path(
    "/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile/"
    "configs/pitch_v2_hf_nli_identity_v2_field_paper_full/tab_main_ours_balanced.yaml"
)
BALANCED_CKPT = Path(
    "/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile/"
    "outputs/benchmark/pitch_v2_hf_nli_identity_v2_clean_paper_full/"
    "tab_main_ours_balanced/checkpoints/last.pt"
)


def _by_id(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {str(row[key]): row for row in rows}


def _build_trials(paths: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_by_utt = _by_id(load_jsonl(paths["voxprofile_root"] + "/manifests/raw_utterances.jsonl"), "utt_id")
    cards = _by_id(load_jsonl(paths["cards"]), "card_id")
    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for row in raw_by_utt.values():
        by_speaker.setdefault(str(row["speaker_id"]), []).append(row)
    for rows in by_speaker.values():
        rows.sort(key=lambda row: str(row["utt_id"]))

    needed: OrderedDict[str, dict[str, Any]] = OrderedDict()
    trials: list[dict[str, Any]] = []
    utt_card: dict[str, str] = {}

    def choose_enroll(speaker_id: str, anchor_utt_id: str) -> str:
        rows = by_speaker.get(speaker_id, [])
        if not rows:
            raise KeyError(f"no raw utterances for speaker_id={speaker_id}")
        for row in rows:
            utt_id = str(row["utt_id"])
            if utt_id != anchor_utt_id:
                return utt_id
        return str(rows[0]["utt_id"])

    for index, triplet in enumerate(iter_jsonl(paths["triplets_test"])):
        anchor = str(triplet["anchor_utt_id"])
        pos_card_id = str(triplet["positive_card_id"])
        hard_card_id = str(triplet["hard_negative_card_id"])
        pos_speaker = str(cards[pos_card_id]["speaker_id"])
        hard_speaker = str(cards[hard_card_id]["speaker_id"])
        pos_utt = choose_enroll(pos_speaker, anchor)
        hard_utt = choose_enroll(hard_speaker, anchor)

        for utt_id, card_id, role in (
            (anchor, pos_card_id, "anchor"),
            (pos_utt, pos_card_id, "positive_enroll"),
            (hard_utt, hard_card_id, "hard_enroll"),
        ):
            if utt_id not in needed:
                raw = dict(raw_by_utt[utt_id])
                raw["assigned_card_id"] = card_id
                raw["first_role"] = role
                needed[utt_id] = raw
            utt_card.setdefault(utt_id, card_id)

        trials.append(
            {
                "triplet_index": index,
                "speaker_id": str(triplet["speaker_id"]),
                "anchor_utt_id": anchor,
                "positive_card_id": pos_card_id,
                "positive_utt_id": pos_utt,
                "hard_card_id": hard_card_id,
                "hard_utt_id": hard_utt,
                "hard_negative_reason": triplet.get("hard_negative_reason"),
            }
        )
    return trials, list(needed.values())


def _extract_embeddings(cache_dir: Path, records: list[dict[str, Any]], batch_size: int, device_name: str) -> None:
    from benchmark.config import load_config
    from benchmark.dataset import build_speaker_label_map, load_triplets
    from benchmark.eval.retrieval import encode_raw_records
    from benchmark.train import build_hf_helpers, build_model, load_init_checkpoint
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
    try:
        emb = encode_raw_records(
            model,
            feature_extractor,
            resolver,
            records,
            device,
            int(cfg.training.get("sample_rate", 16000)),
            float(cfg.training.get("max_audio_seconds", 8.0)),
            batch_size=batch_size,
        )
    finally:
        resolver.close()
    np.save(cache_dir / "emb.npy", emb.numpy().astype(np.float32))
    write_json(
        cache_dir / "emb_index.json",
        {
            "checkpoint": str(BALANCED_CKPT),
            "config": str(BALANCED_CONFIG),
            "dim": int(emb.shape[1]),
            "utt_ids": [str(row["utt_id"]) for row in records],
        },
    )


def _extract_vq25(paths: dict[str, Any], cache_dir: Path, utt_ids: set[str]) -> None:
    from probes.probe_timbre import VOICE_QUALITY_LABELS

    probe_paths: dict[str, Path] = {}
    for row in iter_jsonl(Path(paths["voxprofile_root"]) / "manifests/probe_index.jsonl"):
        utt_id = str(row.get("utt_id"))
        if utt_id in utt_ids:
            path = row.get("probe_paths", {}).get("probe_timbre")
            if path:
                probe_paths[utt_id] = Path(path)
        if len(probe_paths) == len(utt_ids):
            break

    found: dict[str, dict[str, Any]] = {}
    for path in sorted(set(probe_paths.values())):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for record in payload.get("records", []):
            utt_id = str(record.get("utt_id"))
            if utt_id not in utt_ids:
                continue
            probs = record.get("prediction", {}).get("all_probs", {})
            if all(label in probs for label in VOICE_QUALITY_LABELS):
                found[utt_id] = {
                    "utt_id": utt_id,
                    "labels": list(VOICE_QUALITY_LABELS),
                    "values": [float(probs[label]) for label in VOICE_QUALITY_LABELS],
                    "source": "voxprofile.outputs.probes.probe_timbre.records.prediction.all_probs",
                    "probe_path": str(path),
                }

    missing = sorted(utt_ids - set(found))
    if missing:
        raise RuntimeError(f"missing VQ25 probe_timbre outputs for {len(missing)} utterances; first={missing[:5]}")
    write_jsonl(cache_dir / "vq25.jsonl", (found[utt_id] for utt_id in sorted(found)))


def _f0_features(waveform: torch.Tensor, sample_rate: int) -> dict[str, float | int | None]:
    from probes.model_utils import resample_mono

    wav = resample_mono(waveform, sample_rate, 16000)
    y = wav.detach().cpu().numpy().astype("float64")
    if y.size == 0:
        return {"n_frames": 0, "n_voiced": 0, "voiced_fraction": 0.0}
    snd = parselmouth.Sound(y, sampling_frequency=16000)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=50, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"].astype("float64")
    voiced_mask = f0 > 0
    voiced = f0[voiced_mask]
    out: dict[str, float | int | None] = {
        "n_frames": int(f0.shape[0]),
        "n_voiced": int(voiced.shape[0]),
        "voiced_fraction": float(voiced.shape[0] / max(1, f0.shape[0])),
    }
    if voiced.size == 0:
        for key in (
            "mean_hz",
            "median_hz",
            "std_hz",
            "min_hz",
            "max_hz",
            "range_hz",
            "p05_hz",
            "p95_hz",
            "declination_slope_hz_per_s",
            "delta_mean_abs_hz",
            "delta_std_hz",
        ):
            out[key] = None
        return out
    times = pitch.xs()[voiced_mask]
    deltas = np.diff(voiced)
    out.update(
        {
            "mean_hz": float(np.mean(voiced)),
            "median_hz": float(np.median(voiced)),
            "std_hz": float(np.std(voiced)),
            "min_hz": float(np.min(voiced)),
            "max_hz": float(np.max(voiced)),
            "range_hz": float(np.max(voiced) - np.min(voiced)),
            "p05_hz": float(np.percentile(voiced, 5)),
            "p95_hz": float(np.percentile(voiced, 95)),
            "delta_mean_abs_hz": float(np.mean(np.abs(deltas))) if deltas.size else 0.0,
            "delta_std_hz": float(np.std(deltas)) if deltas.size else 0.0,
        }
    )
    if voiced.size >= 2 and np.ptp(times) > 0:
        out["declination_slope_hz_per_s"] = float(np.polyfit(times, voiced, deg=1)[0])
    else:
        out["declination_slope_hz_per_s"] = 0.0
    return out


def _extract_f0(paths: dict[str, Any], cache_dir: Path, records: list[dict[str, Any]]) -> None:
    from benchmark.config import load_config
    from probes.audio_io import LmdbAudioResolver

    cfg = load_config(BALANCED_CONFIG)
    resolver = LmdbAudioResolver(cfg.audio_sources)
    rows: list[dict[str, Any]] = []
    try:
        for index, record in enumerate(records, start=1):
            sample = resolver.load(record)
            rows.append(
                {
                    "utt_id": str(record["utt_id"]),
                    "features": _f0_features(sample.waveform, sample.sample_rate),
                    "source": "parselmouth.Sound.to_pitch",
                }
            )
            if index % 250 == 0:
                print(f"[prep] f0 {index}/{len(records)}", flush=True)
    finally:
        resolver.close()
    write_jsonl(cache_dir / "f0dyn.jsonl", rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.yaml"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    paths = load_paths(args.paths)
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    trials, records = _build_trials(paths)
    write_jsonl(cache_dir / "trials.jsonl", trials)
    write_jsonl(cache_dir / "utterances.jsonl", records)
    write_json(
        cache_dir / "prep_manifest.json",
        {
            "num_trials": len(trials),
            "num_utterances": len(records),
            "balanced_ckpt": str(BALANCED_CKPT),
            "balanced_config": str(BALANCED_CONFIG),
        },
    )
    print(f"[prep] trials={len(trials)} utterances={len(records)}", flush=True)

    if args.force or not (cache_dir / "emb.npy").exists():
        _extract_embeddings(cache_dir, records, args.batch_size, args.device)
        print("[prep] wrote emb.npy", flush=True)
    if args.force or not (cache_dir / "vq25.jsonl").exists():
        _extract_vq25(paths, cache_dir, {str(row["utt_id"]) for row in records})
        print("[prep] wrote vq25.jsonl", flush=True)
    if args.force or not (cache_dir / "f0dyn.jsonl").exists():
        _extract_f0(paths, cache_dir, records)
        print("[prep] wrote f0dyn.jsonl", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

