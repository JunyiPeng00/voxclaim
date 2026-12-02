from __future__ import annotations

import argparse
import json
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .adapters import build_adapter
from .common import (
    MODEL_SPECS,
    add_voxprofile_to_path,
    configure_job_caches,
    environment_block,
    resolve_output_dir,
    resolve_voxprofile_root,
    seed_everything,
    write_json,
)
from .data import load_stage6, records_for_split, shard_records, vox1o_trials
from .features import find_shards, load_feature_shard, save_feature_shard, shard_path
from .scoring import asnorm_scores_for_trials, metric_block


DEFAULT_OUT_DIR = Path("outputs/encoder_probe_perlayer")
TOP_N = 300
EXPECTED_LAYER_COUNTS = {
    "qwen3_omni": 32,
    "qwen2_audio": 33,
    "audio_flamingo_3": 33,
    "salmonn": 33,
}
MULTILAYER_ENCODERS = tuple(EXPECTED_LAYER_COUNTS)


def normalize_layer_means(sequence: torch.Tensor) -> torch.Tensor:
    if sequence.ndim != 3:
        raise RuntimeError(f"Adapter returned {tuple(sequence.shape)}; expected [layers, frames, dim]")
    means = sequence.float().mean(dim=1)
    return F.normalize(means, p=2.0, dim=-1).cpu().to(torch.float16)


def records_for_perlayer_split(
    split: str,
    cfg: Any,
    raw_by_utt: dict[str, dict[str, Any]],
    *,
    max_trials: int | None,
    max_records: int | None,
    cohort_utterances_per_speaker: int,
    max_cohort_speakers: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    return records_for_split(
        split,
        cfg,
        raw_by_utt,
        max_trials=max_trials,
        max_records=max_records,
        cohort_utterances_per_speaker=cohort_utterances_per_speaker,
        max_cohort_speakers=max_cohort_speakers,
    )


def embed(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir or DEFAULT_OUT_DIR)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    configure_job_caches(f"perlayer_embed_{args.encoder}_{args.split}_{args.shard_id}")
    seed_everything(int(args.seed) + int(args.shard_id) * 100_003)
    add_voxprofile_to_path(voxprofile_root)
    cfg, indexes = load_stage6(args.config, voxprofile_root)
    records, trials = records_for_perlayer_split(
        args.split,
        cfg,
        indexes.raw_by_utt,
        max_trials=args.max_trials,
        max_records=args.max_records,
        cohort_utterances_per_speaker=int(args.cohort_utterances_per_speaker),
        max_cohort_speakers=args.max_cohort_speakers,
    )
    selected = shard_records(records, int(args.shard_id), int(args.num_shards))
    if not selected:
        raise RuntimeError(f"No records selected for {args.encoder} {args.split} shard {args.shard_id}/{args.num_shards}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    spec = MODEL_SPECS[args.encoder]
    adapter = build_adapter(spec, voxprofile_root, device=str(device))

    from benchmark.dataset import prepare_waveform
    from probes.audio_io import LmdbAudioResolver

    resolver = LmdbAudioResolver(cfg.audio_sources)
    target = shard_path(out_dir, args.encoder, args.split, int(args.shard_id), int(args.num_shards))
    started = time.time()
    layer_names: list[str] = []
    expected_layers = int(args.expected_layers or EXPECTED_LAYER_COUNTS.get(args.encoder, 0) or 0)
    feature_dim: int | None = None
    written_records: list[dict[str, Any]] = []
    means: list[torch.Tensor] = []
    failures: list[dict[str, Any]] = []
    batch: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal batch, layer_names, feature_dim
        if not batch:
            return
        pending = batch
        batch = []
        try:
            with torch.inference_mode():
                outputs = adapter.encode_batch(
                    [item["waveform"] for item in pending],
                    [int(item["sample_rate"]) for item in pending],
                    to_cpu=True,
                )
            if len(outputs) != len(pending):
                raise RuntimeError(f"Adapter returned {len(outputs)} outputs for batch of {len(pending)}")
            staged_means: list[torch.Tensor] = []
            staged_records: list[dict[str, Any]] = []
            local_layer_names = list(layer_names)
            local_feature_dim = feature_dim
            for item, output in zip(pending, outputs, strict=True):
                sequence = output.sequence
                if sequence.ndim != 3:
                    raise RuntimeError(f"Adapter returned {tuple(sequence.shape)}; expected [layers, frames, dim]")
                if expected_layers and int(sequence.shape[0]) != expected_layers:
                    raise RuntimeError(
                        f"{args.encoder} hidden-state layer count mismatch: got {int(sequence.shape[0])}, expected {expected_layers}"
                    )
                out_names = [str(name) for name in output.layer_names]
                if not local_layer_names:
                    local_layer_names = out_names
                elif out_names != local_layer_names:
                    raise RuntimeError(
                        f"{args.encoder} layer names changed from {local_layer_names} to {out_names}"
                    )
                current_dim = int(sequence.shape[2])
                if local_feature_dim is None:
                    local_feature_dim = current_dim
                elif current_dim != local_feature_dim:
                    raise RuntimeError(f"{args.encoder} feature dim changed from {local_feature_dim} to {current_dim}")
                staged_means.append(normalize_layer_means(sequence))
                staged_records.append({"utt_id": item["utt_id"], "speaker_id": item["speaker_id"]})
            # Commit atomically only after the entire batch validates cleanly
            layer_names = local_layer_names
            feature_dim = local_feature_dim
            means.extend(staged_means)
            written_records.extend(staged_records)
        except Exception as exc:
            tb_txt = traceback.format_exc(limit=4)
            for item in pending:
                failures.append(
                    {
                        "utt_id": str(item.get("utt_id")),
                        "speaker_id": str(item.get("speaker_id")),
                        "error_type": exc.__class__.__name__,
                        "error": f"batch_flush_failed: {exc}",
                        "traceback": tb_txt,
                    }
                )

    try:
        for index, record in enumerate(selected, start=1):
            try:
                sample = resolver.load(record)
                waveform = prepare_waveform(
                    sample.waveform,
                    int(sample.sample_rate),
                    int(cfg.training.get("sample_rate", 16000)),
                    None,
                )
                batch.append(
                    {
                        "utt_id": str(record["utt_id"]),
                        "speaker_id": str(record["speaker_id"]),
                        "waveform": waveform,
                        "sample_rate": int(cfg.training.get("sample_rate", 16000)),
                    }
                )
                if len(batch) >= int(args.batch_size):
                    flush()
            except Exception as exc:
                failures.append(
                    {
                        "utt_id": str(record.get("utt_id")),
                        "speaker_id": str(record.get("speaker_id")),
                        "error_type": exc.__class__.__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(limit=4),
                    }
                )
            if index % max(1, int(args.log_every)) == 0 or index == len(selected):
                print(
                    {
                        "event": "perlayer_embed_progress",
                        "encoder": args.encoder,
                        "split": args.split,
                        "shard": int(args.shard_id),
                        "done": index,
                        "ok": len(written_records) + len(batch),
                        "failures": len(failures),
                    },
                    flush=True,
                )
        flush()
    finally:
        resolver.close()

    save_feature_shard(
        target,
        encoder=args.encoder,
        split=args.split,
        shard_id=int(args.shard_id),
        num_shards=int(args.num_shards),
        records=written_records,
        means=means,
        sequences=None,
        layer_names=layer_names,
        meta={
            "schema": "spkreasoner.encoder_probe.perlayer.means.v1",
            "adapter": spec.adapter,
            "model_path": str(adapter.model_path),
            "target_sample_rate": adapter.target_sample_rate,
            "layer_l2_normalized": True,
            "mean_pooling": "frames",
            "augment": False,
            "duration_seconds": time.time() - started,
            "num_failures": len(failures),
            "trials_count": len(trials) if trials is not None else None,
            "expected_layers": expected_layers or None,
            "feature_dim": feature_dim,
        },
    )
    if failures:
        write_json(target.with_suffix(".failures.json"), {"num_failures": len(failures), "failures": failures[:1000]})
    print(
        {
            "event": "perlayer_embed_done",
            "encoder": args.encoder,
            "split": args.split,
            "shard": int(args.shard_id),
            "written": len(written_records),
            "failures": len(failures),
            "target": str(target),
        },
        flush=True,
    )
    return 0 if written_records and not failures else 2


def load_trial_matrix(paths: list[Path]) -> tuple[list[str], dict[str, str], np.ndarray, list[str]]:
    utt_ids: list[str] = []
    speakers: dict[str, str] = {}
    chunks: list[np.ndarray] = []
    layer_names: list[str] = []
    for path in paths:
        payload = load_feature_shard(path)
        means = payload["means"]
        if means.ndim != 3:
            raise RuntimeError(f"{path} means shape {tuple(means.shape)}; expected [utts, layers, dim]")
        if not layer_names:
            layer_names = [str(item) for item in payload.get("layer_names", [])]
        elif len(payload.get("layer_names", [])) != len(layer_names):
            raise RuntimeError(f"Layer-name count mismatch in {path}")
        ids = [str(item) for item in payload["utt_ids"]]
        spks = [str(item) for item in payload["speaker_ids"]]
        utt_ids.extend(ids)
        speakers.update({utt_id: speaker for utt_id, speaker in zip(ids, spks, strict=True)})
        chunks.append(means.float().cpu().numpy().astype(np.float32))
    if not chunks:
        raise FileNotFoundError("No trial feature shards found")
    return utt_ids, speakers, np.concatenate(chunks, axis=0), layer_names


def cohort_stats_all_layers(
    paths: list[Path],
    *,
    weights_only: bool = True,
) -> dict[int, tuple[list[str], np.ndarray, np.ndarray, int]]:
    """Shard-major single-pass cohort statistics across all layers (avoids O(layers*shards) reloads)."""
    sums_by_layer: dict[int, dict[str, np.ndarray]] = {}
    counts: dict[str, int] = defaultdict(int)
    mean_sum_by_layer: dict[int, np.ndarray] = {}
    mean_count = 0
    num_layers: int | None = None
    expected_dim: int | None = None
    expected_layer_names: list[str] | None = None
    seen_utts: set[str] = set()

    for path in paths:
        payload = load_feature_shard(path, map_location="cpu", weights_only=weights_only)
        means = payload["means"]
        if means.ndim != 3:
            raise RuntimeError(f"{path} means shape {tuple(means.shape)}; expected [utts, layers, dim]")
        l_count = int(means.shape[1])
        dim = int(means.shape[2])
        shard_layer_names = [str(x) for x in payload.get("layer_names", [])]
        if num_layers is None:
            num_layers = l_count
            expected_dim = dim
            expected_layer_names = shard_layer_names
            for li in range(num_layers):
                sums_by_layer[li] = {}
                mean_sum_by_layer[li] = np.zeros(dim, dtype=np.float64)
        else:
            if l_count != num_layers:
                raise RuntimeError(f"{path} has {l_count} layers; expected {num_layers}")
            if dim != expected_dim:
                raise RuntimeError(f"{path} has feature dim {dim}; expected {expected_dim}")
            if expected_layer_names and shard_layer_names and shard_layer_names != expected_layer_names:
                raise RuntimeError(f"{path} layer_names mismatch: {shard_layer_names} != {expected_layer_names}")

        utt_ids = [str(item) for item in payload.get("utt_ids", [])]
        for uid in utt_ids:
            if uid in seen_utts:
                raise RuntimeError(f"Duplicate utterance id {uid!r} across cohort shards (found in {path})")
            seen_utts.add(uid)

        arr = means.float().cpu().numpy().astype(np.float32)
        speaker_ids = [str(item) for item in payload["speaker_ids"]]
        if len(speaker_ids) != int(arr.shape[0]):
            raise RuntimeError(f"{path} speaker_ids length {len(speaker_ids)} != means rows {int(arr.shape[0])}")
        mean_count += int(arr.shape[0])
        for spk in speaker_ids:
            counts[spk] += 1
        for li in range(num_layers):
            layer = arr[:, li, :]
            mean_sum_by_layer[li] += layer.sum(axis=0, dtype=np.float64)
            layer_sums = sums_by_layer[li]
            for spk, vec in zip(speaker_ids, layer, strict=True):
                if spk not in layer_sums:
                    layer_sums[spk] = np.zeros(dim, dtype=np.float64)
                layer_sums[spk] += vec.astype(np.float64)

    if num_layers is None or mean_count == 0:
        raise RuntimeError("No cohort embeddings loaded")
    sorted_speakers = sorted(counts)
    out: dict[int, tuple[list[str], np.ndarray, np.ndarray, int]] = {}
    for li in range(num_layers):
        layer_sums = sums_by_layer[li]
        spk_mat = np.stack(
            [layer_sums[spk] / float(counts[spk]) for spk in sorted_speakers],
            axis=0,
        ).astype(np.float32)
        mean_vec = (mean_sum_by_layer[li] / float(mean_count)).astype(np.float32)
        out[li] = (sorted_speakers, spk_mat, mean_vec, mean_count)
    return out


def cohort_stats_for_layer(paths: list[Path], layer_index: int) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = defaultdict(int)
    mean_sum: np.ndarray | None = None
    mean_count = 0
    for path in paths:
        payload = load_feature_shard(path, map_location="cpu", weights_only=True)
        means = payload["means"]
        if means.ndim != 3:
            raise RuntimeError(f"{path} means shape {tuple(means.shape)}; expected [utts, layers, dim]")
        if layer_index >= int(means.shape[1]):
            raise RuntimeError(f"{path} has only {int(means.shape[1])} layers; requested {layer_index}")
        layer = means[:, layer_index, :].float().cpu().numpy().astype(np.float32)
        speaker_ids = [str(item) for item in payload["speaker_ids"]]
        if mean_sum is None:
            mean_sum = np.zeros(layer.shape[1], dtype=np.float64)
        mean_sum += layer.sum(axis=0, dtype=np.float64)
        mean_count += int(layer.shape[0])
        for speaker, vector in zip(speaker_ids, layer, strict=True):
            if speaker not in sums:
                sums[speaker] = np.zeros(layer.shape[1], dtype=np.float64)
            sums[speaker] += vector.astype(np.float64)
            counts[speaker] += 1
    if mean_sum is None or mean_count == 0:
        raise RuntimeError("No cohort embeddings loaded")
    sorted_speakers = sorted(sums)
    speaker_matrix = np.stack([sums[speaker] / float(counts[speaker]) for speaker in sorted_speakers], axis=0)
    mean_vec = mean_sum / float(mean_count)
    return sorted_speakers, speaker_matrix.astype(np.float32), mean_vec.astype(np.float32), mean_count


def score(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir or DEFAULT_OUT_DIR)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    configure_job_caches(f"perlayer_score_{args.encoder}")
    add_voxprofile_to_path(voxprofile_root)
    cfg, _indexes = load_stage6(args.config, voxprofile_root)
    trials = vox1o_trials(cfg, max_trials=args.max_trials)
    trial_paths = find_shards(out_dir, args.encoder, "vox1o")
    cohort_paths = find_shards(out_dir, args.encoder, "vox2_cohort")
    if not trial_paths:
        raise FileNotFoundError(f"No vox1o per-layer shards for {args.encoder} under {out_dir}")
    if not cohort_paths:
        raise FileNotFoundError(f"No vox2_cohort per-layer shards for {args.encoder} under {out_dir}")

    trial_ids, _trial_speakers, trial_matrix, layer_names = load_trial_matrix(trial_paths)
    trial_index = {utt_id: index for index, utt_id in enumerate(trial_ids)}
    trial_utts = sorted({str(trial["utt1"]) for trial in trials} | {str(trial["utt2"]) for trial in trials})
    missing = [utt_id for utt_id in trial_utts if utt_id not in trial_index]
    if missing:
        raise KeyError(f"Missing {len(missing)} trial embeddings for {args.encoder}; first={missing[:5]}")
    layer_count = int(trial_matrix.shape[1])
    feature_dim = int(trial_matrix.shape[2])
    expected_layers = int(args.expected_layers or EXPECTED_LAYER_COUNTS.get(args.encoder, 0) or 0)
    if expected_layers and layer_count != expected_layers:
        raise RuntimeError(f"{args.encoder} layer count mismatch: got {layer_count}, expected {expected_layers}")

    cohort_by_layer = cohort_stats_all_layers(cohort_paths)
    rows: list[dict[str, Any]] = []
    labels_seen: np.ndarray | None = None
    started = time.time()
    for layer_index in range(layer_count):
        embeddings = {
            utt_id: trial_matrix[trial_index[utt_id], layer_index, :].astype(np.float64)
            for utt_id in trial_utts
        }
        cohort_speakers, cohort_matrix, mean_vec, cohort_utt_count = cohort_by_layer[layer_index]
        norm_scores, raw_scores, labels = asnorm_scores_for_trials(
            trials,
            embeddings,
            cohort_matrix,
            mean_vec,
            top_n=int(args.top_n),
        )
        labels_seen = labels
        metrics = metric_block(norm_scores, labels)
        raw_metrics = metric_block(raw_scores, labels)
        name = layer_names[layer_index] if layer_index < len(layer_names) else f"layer_{layer_index}"
        row = {
            "layer_index": int(layer_index),
            "layer_name": name,
            "eer_percent": float(metrics["eer_percent"]),
            "cllr": float(metrics["cllr_actual"]),
            "auc": float(metrics["auc"]),
            "cllr_min": float(metrics["cllr_min"]),
            "cllr_actual": float(metrics["cllr_actual"]),
            "cosine_mean_norm_eer_percent": float(raw_metrics["eer_percent"]),
            "embedding_dim": feature_dim,
            "num_trials": len(trials),
            "num_trial_utts": len(trial_utts),
            "num_cohort_speakers": int(len(cohort_speakers)),
            "num_cohort_utts": int(cohort_utt_count),
            "top_n": int(args.top_n),
        }
        rows.append(row)
        print(
            {
                "event": "perlayer_score_layer",
                "encoder": args.encoder,
                "layer_index": layer_index,
                "eer_percent": row["eer_percent"],
                "cllr": row["cllr"],
                "auc": row["auc"],
            },
            flush=True,
        )

    target = out_dir / "per_layer_eer" / f"{args.encoder}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(target)

    best = min(rows, key=lambda item: float(item["eer_percent"]))
    meta = {
        "schema": "spkreasoner.encoder_probe.perlayer.eer.v1",
        "encoder": args.encoder,
        "status": "ok",
        "created_at_unix": time.time(),
        "environment": environment_block(),
        "out_json": str(target),
        "num_layers": layer_count,
        "feature_dim": feature_dim,
        "num_trials": len(trials),
        "num_trial_utts": len(trial_utts),
        "top_n": int(args.top_n),
        "best_layer": best,
        "duration_seconds": time.time() - started,
        "labels_count": int(labels_seen.shape[0]) if labels_seen is not None else None,
        "embedding_definition": "per-layer frame mean, L2-normalized before cohort means and AS-Norm",
        "training": False,
    }
    write_json(out_dir / "per_layer_eer" / f"{args.encoder}.meta.json", meta)
    print(
        {
            "event": "perlayer_score_done",
            "encoder": args.encoder,
            "best_layer": best["layer_index"],
            "eer_percent": best["eer_percent"],
            "target": str(target),
        },
        flush=True,
    )
    return 0 if rows else 2


def curve_shape(rows: list[dict[str, Any]]) -> str:
    eers = np.array([float(row["eer_percent"]) for row in rows], dtype=np.float64)
    best_idx = int(np.argmin(eers))
    last_idx = len(rows) - 1
    first = float(eers[0])
    best = float(eers[best_idx])
    last = float(eers[last_idx])
    if best_idx == last_idx:
        return "minimum is at the last layer"
    if best < first and best < last:
        return "U-shaped/depth-peaked: improves toward an interior layer, then degrades by the interface layer"
    if last <= best + 1e-9:
        return "monotone or near-monotone improvement toward the interface layer"
    if first <= best + 1e-9:
        return "best at the shallow edge with degradation afterward"
    return "non-monotone with a shallow local optimum"


def summarize(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir or DEFAULT_OUT_DIR)
    summary_dir = resolve_output_dir(args.summary_dir) if getattr(args, "summary_dir", None) else out_dir
    encoders = list(args.encoders or MULTILAYER_ENCODERS)
    lines = [
        "# E5 Head-Free Per-Layer Encoder Probe",
        "",
        "VoxCeleb1-O, per-layer frame mean embeddings, L2-normalized, cosine + AS-Norm top-300 with VoxCeleb2 K=10 speaker-mean cohorts. No training, no MHFA/head.",
        "",
        "| Encoder | Layers | Best layer | Depth fraction | Best EER (%) | Last-layer EER (%) | Shape |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    missing: list[str] = []
    summary: dict[str, Any] = {}
    for encoder in encoders:
        path = out_dir / "per_layer_eer" / f"{encoder}.json"
        if not path.exists():
            missing.append(encoder)
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not rows:
            missing.append(encoder)
            continue
        best = min(rows, key=lambda item: float(item["eer_percent"]))
        last = rows[-1]
        layer_count = len(rows)
        denom = max(1, layer_count - 1)
        depth_fraction = float(best["layer_index"]) / float(denom)
        shape = curve_shape(rows)
        lines.append(
            "| {encoder} | {layers} | {best_layer} | {frac:.3f} | {best_eer:.3f} | {last_eer:.3f} | {shape} |".format(
                encoder=encoder,
                layers=layer_count,
                best_layer=int(best["layer_index"]),
                frac=depth_fraction,
                best_eer=float(best["eer_percent"]),
                last_eer=float(last["eer_percent"]),
                shape=shape,
            )
        )
        summary[encoder] = {
            "layers": layer_count,
            "best_layer": int(best["layer_index"]),
            "depth_fraction": depth_fraction,
            "best_eer_percent": float(best["eer_percent"]),
            "last_layer_eer_percent": float(last["eer_percent"]),
            "shape": shape,
            "embedding_dim": int(best.get("embedding_dim", 0)),
            "num_trial_utts": int(best.get("num_trial_utts", 0)),
            "num_cohort_speakers": int(best.get("num_cohort_speakers", 0)),
        }
    if missing:
        lines.extend(["", f"Missing curves: {', '.join(missing)}"])
    lines.append("")
    for encoder, item in summary.items():
        lines.append(
            "- {encoder}: {layers} layers, dim={dim}, Vox1-O utts={utts}, cohort speakers={cohort}; {shape}.".format(
                encoder=encoder,
                layers=item["layers"],
                dim=item["embedding_dim"],
                utts=item["num_trial_utts"],
                cohort=item["num_cohort_speakers"],
                shape=item["shape"],
            )
        )
    target = summary_dir / "per_layer_summary.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(summary_dir / "per_layer_summary.json", {"summary": summary, "missing": missing})
    print(target.read_text(encoding="utf-8"), flush=True)
    return 0 if not missing else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Head-free per-layer raw-cosine AS-Norm EER for E5 encoder probes.")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--encoder", choices=sorted(MULTILAYER_ENCODERS), required=True)
    common.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    common.add_argument("--voxprofile-root", type=Path, default=None)
    common.add_argument("--config", type=Path, default=None)
    common.add_argument("--max-trials", type=int, default=None)
    common.add_argument("--expected-layers", type=int, default=None)

    embed_parser = subparsers.add_parser("embed", parents=[common])
    embed_parser.add_argument("--split", choices=("vox1o", "vox2_cohort"), required=True)
    embed_parser.add_argument("--device", default="cuda:0")
    embed_parser.add_argument("--shard-id", type=int, default=0)
    embed_parser.add_argument("--num-shards", type=int, default=1)
    embed_parser.add_argument("--batch-size", type=int, default=4)
    embed_parser.add_argument("--max-records", type=int, default=None)
    embed_parser.add_argument("--max-cohort-speakers", type=int, default=None)
    embed_parser.add_argument("--cohort-utterances-per-speaker", type=int, default=10)
    embed_parser.add_argument("--seed", type=int, default=606060)
    embed_parser.add_argument("--log-every", type=int, default=100)
    embed_parser.set_defaults(func=embed)

    score_parser = subparsers.add_parser("score", parents=[common])
    score_parser.add_argument("--top-n", type=int, default=TOP_N)
    score_parser.set_defaults(func=score)

    summary_parser = subparsers.add_parser("summarize")
    summary_parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    summary_parser.add_argument(
        "--summary-dir",
        type=Path,
        default=None,
        help="Optional separate output directory for per_layer_summary.{md,json} (keeps --out-dir strictly read-only).",
    )
    summary_parser.add_argument("--encoders", nargs="*", choices=sorted(MULTILAYER_ENCODERS), default=list(MULTILAYER_ENCODERS))
    summary_parser.set_defaults(func=summarize)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
