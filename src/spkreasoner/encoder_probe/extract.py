from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from typing import Any

import torch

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
from .data import load_stage6, records_for_split, shard_records
from .features import save_feature_shard, shard_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract frozen audio-LLM encoder features for SV probing.")
    parser.add_argument("--encoder", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--split", choices=("vox1o", "vox2_train", "vox2_cohort"), required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--voxprofile-root", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--max-cohort-speakers", type=int, default=None)
    parser.add_argument("--cohort-utterances-per-speaker", type=int, default=None)
    parser.add_argument("--store-sequences", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--augment-train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=606060)
    parser.add_argument("--save-every", type=int, default=256)
    return parser


def waveform_for_record(record: dict[str, Any], sample: Any, config: Any, augmentor: Any | None) -> tuple[torch.Tensor, int]:
    from benchmark.dataset import prepare_waveform

    sample_rate = int(config.training.get("sample_rate", 16000))
    waveform = prepare_waveform(sample.waveform, int(sample.sample_rate), sample_rate, None)
    if augmentor is not None:
        waveform = augmentor(waveform)
    return waveform, sample_rate


def run(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    configure_job_caches(f"{args.encoder}_{args.split}_{args.shard_id}")
    seed_everything(int(args.seed) + int(args.shard_id) * 100_003)
    add_voxprofile_to_path(voxprofile_root)
    cfg, indexes = load_stage6(args.config, voxprofile_root)
    records, trials = records_for_split(
        args.split,
        cfg,
        indexes.raw_by_utt,
        max_trials=args.max_trials,
        max_records=args.max_records,
        cohort_utterances_per_speaker=args.cohort_utterances_per_speaker,
        max_cohort_speakers=args.max_cohort_speakers,
    )
    selected = shard_records(records, args.shard_id, args.num_shards)
    spec = MODEL_SPECS[args.encoder]
    started = time.time()
    manifest = {
        "schema_version": "spkreasoner.encoder_probe.extract_manifest.v1",
        "encoder": args.encoder,
        "split": args.split,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "num_records_total_before_shard": len(records),
        "num_records_shard": len(selected),
        "store_sequences": bool(args.store_sequences),
        "augment_train": bool(args.augment_train),
        "environment": environment_block(),
        "status": "running",
    }
    target = shard_path(out_dir, args.encoder, args.split, args.shard_id, args.num_shards)
    write_json(target.with_suffix(".manifest.json"), manifest)

    from benchmark.augmentation import build_augmentor
    from probes.audio_io import LmdbAudioResolver

    adapter = build_adapter(spec, voxprofile_root, device=args.device)
    augmentor = None
    if args.split == "vox2_train" and args.augment_train:
        augmentor = build_augmentor(cfg, rank=args.shard_id)
    resolver = LmdbAudioResolver(cfg.audio_sources)
    written_records: list[dict[str, Any]] = []
    means: list[torch.Tensor] = []
    sequences: list[torch.Tensor] | None = [] if args.store_sequences else None
    layer_names: list[str] = []
    failures: list[dict[str, Any]] = []
    try:
        for index, record in enumerate(selected, start=1):
            try:
                sample = resolver.load(record)
                waveform, waveform_sample_rate = waveform_for_record(record, sample, cfg, augmentor)
                output = adapter.encode(waveform, waveform_sample_rate)
                sequence = output.sequence
                if sequence.ndim != 3:
                    raise RuntimeError(f"Adapter returned {tuple(sequence.shape)}; expected [layers, frames, dim]")
                if not layer_names:
                    layer_names = output.layer_names
                means.append(sequence.float().mean(dim=1).cpu().to(torch.float16))
                if sequences is not None:
                    sequences.append(sequence.cpu().to(torch.float16))
                written_records.append(dict(record))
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
            if index % max(1, int(args.save_every)) == 0 or index == len(selected):
                print(
                    {
                        "event": "extract_progress",
                        "encoder": args.encoder,
                        "split": args.split,
                        "shard": args.shard_id,
                        "done": index,
                        "ok": len(written_records),
                        "failures": len(failures),
                    },
                    flush=True,
                )
        save_feature_shard(
            target,
            encoder=args.encoder,
            split=args.split,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            records=written_records,
            means=means,
            sequences=sequences,
            layer_names=layer_names,
            meta={
                "adapter": spec.adapter,
                "model_path": str(adapter.model_path),
                "target_sample_rate": adapter.target_sample_rate,
                "duration_seconds": time.time() - started,
                "num_failures": len(failures),
                "trials_count": len(trials) if trials is not None else None,
            },
        )
        if failures:
            write_json(target.with_suffix(".failures.json"), {"failures": failures[:1000], "num_failures": len(failures)})
        manifest.update(
            {
                "status": "ok" if written_records else "failed_no_features",
                "feature_path": str(target),
                "num_records_written": len(written_records),
                "num_failures": len(failures),
                "duration_seconds": time.time() - started,
                "layer_count": len(layer_names),
                "layer_names": layer_names,
            }
        )
        write_json(target.with_suffix(".manifest.json"), manifest)
        return 0 if written_records else 2
    finally:
        resolver.close()
        if augmentor is not None:
            augmentor.close()


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
