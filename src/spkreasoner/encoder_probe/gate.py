from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from .adapters import build_adapter
from .common import (
    DEFAULT_REFERENCE_METRICS_CACHE,
    DEFAULT_REFERENCE_CONFIG,
    DEFAULT_REFERENCE_EER,
    MODEL_SPECS,
    add_voxprofile_to_path,
    configure_job_caches,
    environment_block,
    resolve_output_dir,
    resolve_voxprofile_root,
    seed_everything,
    write_json,
)
from .data import load_stage6, records_for_split
from .extract import waveform_for_record


def load_one_encoder_feature(args: argparse.Namespace) -> dict[str, Any]:
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    add_voxprofile_to_path(voxprofile_root)
    cfg, indexes = load_stage6(args.config, voxprofile_root)
    records, _trials = records_for_split("vox1o", cfg, indexes.raw_by_utt, max_records=1, max_trials=1)
    if not records:
        raise RuntimeError("No Vox1-O record available for encoder load gate")
    spec = MODEL_SPECS[args.encoder]
    adapter = build_adapter(spec, voxprofile_root, device=args.device)
    from probes.audio_io import LmdbAudioResolver

    resolver = LmdbAudioResolver(cfg.audio_sources)
    try:
        sample = resolver.load(records[0])
        waveform, sample_rate = waveform_for_record(records[0], sample, cfg, augmentor=None)
        output = adapter.encode(waveform, sample_rate)
    finally:
        resolver.close()
    return {
        "status": "ok",
        "encoder": args.encoder,
        "utt_id": str(records[0]["utt_id"]),
        "speaker_id": str(records[0]["speaker_id"]),
        "shape": list(output.sequence.shape),
        "layer_count": int(output.sequence.shape[0]),
        "frames": int(output.sequence.shape[1]),
        "dim": int(output.sequence.shape[2]),
        "sample_rate": int(output.sample_rate),
        "adapter_note": output.adapter_note,
        "layer_names_preview": output.layer_names[:5],
    }


def run_wavlm_reference(args: argparse.Namespace) -> dict[str, Any]:
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    add_voxprofile_to_path(voxprofile_root)
    if args.reference_metrics_cache and Path(args.reference_metrics_cache).exists() and not args.force_reference:
        cached = json.loads(Path(args.reference_metrics_cache).read_text(encoding="utf-8"))
        metrics = cached.get("score_metrics", {}).get("S_full_asnorm_k10_top300_svfull")
        if not metrics:
            metrics = cached.get("score_metrics_asnorm", {}).get("S_full")
        if metrics:
            return {
                "schema_version": "spkreasoner.encoder_probe.cached_wavlm_reference.v1",
                "status": "ok",
                "mode": "cached_prior_harness_result",
                "source": str(args.reference_metrics_cache),
                "eer_percent": float(metrics["eer"]) * 100.0,
                "min_dcf_p01": float(metrics.get("min_dcf_0p01", metrics.get("min_dcf_p01", float("nan")))),
                "cllr_actual": float(metrics.get("cllr_actual", float("nan"))),
                "cllr_min": float(metrics.get("cllr_min", float("nan"))),
                "cached_gate_status": cached.get("status"),
                "cached_gate_decision": cached.get("gate_decision"),
            }
    from benchmark.config import load_config
    from benchmark.dataset import load_stage6_indexes
    from benchmark.eval.sv_trials import evaluate_sv_trials, resolve_trial_path

    reference_out = resolve_output_dir(args.out_dir) / "wavlm_reference"
    cfg = load_config(Path(args.reference_config), reference_out)
    indexes = load_stage6_indexes(
        cfg.raw_manifest_path,
        cfg.clean_speaker_cards_path,
        cfg.triplets_train_path,
        cfg.triplets_val_path,
        cfg.triplets_test_path,
    )
    output_path = cfg.output_dir / "metrics" / "sv_trials_voxceleb_o.json"
    if output_path.exists() and not args.force_reference:
        return json.loads(output_path.read_text(encoding="utf-8"))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    result = evaluate_sv_trials(
        resolve_trial_path(cfg, cfg.sv_trials.get("voxceleb_o_trials_path")),
        output_path,
        "voxceleb_o",
        raw_by_utt=indexes.raw_by_utt,
        config=cfg,
        checkpoint_path=None,
        batch_size=int(args.batch_size),
        device=device,
        trial_corpus="voxceleb1",
        max_trials=args.max_trials,
        mock=False,
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Step-0 gate for encoder-probe study.")
    parser.add_argument("--encoder", choices=sorted(MODEL_SPECS), default="qwen2_audio")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--voxprofile-root", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--reference-config", type=Path, default=DEFAULT_REFERENCE_CONFIG)
    parser.add_argument("--reference-metrics-cache", type=Path, default=DEFAULT_REFERENCE_METRICS_CACHE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--reference-eer-percent", type=float, default=DEFAULT_REFERENCE_EER)
    parser.add_argument("--reference-tolerance-percent", type=float, default=0.35)
    parser.add_argument("--skip-encoder", action="store_true")
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--force-reference", action="store_true")
    parser.add_argument("--seed", type=int, default=606060)
    return parser


def run(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_job_caches(f"gate_{args.encoder}")
    seed_everything(int(args.seed))
    started = time.time()
    payload: dict[str, Any] = {
        "schema_version": "spkreasoner.encoder_probe.step0_gate.v1",
        "status": "running",
        "environment": environment_block(),
        "started_at_unix": started,
        "encoder_gate": None,
        "reference_gate": None,
    }
    gate_path = (
        out_dir / "runs" / args.encoder / "preflight_gate.json"
        if args.skip_reference
        else out_dir / "step0_gate.json"
    )
    write_json(gate_path, payload)
    if args.skip_encoder:
        payload["encoder_gate"] = {"status": "skipped_by_user"}
    else:
        try:
            payload["encoder_gate"] = load_one_encoder_feature(args)
        except Exception as exc:
            payload["encoder_gate"] = {
                "status": "failed",
                "error_type": exc.__class__.__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=8),
            }
            payload["status"] = "failed_encoder_load"
            payload["duration_seconds"] = time.time() - started
            write_json(gate_path, payload)
            if args.skip_reference:
                write_json(
                    out_dir / "runs" / args.encoder / "unprobeable.json",
                    {
                        "encoder": args.encoder,
                        "status": "unprobeable",
                        "reason": "encoder_load_or_feature_tap_failed",
                        "gate_path": str(gate_path),
                        "error": payload["encoder_gate"],
                    },
                )
            print(json.dumps(payload, indent=2), flush=True)
            return 2

    if args.skip_reference:
        payload["reference_gate"] = {"status": "skipped_by_user"}
        payload["status"] = "ok_reference_skipped"
        payload["duration_seconds"] = time.time() - started
        write_json(gate_path, payload)
        print(json.dumps(payload, indent=2), flush=True)
        return 0

    try:
        reference = run_wavlm_reference(args)
        eer = float(reference.get("eer_percent"))
        target = float(args.reference_eer_percent)
        tolerance = float(args.reference_tolerance_percent)
        passed = abs(eer - target) <= tolerance
        payload["reference_gate"] = {
            "status": "ok" if passed else "failed_eer_mismatch",
            "target_eer_percent": target,
            "tolerance_percent": tolerance,
            "observed_eer_percent": eer,
            "metrics": reference,
        }
        payload["status"] = "ok" if passed else "failed_reference_alignment"
        payload["duration_seconds"] = time.time() - started
        write_json(gate_path, payload)
        print(json.dumps(payload, indent=2), flush=True)
        return 0 if passed else 3
    except Exception as exc:
        payload["reference_gate"] = {
            "status": "failed_exception",
            "error_type": exc.__class__.__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(limit=8),
        }
        payload["status"] = "failed_reference_exception"
        payload["duration_seconds"] = time.time() - started
        write_json(gate_path, payload)
        print(json.dumps(payload, indent=2), flush=True)
        return 3


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
