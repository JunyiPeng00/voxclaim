"""WeSpeaker-style CLI for CSL 2.0 Pillar 2 orthogonal intervention design and evaluation."""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from spkreasoner.io import iter_jsonl, write_json, write_jsonl
from spkreasoner.system2.interventions import (
    CounterfactualTrialPacket,
    InterventionCondition,
    build_orthogonal_design,
    evaluate_intervention_responses,
)


def _packet_to_dict(pkt: CounterfactualTrialPacket) -> dict[str, Any]:
    return dataclasses.asdict(pkt)


def _packet_from_dict(row: dict[str, Any]) -> CounterfactualTrialPacket:
    cond = InterventionCondition(**row["condition"])
    data = {k: v for k, v in row.items() if k != "condition"}
    return CounterfactualTrialPacket(condition=cond, **data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or score CSL 2.0 Pillar 2 positivity-aware orthogonal counterfactual intervention grids."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Generate orthogonal counterfactual packets JSONL.")
    p_build.add_argument("--trials-jsonl", type=Path, required=True)
    p_build.add_argument("--out-jsonl", type=Path, required=True)
    p_build.add_argument("--verdict-modes", nargs="+", default=["true", "threshold_shift", "inconsistent_with_llr"])
    p_build.add_argument("--attribute-modes", nargs="+", default=["none", "true", "wrong_attribute"])
    p_build.add_argument("--audio-modes", nargs="+", default=["on", "off"])
    p_build.add_argument("--operating-threshold", type=float, default=0.0)
    p_build.add_argument("--near-threshold-delta", type=float, default=1.5)
    p_build.add_argument("--threshold-shift-margin", type=float, default=1.0)
    p_build.add_argument(
        "--admissible-threshold-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("LOW", "HIGH"),
        help="Optional declared deployment threshold policy [LOW, HIGH] for threshold_shift support.",
    )
    p_build.add_argument("--seed", type=int, default=606060)

    p_eval = sub.add_parser("score", help="Score model responses JSONL against intervention packets JSONL.")
    p_eval.add_argument("--packets-jsonl", type=Path, required=True)
    p_eval.add_argument("--responses-jsonl", type=Path, required=True)
    p_eval.add_argument(
        "--transcripts-jsonl",
        type=Path,
        default=None,
        help="Optional ASR transcripts JSONL (utt_id, transcript) for lexical content-grounding audit.",
    )
    p_eval.add_argument("--out-json", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "build":
        trials = list(iter_jsonl(args.trials_jsonl))
        packets = build_orthogonal_design(
            trials,
            verdict_modes=tuple(args.verdict_modes),
            attribute_modes=tuple(args.attribute_modes),
            audio_modes=tuple(args.audio_modes),
            operating_threshold=float(args.operating_threshold),
            near_threshold_delta=float(args.near_threshold_delta),
            threshold_shift_margin=float(args.threshold_shift_margin),
            admissible_threshold_range=(
                (float(args.admissible_threshold_range[0]), float(args.admissible_threshold_range[1]))
                if args.admissible_threshold_range is not None
                else None
            ),
            seed=int(args.seed),
        )
        write_jsonl(args.out_jsonl, (_packet_to_dict(p) for p in packets))
        summary = {
            "num_packets": len(packets),
            "deployment_support": sum(1 for p in packets if p.regime == "deployment_support"),
            "stress_test": sum(1 for p in packets if p.regime == "stress_test"),
            "out_jsonl": str(args.out_jsonl),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    packets = [_packet_from_dict(r) for r in iter_jsonl(args.packets_jsonl)]
    responses = {str(r["packet_id"]): r for r in iter_jsonl(args.responses_jsonl)}
    transcripts: dict[str, str] | None = None
    if args.transcripts_jsonl is not None:
        transcripts = {
            str(r["utt_id"]): str(r.get("transcript") or "")
            for r in iter_jsonl(args.transcripts_jsonl)
        }
    report = evaluate_intervention_responses(packets, responses, transcripts=transcripts)
    if args.out_json is not None:
        write_json(args.out_json, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
