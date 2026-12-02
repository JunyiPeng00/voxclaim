"""WeSpeaker-style CLI for stratified randomized Over-Reliance RCT export and crossed-bootstrap scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from spkreasoner.io import iter_jsonl, write_json
from spkreasoner.system2.over_reliance import sample_over_reliance_study, score_over_reliance_study


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build blinded randomized Over-Reliance study packets or score rater judgments."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sample = sub.add_parser("sample", help="Sample & randomize blinded rater packets and answer key.")
    p_sample.add_argument("--trials-jsonl", type=Path, required=True)
    p_sample.add_argument("--out-json", type=Path, required=True)
    p_sample.add_argument("--n-total", type=int, default=300)
    p_sample.add_argument("--error-min-fraction", type=float, default=0.50)
    p_sample.add_argument("--n-raters", type=int, default=3)
    p_sample.add_argument(
        "--randomize-conditions",
        nargs="+",
        default=None,
        help="Optional arm names for stratified randomized treatment assignment.",
    )
    p_sample.add_argument("--strict-blinding", action="store_true")
    p_sample.add_argument("--seed", type=int, default=606060)

    p_score = sub.add_parser("score", help="Score rater judgments JSONL against a locked answer key.")
    p_score.add_argument("--study-json", type=Path, required=True)
    p_score.add_argument("--judgments-jsonl", type=Path, required=True)
    p_score.add_argument("--bootstrap-reps", type=int, default=500)
    p_score.add_argument("--seed", type=int, default=606060)
    p_score.add_argument("--out-json", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "sample":
        trials = list(iter_jsonl(args.trials_jsonl))
        study = sample_over_reliance_study(
            trials,
            n_total=int(args.n_total),
            backend_error_min_fraction=float(args.error_min_fraction),
            n_raters=int(args.n_raters),
            randomize_conditions=args.randomize_conditions,
            strict_blinding=bool(args.strict_blinding),
            seed=int(args.seed),
        )
        write_json(args.out_json, study)
        print(
            json.dumps(
                {
                    "assignment_mode": study["assignment_mode"],
                    "num_items": study["num_items"],
                    "backend_error_fraction": study["backend_error_fraction"],
                    "blinding_leak_count": study["blinding_leak_count"],
                    "out_json": str(args.out_json),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    study = json.loads(args.study_json.read_text(encoding="utf-8"))
    judgments = list(iter_jsonl(args.judgments_jsonl))
    report = score_over_reliance_study(
        study["answer_key"],
        judgments,
        bootstrap_reps=int(args.bootstrap_reps),
        seed=int(args.seed),
    )
    if args.out_json is not None:
        write_json(args.out_json, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
