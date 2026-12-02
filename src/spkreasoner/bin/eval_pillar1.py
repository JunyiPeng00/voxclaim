"""WeSpeaker-style CLI for CSL 2.0 Pillar 1 operational verbalizability gap and saturation evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from spkreasoner.core.traits import t1_score, trait_card
from spkreasoner.io import iter_jsonl, write_json
from spkreasoner.system2.pillar1 import attribute_saturation_curve, operational_verbalizability_gap


def _speaker_from_utt(utt: str) -> str:
    parts = [p for p in str(utt).strip().replace("\\", "/").split("/") if p]
    if len(parts) >= 3:
        return parts[-3]
    return parts[0] if parts else ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate CSL 2.0 Pillar 1 operational verbalizability gap with dual-endpoint speaker-disjoint CV."
    )
    parser.add_argument("--lrs-jsonl", type=Path, required=True, help="Path to trial LLR JSONL (e.g. b1_trial_lrs.jsonl).")
    parser.add_argument("--t1-cache-jsonl", type=Path, default=None, help="Optional T1 traits cache for raw T1 score.")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["logistic", "hist_gbdt", "mlp"],
        choices=["logistic", "hist_gbdt", "mlp"],
        help="Fusion backends to evaluate.",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of speaker-disjoint CV folds.")
    parser.add_argument("--max-trials", type=int, default=None, help="Optional random subsample size.")
    parser.add_argument("--seed", type=int, default=606060, help="Deterministic RNG seed.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = list(iter_jsonl(args.lrs_jsonl))
    if args.max_trials is not None and int(args.max_trials) < len(rows):
        rng = np.random.default_rng(int(args.seed))
        idx = np.sort(rng.choice(len(rows), size=int(args.max_trials), replace=False))
        rows = [rows[int(i)] for i in idx]

    labels = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    speaker_pairs = [(_speaker_from_utt(r["enroll"]), _speaker_from_utt(r["test"])) for r in rows]

    if args.t1_cache_jsonl is not None:
        t1_by_utt = {
            str(r["utt_id"]): {k: str(v) for k, v in r["traits"].items()}
            for r in iter_jsonl(args.t1_cache_jsonl)
        }
        t1_feat = np.asarray(
            [t1_score(trait_card(t1_by_utt[r["enroll"]]), trait_card(t1_by_utt[r["test"]])) for r in rows],
            dtype=np.float64,
        )
    else:
        t1_feat = np.asarray([float(r["score_T1"]) for r in rows], dtype=np.float64)

    t2_feat = np.asarray([float(r["score_T2"]) for r in rows], dtype=np.float64)
    t3_full = np.asarray([float(r["score_T3"]) for r in rows], dtype=np.float64)
    t3_resid = np.asarray([float(r["score_T3_residual"]) for r in rows], dtype=np.float64)
    named_2d = np.column_stack([t1_feat, t2_feat])

    inventory = ("gender", "age_range", "accent", "pitch_level", "VQ25", "F0_CREPE", "LTF24")
    gaps: dict[str, Any] = {}
    for backend in args.backends:
        gaps[backend] = operational_verbalizability_gap(
            {"named_only": named_2d, "residual_only": t3_resid, "full_only": t3_full},
            labels,
            backend=backend,
            attribute_inventory=inventory,
            speaker_pairs=speaker_pairs,
            n_splits=int(args.n_splits),
            seed=int(args.seed),
        )

    sat = attribute_saturation_curve(
        [("T1", t1_feat), ("T2_LTF", t2_feat), ("T3_residual", t3_resid)],
        labels,
        backend=args.backends[0],
        speaker_pairs=speaker_pairs,
        n_splits=int(args.n_splits),
        seed=int(args.seed),
    )

    payload = {
        "schema": "spkreasoner.bin.eval_pillar1.v1",
        "num_input_trials": len(rows),
        "backends": gaps,
        "saturation_curve": sat,
    }
    if args.out_json is not None:
        write_json(args.out_json, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
