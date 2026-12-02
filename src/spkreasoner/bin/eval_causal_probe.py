"""WeSpeaker-style CLI for CSL 2.0 Pillar 3 causal probing (Selectivity, Online MDL, out-of-sample LEACE)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from spkreasoner.encoder_probe.causal_probe import (
    control_task_selectivity,
    evaluate_leace_out_of_sample,
    online_codelength_mdl,
)
from spkreasoner.io import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run leak-free CSL 2.0 Pillar 3 causal probes (Selectivity, Online MDL, held-out LEACE)."
    )
    parser.add_argument(
        "--npz",
        type=Path,
        required=True,
        help="Input .npz containing `representations` [N, D] and `labels` [N].",
    )
    parser.add_argument("--test-fraction", type=float, default=0.30, help="Outer holdout fraction for LEACE eval.")
    parser.add_argument("--nonlinear-backend", choices=["rbf_svc", "mlp"], default="rbf_svc")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=606060)
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data = np.load(args.npz, allow_pickle=False)
    reps = np.asarray(data["representations"], dtype=np.float64)
    labels = np.asarray(data["labels"])

    payload: dict[str, Any] = {
        "schema": "spkreasoner.bin.eval_causal_probe.v1",
        "source_npz": str(args.npz),
        "selectivity": control_task_selectivity(reps, labels, n_splits=int(args.n_splits), seed=int(args.seed)),
        "online_mdl": online_codelength_mdl(reps, labels, seed=int(args.seed)),
        "leace_out_of_sample": evaluate_leace_out_of_sample(
            reps,
            labels,
            test_fraction=float(args.test_fraction),
            nonlinear_backend=str(args.nonlinear_backend),
            seed=int(args.seed),
        ),
    }
    if args.out_json is not None:
        write_json(args.out_json, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
