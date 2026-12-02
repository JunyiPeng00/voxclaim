"""WeSpeaker-style CLI for computing exact interpolated EER, tie-grouped minDCF, and PAV C_llr."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from spkreasoner.core.metrics import json_float_dict, metric_block
from spkreasoner.io import iter_jsonl, write_json


def _load_scores_and_labels(
    path: Path,
    *,
    score_key: str = "score",
    label_key: str = "label",
) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".jsonl":
        scores: list[float] = []
        labels: list[int] = []
        for row in iter_jsonl(path):
            scores.append(float(row[score_key]))
            labels.append(int(row[label_key]))
        return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)

    # Standard Kaldi/WeSpeaker whitespace score file: `utt1 utt2 score label` or `score label`
    scores = []
    labels = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) == 2:
                s_tok, l_tok = parts
            elif len(parts) >= 4:
                s_tok, l_tok = parts[2], parts[3]
            else:
                raise ValueError(f"unsupported score line {line_no} in {path}: {line!r}")
            lbl = 1 if l_tok.lower() in {"1", "target"} else 0 if l_tok.lower() in {"0", "nontarget"} else None
            if lbl is None:
                raise ValueError(f"invalid label token {l_tok!r} on line {line_no} in {path}")
            scores.append(float(s_tok))
            labels.append(lbl)
    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute exact interpolated EER, tie-grouped minDCF(0.01), AUC, and PAV C_llr."
    )
    parser.add_argument("--scores", type=Path, required=True, help="Input JSONL or Kaldi/WeSpeaker score file.")
    parser.add_argument("--score-key", default="score", help="JSONL field name for scores (default: score).")
    parser.add_argument("--label-key", default="label", help="JSONL field name for binary labels (default: label).")
    parser.add_argument("--raw-scores", action="store_true", help="Treat inputs as uncalibrated scores (skip cllr_actual).")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scores, labels = _load_scores_and_labels(
        args.scores,
        score_key=str(args.score_key),
        label_key=str(args.label_key),
    )
    block = metric_block(scores, labels, scores_are_loglr=not bool(args.raw_scores))
    payload: dict[str, Any] = {
        "schema": "spkreasoner.bin.compute_metrics.v1",
        "scores_path": str(args.scores),
        "num_trials": int(labels.size),
        "num_target": int(np.sum(labels == 1)),
        "num_nontarget": int(np.sum(labels == 0)),
        "metrics": json_float_dict(block),
    }
    if args.out_json is not None:
        write_json(args.out_json, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
