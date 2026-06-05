from __future__ import annotations

import argparse
from pathlib import Path

from spkreasoner.rhythm import RHYTHM_OUT_DIR, merge_shards, score_enriched


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=RHYTHM_OUT_DIR)
    parser.add_argument("--num-tasks", "--num-nodes", dest="num_tasks", type=int, default=64)
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.yaml"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/verbalizability_vox1o"))
    args = parser.parse_args()
    merge = merge_shards(out_dir=args.out_dir, num_nodes=args.num_tasks)
    print(f"[rhythm] merged {merge['merged']}/{merge['expected']} rows", flush=True)
    payload = score_enriched(out_dir=args.out_dir, paths_path=args.paths, baseline_dir=args.baseline_dir)
    print(f"[rhythm] status={payload['status']} {payload['gate_decision']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
