from __future__ import annotations

import argparse
from pathlib import Path

from spkreasoner.rhythm import (
    QWEN3_ASR_1P7B,
    QWEN3_FORCED_ALIGNER_0P6B,
    RHYTHM_OUT_DIR,
    WHISPER_LARGE_V3,
    extract_shard,
    step0_gate,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", "--node-index", dest="task_id", type=int, required=True)
    parser.add_argument("--num-tasks", "--num-nodes", dest="num_tasks", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, default=RHYTHM_OUT_DIR)
    parser.add_argument("--model-path", type=Path, default=WHISPER_LARGE_V3)
    parser.add_argument("--qwen-model-path", type=Path, default=QWEN3_ASR_1P7B)
    parser.add_argument("--qwen-aligner-path", type=Path, default=QWEN3_FORCED_ALIGNER_0P6B)
    parser.add_argument("--engine", choices=["auto", "qwen3", "whisper"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--step0-only", action="store_true")
    parser.add_argument("--local-worker-index", type=int, default=0)
    parser.add_argument("--local-workers", type=int, default=1)
    args = parser.parse_args()
    if args.step0_only:
        payload = step0_gate(
            out_dir=args.out_dir,
            model_path=args.model_path,
            qwen_model_path=args.qwen_model_path,
            qwen_aligner_path=args.qwen_aligner_path,
            engine=args.engine,
        )
        print(
            f"[rhythm] step0 passed={payload['passed']} engine={payload['environment'].get('asr_engine')} "
            f"unique_utterances={payload['unique_utterances']}",
            flush=True,
        )
        return 0 if payload["passed"] else 2
    summary = extract_shard(
        node_index=args.task_id,
        num_nodes=args.num_tasks,
        out_dir=args.out_dir,
        model_path=args.model_path,
        qwen_model_path=args.qwen_model_path,
        qwen_aligner_path=args.qwen_aligner_path,
        engine=args.engine,
        batch_size=args.batch_size,
        limit=args.limit,
        force=args.force,
        local_worker_index=args.local_worker_index,
        local_workers=args.local_workers,
    )
    print(summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
