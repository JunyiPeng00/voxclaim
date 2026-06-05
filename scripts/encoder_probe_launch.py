from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENCODERS = [
    "qwen2_audio",
    "audio_flamingo_3",
    "mimo_audio",
    "kimi_audio",
    "qwen3_omni",
    "salmonn",
]


def pycmd(module: str, *args: str) -> str:
    return " ".join(
        [
            "singularity",
            "exec",
            '"$SIF"',
            "/user-software/venv/pytorch/bin/python",
            "-m",
            module,
            *map(shlex.quote, args),
        ]
    )


def node_command(encoder: str, out_dir: Path, config: Path | None, smoke: bool) -> str:
    common = ["--encoder", encoder, "--out-dir", str(out_dir)]
    if config is not None:
        common.extend(["--config", str(config)])
    limit = ["--max-records", "64", "--max-cohort-speakers", "32", "--max-trials", "200"] if smoke else []
    lines = [
        "taskset -pc 0-64 $$ >/dev/null",
        f"cd {shlex.quote(str(PROJECT_ROOT))}",
        (
            f"export PYTHONPATH={shlex.quote(str(PROJECT_ROOT / 'src'))}:"
            "/scratch/project_465002316/junyi/spktag/voxprofile/src:"
            "/scratch/project_465002316/junyi/spktag/voxprofile/.deps/lalm_eval:${PYTHONPATH:-}"
        ),
        "mkdir -p outputs/encoder_probe/logs",
    ]
    for split in ("vox1o", "vox2_cohort", "vox2_train"):
        lines.append("for gpu in 0 1 2 3 4 5 6 7; do")
        cmd = pycmd(
            "spkreasoner.encoder_probe.extract",
            *common,
            "--split",
            split,
            "--shard-id",
            "${gpu}",
            "--num-shards",
            "8",
            "--device",
            "cuda:0",
            *limit,
        )
        lines.append(
            f"  env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES=${{gpu}} {cmd} "
            f"> outputs/encoder_probe/logs/{encoder}_{split}_gpu${{gpu}}.log 2>&1 &"
        )
        lines.append("done")
        lines.append("wait")
    lines.append(pycmd("spkreasoner.encoder_probe.train_score", "phase1", *common))
    train_limit = ["--max-steps", "20"] if smoke else ["--max-steps", "10000"]
    lines.append(pycmd("spkreasoner.encoder_probe.train_score", "train", *common, *train_limit))
    lines.append(pycmd("spkreasoner.encoder_probe.train_score", "score", *common))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch one encoder-probe run per existing LUMI allocation.")
    parser.add_argument("--jobids", nargs="+", required=True)
    parser.add_argument("--encoders", nargs="+", default=DEFAULT_ENCODERS)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "encoder_probe")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if len(args.jobids) < len(args.encoders):
        raise SystemExit(f"Need at least one jobid per encoder: {len(args.jobids)} jobids for {len(args.encoders)} encoders")
    for jobid, encoder in zip(args.jobids, args.encoders, strict=True):
        script = node_command(encoder, args.out_dir, args.config, args.smoke)
        command = ["srun", "--export=ALL", "--overlap", f"--jobid={jobid}", "-n1", "bash", "-lc", script]
        print(" ".join(shlex.quote(part) for part in command), flush=True)
        if not args.dry_run:
            log_dir = args.out_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = (log_dir / f"{encoder}_controller.log").open("ab")
            subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
