from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import DEFAULT_MAIN_REPO, DEFAULT_OUT_DIR, SubstratePaths, write_json
from .orchestrate import add_orch_subcommands, handle_orch_command
from .trace_eval import add_trace_eval_subcommand, handle_trace_eval_command


def _paths(args: argparse.Namespace) -> SubstratePaths:
    return SubstratePaths(main_repo=Path(args.main_repo).expanduser().resolve())


def _print_report(path: Path) -> None:
    if path.exists():
        print(path.read_text(encoding="utf-8"), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="System 2 verification reasoner")
    parser.add_argument("--main-repo", type=Path, default=DEFAULT_MAIN_REPO)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate")
    b1 = sub.add_parser("b1")
    b1.add_argument("--limit", type=int, default=None)
    sub.add_parser("subset")
    sub.add_parser("b2-system0")
    all_cmd = sub.add_parser("all")
    all_cmd.add_argument("--limit", type=int, default=None)
    add_orch_subcommands(sub)
    add_trace_eval_subcommand(sub)
    args = parser.parse_args(argv)
    paths = _paths(args)
    out_dir = Path(args.out_dir)
    trace_eval_rc = handle_trace_eval_command(args, paths, out_dir)
    if trace_eval_rc is not None:
        return trace_eval_rc
    orch_rc = handle_orch_command(args, paths, out_dir)
    if orch_rc is not None:
        return orch_rc
    if args.cmd == "calibrate":
        from .b1 import load_or_fit_calibration

        bundle = load_or_fit_calibration(paths, out_dir)
        print(json.dumps(bundle.to_json(), indent=2, sort_keys=True), flush=True)
        return 0
    if args.cmd == "b1":
        from .b1 import run_b1

        payload = run_b1(paths, out_dir, limit=args.limit)
        _print_report(out_dir / "report_b1.md")
        return 0 if payload["status"] == "GREEN" or args.limit is not None else 2
    if args.cmd == "subset":
        from .b2 import build_subset

        subset = build_subset(paths, out_dir)
        print(json.dumps({"subset_count": len(subset), "path": str(out_dir / "b2_subset.jsonl")}, indent=2), flush=True)
        return 0
    if args.cmd == "b2-system0":
        from .b2 import run_b2_system0

        payload = run_b2_system0(paths, out_dir)
        print(json.dumps(payload["system0"], indent=2, sort_keys=True), flush=True)
        return 0
    if args.cmd == "all":
        from .b1 import run_b1
        from .b2 import run_b2_system0

        b1_payload = run_b1(paths, out_dir, limit=args.limit)
        if args.limit is None and b1_payload["status"] != "GREEN":
            write_json(out_dir / "metrics.json", {"status": "RED", "b1": b1_payload, "b2": None})
            _print_report(out_dir / "report_b1.md")
            return 2
        b2_payload = run_b2_system0(paths, out_dir)
        final = {"schema": "spkreasoner.system2.metrics.v1", "status": b1_payload["status"], "b1": b1_payload, "b2": b2_payload}
        write_json(out_dir / "metrics.json", final)
        write_final_report(out_dir / "report.md", final)
        _print_report(out_dir / "report.md")
        return 0 if b1_payload["status"] == "GREEN" or args.limit is not None else 2
    raise AssertionError(args.cmd)


def write_final_report(path: Path, payload: dict) -> None:
    b1 = payload["b1"]
    b2 = payload["b2"]
    lines = [
        "# ICASSP System 2 Verification Reasoner",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## B1 Gate",
        "",
        f"- Full System-0 EER: {100.0 * b1['gate']['full_eer']:.3f}%",
        f"- Trace verification pass rate: {100.0 * b1['verify_trace']['pass_rate']:.2f}%",
        f"- Demo traces: {b1['demo_trace_count']}",
        "",
        "## B2 Scope",
        "",
        f"- Stratified subset trials: {b2['subset_count']}",
        "- System 0 evaluated at budgets 1 and 2 on the paired subset.",
        "- System 1/2 Qwen3-Omni orchestration was not executed in this pass; the subset, shared LR head, and planner parser scaffold are ready for that GPU run.",
        "",
        "## Branch",
        "",
        "- `system2`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
