from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .common import DEFAULT_REFERENCE_EER, MODEL_SPECS, resolve_output_dir, write_json


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def metric_cell(payload: dict[str, Any] | None, path: list[str], key: str = "eer_percent") -> str:
    if payload is None:
        return "pending"
    value: Any = payload
    for part in path:
        if not isinstance(value, dict) or part not in value:
            return "n/a"
        value = value[part]
    if not isinstance(value, dict) or key not in value:
        return "n/a"
    return f"{float(value[key]):.3f}%"


def build(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = resolve_output_dir(args.out_dir)
    gate = read_json(out_dir / "step0_gate.json")
    encoders: dict[str, Any] = {}
    for encoder in args.encoders:
        run_dir = out_dir / "runs" / encoder
        phase1 = read_json(run_dir / "phase1_metrics.json")
        train = read_json(run_dir / "phase2_train_metrics.json")
        phase2 = read_json(run_dir / "phase2_metrics.json")
        unprobeable = read_json(run_dir / "unprobeable.json")
        encoders[encoder] = {
            "phase1": phase1,
            "phase2_train": train,
            "phase2": phase2,
            "unprobeable": unprobeable,
        }
    return {
        "schema_version": "spkreasoner.encoder_probe.report.v1",
        "reference": {
            "wavlm_mhfa_vox1o_eer_percent_expected": float(args.reference_eer_percent),
            "step0_gate": gate,
        },
        "encoders": encoders,
        "part_b": read_json(out_dir / "part_b_metrics.json"),
    }


def write_markdown(out_dir: Path, payload: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# Encoder Probe Report")
    lines.append("")
    gate = payload.get("reference", {}).get("step0_gate")
    if gate:
        lines.append(f"Step-0 gate: **{gate.get('status')}**.")
        ref = gate.get("reference_gate") or {}
        if ref.get("observed_eer_percent") is not None:
            lines.append(
                f"WavLM-MHFA reference observed Vox1-O AS-Norm EER: {float(ref['observed_eer_percent']):.3f}% "
                f"(target {float(ref.get('target_eer_percent', DEFAULT_REFERENCE_EER)):.3f}%)."
            )
    else:
        lines.append("Step-0 gate: pending.")
    lines.append("")
    lines.append("| Encoder | Phase 1 best layer AS-Norm EER | Phase 1 mean AS-Norm EER | Phase 2 MHFA AS-Norm EER | minDCF | Cllr(actual) | Status |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for encoder, item in payload["encoders"].items():
        unprobeable = item.get("unprobeable")
        phase1 = item.get("phase1")
        phase2 = item.get("phase2")
        if unprobeable:
            status = "unprobeable"
        elif phase2:
            status = phase2.get("status", "ok")
        elif phase1:
            status = "phase1_done"
        else:
            status = "pending"
        phase1_best = metric_cell(phase1, ["best_layer", "asnorm"])
        phase1_mean = metric_cell(phase1, ["mean_pool_layers", "asnorm"])
        phase2_eer = metric_cell(phase2, ["asnorm"])
        min_dcf = "pending"
        cllr = "pending"
        if phase2 and phase2.get("asnorm"):
            min_dcf = f"{float(phase2['asnorm'].get('min_dcf_p01', float('nan'))):.4f}"
            cllr = f"{float(phase2['asnorm'].get('cllr_actual', float('nan'))):.4f}"
        lines.append(f"| {encoder} | {phase1_best} | {phase1_mean} | {phase2_eer} | {min_dcf} | {cllr} | {status} |")
    lines.append("")
    lines.append("Layer-weight data are stored in each encoder's `phase2_train_metrics.json` / `phase2_metrics.json` when Phase 2 completes.")
    part_b = payload.get("part_b")
    lines.append("")
    if part_b:
        lines.append("Part B: completed; see `part_b_metrics.json`.")
    else:
        lines.append("Part B: not run.")
    lines.append("")
    completed = [
        (encoder, item["phase2"]["asnorm"]["eer_percent"])
        for encoder, item in payload["encoders"].items()
        if item.get("phase2") and item["phase2"].get("asnorm")
    ]
    if completed:
        best = min(completed, key=lambda row: float(row[1]))
        lines.append(
            f"Conclusion draft: among completed open audio-LLM encoders, the best Phase 2 EER is {float(best[1]):.3f}% "
            f"({best[0]}) versus WavLM-MHFA {float(payload['reference']['wavlm_mhfa_vox1o_eer_percent_expected']):.3f}%."
        )
    else:
        lines.append("Conclusion draft: pending Phase 2 completion.")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect encoder probe metrics into report.md/metrics.json.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--encoders", nargs="+", default=list(MODEL_SPECS))
    parser.add_argument("--reference-eer-percent", type=float, default=DEFAULT_REFERENCE_EER)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = resolve_output_dir(args.out_dir)
    payload = build(args)
    write_json(out_dir / "metrics.json", payload)
    write_markdown(out_dir, payload)
    print(out_dir / "report.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

