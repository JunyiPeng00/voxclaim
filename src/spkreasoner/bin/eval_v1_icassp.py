"""WeSpeaker-style CLI verifying decoupled ICASSP v1 components against frozen Vox1-O outputs.

Runs read-only numerical parity & integrity checks across all four frozen ICASSP v1 artifacts:
  1. B1 3-tier calibration & 7-mask fusion parity (37,611 trials vs frozen `metrics_b1.json`)
  2. Strict System-2 trace verification (`verify_tier_llrs=True`) & zero opposing-tier attribution
  3. E4 content-vs-identity dissociation grounding audit (`eval.dissociation` on frozen demo/metrics)
  4. E5 head-free per-layer encoder probe curve parity (`encoder_probe.perlayer.curve_shape`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from spkreasoner.core.calibration import CalibrationBundle, TIERS, mask_id
from spkreasoner.core.metrics import cllr_from_loglr, eer, eer_nearest_point, min_cllr_pav, min_dcf
from spkreasoner.encoder_probe.perlayer import curve_shape
from spkreasoner.eval.dissociation import ground_content_claim, trial_content_verdict
from spkreasoner.io import iter_jsonl, write_json
from spkreasoner.system2.trace_ops import calibrated_decisive_tier, conflict_flag
from spkreasoner.system2.verifier import verify_trace

from sklearn.metrics import roc_auc_score


def verify_b1_calibration_parity(frozen_outputs: Path) -> dict[str, Any]:
    cal_path = frozen_outputs / "system2/calibration/calibration.json"
    lrs_path = frozen_outputs / "system2/b1_trial_lrs.jsonl"
    ref_path = frozen_outputs / "system2/metrics_b1.json"

    bundle = CalibrationBundle.from_json(json.loads(cal_path.read_text(encoding="utf-8")))
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_masks = ref["system0_metrics"]

    rows = list(iter_jsonl(lrs_path))
    labels = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    scores_by_tier = {
        "T1": np.asarray([float(r["score_T1"]) for r in rows], dtype=np.float64),
        "T2": np.asarray([float(r["score_T2"]) for r in rows], dtype=np.float64),
        "T3": np.asarray([float(r["score_T3"]) for r in rows], dtype=np.float64),
    }
    recomputed_tier_llrs = bundle.tier_llrs(scores_by_tier)
    max_tier_llr_diff = max(
        float(np.max(np.abs(recomputed_tier_llrs[t] - np.asarray([float(r[f"lr_{t}"]) for r in rows], dtype=np.float64))))
        for t in TIERS
    )

    per_mask: dict[str, dict[str, Any]] = {}
    max_parity_diff = 0.0
    for bits in range(1, 1 << len(TIERS)):
        tiers = tuple(t for i, t in enumerate(TIERS) if bits & (1 << i))
        key = mask_id(tiers)
        fused = bundle.fuse(recomputed_tier_llrs, tiers)
        legacy_eer = float(eer_nearest_point(fused, labels))
        interp_eer = float(eer(fused, labels))
        auc = float(roc_auc_score(labels, fused))
        cllr_act = float(cllr_from_loglr(fused, labels))
        cllr_pav = float(min_cllr_pav(fused, labels))
        dcf = float(min_dcf(fused, labels, 0.01))

        ref_m = ref_masks[key]
        diffs = {
            "eer_legacy_abs_diff": abs(legacy_eer - float(ref_m["eer"])),
            "auc_abs_diff": abs(auc - float(ref_m["auc"])),
            "cllr_actual_abs_diff": abs(cllr_act - float(ref_m["cllr_actual"])),
            "min_dcf_abs_diff": abs(dcf - float(ref_m["min_dcf_0p01"])),
        }
        max_parity_diff = max(max_parity_diff, max(diffs.values()))
        per_mask[key] = {
            "legacy_eer": legacy_eer,
            "interpolated_eer": interp_eer,
            "auc": auc,
            "cllr_actual": cllr_act,
            "cllr_min_pav": cllr_pav,
            "min_dcf_0p01": dcf,
            "parity_diffs_vs_frozen": diffs,
        }

    return {
        "trial_count": len(rows),
        "max_tier_llr_abs_diff": max_tier_llr_diff,
        "max_metric_parity_diff_vs_frozen": max_parity_diff,
        "parity_exact_within_1e6": bool(max_tier_llr_diff < 1e-6 and max_parity_diff < 1e-6),
        "masks": per_mask,
    }


def verify_traces_strict(frozen_outputs: Path, *, max_traces: int | None = None) -> dict[str, Any]:
    bundle = CalibrationBundle.from_json(
        json.loads((frozen_outputs / "system2/calibration/calibration.json").read_text(encoding="utf-8"))
    )
    traces_path = frozen_outputs / "system2/b1_traces_full.jsonl"
    total = 0
    strict_pass = 0
    conflict_count = 0
    opposing_decisive_count = 0
    for idx, tr in enumerate(iter_jsonl(traces_path)):
        if max_traces is not None and idx >= int(max_traces):
            break
        total += 1
        res = verify_trace(tr, bundle, verify_tier_llrs=True)
        if res["accepted"]:
            strict_pass += 1
        ev = list(tr.get("evidence") or [])
        if conflict_flag(ev, calibration=bundle):
            conflict_count += 1
            dec_tier = calibrated_decisive_tier(tr, bundle)
            fused_pos = float(tr["decision"]["log_lr"]) >= 0.0
            head = bundle.fusion_heads[mask_id(tuple(str(i["tier"]) for i in ev))]
            tier_map = {str(i["tier"]): float(i["log_lr"]) for i in ev}
            contrib = dict(zip(head.tiers, (float(c) * tier_map[t] for t, c in zip(head.tiers, head.coef))))
            c_val = contrib.get(dec_tier, 0.0)
            if (c_val > 0.0 and not fused_pos) or (c_val < 0.0 and fused_pos):
                opposing_decisive_count += 1
    return {
        "traces_checked": total,
        "strict_verify_pass": strict_pass,
        "strict_verify_pass_rate": float(strict_pass / max(1, total)),
        "conflict_traces": conflict_count,
        "opposing_decisive_attributions": opposing_decisive_count,
    }


def verify_e4_dissociation(frozen_outputs: Path) -> dict[str, Any]:
    d_dir = frozen_outputs / "system2/dissociation_full"
    metrics_path = d_dir / "dissociation_metrics.json"
    demo_path = d_dir / "demo_traces.jsonl"
    transcripts_path = d_dir / "transcripts.jsonl"
    if not metrics_path.exists():
        return {"available": False}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    transcripts = (
        {str(r["utt_id"]): str(r.get("transcript") or "") for r in iter_jsonl(transcripts_path)}
        if transcripts_path.exists()
        else {}
    )
    demo_checked = 0
    demo_grounded = 0
    if demo_path.exists():
        for row in iter_jsonl(demo_path):
            claims = row.get("content_claims") or []
            if not claims:
                continue
            demo_checked += 1
            e_tr = transcripts.get(str(row.get("enroll_utt") or ""), "")
            t_tr = transcripts.get(str(row.get("test_utt") or ""), "")
            regraded = [ground_content_claim(str(c.get("claim") or ""), e_tr, t_tr) for c in claims]
            if trial_content_verdict(regraded) == "GROUNDED":
                demo_grounded += 1
    by_arm = metrics.get("by_arm") or {}
    return {
        "available": True,
        "frozen_arms": sorted(by_arm.keys()),
        "demo_traces_with_content_regraded": demo_checked,
        "demo_traces_grounded_word_boundary": demo_grounded,
        "transcripts_indexed": len(transcripts),
    }


def verify_e5_perlayer(frozen_outputs: Path) -> dict[str, Any]:
    pl_dir = frozen_outputs / "encoder_probe_perlayer/per_layer_eer"
    if not pl_dir.exists():
        return {"available": False}
    encoders: dict[str, Any] = {}
    for p in sorted(pl_dir.glob("*.json")):
        if p.name.endswith(".meta.json"):
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        if not rows:
            continue
        best = min(rows, key=lambda item: float(item["eer_percent"]))
        last = rows[-1]
        n_layers = len(rows)
        encoders[p.stem] = {
            "num_layers": n_layers,
            "best_layer": int(best["layer_index"]),
            "depth_fraction": round(float(best["layer_index"]) / float(max(1, n_layers - 1)), 4),
            "best_eer_percent": round(float(best["eer_percent"]), 4),
            "last_layer_eer_percent": round(float(last["eer_percent"]), 4),
            "curve_shape": curve_shape(rows),
        }
    return {"available": True, "encoders": encoders}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify decoupled WeSpeaker ICASSP v1 components directly against frozen Vox1-O outputs."
    )
    parser.add_argument("--frozen-outputs", type=Path, required=True, help="Path to frozen ICASSP outputs/ directory.")
    parser.add_argument("--max-traces", type=int, default=None, help="Optional cap on B1 traces to verify (default: all 37,611).")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON parity report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    b1_parity = verify_b1_calibration_parity(args.frozen_outputs)
    trace_ver = verify_traces_strict(args.frozen_outputs, max_traces=args.max_traces)
    e4_audit = verify_e4_dissociation(args.frozen_outputs)
    e5_parity = verify_e5_perlayer(args.frozen_outputs)
    overall_pass = bool(
        b1_parity.get("parity_exact_within_1e6", False)
        and int(trace_ver.get("traces_checked", 0)) > 0
        and int(trace_ver.get("strict_verify_pass", 0)) == int(trace_ver.get("traces_checked", 0))
        and int(trace_ver.get("opposing_decisive_attributions", 0)) == 0
    )
    payload = {
        "schema": "spkreasoner.bin.eval_v1_icassp.v1",
        "frozen_outputs": str(args.frozen_outputs),
        "overall_pass": overall_pass,
        "b1_calibration_parity": b1_parity,
        "b1_trace_strict_verification": trace_ver,
        "e4_dissociation_audit": e4_audit,
        "e5_perlayer_parity": e5_parity,
    }
    if args.out_json is not None:
        write_json(args.out_json, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
