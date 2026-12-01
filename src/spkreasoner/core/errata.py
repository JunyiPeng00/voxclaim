from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from spkreasoner.core.metrics import cllr_from_loglr, eer, metric_block, min_cllr_from_scores, min_cllr_pav
from spkreasoner.core.traits import t1_score
from spkreasoner.io import iter_jsonl, write_json
from spkreasoner.system2.calibration import CalibrationBundle, fit_logistic_head
from spkreasoner.system2.trace_ops import calibrated_decisive_tier, conflict_flag, decisive_tier


def _legacy_conflict_flag(revealed: list[dict[str, Any]]) -> bool:
    by_tier = {str(item["tier"]): float(item["log_lr"]) for item in revealed}
    if not all(tier in by_tier for tier in ("T1", "T2", "T3")):
        return False
    named = [by_tier["T1"], by_tier["T2"]]
    if not (all(v >= 0.0 for v in named) or all(v < 0.0 for v in named)):
        return False
    return (named[0] >= 0.0) != (by_tier["T3"] >= 0.0)


def run_icassp_errata_check(frozen_outputs_dir: Path, out_path: Path | None = None) -> dict[str, Any]:
    """Read-only diagnostic quantifying impact of Phase-1 metric/calibration fixes on frozen v1 outputs.

    Strictly read-only on `frozen_outputs_dir`. Writes only to `out_path` if supplied.
    """
    sys2_dir = frozen_outputs_dir / "system2"
    cal_path = sys2_dir / "calibration" / "calibration.json"
    lrs_path = sys2_dir / "b1_trial_lrs.jsonl"
    traces_path = sys2_dir / "b1_traces_full.jsonl"
    ltf_scores_path = frozen_outputs_dir / "verbalizability_vox1o_ltf_ltas" / "trial_scores_full_ladder.jsonl"
    t1_cache_path = frozen_outputs_dir / "verbalizability_vox1o_pitchfix" / "cache" / "t1.jsonl"

    report: dict[str, Any] = {
        "schema": "spkreasoner.csl2.icassp_errata_check.v1",
        "frozen_outputs_dir": str(frozen_outputs_dir),
    }

    if cal_path.exists() and lrs_path.exists():
        calibration = CalibrationBundle.from_json(json.loads(cal_path.read_text(encoding="utf-8")))
        rows = list(iter_jsonl(lrs_path))
        labels = np.asarray([int(r["label"]) for r in rows], dtype=int)
        tier_llrs = {
            tier: np.asarray([float(r[f"lr_{tier}"]) for r in rows], dtype=np.float64)
            for tier in ("T1", "T2", "T3")
        }

        mask_comparison: dict[str, Any] = {}
        for mask_key in ("T1", "T2", "T1+T2", "T3", "T1+T3", "T2+T3", "T1+T2+T3"):
            tiers = tuple(mask_key.split("+"))
            llrs = calibration.fuse(tier_llrs, tiers)
            mb = metric_block(llrs, labels, scores_are_loglr=True)
            mask_comparison[mask_key] = {
                "eer_percent": round(float(mb["eer"]) * 100.0, 4),
                "min_dcf_0p01": round(float(mb["min_dcf_0p01"]), 6),
                "auc": round(float(mb["auc"]), 6),
                "cllr_actual": round(float(mb["cllr_actual"]), 6),
                "cllr_min_parametric": round(float(mb["cllr_min"]), 6),
                "cllr_min_pav": round(float(mb["cllr_min_pav"]), 6),
                "pav_minus_parametric": round(float(mb["cllr_min_pav"]) - float(mb["cllr_min"]), 6),
                "calibration_loss_vs_pav": round(float(mb["cllr_actual"]) - float(mb["cllr_min_pav"]), 6),
            }
        report["b1_mask_pav_vs_parametric"] = mask_comparison

        # Disagreement check on decisive_tier and conflict_flag
        if traces_path.exists():
            decisive_disagree = 0
            conflict_legacy_count = 0
            conflict_unified_count = 0
            conflict_disagree = 0
            total = 0
            for trace in iter_jsonl(traces_path):
                total += 1
                old_dt = decisive_tier(trace, calibration=None)
                new_dt = calibrated_decisive_tier(trace, calibration)
                if old_dt != new_dt:
                    decisive_disagree += 1
                ev = list(trace.get("evidence") or [])
                old_cf = _legacy_conflict_flag(ev)
                new_cf = conflict_flag(ev, calibration=calibration)
                conflict_legacy_count += int(old_cf)
                conflict_unified_count += int(new_cf)
                if old_cf != new_cf:
                    conflict_disagree += 1
            report["evaluator_alignment"] = {
                "total_trials": total,
                "decisive_tier_disagreements": decisive_disagree,
                "decisive_tier_disagreement_rate": round(decisive_disagree / max(total, 1), 6),
                "conflict_legacy_count": conflict_legacy_count,
                "conflict_unified_count": conflict_unified_count,
                "conflict_disagreements": conflict_disagree,
                "conflict_disagreement_rate": round(conflict_disagree / max(total, 1), 6),
            }

    # Raw bounded T1 vs exploded T1 AS-Norm comparison on Vox1-O
    if ltf_scores_path.exists() and t1_cache_path.exists():
        t1_by_utt = {
            str(r["utt_id"]): {"traits": {k: {"value": str(v)} for k, v in r["traits"].items()}}
            for r in iter_jsonl(t1_cache_path)
        }
        score_rows = list(iter_jsonl(ltf_scores_path))
        labels_s = np.asarray([int(r["label"]) for r in score_rows], dtype=int)
        t1_asnorm = np.asarray([float(r["S_T1_asnorm"]) for r in score_rows], dtype=np.float64)
        t1_raw = np.asarray(
            [t1_score(t1_by_utt[str(r["enroll"])], t1_by_utt[str(r["test"])]) for r in score_rows],
            dtype=np.float64,
        )
        # In-sample affine logistic on raw bounded T1 vs exploded T1 AS-Norm
        head_raw = fit_logistic_head("errata_t1_raw", ("T1",), t1_raw, labels_s)
        head_asnorm = fit_logistic_head("errata_t1_asnorm", ("T1",), t1_asnorm, labels_s)
        report["t1_raw_vs_asnorm"] = {
            "t1_asnorm_min": float(np.min(t1_asnorm)),
            "t1_asnorm_max": float(np.max(t1_asnorm)),
            "t1_asnorm_eer_percent": round(eer(t1_asnorm, labels_s) * 100.0, 4),
            "t1_asnorm_cllr_min_parametric": round(min_cllr_from_scores(t1_asnorm, labels_s), 6),
            "t1_asnorm_cllr_min_pav": round(min_cllr_pav(t1_asnorm, labels_s), 6),
            "t1_asnorm_logistic_coef": head_asnorm.coef[0],
            "t1_raw_min": float(np.min(t1_raw)),
            "t1_raw_max": float(np.max(t1_raw)),
            "t1_raw_eer_percent": round(eer(t1_raw, labels_s) * 100.0, 4),
            "t1_raw_cllr_min_parametric": round(min_cllr_from_scores(t1_raw, labels_s), 6),
            "t1_raw_cllr_min_pav": round(min_cllr_pav(t1_raw, labels_s), 6),
            "t1_raw_logistic_coef": head_raw.coef[0],
            "t1_raw_cllr_actual_insample": round(
                cllr_from_loglr(head_raw.transform(t1_raw), labels_s), 6
            ),
        }

    if out_path is not None:
        write_json(out_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only ICASSP calibration/evaluator errata check.")
    parser.add_argument(
        "--frozen-outputs",
        type=Path,
        default=Path("/scratch/project_465002316/junyi/spkreasoner/outputs"),
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run_icassp_errata_check(args.frozen_outputs, args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
