from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .calibration import CalibrationBundle
from .core import mask_id
from .schema import TraceValidationError, validate_trace_schema


def verify_trace(
    trace: Mapping[str, Any],
    calibration: CalibrationBundle,
    *,
    atol: float = 1e-5,
    verify_tier_llrs: bool = True,
) -> dict[str, Any]:
    if not (math.isfinite(float(atol)) and float(atol) >= 0.0):
        raise ValueError(f"atol must be finite and nonnegative, got {atol}")
    try:
        validate_trace_schema(trace)
        tiers = tuple(str(item) for item in trace["plan"]["revealed_tiers"])
        key = mask_id(tiers)
        if key not in calibration.fusion_heads:
            raise TraceValidationError(f"unknown fusion mask {key}")
        expected_head = calibration.fusion_heads[key]
        observed_head_id = str(trace["decision"]["fusion_head_id"])
        if observed_head_id != expected_head.head_id:
            raise TraceValidationError(
                f"fusion_head_id_mismatch: expected={expected_head.head_id} observed={observed_head_id}"
            )
        if verify_tier_llrs:
            for item in trace["evidence"]:
                tier = str(item["tier"])
                if tier not in calibration.tier_heads:
                    raise TraceValidationError(f"unknown tier head {tier}")
                exp_tier_llr = float(
                    calibration.tier_heads[tier].transform(np.asarray([float(item["score"])], dtype=np.float64))[0]
                )
                obs_tier_llr = float(item["log_lr"])
                if not math.isfinite(exp_tier_llr) or not math.isfinite(obs_tier_llr):
                    raise TraceValidationError(
                        f"non_finite_tier_llr({tier}): expected={exp_tier_llr} observed={obs_tier_llr}"
                    )
                if abs(obs_tier_llr - exp_tier_llr) > float(atol):
                    raise TraceValidationError(
                        f"tier_llr_mismatch({tier}): expected={exp_tier_llr:.6f} observed={obs_tier_llr:.6f}"
                    )
        observed = float(trace["decision"]["log_lr"])
        llrs = {
            str(item["tier"]): np.asarray([float(item["log_lr"])], dtype=np.float64)
            for item in trace["evidence"]
        }
        expected = float(calibration.fuse(llrs, tiers)[0])
        if not math.isfinite(expected) or not math.isfinite(observed):
            raise TraceValidationError(f"non_finite_fused_llr: expected={expected} observed={observed}")
        expected_decision = "accept" if expected >= 0 else "reject"
        observed_decision = str(trace["decision"]["label"])
        within_tol = abs(observed - expected) <= float(atol)
        decision_matches = expected_decision == observed_decision
        ok = within_tol and decision_matches
        err: str | None = None
        if not within_tol:
            err = "decision_inconsistent_with_fusion_head"
        elif not decision_matches:
            err = "decision_label_mismatch_with_expected_log_lr"
        return {
            "accepted": bool(ok),
            "expected_log_lr": expected,
            "observed_log_lr": observed,
            "expected_decision": expected_decision,
            "observed_decision": observed_decision,
            "error": err,
        }
    except (TraceValidationError, KeyError, TypeError, ValueError) as exc:
        return {
            "accepted": False,
            "expected_log_lr": None,
            "observed_log_lr": None,
            "expected_decision": None,
            "observed_decision": None,
            "error": str(exc),
        }
