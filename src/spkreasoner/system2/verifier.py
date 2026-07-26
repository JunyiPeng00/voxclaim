from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .calibration import CalibrationBundle
from .core import mask_id
from .schema import TraceValidationError, validate_trace_schema


def verify_trace(trace: Mapping[str, Any], calibration: CalibrationBundle, *, atol: float = 1e-5) -> dict[str, Any]:
    try:
        validate_trace_schema(trace)
        tiers = tuple(str(item) for item in trace["plan"]["revealed_tiers"])
        key = mask_id(tiers)
        if key not in calibration.fusion_heads:
            raise TraceValidationError(f"unknown fusion mask {key}")
        observed = float(trace["decision"]["log_lr"])
        llrs = {
            str(item["tier"]): np.asarray([float(item["log_lr"])], dtype=np.float64)
            for item in trace["evidence"]
        }
        expected = float(calibration.fuse(llrs, tiers)[0])
        ok = abs(observed - expected) <= atol
        return {
            "accepted": bool(ok),
            "expected_log_lr": expected,
            "observed_log_lr": observed,
            "expected_decision": "accept" if expected >= 0 else "reject",
            "observed_decision": str(trace["decision"]["label"]),
            "error": None if ok else "decision_inconsistent_with_fusion_head",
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
