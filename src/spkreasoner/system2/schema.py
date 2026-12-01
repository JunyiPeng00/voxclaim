from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping

from .core import TIERS, binary_label, strength_label

TRACE_SCHEMA_VERSION = "speaker_reasoner.verification_trace.v2"


class TraceValidationError(ValueError):
    pass


@dataclass(frozen=True)
class SVTrial:
    trial_id: str
    enroll_utt: str
    test_utt: str
    label: int | None = None
    claim: str = "same speaker?"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TraceValidationError(message)


def _is_finite_real(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_trace_schema(trace: Mapping[str, Any]) -> None:
    expected = {"claim", "plan", "evidence", "decision", "verify"}
    got = set(trace)
    _require(got == expected, f"trace fields mismatch: missing={sorted(expected - got)} extra={sorted(got - expected)}")
    claim = trace["claim"]
    plan = trace["plan"]
    evidence = trace["evidence"]
    decision = trace["decision"]
    verify = trace["verify"]
    _require(isinstance(claim, Mapping), "claim must be an object")
    _require(claim.get("schema_version") == TRACE_SCHEMA_VERSION, "invalid schema_version")
    for field in ("trial_id", "claim", "enroll_utt", "test_utt"):
        _require(isinstance(claim.get(field), str) and bool(claim[field]), f"claim.{field} required")
    _require(isinstance(plan, Mapping), "plan must be an object")
    _require(isinstance(plan.get("revealed_tiers"), list) and plan["revealed_tiers"], "plan.revealed_tiers required")
    revealed_strs = [str(tier) for tier in plan["revealed_tiers"]]
    for tier in revealed_strs:
        _require(tier in TIERS, f"invalid revealed tier {tier!r}")
    _require(len(set(revealed_strs)) == len(revealed_strs), f"duplicate revealed_tiers: {revealed_strs}")
    _require(isinstance(evidence, list) and evidence, "evidence must be non-empty")
    evidence_tiers = []
    for item in evidence:
        _require(isinstance(item, Mapping), "evidence item must be an object")
        tier = str(item.get("tier"))
        evidence_tiers.append(tier)
        _require(tier in TIERS, f"invalid evidence tier {tier!r}")
        _require(str(item.get("tool_name")) == f"compare_{tier}", f"invalid tool_name for {tier}")
        for field in ("score", "log_lr"):
            _require(_is_finite_real(item.get(field)), f"evidence.{tier}.{field} must be finite numeric (not bool)")
        _require(isinstance(item.get("provenance"), Mapping), f"evidence.{tier}.provenance must be object")
        _require(isinstance(item.get("values"), Mapping), f"evidence.{tier}.values must be object")
    _require(tuple(evidence_tiers) == tuple(revealed_strs), "evidence tier order must match plan")
    _require(isinstance(decision, Mapping), "decision must be an object")
    _require(_is_finite_real(decision.get("log_lr")), "decision.log_lr must be finite numeric (not bool)")
    _require(decision.get("label") == binary_label(float(decision["log_lr"])), "decision label/log_lr mismatch")
    _require(decision.get("strength") == strength_label(float(decision["log_lr"])), "decision strength/log_lr mismatch")
    _require(isinstance(decision.get("fusion_head_id"), str) and bool(decision["fusion_head_id"]), "decision.fusion_head_id required")
    if "rule" in decision:
        _require(isinstance(decision.get("rule"), str) and bool(decision["rule"]), "decision.rule must be non-empty string")
    _require(isinstance(verify, Mapping), "verify must be an object")


def decision_payload(log_lr: float, fusion_head_id: str) -> dict[str, Any]:
    return {
        "label": binary_label(log_lr),
        "log_lr": float(log_lr),
        "strength": strength_label(log_lr),
        "fusion_head_id": str(fusion_head_id),
        "rule": "calibrated_lr_fusion_head",
    }
