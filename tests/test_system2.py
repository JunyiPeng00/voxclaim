from __future__ import annotations

import numpy as np

from spkreasoner.system2.calibration import fit_bundle
from spkreasoner.system2.core import binary_label, mask_id, strength_label
from spkreasoner.system2.planner import parse_planner_actions
from spkreasoner.system2.orchestrate import ScriptedPolicy, run_trial
from spkreasoner.system2.schema import TRACE_SCHEMA_VERSION, decision_payload
from spkreasoner.system2.verifier import verify_trace


def tiny_bundle():
    labels = np.asarray([1, 1, 0, 0], dtype=int)
    pair_scores = {
        "T1": np.asarray([2.0, 1.5, -1.0, -2.0]),
        "T2": np.asarray([1.0, 1.2, -1.2, -1.0]),
        "T3": np.asarray([3.0, 2.5, -2.5, -3.0]),
    }
    return fit_bundle(pair_scores, labels, seed=606060, pair_score_path="memory")


def test_strength_and_label():
    assert binary_label(0.0) == "accept"
    assert binary_label(-0.1) == "reject"
    assert strength_label(0.5) == "inconclusive"
    assert strength_label(2.5) == "moderate"
    assert mask_id(("T1", "T3")) == "T1+T3"


def test_calibration_and_verifier_accepts_consistent_trace():
    bundle = tiny_bundle()
    t1_llr = float(bundle.tier_heads["T1"].transform(np.asarray([1.0]))[0])
    t3_llr = float(bundle.tier_heads["T3"].transform(np.asarray([2.0]))[0])
    llrs = {"T1": np.asarray([t1_llr]), "T2": np.asarray([0.2]), "T3": np.asarray([t3_llr])}
    fused = float(bundle.fuse(llrs, ("T1", "T3"))[0])
    trace = {
        "claim": {
            "schema_version": TRACE_SCHEMA_VERSION,
            "trial_id": "1",
            "claim": "same speaker?",
            "enroll_utt": "a.wav",
            "test_utt": "b.wav",
        },
        "plan": {"planner": "test", "revealed_tiers": ["T1", "T3"], "budget": 2},
        "evidence": [
            {"tier": "T1", "tool_name": "compare_T1", "score": 1.0, "log_lr": t1_llr, "values": {}, "provenance": {}},
            {"tier": "T3", "tool_name": "compare_T3", "score": 2.0, "log_lr": t3_llr, "values": {}, "provenance": {}},
        ],
        "decision": decision_payload(fused, bundle.fusion_heads["T1+T3"].head_id),
        "verify": {"checked_by": "test"},
    }
    result = verify_trace(trace, bundle)
    assert result["accepted"]


def test_verifier_rejects_tampered_decision():
    bundle = tiny_bundle()
    trace = {
        "claim": {
            "schema_version": TRACE_SCHEMA_VERSION,
            "trial_id": "1",
            "claim": "same speaker?",
            "enroll_utt": "a.wav",
            "test_utt": "b.wav",
        },
        "plan": {"planner": "test", "revealed_tiers": ["T1"], "budget": 1},
        "evidence": [
            {"tier": "T1", "tool_name": "compare_T1", "score": 1.0, "log_lr": 0.7, "values": {}, "provenance": {}},
        ],
        "decision": {"label": "accept", "log_lr": 99.0, "strength": "very_strong", "fusion_head_id": "wrong", "rule": "calibrated_lr_fusion_head"},
        "verify": {"checked_by": "test"},
    }
    result = verify_trace(trace, bundle)
    assert not result["accepted"]


def test_planner_parser():
    assert parse_planner_actions('{"action":"reveal","tier":"T3"}') == ["compare_T3"]
    assert parse_planner_actions('```json\n[{"tool":"compare_T1"},{"name":"STOP"}]\n```') == ["compare_T1", "STOP"]


def test_orchestration_uses_revealed_tiers_only():
    bundle = tiny_bundle()
    t1_llr = float(bundle.tier_heads["T1"].transform(np.asarray([1.0]))[0])
    t2_llr = float(bundle.tier_heads["T2"].transform(np.asarray([2.0]))[0])
    t3_llr = float(bundle.tier_heads["T3"].transform(np.asarray([3.0]))[0])
    full_trace = {
        "claim": {
            "schema_version": TRACE_SCHEMA_VERSION,
            "trial_id": "42",
            "claim": "same speaker?",
            "enroll_utt": "a.wav",
            "test_utt": "b.wav",
            "label": 1,
        },
        "plan": {"planner": "test", "revealed_tiers": ["T1", "T2", "T3"], "budget": 3},
        "evidence": [
            {"tier": "T1", "tool_name": "compare_T1", "score": 1.0, "log_lr": t1_llr, "values": {"score_name": "S_T1_asnorm"}, "provenance": {}},
            {"tier": "T2", "tool_name": "compare_T2", "score": 2.0, "log_lr": t2_llr, "values": {"score_name": "S_T2_plus_LTF_asnorm"}, "provenance": {}},
            {
                "tier": "T3",
                "tool_name": "compare_T3",
                "score": 3.0,
                "log_lr": t3_llr,
                "values": {
                    "score_name": "S_full_asnorm",
                    "residual_score": 2.5,
                    "enroll_exemplar": {"nearest_speaker": "voxceleb2/id00001", "nearest_residual_cosine": 0.4},
                    "test_exemplar": {"nearest_speaker": "voxceleb2/id00002", "nearest_residual_cosine": 0.5},
                },
                "provenance": {},
            },
        ],
        "decision": decision_payload(0.0, "placeholder"),
        "verify": {"checked_by": "test"},
    }
    row = {"trial_index": 42, "enroll": "a.wav", "test": "b.wav", "label": 1, "hard_same_gender_accent": True}
    policy = ScriptedPolicy(["compare_T1", "compare_T3", "STOP"])
    result = run_trial(row, full_trace, bundle, policy)
    assert result["revealed_tiers"] == ["T1", "T3"]
    assert result["trace"]["verify"]["accepted"]
    assert result["trace"]["decision"]["fusion_head_id"] == bundle.fusion_heads["T1+T3"].head_id
    assert result["narration"]["faithfulness"]["passed"]
