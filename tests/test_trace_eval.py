from __future__ import annotations

import copy

from spkreasoner.system2.calibration import CalibrationBundle, LogisticHead
from spkreasoner.system2.schema import TRACE_SCHEMA_VERSION, decision_payload
from spkreasoner.system2.trace_eval import (
    apply_rubric,
    articulates_named_residual_conflict,
    deterministic_template,
    evaluate_trace_row,
    grounded_content_delta,
)


def simple_bundle() -> CalibrationBundle:
    tier_heads = {
        tier: LogisticHead(f"tier_{tier}", (tier,), (1.0,), 0.0, 4)
        for tier in ("T1", "T2", "T3")
    }
    fusion_heads = {
        "T1": LogisticHead("fusion_T1", ("T1",), (1.0,), 0.0, 4),
        "T2": LogisticHead("fusion_T2", ("T2",), (1.0,), 0.0, 4),
        "T3": LogisticHead("fusion_T3", ("T3",), (1.0,), 0.0, 4),
        "T1+T2": LogisticHead("fusion_T1+T2", ("T1", "T2"), (1.0, 1.0), 0.0, 4),
        "T1+T3": LogisticHead("fusion_T1+T3", ("T1", "T3"), (1.0, 1.0), 0.0, 4),
        "T2+T3": LogisticHead("fusion_T2+T3", ("T2", "T3"), (1.0, 1.0), 0.0, 4),
        "T1+T2+T3": LogisticHead("fusion_T1+T2+T3", ("T1", "T2", "T3"), (1.0, 1.0, 1.0), 0.0, 4),
    }
    return CalibrationBundle(
        schema="test",
        seed=606060,
        tier_heads=tier_heads,
        fusion_heads=fusion_heads,
        pair_score_path="memory",
    )


def conflict_trace() -> dict:
    return {
        "claim": {
            "schema_version": TRACE_SCHEMA_VERSION,
            "trial_id": "9001",
            "claim": "same speaker?",
            "enroll_utt": "a.wav",
            "test_utt": "b.wav",
            "label": 0,
        },
        "plan": {
            "planner": "synthetic",
            "arm": "system2",
            "revealed_tiers": ["T1", "T2", "T3"],
            "budget": 3,
            "actions": [
                {"step": 1, "action": "compare_T1", "applied": True, "legal": True},
                {"step": 2, "action": "compare_T2", "applied": True, "legal": True},
                {"step": 3, "action": "compare_T3", "applied": True, "legal": True},
            ],
            "conflict_flag": True,
        },
        "evidence": [
            {"tier": "T1", "tool_name": "compare_T1", "score": 1.0, "log_lr": 1.0, "values": {}, "provenance": {}},
            {"tier": "T2", "tool_name": "compare_T2", "score": 1.0, "log_lr": 1.0, "values": {}, "provenance": {}},
            {
                "tier": "T3",
                "tool_name": "compare_T3",
                "score": -3.0,
                "log_lr": -3.0,
                "values": {
                    "residual_score": -3.0,
                    "enroll_exemplar": {"nearest_speaker": "voxceleb2/id00001", "nearest_residual_cosine": 0.40},
                    "test_exemplar": {"nearest_speaker": "voxceleb2/id00002", "nearest_residual_cosine": 0.50},
                },
                "provenance": {},
            },
        ],
        "decision": decision_payload(-1.0, "fusion_T1+T2+T3"),
        "verify": {"checked_by": "test", "accepted": True},
    }


def conflict_row(report_suffix: str = "") -> dict:
    trace = conflict_trace()
    row = {
        "arm": "system2",
        "policy": "synthetic_llm",
        "trial_id": "9001",
        "trial_index": 9001,
        "label": 0,
        "hard_same_gender_accent": True,
        "revealed_tiers": ["T1", "T2", "T3"],
        "tiers_revealed_count": 3,
        "t3_revealed": True,
        "actions_legal": True,
        "step_fusions": [
            {"tiers_revealed": 1, "revealed_tiers": ["T1"], "log_lr": 1.0, "label": "accept", "strength": "weak"},
            {"tiers_revealed": 2, "revealed_tiers": ["T1", "T2"], "log_lr": 2.0, "label": "accept", "strength": "moderate"},
            {"tiers_revealed": 3, "revealed_tiers": ["T1", "T2", "T3"], "log_lr": -1.0, "label": "reject", "strength": "weak"},
        ],
        "verdict": "reject",
        "strength": "weak",
        "fused_log_lr": -1.0,
        "correct": True,
        "trace": trace,
    }
    row["narration"] = {
        "report": deterministic_template(row)
        + " The named T1 and T2 evidence conflicts with the T3 residual tier, and T3 is decisive for the final reject verdict."
        + report_suffix
    }
    return row


def conflict_index() -> dict:
    return {"9001": {"conflict": True, "fused_t1_t2_log_lr": 2.0, "t3_log_lr": -3.0}}


def test_trace_eval_flags_fabricated_number_and_perceptual_claim():
    bundle = simple_bundle()
    fabricated = conflict_row(" Fabricated value 999.123.")
    fabricated_eval = evaluate_trace_row(fabricated, calibration=bundle, conflict_index=conflict_index())
    assert not fabricated_eval["faithfulness"]["passed"]
    assert "fabricated_or_mismatched_number" in fabricated_eval["faithfulness"]["failures"]
    assert "ungrounded_llm_only_token" in fabricated_eval["faithfulness"]["failures"]
    assert fabricated_eval["value_add"]["ungrounded_delta_count"] > 0

    perceptual = conflict_row(" The voices sound similar by ear.")
    perceptual_eval = evaluate_trace_row(perceptual, calibration=bundle, conflict_index=conflict_index())
    assert not perceptual_eval["faithfulness"]["passed"]
    assert perceptual_eval["perceptual_claim"]["present"]
    assert "perceptual_audio_claim" in perceptual_eval["faithfulness"]["failures"]


def test_conflict_articulation_and_template_delta():
    bundle = simple_bundle()
    row = conflict_row()
    evaluation = evaluate_trace_row(row, calibration=bundle, conflict_index=conflict_index())
    assert evaluation["faithfulness"]["passed"]
    assert evaluation["conflict"]["subset"]
    assert evaluation["conflict"]["llm_articulates"]
    assert evaluation["conflict"]["template_articulates"]

    template = deterministic_template(row)
    delta = grounded_content_delta(row["narration"]["report"], template, row["trace"], row["step_fusions"])
    assert delta["grounded_delta_count"] == 0
    assert delta["ungrounded_delta_count"] == 0


def test_conflict_subset_without_articulation_is_detected():
    bundle = simple_bundle()
    row = conflict_row()
    row = copy.deepcopy(row)
    row["narration"] = {
        "report": "Final calibrated fusion gives reject with weak strength at fused log-LR -1.000000; decisive tier is T3."
    }
    evaluation = evaluate_trace_row(row, calibration=bundle, conflict_index=conflict_index())
    assert evaluation["faithfulness"]["passed"]
    assert evaluation["conflict"]["subset"]
    assert not evaluation["conflict"]["llm_articulates"]
    assert articulates_named_residual_conflict(deterministic_template(row), final_label="reject")


def test_rubric_red_mediocre_and_stunning_branches():
    good_floor = {
        "faithfulness_pass_rate": 1.0,
        "perceptual_claim_count": 0,
        "actions_legal_rate": 1.0,
        "decisive_tier_localization_accuracy": 1.0,
    }
    stunning_candidate = {
        "floor": good_floor,
        "adaptivity": {
            "revealed_path_distribution": {"modal_path_fraction": 0.50},
            "t3_escalation": {"hard_vs_easy_ratio": 1.6},
        },
        "value_add_vs_template": {
            "grounded_content_delta_total": 1,
            "conflict_articulation_rate_llm": 0.8,
            "conflict_articulation_rate_template": 0.6,
        },
    }
    assert apply_rubric(stunning_candidate, human_sidebyside="clearly_better")["verdict"] == "STUNNING"

    red = copy.deepcopy(stunning_candidate)
    red["floor"] = {**good_floor, "faithfulness_pass_rate": 0.94}
    assert apply_rubric(red)["verdict"] == "RED"

    mediocre = copy.deepcopy(stunning_candidate)
    mediocre["adaptivity"]["revealed_path_distribution"]["modal_path_fraction"] = 0.95
    assert apply_rubric(mediocre, human_sidebyside="clearly_better")["verdict"] == "MEDIOCRE"

    no_value_add = copy.deepcopy(stunning_candidate)
    no_value_add["value_add_vs_template"]["grounded_content_delta_total"] = 0
    no_value_add["value_add_vs_template"]["conflict_articulation_rate_llm"] = 0.6
    no_value_add["value_add_vs_template"]["conflict_articulation_rate_template"] = 0.6
    result = apply_rubric(no_value_add, human_sidebyside="clearly_better")
    assert result["verdict"] == "MEDIOCRE"
    assert "grounded value-add over template == 0" in result["deciding_components"][0]
