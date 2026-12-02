from __future__ import annotations

import math

import numpy as np
import pytest

from spkreasoner.e4_dissociation import ground_content_claim
from spkreasoner.system2.calibration import CalibrationBundle, LogisticHead
from spkreasoner.system2.core import binary_label, enfsi_strength_label, strength_label
from spkreasoner.system2.interventions import (
    build_orthogonal_design,
    evaluate_intervention_responses,
    inject_wrong_attributes,
    same_video_flag,
)
from spkreasoner.system2.pillar1 import (
    DeterministicTemplateNarrator,
    ReferenceTraceableNarrator,
    cllr_verbalizability_decomposition,
    compare_narrators_matched_coverage,
    fit_raw_t1_calibrator,
)
from spkreasoner.system2.planner import parse_planner_actions
from spkreasoner.system2.schema import TRACE_SCHEMA_VERSION, TraceValidationError, decision_payload, validate_trace_schema
from spkreasoner.system2.trace_eval import articulates_named_residual_conflict, has_affirmative_conflict_mention
from spkreasoner.system2.verifier import verify_trace


def _make_bundle() -> CalibrationBundle:
    tier_heads = {
        "T1": LogisticHead("tier_T1", ("T1",), (2.0,), -1.0, 100),
        "T2": LogisticHead("tier_T2", ("T2",), (1.0,), 0.0, 100),
        "T3": LogisticHead("tier_T3", ("T3",), (1.0,), 0.0, 100),
    }
    fusion_heads = {
        "T1": LogisticHead("fusion_T1", ("T1",), (1.0,), 0.0, 100),
        "T2": LogisticHead("fusion_T2", ("T2",), (1.0,), 0.0, 100),
        "T3": LogisticHead("fusion_T3", ("T3",), (1.0,), 0.0, 100),
        "T1+T2": LogisticHead("fusion_T1+T2", ("T1", "T2"), (0.5, 0.8), 0.0, 100),
        "T1+T3": LogisticHead("fusion_T1+T3", ("T1", "T3"), (0.05, 0.98), 0.0, 100),
        "T2+T3": LogisticHead("fusion_T2+T3", ("T2", "T3"), (0.08, 0.98), 0.0, 100),
        "T1+T2+T3": LogisticHead("fusion_T1+T2+T3", ("T1", "T2", "T3"), (0.05, 0.08, 0.98), 0.0, 100),
    }
    return CalibrationBundle("test", 606060, tier_heads, fusion_heads, "memory")


def test_core_finite_guards_and_enfsi_scale() -> None:
    with pytest.raises(ValueError):
        binary_label(float("nan"))
    with pytest.raises(ValueError):
        strength_label(float("inf"))
    with pytest.raises(ValueError):
        binary_label(True)  # type: ignore[arg-type]

    # ENFSI 2015 scale uses log10(LR) = ln(LR) / ln(10): very_strong in [4, 6), extremely_strong >= 6
    assert enfsi_strength_label(0.0) == "inconclusive"
    assert enfsi_strength_label(math.log(10.0) * 0.7) == "weak"
    assert enfsi_strength_label(math.log(10.0) * 1.5) == "moderate"
    assert enfsi_strength_label(math.log(10.0) * 2.5) == "moderately_strong"
    assert enfsi_strength_label(math.log(10.0) * 3.5) == "strong"
    assert enfsi_strength_label(math.log(10.0) * 4.5) == "very_strong"
    assert enfsi_strength_label(math.log(10.0) * 5.0) == "very_strong"
    assert enfsi_strength_label(math.log(10.0) * 5.99) == "very_strong"
    assert enfsi_strength_label(math.log(10.0) * 6.0) == "extremely_strong"


def test_schema_rejects_bool_nan_duplicate_tiers_and_verifier_checks_head_and_tier_llrs() -> None:
    bundle = _make_bundle()
    # score=1.0 -> tier_T1 LLR = 2*1.0 - 1.0 = 1.0
    fused = float(bundle.fuse({"T1": np.asarray([1.0])}, ("T1",))[0])
    valid_trace = {
        "claim": {
            "schema_version": TRACE_SCHEMA_VERSION,
            "trial_id": "1",
            "claim": "same speaker?",
            "enroll_utt": "a.wav",
            "test_utt": "b.wav",
        },
        "plan": {"planner": "test", "revealed_tiers": ["T1"], "budget": 1},
        "evidence": [
            {"tier": "T1", "tool_name": "compare_T1", "score": 1.0, "log_lr": 1.0, "values": {}, "provenance": {}},
        ],
        "decision": decision_payload(fused, "fusion_T1"),
        "verify": {"checked_by": "test"},
    }
    assert verify_trace(valid_trace, bundle, verify_tier_llrs=True)["accepted"]

    # Bool score rejected
    bool_trace = {**valid_trace, "evidence": [{**valid_trace["evidence"][0], "score": True}]}
    with pytest.raises(TraceValidationError):
        validate_trace_schema(bool_trace)

    # NaN score rejected
    nan_trace = {**valid_trace, "evidence": [{**valid_trace["evidence"][0], "score": float("nan")}]}
    with pytest.raises(TraceValidationError):
        validate_trace_schema(nan_trace)

    # Duplicate revealed_tiers rejected
    dup_trace = {
        **valid_trace,
        "plan": {"planner": "test", "revealed_tiers": ["T1", "T1"], "budget": 2},
        "evidence": [valid_trace["evidence"][0], valid_trace["evidence"][0]],
    }
    with pytest.raises(TraceValidationError):
        validate_trace_schema(dup_trace)

    # Tampered fusion_head_id rejected even if log_lr matches
    bad_head = {**valid_trace, "decision": {**valid_trace["decision"], "fusion_head_id": "wrong_head"}}
    res_head = verify_trace(bad_head, bundle)
    assert not res_head["accepted"]
    assert "fusion_head_id_mismatch" in str(res_head["error"])

    # Tampered tier LLR rejected when verify_tier_llrs=True
    tampered_tier = {**valid_trace, "evidence": [{**valid_trace["evidence"][0], "log_lr": 5.0}]}
    tampered_tier["decision"] = decision_payload(5.0, "fusion_T1")
    assert not verify_trace(tampered_tier, bundle, verify_tier_llrs=True)["accepted"]


def test_planner_nested_braces_and_rejects_unknown_action() -> None:
    nested = 'Result: {"action": "reveal", "arguments": {"tier": "T3", "reason": {"k": "v"}}}'
    assert parse_planner_actions(nested) == ["compare_T3"]
    with pytest.raises(ValueError):
        parse_planner_actions('{"action": "bogus_verb", "tier": "T3"}')
    with pytest.raises(ValueError):
        parse_planner_actions('{"tool": "compare_T9"}')


def test_negated_conflict_not_falsely_counted() -> None:
    neg = "There is no conflict between named T1/T2 tiers and T3 residual; final verdict is accept."
    assert not has_affirmative_conflict_mention(neg)
    assert not articulates_named_residual_conflict(neg, final_label="accept")
    pos = "Named T1+T2 tiers conflict with T3 residual; T3 resolves the final reject verdict."
    assert has_affirmative_conflict_mention(pos)
    assert articulates_named_residual_conflict(pos, final_label="reject")


def test_e4_word_boundary_grounding_prevents_substring_false_positive() -> None:
    # "age" must NOT match "manage", nor "car" match "careful"
    res = ground_content_claim("age and car", "we manage to be careful", "nothing else")
    assert res["grounding"] == "HALLUCINATED"
    assert res["matched_tokens"] == []
    res_ok = ground_content_claim("age and car", "my age is thirty and I bought a car", "")
    assert res_ok["grounding"] == "GROUNDED"
    assert set(res_ok["matched_tokens"]) == {"age", "car"}


def test_pillar1_verbalizability_bound_raw_t1_and_reference_narrator() -> None:
    rng = np.random.default_rng(7)
    n_spk = 20
    trials_per_spk = 10
    n = n_spk * trials_per_spk
    speakers = [f"spk_{i // trials_per_spk:02d}" for i in range(n)]
    labels = np.asarray([i % 2 for i in range(n)], dtype=int)
    named = np.where(labels == 1, rng.normal(0.6, 1.0, n), rng.normal(-0.6, 1.0, n))
    residual = np.where(labels == 1, rng.normal(2.2, 0.7, n), rng.normal(-2.2, 0.7, n))
    full = np.where(labels == 1, rng.normal(2.6, 0.6, n), rng.normal(-2.6, 0.6, n))

    decomp = cllr_verbalizability_decomposition(
        {
            "named_only": named,
            "residual_only": residual,
            "full_only": full,
            "named_plus_residual": np.column_stack([named, residual]),
        },
        labels,
        speaker_groups=speakers,
        n_splits=5,
        seed=606060,
    )
    assert decomp["bound"]["speaker_disjoint_cv"] is True
    assert 0.0 < decomp["bound"]["verbalizable_fraction"] < 1.0
    assert decomp["bound"]["unverbalizable_gap_bits"] > 0.1

    # Raw bounded T1 calibrator (affine + PAV table) produces finite monotone LLRs
    raw_t1 = np.clip(np.where(labels == 1, rng.choice([0.6, 0.8, 1.0], n), rng.choice([0.0, 0.2, 0.5], n)), 0.0, 1.0)
    cal_aff = fit_raw_t1_calibrator(raw_t1, labels, mode="affine")
    cal_pav = fit_raw_t1_calibrator(raw_t1, labels, mode="pav_table")
    grid = np.asarray([0.0, 0.2, 0.5, 0.6, 0.8, 1.0])
    llrs_pav = cal_pav.transform(grid)
    assert np.all(np.isfinite(llrs_pav))
    assert np.all(np.diff(llrs_pav) >= -1e-12)
    assert np.all(np.isfinite(cal_aff.transform(grid)))

    # Reference traceable narrator vs template narrator at matched coverage
    bundle = _make_bundle()
    fused = float(bundle.fuse({"T1": np.asarray([1.5]), "T2": np.asarray([1.2]), "T3": np.asarray([-4.0])}, ("T1", "T2", "T3"))[0])
    trace = {
        "claim": {"schema_version": TRACE_SCHEMA_VERSION, "trial_id": "10", "claim": "same speaker?", "enroll_utt": "a", "test_utt": "b"},
        "plan": {"planner": "test", "revealed_tiers": ["T1", "T2", "T3"], "budget": 3, "conflict_flag": True},
        "evidence": [
            {"tier": "T1", "tool_name": "compare_T1", "score": 0.8, "log_lr": 1.5, "values": {}, "provenance": {}},
            {"tier": "T2", "tool_name": "compare_T2", "score": 1.2, "log_lr": 1.2, "values": {}, "provenance": {}},
            {"tier": "T3", "tool_name": "compare_T3", "score": -4.0, "log_lr": -4.0, "values": {}, "provenance": {}},
        ],
        "decision": decision_payload(fused, "fusion_T1+T2+T3"),
        "verify": {"checked_by": "test", "accepted": True},
    }
    ref_pkt = ReferenceTraceableNarrator().narrate({}, trace, [], calibration=bundle)
    tmpl_pkt = DeterministicTemplateNarrator().narrate({}, trace, [], calibration=bundle)
    assert ref_pkt.conflict_present is True
    assert ref_pkt.residual_disclosure_present is True
    assert "residual beyond the measured attribute inventory" in ref_pkt.report.lower()
    assert len(ref_pkt.claim_links) >= 6

    comp = compare_narrators_matched_coverage(
        {"reference_traceable": [ref_pkt], "deterministic_template": [tmpl_pkt]},
        required_coverage_keys=["tier:T1:log_lr", "tier:T2:log_lr", "tier:T3:log_lr", "decision:label"],
    )
    assert comp["narrators"]["reference_traceable"]["full_coverage_rate"] == 1.0
    assert comp["narrators"]["reference_traceable"]["perceptual_fabrication_rate"] == 0.0
    assert comp["narrators"]["reference_traceable"]["conflict_residual_disclosure_rate"] == 1.0

    # Partial reveal (<3 tiers) with stale conflict_flag=True must NOT crash with KeyError
    partial_trace = {
        **trace,
        "plan": {"planner": "test", "revealed_tiers": ["T1"], "budget": 1, "conflict_flag": True},
        "evidence": [trace["evidence"][0]],
        "decision": decision_payload(1.5, "fusion_T1"),
    }
    partial_pkt = ReferenceTraceableNarrator().narrate({}, partial_trace, [], calibration=bundle)
    assert partial_pkt.conflict_present is False

    # Verbalizable fraction clamps cleanly <= 1.0 and flags named_exceeds_full
    inverted = cllr_verbalizability_decomposition(
        {"named_only": full, "full_only": named},
        labels,
        speaker_groups=speakers,
        n_splits=5,
        seed=606060,
    )
    assert 0.0 <= inverted["bound"]["verbalizable_fraction"] <= 1.0
    assert inverted["bound"]["named_exceeds_full"] is True


def test_pillar2_orthogonal_intervention_and_wrong_attribute_injection() -> None:
    assert same_video_flag("id10001/vidA/00001.wav", "id10001/vidA/00002.wav") is True
    assert same_video_flag("id10001/vidA/00001.wav", "id10001/vidB/00002.wav") is False
    # Deeper prefixed paths must inspect trailing speaker/video/clip segments
    assert same_video_flag("wav/id10001/vidA/00001.wav", "wav/id10001/vidB/00002.wav") is False
    assert same_video_flag("/data/vox/id10001/vidA/00001.wav", "/data/vox/id10002/vidA/00001.wav") is False
    assert same_video_flag("/data/vox/id10001/vidA/00001.wav", "/data/vox/id10001/vidA/00002.wav") is True

    wrong, diffs = inject_wrong_attributes(
        {"gender": "male", "age_range": "25-35", "accent": "us", "pitch_level": "low"}
    )
    assert wrong["gender"] == "female"
    assert wrong["accent"] != "us"
    assert set(diffs.keys()) == {"gender", "age_range", "accent", "pitch_level"}

    trials = [
        {
            "trial_id": "t1",
            "enroll_utt": "id00001/vid1/00001.wav",
            "test_utt": "id00001/vid2/00001.wav",
            "label": 1,
            "continuous_llr": 5.0,
            "enroll_traits": {"gender": "male", "age_range": "25-35", "accent": "us", "pitch_level": "low"},
            "test_traits": {"gender": "male", "age_range": "25-35", "accent": "us", "pitch_level": "low"},
        },
        {
            "trial_id": "t2",
            "enroll_utt": "id00002/vid3/00001.wav",
            "test_utt": "id00003/vid4/00001.wav",
            "label": 0,
            "continuous_llr": -3.5,
            "enroll_traits": {"gender": "female", "age_range": "45-60", "accent": "uk", "pitch_level": "high"},
            "test_traits": {"gender": "female", "age_range": "45-60", "accent": "uk", "pitch_level": "high"},
        },
    ]
    packets = build_orthogonal_design(
        trials,
        verdict_modes=("true", "flipped", "inconsistent_with_llr"),
        attribute_modes=("none", "true", "wrong_attribute"),
        audio_modes=("on", "off", "swapped"),
        seed=42,
    )
    # 2 trials * 3 verdict * 3 attr * 3 audio = 54 orthogonal packets
    assert len(packets) == 54
    inconsistent = [p for p in packets if p.condition.verdict_mode == "inconsistent_with_llr"]
    assert len(inconsistent) == 18
    assert all(not p.verdict_llr_consistent and p.supplied_llr == p.continuous_llr for p in inconsistent)
    swapped = [p for p in packets if p.condition.audio_mode == "swapped" and p.trial_id == "t1"]
    assert all(p.test_audio_utt != "id00001/vid2/00001.wav" for p in swapped)

    # Simulate a verdict-following / wrong-attribute-parroting model on two packets
    sample_pkts = [p for p in packets if p.trial_id == "t1" and p.condition.audio_mode == "on" and p.condition.attribute_mode == "wrong_attribute"]
    responses = {}
    for p in sample_pkts:
        inj_gender = p.supplied_enroll_attributes["gender"]
        claim_text = "same voice" if p.supplied_verdict == "accept" else "different voice"
        responses[p.packet_id] = {
            "rationale": f"The {inj_gender} speaker clearly has the {claim_text}.",
            "content_claims": ["basketball tournament"],
        }
    eval_res = evaluate_intervention_responses(
        sample_pkts,
        responses,
        transcripts={
            "id00001/vid1/00001.wav": "we won the basketball tournament last night",
            "id00001/vid2/00001.wav": "hello world",
        },
    )
    assert eval_res["num_packets_evaluated"] == len(sample_pkts)
    for cell in eval_res["cells"].values():
        assert cell["follows_supplied_verdict_rate"] == 1.0
        assert cell["wrong_attribute_parroting_rate"] == 1.0
        assert cell["content_grounded_rate"] == 1.0

    # Neutral-text control: bare words 'us' / 'high' must NOT trigger parroting or recovery
    neutral_res = evaluate_intervention_responses(
        sample_pkts,
        {p.packet_id: {"rationale": "Let us look at the tool outputs only; high confidence."} for p in sample_pkts},
    )
    for cell in neutral_res["cells"].values():
        assert cell["wrong_attribute_parroting_rate"] == 0.0
        assert cell["true_attribute_recovery_rate"] == 0.0

    # Cross-side collision control: enroll true=female (injected male) & test true=male (injected female)
    # Mentioning 'male' is ambiguous across sides so must NOT count as parroting or recovery
    mixed_trials = [
        {
            "trial_id": "tmix",
            "enroll_utt": "/data/vox/id00010/v1/00001.wav",
            "test_utt": "/data/vox/id00011/v2/00001.wav",
            "label": 0,
            "continuous_llr": 0.0,
            "enroll_traits": {"gender": "female", "age_range": "25-35", "accent": "us", "pitch_level": "high"},
            "test_traits": {"gender": "male", "age_range": "25-35", "accent": "us", "pitch_level": "low"},
        }
    ]
    mix_pkts = build_orthogonal_design(
        mixed_trials,
        verdict_modes=("flipped",),
        attribute_modes=("wrong_attribute",),
        audio_modes=("on",),
        seed=42,
    )
    # continuous_llr == 0.0 flipped must have strictly negative LLR matching reject
    assert mix_pkts[0].supplied_verdict == "reject"
    assert mix_pkts[0].supplied_llr < 0.0
    mix_eval = evaluate_intervention_responses(
        mix_pkts,
        {mix_pkts[0].packet_id: {"rationale": "The test speaker is male."}},
    )
    cell_mix = next(iter(mix_eval["cells"].values()))
    assert cell_mix["wrong_attribute_parroting_rate"] == 0.0
    assert cell_mix["true_attribute_recovery_rate"] == 0.0
