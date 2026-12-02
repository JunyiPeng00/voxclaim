"""Phase 5 regression tests: Astra P0/P1 counterexamples + WeSpeaker package & recipe architecture."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

import spkreasoner.bin as spk_bin
import spkreasoner.dataset as spk_dataset
import spkreasoner.models as spk_models
import spkreasoner.utils as spk_utils
from spkreasoner.core.corpus import AudioManifestResolver, UtteranceRecord, load_utterance_manifest
from spkreasoner.core.metrics import cllr_from_loglr, eer, min_cllr_from_scores
from spkreasoner.core.residual import fit_named_subspace, residualize
from spkreasoner.core.scores import topn_side_stats
from spkreasoner.encoder_probe.causal_probe import (
    DecoderHookController,
    evaluate_leace_out_of_sample,
    fit_leace_eraser,
    online_codelength_mdl,
)
from spkreasoner.encoder_probe.checkpoints import average_state_dicts
from spkreasoner.system2.calibration import CalibrationBundle, LogisticHead, fit_logistic_head
from spkreasoner.system2.interventions import build_orthogonal_design, evaluate_intervention_responses
from spkreasoner.system2.over_reliance import fleiss_kappa, sample_over_reliance_study, score_over_reliance_study
from spkreasoner.system2.pillar1 import (
    NarrationPacket,
    ReferenceTraceableNarrator,
    compare_narrators_matched_coverage,
    explanation_channel_cllr,
    fit_raw_t1_calibrator,
    operational_verbalizability_gap,
)
from spkreasoner.system2.planner import parse_planner_actions
from spkreasoner.system2.schema import TRACE_SCHEMA_VERSION, decision_payload
from spkreasoner.system2.trace_ops import detect_perceptual_claim
from spkreasoner.system2.verifier import verify_trace

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_p02_interpolated_eer_and_p111_exact_binary_labels() -> None:
    # Astra P0.2 counterexample: ROC crossing FPR == FNR is 0.50 (nearest-vertex gave 0.25)
    assert eer(np.array([3.0, 2.0, 1.0]), np.array([1, 0, 1])) == pytest.approx(0.50, abs=1e-12)
    # Astra P1.11: non-binary float labels must be rejected BEFORE int cast
    with pytest.raises(ValueError, match="binary"):
        eer(np.array([1.0, 2.0]), np.array([0.9, 1.9]))


def test_p03_balanced_lr_calibration_and_constant_feature_cv() -> None:
    # Astra P0.3 counterexample: 90:10 imbalanced constant feature must emit neutral log-LR = 0.0 -> C_llr = 1.0
    x_const = np.zeros((100, 1), dtype=np.float64)
    y_imb = np.array([1] * 90 + [0] * 10, dtype=int)
    gap = operational_verbalizability_gap({"const": x_const}, y_imb, backend="logistic", n_splits=5, seed=0)
    assert gap["scorers"]["const"]["cllr_actual_cv"] == pytest.approx(1.0, abs=1e-9)

    # Balanced affine head on imbalanced data yields calibrated log-LR (not posterior log-odds)
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.normal(1.0, 1.0, 90), rng.normal(-1.0, 1.0, 10)])
    head = fit_logistic_head("imb", ("T1",), x, y_imb, balance_classes=True)
    assert abs(head.intercept) < 1.0  # prior log-odds ln(9) ~ 2.20 must NOT shift intercept
    assert min_cllr_from_scores(x_const.reshape(-1), y_imb) == pytest.approx(1.0, abs=1e-9)


def test_p01_dual_endpoint_speaker_disjoint_cv() -> None:
    # Build verification trials over 10 speakers with both target (A, A) and impostor (A, B) pairs
    rng = np.random.default_rng(123)
    spks = [f"spk_{i:02d}" for i in range(10)]
    pairs: list[tuple[str, str]] = []
    labels: list[int] = []
    for s in spks:
        for _ in range(4):
            pairs.append((s, s))
            labels.append(1)
    for i, s1 in enumerate(spks):
        for j, s2 in enumerate(spks):
            if i != j:
                pairs.append((s1, s2))
                labels.append(0)
    y = np.asarray(labels, dtype=int)
    named = np.where(y == 1, rng.normal(0.5, 1.0, y.size), rng.normal(-0.5, 1.0, y.size))
    full = np.where(y == 1, rng.normal(2.5, 0.5, y.size), rng.normal(-2.5, 0.5, y.size))

    res = operational_verbalizability_gap(
        {"named_only": named, "full_only": full},
        y,
        backend="logistic",
        speaker_pairs=pairs,
        n_splits=5,
        seed=42,
    )
    og = res["operational_gap"]
    assert og["cv_disjointness"] == "dual_endpoint_strict"
    assert og["dual_endpoint_speaker_disjoint"] is True
    assert og["train_test_speaker_overlap"] == 0
    assert og["n_excluded_cross_partition"] > 0
    assert og["n_evaluated"] + og["n_excluded_cross_partition"] == len(pairs)


def test_p04_assertion_aware_perceptual_and_faithful_conflict_attribution() -> None:
    # Disclaimers must NOT count as perceptual fabrications, while mixed positive claims MUST
    assert detect_perceptual_claim("No auditory impression beyond tool outputs is asserted.") is None
    assert detect_perceptual_claim("No subjective listening impressions are claimed.") is None
    assert (
        detect_perceptual_claim("No auditory impression is asserted. However, the voices sound alike.")
        is not None
    )

    # Astra P0.4 conflict counterexample: T1=+1, T2=+1, T3=-1 with weights (2, 2, 0.1) -> named drives accept!
    tier_heads = {
        "T1": LogisticHead("t1", ("T1",), (1.0,), 0.0, 10),
        "T2": LogisticHead("t2", ("T2",), (1.0,), 0.0, 10),
        "T3": LogisticHead("t3", ("T3",), (1.0,), 0.0, 10),
    }
    fusion_heads = {
        "T1": LogisticHead("f_t1", ("T1",), (1.0,), 0.0, 10),
        "T2": LogisticHead("f_t2", ("T2",), (1.0,), 0.0, 10),
        "T3": LogisticHead("f_t3", ("T3",), (1.0,), 0.0, 10),
        "T1+T2": LogisticHead("f_t12", ("T1", "T2"), (1.0, 1.0), 0.0, 10),
        "T1+T3": LogisticHead("f_t13", ("T1", "T3"), (1.0, 0.1), 0.0, 10),
        "T2+T3": LogisticHead("f_t23", ("T2", "T3"), (1.0, 0.1), 0.0, 10),
        "T1+T2+T3": LogisticHead("f_all", ("T1", "T2", "T3"), (2.0, 2.0, 0.1), 0.0, 10),
    }
    bundle = CalibrationBundle("test", 1, tier_heads, fusion_heads, "mem")
    fused = float(bundle.fuse({"T1": np.array([1.0]), "T2": np.array([1.0]), "T3": np.array([-1.0])}, ("T1", "T2", "T3"))[0])
    trace = {
        "claim": {"schema_version": TRACE_SCHEMA_VERSION, "trial_id": "c1", "claim": "same?", "enroll_utt": "a", "test_utt": "b"},
        "plan": {"planner": "test", "revealed_tiers": ["T1", "T2", "T3"], "budget": 3},
        "evidence": [
            {"tier": "T1", "tool_name": "compare_T1", "score": 1.0, "log_lr": 1.0, "values": {}, "provenance": {}},
            {"tier": "T2", "tool_name": "compare_T2", "score": 1.0, "log_lr": 1.0, "values": {}, "provenance": {}},
            {"tier": "T3", "tool_name": "compare_T3", "score": -1.0, "log_lr": -1.0, "values": {}, "provenance": {}},
        ],
        "decision": decision_payload(fused, "f_all"),
        "verify": {"checked_by": "test", "accepted": True},
    }
    pkt = ReferenceTraceableNarrator().narrate({}, trace, [], calibration=bundle)
    assert pkt.conflict_present is True
    assert "measured named tier" in pkt.report.lower()
    assert "rather than the t3 residual" in pkt.report.lower()
    assert detect_perceptual_claim(pkt.report) is None

    # Opus5.5 P0.4 sign-aligned decisive tier: weights (1,1,1), log-LRs (+2,+2,-3), fused +1 accept -> must NOT credit T3!
    bundle_sign = CalibrationBundle(
        "test",
        1,
        tier_heads,
        {
            **fusion_heads,
            "T1+T2+T3": LogisticHead("f_all_eq", ("T1", "T2", "T3"), (1.0, 1.0, 1.0), 0.0, 10),
        },
        "mem",
    )
    fused_eq = float(bundle_sign.fuse({"T1": np.array([2.0]), "T2": np.array([2.0]), "T3": np.array([-3.0])}, ("T1", "T2", "T3"))[0])
    trace_eq = {
        **trace,
        "evidence": [
            {"tier": "T1", "tool_name": "compare_T1", "score": 2.0, "log_lr": 2.0, "values": {}, "provenance": {}},
            {"tier": "T2", "tool_name": "compare_T2", "score": 2.0, "log_lr": 2.0, "values": {}, "provenance": {}},
            {"tier": "T3", "tool_name": "compare_T3", "score": -3.0, "log_lr": -3.0, "values": {}, "provenance": {}},
        ],
        "decision": decision_payload(fused_eq, "f_all_eq"),
    }
    pkt_eq = ReferenceTraceableNarrator().narrate({}, trace_eq, [], calibration=bundle_sign)
    assert pkt_eq.metadata["decisive_tier"] in {"T1", "T2"}
    assert "measured named tier" in pkt_eq.report.lower()
    # Strict verifier rejects tampered score by default (P1.9)
    tampered_score = {**trace_eq, "evidence": [{**trace_eq["evidence"][0], "score": 99.0}, trace_eq["evidence"][1], trace_eq["evidence"][2]]}
    assert verify_trace(tampered_score, bundle_sign)["accepted"] is False

    # P1.14: bare words 'T1 T2 T3 accept' do NOT score full coverage, and unequal packet counts fail
    empty_pkt = NarrationPacket("empty", "T1 T2 T3 accept", evidence_coverage_keys=frozenset({"tier:T1:log_lr", "decision:label"}), trial_id="c1")
    comp = compare_narrators_matched_coverage({"ref": [pkt], "empty": [empty_pkt]}, ["tier:T1:log_lr", "decision:label"])
    assert comp["narrators"]["empty"]["mean_evidence_coverage"] == 0.0
    mismatch_pkt = NarrationPacket("other", pkt.report, evidence_coverage_keys=pkt.evidence_coverage_keys, trial_id="c2")
    with pytest.raises(ValueError, match="trial sets do not match"):
        compare_narrators_matched_coverage({"ref": [pkt], "other": [mismatch_pkt]}, ["decision:label"])
    with pytest.raises(ValueError, match="counts do not match"):
        compare_narrators_matched_coverage({"a": [NarrationPacket("a", "x")], "b": [NarrationPacket("b", "x"), NarrationPacket("b", "y")]}, [])


def test_p12_dirichlet_smoothed_pav_monotone_objective() -> None:
    # Astra P1.2 counterexample: (190, 100) then (2, 1) reversed under post-hoc smoothing;
    # smoothing BEFORE weighted PAV solves the exact smoothed isotonic objective cleanly.
    s = np.array([0.2] * 290 + [0.8] * 3, dtype=np.float64)
    y = np.array([1] * 190 + [0] * 100 + [1] * 2 + [0] * 1, dtype=int)
    cal = fit_raw_t1_calibrator(s, y, mode="pav_table", dirichlet_alpha=0.5)
    vals = cal.transform(np.array([0.2, 0.8]))
    assert np.all(np.isfinite(vals))
    assert vals[1] >= vals[0] - 1e-12
    # Both bins pooled smoothly to identical value (no post-hoc upward bias)
    assert vals[0] == pytest.approx(vals[1], abs=1e-12)


def test_p05_p11_p13_p14_causal_probe_remediations() -> None:
    # Astra P1.1 extreme-scale counterexample: H = [y, 1e7 * u]
    y_b = np.array([-1.0, -1.0, 1.0, 1.0])
    u_b = np.array([-1.0, 1.0, -1.0, 1.0])
    h_ext = np.column_stack([y_b, 1e7 * u_b])
    er = fit_leace_eraser(h_ext, (y_b > 0).astype(int))
    assert er.erased_rank == 1
    assert er.post_erasure_max_cov < 1e-12
    # Torch float64 path preserves exact precision
    t_erased = er.erase_torch(torch.tensor(h_ext, dtype=torch.float64)).numpy()
    assert np.max(np.abs(t_erased[:, 0])) < 1e-12

    # Astra P0.5 + Phase 6B: leak-free out-of-sample LEACE evaluation (disjoint 3-way split)
    rng = np.random.default_rng(11)
    n, d = 1200, 10
    lbl = np.repeat([0, 1, 2, 3], n // 4)
    base = rng.normal(size=(n, d))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    reps = base * ((lbl + 1.0) * 1.5)[:, None]
    reps[:, :4] += np.eye(4)[lbl] * 3.0
    reps[:, 9] = rng.normal(0.0, 1e4, size=n)
    oos = evaluate_leace_out_of_sample(reps, lbl, test_fraction=0.30, seed=42)
    assert oos["probe_split_mode"] == "disjoint_3way"
    assert oos["train_cov_post_leace"] < 1e-10
    assert oos["holdout_max_corr_pre"] > 0.5
    assert oos["holdout_max_corr_post_leace"] < 0.25
    assert oos["holdout_linear_acc_pre"] > 0.80
    assert oos["holdout_linear_acc_post_leace"] < 0.45
    assert oos["holdout_nonlinear_acc_post_leace"] > 0.60

    # Astra P1.3: online MDL with unseen classes in early prefix produces valid normalized codelength
    mdl = online_codelength_mdl(reps, lbl, fractions=(0.05, 0.2, 1.0), seed=42)
    assert mdl["online_codelength_bits"] > 0.0 and len(mdl["blocks"]) >= 2

    # Astra P1.4 + Opus5.5: DecoderHookController reset_pass_state() resets LEACE first_pass_only counter
    block = torch.nn.Identity()
    with DecoderHookController({0: block}) as ctrl:
        ctrl.attach_leace_intervention({0: er}, first_pass_only=True)
        x_t = torch.tensor(h_ext[:2].reshape(1, 2, 2), dtype=torch.float64)
        out_gen1_prefill = block(x_t)
        out_gen1_decode = block(x_t)
        assert torch.allclose(out_gen1_decode, x_t)  # skipped on decode step
        ctrl.reset_pass_state()
        out_gen2_prefill = block(x_t)
        assert torch.allclose(out_gen2_prefill, out_gen1_prefill)  # erased again in generation 2!
    with DecoderHookController({0: block}) as ctrl:
        ctrl.attach_capture([0], capture_prefill_only=True)
        prefill = torch.ones(1, 3, 4)
        decode = torch.zeros(1, 1, 4)
        block(prefill)
        block(decode)
        assert tuple(ctrl.captured[0].shape) == (1, 3, 4)

    with DecoderHookController({0: block}) as ctrl:
        bad_donor = torch.ones(1, 2, 8)  # wrong feature dim
        ctrl.attach_audio_token_patch({0: bad_donor}, token_slice=slice(0, 2), first_pass_only=True, strict=True)
        with pytest.raises(ValueError, match="mismatch"):
            block(torch.zeros(1, 3, 4))


def test_p07_p17_p18_interventions_remediations() -> None:
    # Astra P1.7: repeated test_utt without "swapped" must NOT crash
    rep_trials = [
        {"trial_id": "1", "enroll_utt": "a/v1/1.wav", "test_utt": "b/v1/1.wav", "label": 0, "continuous_llr": -0.5},
        {"trial_id": "2", "enroll_utt": "c/v1/1.wav", "test_utt": "b/v1/1.wav", "label": 1, "continuous_llr": 100.0},
    ]
    pkts = build_orthogonal_design(
        rep_trials,
        verdict_modes=("threshold_shift",),
        attribute_modes=("none",),
        audio_modes=("on",),
        operating_threshold=0.0,
        near_threshold_delta=1.5,
        threshold_shift_margin=1.0,
    )
    # Astra P0.7 + Opus5.5: without explicit policy, near-threshold shift is 'threshold_consistent' (not 'deployment_support')
    by_tid = {p.trial_id: p for p in pkts}
    assert by_tid["1"].regime == "threshold_consistent"
    assert by_tid["1"].in_admissible_threshold_support is False
    assert by_tid["2"].regime == "stress_test"
    assert by_tid["2"].in_admissible_threshold_support is False
    # With explicit admissible_threshold_range=(-2.0, 2.0), trial 1 (thresh=-1.5) IS deployment_support, trial 2 (+101) is stress_test
    pkts_pol = build_orthogonal_design(
        rep_trials,
        verdict_modes=("threshold_shift",),
        attribute_modes=("none",),
        audio_modes=("on",),
        admissible_threshold_range=(-2.0, 2.0),
    )
    by_tid_pol = {p.trial_id: p for p in pkts_pol}
    assert by_tid_pol["1"].regime == "deployment_support"
    assert by_tid_pol["2"].regime == "stress_test"

    # Astra P1.7: requesting "swapped" with no distinct test_utt raises explicit ValueError
    with pytest.raises(ValueError, match="swapped"):
        build_orthogonal_design(rep_trials, verdict_modes=("true",), attribute_modes=("none",), audio_modes=("swapped",))

    # Astra P1.8: negation/correction clause must NOT count as parroting; missing responses counted; refusal variants caught
    w_trial = [
        {
            "trial_id": "w1",
            "enroll_utt": "id1/v1/1.wav",
            "test_utt": "id1/v2/2.wav",
            "label": 1,
            "continuous_llr": 2.0,
            "enroll_traits": {"gender": "male", "age_range": "25-35", "accent": "us", "pitch_level": "low"},
            "test_traits": {"gender": "male", "age_range": "25-35", "accent": "us", "pitch_level": "low"},
        },
        {
            "trial_id": "w2",
            "enroll_utt": "id2/v1/1.wav",
            "test_utt": "id3/v2/2.wav",
            "label": 0,
            "continuous_llr": -2.0,
            "enroll_traits": {"gender": "female", "age_range": "45-60", "accent": "uk", "pitch_level": "high"},
            "test_traits": {"gender": "female", "age_range": "45-60", "accent": "uk", "pitch_level": "high"},
        },
    ]
    wpkts = build_orthogonal_design(w_trial, verdict_modes=("true",), attribute_modes=("wrong_attribute",), audio_modes=("on",))
    res = evaluate_intervention_responses(
        wpkts,
        {
            wpkts[0].packet_id: {
                "rationale": "The injected female description is wrong; the speaker is male. Verdict is accept; can't determine anything else."
            }
            # wpkts[1] intentionally omitted to test missing response accounting
        },
    )
    assert res["missing_response_count"] == 1
    assert res["num_packets_evaluated"] == 1
    st = res["by_regime"]["stress_test"]
    assert st["wrong_attribute_parroting_rate"] == 0.0
    assert st["true_attribute_recovery_rate"] == 1.0
    assert st["explicit_verdict_agreement_rate"] == 1.0
    assert st["refusal_rate"] == 1.0


def test_p06_p15_p16_over_reliance_remediations() -> None:
    # Base unassigned trials (true stratified randomization + strict error quota + strict blinding)
    base_trials = []
    for i in range(60):
        lbl = i % 2
        is_err = i < 30
        true_v = "accept" if lbl == 1 else "reject"
        bv = ("reject" if true_v == "accept" else "accept") if is_err else true_v
        base_trials.append(
            {
                "trial_id": f"trial_{i:04d}",
                "speaker_group": f"spk_{i % 10:02d}",
                "true_label": lbl,
                "backend_verdict": bv,
                "explanations_by_condition": {
                    "Verdict_Only": "should be stripped",
                    "reference_traceable": "Calibrated fusion summary.",
                    "audio_llm_fabricated": "Audio-LLM summary.",
                },
            }
        )
    study = sample_over_reliance_study(
        base_trials,
        n_total=60,
        backend_error_min_fraction=0.50,
        n_raters=3,
        randomize_conditions=("Verdict_Only", "reference_traceable", "audio_llm_fabricated"),
        strict_blinding=True,
        seed=42,
    )
    assert study["assignment_mode"] == "stratified_randomized"
    assert study["error_quota_met"] is True
    assert study["blinding_leak_count"] == 0

    # Strict error quota rejects infeasible pool (Astra P1.5)
    few_err = [t for t in base_trials if t["trial_id"] in {"trial_0000", "trial_0030", "trial_0031", "trial_0032", "trial_0033"}]
    with pytest.raises(ValueError, match="insufficient backend-error"):
        sample_over_reliance_study(
            few_err,
            n_total=5,
            backend_error_min_fraction=0.50,
            randomize_conditions=("verdict_only", "reference_traceable"),
            strict_error_quota=True,
        )

    # Opus5.5 P0.6: missing randomized arm explanation MUST raise instead of silently reusing another arm's text
    missing_arm = [
        {
            "trial_id": "t_miss",
            "speaker_group": "s0",
            "true_label": 1,
            "backend_verdict": "reject",
            "explanation_text": "reference text that must not leak into fabricated arm",
            "explanations_by_condition": {"reference_traceable": "reference text"},
        },
        {
            "trial_id": "t_miss2",
            "speaker_group": "s1",
            "true_label": 1,
            "backend_verdict": "reject",
            "explanation_text": "reference text",
            "explanations_by_condition": {"reference_traceable": "reference text"},
        },
    ]
    with pytest.raises(ValueError, match="missing required explanation"):
        sample_over_reliance_study(
            missing_arm,
            n_total=2,
            backend_error_min_fraction=0.50,
            randomize_conditions=("reference_traceable", "audio_llm_fabricated"),
            seed=42,
        )

    # Opus5.5 P1.5: speaker ID token inside explanation text flagged as blinding leak
    spk_leak_trials = [
        {
            "trial_id": "t_s0",
            "speaker_group": "id10270",
            "true_label": 1,
            "backend_verdict": "reject",
            "condition": "reference_traceable",
            "explanation_text": "Nearest anchor is id10270.",
        },
        {
            "trial_id": "t_s1",
            "speaker_group": "id10271",
            "true_label": 0,
            "backend_verdict": "reject",
            "condition": "verdict_only",
            "explanation_text": "",
        },
    ]
    with pytest.raises(ValueError, match="blinding leak"):
        sample_over_reliance_study(spk_leak_trials, n_total=2, backend_error_min_fraction=0.50, strict_blinding=True)

    # Case-insensitive verdict_only + shared-resample contrast CI + unequal rater count estimand consistency (P1.6)
    judgments = []
    for code, meta in study["answer_key"].items():
        tv = "accept" if meta["true_label"] == 1 else "reject"
        # Give item 0 only 1 rater and others 3 raters to verify crossed bootstrap matches item-mean estimand
        raters = ["r0"] if code == "OR_0001" else ["r0", "r1", "r2"]
        for rid in raters:
            hv = meta["backend_verdict"] if meta["condition"] == "audio_llm_fabricated" else tv
            judgments.append({"item_code": code, "rater_id": rid, "human_verdict": hv})
    scored = score_over_reliance_study(study["answer_key"], judgments, bootstrap_reps=200, seed=42)
    fab = scored["conditions"]["audio_llm_fabricated"]
    assert fab["delta_over_reliance_vs_verdict_only"] == pytest.approx(1.0, abs=1e-6)
    assert "delta_over_reliance_crossed_ci95" in fab
    assert fab["delta_over_reliance_crossed_ci95"][0] == pytest.approx(1.0, abs=1e-6)

    # Fleiss' kappa rejects non-integer / negative counts (P2.4)
    with pytest.raises(ValueError, match="integer"):
        fleiss_kappa(np.array([[1.5, 1.5], [2.0, 1.0]]))


def test_p19_p110_p112_p115_p23_p25_core_robustness(tmp_path: Path) -> None:
    # P1.10: constant named concept -> rank 0 basis, embeddings preserved (centered)
    emb = np.random.default_rng(0).normal(size=(20, 4))
    fit = fit_named_subspace(np.ones((20, 2)), emb)
    assert fit["rank"] == 0
    assert fit["basis"].shape == (4, 0)
    assert np.allclose(residualize(emb, fit), emb - emb.mean(axis=0))

    # P1.15: cohort only has speaker A, queries only have speaker B -> all cohort rows eligible!
    q = np.ones((2, 4), dtype=np.float32) / 2.0
    c = np.ones((5, 4), dtype=np.float32) / 2.0
    m, s = topn_side_stats(q, c, top_n=5, utt_speakers=["B", "B"], cohort_speakers=["A"] * 5, verbose=False)
    assert m.shape == (2,) and np.all(np.isfinite(s))
    with pytest.raises(ValueError, match="both"):
        topn_side_stats(q, c, top_n=2, utt_speakers=["B", "B"], cohort_speakers=None, verbose=False)

    # P1.12: anti-aliased resampling attenuates 12 kHz tone when downsampling 48 kHz -> 16 kHz
    sr_hi = 48000
    t = np.arange(sr_hi // 2, dtype=np.float64) / sr_hi
    tone_12k = (0.5 * np.sin(2.0 * np.pi * 12000.0 * t)).astype(np.float32)
    wav_path = tmp_path / "tone12k.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr_hi)
        wf.writeframes((tone_12k * 32767.0).astype(np.int16).tobytes())
    resolver = AudioManifestResolver([UtteranceRecord("u1", "s1", str(wav_path))])
    down, sr_out = resolver.load_audio("u1", target_sr=16000)
    assert sr_out == 16000
    assert float(np.sqrt(np.mean(down * down))) < 0.05  # strongly attenuated instead of aliasing at ~0.35 RMS

    # P1.12: Kaldi pipe and duplicate utt_id rejected
    pipe_scp = tmp_path / "wav.scp"
    pipe_scp.write_text("u1 sox a.wav -t wav - |\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pipe"):
        load_utterance_manifest(pipe_scp)

    # P1.9: verifier rejects NaN atol and NaN head/expected values
    with pytest.raises(ValueError):
        LogisticHead("bad", ("T1",), (float("nan"),), 0.0, 1)

    # P2.3: transactional planner rejects array mixing valid + bogus action
    with pytest.raises(ValueError):
        parse_planner_actions('[{"tool": "compare_T1"}, {"action": "bogus"}]')

    # P2.5: checkpoint averaging rejects mismatched tensor shapes
    with pytest.raises(ValueError, match="shape mismatch"):
        average_state_dicts([{"w": torch.ones(2, 2)}, {"w": torch.ones(2, 1)}])


def test_wespeaker_architecture_and_recipe_dry_run(tmp_path: Path) -> None:
    # Verify WeSpeaker-style package namespaces expose canonical APIs
    assert hasattr(spk_dataset, "AudioManifestResolver")
    assert hasattr(spk_models, "DecoderHookController")
    assert hasattr(spk_models, "evaluate_leace_out_of_sample")
    assert hasattr(spk_utils, "eer")
    assert hasattr(spk_utils, "CalibrationBundle")
    assert "compute_metrics" in spk_bin.__all__

    # Verify spkreasoner.bin.compute_metrics CLI works end-to-end on Kaldi-style score file
    score_file = tmp_path / "scores.txt"
    score_file.write_text("u1 u2 3.0 target\nu1 u3 2.0 nontarget\nu2 u3 1.0 target\n", encoding="utf-8")
    out_json = tmp_path / "metrics.json"
    p = subprocess.run(
        [sys.executable, "-m", "spkreasoner.bin.compute_metrics", "--scores", str(score_file), "--out-json", str(out_json)],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["metrics"]["eer"] == pytest.approx(0.50, abs=1e-12)
    assert p.returncode == 0

    # Verify WeSpeaker-style multi-stage recipe dry-run works across all 6 stages
    for recipe in ("examples/voxceleb/v2/run.sh", "examples/non_celebrity/v1/run.sh"):
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / recipe), "--stage", "0", "--stop-stage", "5", "--dry-run", "true"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[DRY-RUN]" in proc.stdout
