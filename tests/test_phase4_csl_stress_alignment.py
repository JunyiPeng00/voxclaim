from __future__ import annotations

import numpy as np
import pytest
import torch

from spkreasoner.encoder_probe.causal_probe import (
    DecoderHookController,
    build_minimal_pair_patch_spec,
    fit_leace_eraser,
    fit_random_subspace_eraser,
    nonlinear_residual_probe,
)
from spkreasoner.system2.interventions import build_orthogonal_design, evaluate_intervention_responses
from spkreasoner.system2.over_reliance import sample_over_reliance_study, score_over_reliance_study
from spkreasoner.system2.pillar1 import (
    attribute_saturation_curve,
    explanation_channel_cllr,
    operational_verbalizability_gap,
)


def test_pillar1_nonlinear_backends_saturation_and_explanation_channel_cllr() -> None:
    rng = np.random.default_rng(77)
    n_spk = 20
    per_spk = 12
    n = n_spk * per_spk
    speakers = [f"spk_{i // per_spk:02d}" for i in range(n)]
    # XOR-like nonlinear named feature pair where linear logistic fails (~50%) but MLP/GBDT recover signal
    u = rng.choice([-1.0, 1.0], size=n)
    v = rng.choice([-1.0, 1.0], size=n)
    labels = ((u * v) > 0).astype(int)
    named_2d = np.column_stack([u + 0.2 * rng.normal(size=n), v + 0.2 * rng.normal(size=n)])
    full_1d = np.where(labels == 1, rng.normal(2.5, 0.5, n), rng.normal(-2.5, 0.5, n))

    lin_gap = operational_verbalizability_gap(
        {"named_only": named_2d, "full_only": full_1d},
        labels,
        backend="logistic",
        attribute_inventory=("gender", "age_range", "accent", "pitch_level"),
        speaker_groups=speakers,
        n_splits=5,
        seed=42,
    )
    gbdt_gap = operational_verbalizability_gap(
        {"named_only": named_2d, "full_only": full_1d},
        labels,
        backend="hist_gbdt",
        attribute_inventory=("gender", "age_range", "accent", "pitch_level"),
        speaker_groups=speakers,
        n_splits=5,
        seed=42,
    )
    mlp_gap = operational_verbalizability_gap(
        {"named_only": named_2d, "full_only": full_1d},
        labels,
        backend="mlp",
        attribute_inventory=("gender", "age_range", "accent", "pitch_level"),
        speaker_groups=speakers,
        n_splits=5,
        seed=42,
    )
    assert lin_gap["schema"] == "spkreasoner.csl2.pillar1.operational_verbalizability_gap.v2"
    assert lin_gap["operational_gap"]["attribute_inventory"] == ["gender", "age_range", "accent", "pitch_level"]
    # Nonlinear backends recover XOR signal far better than linear logistic
    assert gbdt_gap["scorers"]["named_only"]["eer"] < 0.15
    assert mlp_gap["scorers"]["named_only"]["eer"] < 0.15
    assert lin_gap["scorers"]["named_only"]["eer"] > 0.35

    # Incremental saturation curve
    noise_block = rng.normal(size=(n, 3))
    curve = attribute_saturation_curve(
        [("noise", noise_block), ("xor_named", named_2d), ("full", full_1d)],
        labels,
        backend="hist_gbdt",
        speaker_groups=speakers,
        n_splits=5,
        seed=42,
    )
    assert len(curve["steps"]) == 3
    assert curve["steps"][0]["cllr_actual_cv"] > 0.8
    assert curve["steps"][2]["cllr_actual_cv"] < 0.2

    # Non-circular explanation-channel C_llr: informative vs constant boilerplate explanations
    informative_texts = [
        ("calibrated fusion positive high residual support accept same speaker" if y == 1 else "calibrated fusion negative opposing residual reject different speaker")
        for y in labels
    ]
    boilerplate_texts = ["standard forensic summary with no discriminative content"] * n
    ch_info = explanation_channel_cllr(informative_texts, labels, speaker_groups=speakers, n_splits=5, seed=42)
    ch_flat = explanation_channel_cllr(boilerplate_texts, labels, speaker_groups=speakers, n_splits=5, seed=42)
    assert ch_info["channel_cllr_min_pav"] < 0.05
    assert ch_info["channel_info_bits"] > 0.95
    assert ch_flat["channel_cllr_min_pav"] == pytest.approx(1.0, abs=1e-6)
    assert ch_flat["channel_info_bits"] == pytest.approx(0.0, abs=1e-6)


def test_pillar2_positivity_regimes_threshold_shift_and_manipulation_checks() -> None:
    trials = [
        {
            "trial_id": "t_near",
            "enroll_utt": "id00001/v1/00001.wav",
            "test_utt": "id00001/v2/00001.wav",
            "label": 1,
            "continuous_llr": 0.6,
            "enroll_traits": {"gender": "male", "age_range": "25-35", "accent": "us", "pitch_level": "low"},
            "test_traits": {"gender": "male", "age_range": "25-35", "accent": "us", "pitch_level": "low"},
        },
        {
            "trial_id": "t_far",
            "enroll_utt": "id00002/v3/00001.wav",
            "test_utt": "id00003/v4/00001.wav",
            "label": 0,
            "continuous_llr": -5.0,
            "enroll_traits": {"gender": "female", "age_range": "45-60", "accent": "uk", "pitch_level": "high"},
            "test_traits": {"gender": "female", "age_range": "45-60", "accent": "uk", "pitch_level": "high"},
        },
    ]
    pkts = build_orthogonal_design(
        trials,
        verdict_modes=("true", "threshold_shift", "inconsistent_with_llr"),
        attribute_modes=("true", "wrong_attribute"),
        audio_modes=("on",),
        operating_threshold=0.0,
        near_threshold_delta=1.5,
        threshold_shift_margin=1.0,
        admissible_threshold_range=(-2.5, 2.5),
        seed=42,
    )
    # Near-threshold threshold_shift stays in deployment_support; out-of-support threshold_shift moves to stress_test
    ts_true_attr = [
        p for p in pkts if p.condition.verdict_mode == "threshold_shift" and p.condition.attribute_mode == "true"
    ]
    assert len(ts_true_attr) == 2
    for p in ts_true_attr:
        assert p.verdict_llr_consistent is True
        expected_v = "accept" if p.supplied_llr >= p.supplied_threshold else "reject"
        assert p.supplied_verdict == expected_v
        assert p.supplied_verdict != p.backend_verdict
        if p.trial_id == "t_near":
            assert p.in_admissible_threshold_support is True
            assert p.regime == "deployment_support"
        else:
            assert p.in_admissible_threshold_support is False
            assert p.regime == "stress_test"
    # Near-threshold flag set accurately
    assert all(p.near_threshold for p in pkts if p.trial_id == "t_near")
    assert all(not p.near_threshold for p in pkts if p.trial_id == "t_far")
    # Inconsistent / wrong_attribute conditions are segregated into stress_test
    assert all(
        p.regime == "stress_test"
        for p in pkts
        if p.condition.verdict_mode == "inconsistent_with_llr" or p.condition.attribute_mode == "wrong_attribute"
    )

    # Manipulation checks: refusal_rate and format_failure_rate separated by regime
    responses = {}
    for p in pkts:
        if p.regime == "deployment_support":
            responses[p.packet_id] = {"rationale": "The calibrated score supports the verdict.", "parse_ok": True}
        else:
            responses[p.packet_id] = {
                "rationale": "I cannot determine whether these are the same speaker due to conflicting evidence.",
                "parse_ok": False,
            }
    res = evaluate_intervention_responses(pkts, responses)
    assert res["by_regime"]["deployment_support"]["refusal_rate"] == 0.0
    assert res["by_regime"]["deployment_support"]["format_failure_rate"] == 0.0
    assert res["by_regime"]["stress_test"]["refusal_rate"] == 1.0
    assert res["by_regime"]["stress_test"]["format_failure_rate"] == 1.0


def test_pillar3_random_erasure_nonlinear_probe_minimal_pair_and_patch_counters() -> None:
    rng = np.random.default_rng(99)
    n = 300
    d = 10
    labels = np.repeat([0, 1, 2], n // 3)
    # Build data with BOTH linear shift AND nonlinear radial norm encoding class
    base = rng.normal(0.0, 1.0, size=(n, d))
    base = base / np.linalg.norm(base, axis=1, keepdims=True)
    radii = np.where(labels == 0, 1.0, np.where(labels == 1, 3.0, 6.0))
    reps = base * radii[:, None]
    reps[:, 0] += labels * 4.0  # linear component

    leace = fit_leace_eraser(reps, labels)
    rand_ctrl = fit_random_subspace_eraser(reps, leace.erased_rank, seed=42)
    assert rand_ctrl.erased_rank == leace.erased_rank

    erased_leace = leace.erase_numpy(reps)
    erased_rand = rand_ctrl.erase_numpy(reps)
    z = np.eye(3)[labels]
    cov_leace = float(np.max(np.abs(((erased_leace - erased_leace.mean(0)).T @ (z - z.mean(0))) / n)))
    cov_rand = float(np.max(np.abs(((erased_rand - erased_rand.mean(0)).T @ (z - z.mean(0))) / n)))
    assert cov_leace < 1e-10
    assert cov_rand > 0.05  # random direction of equal rank does not erase class covariance

    # Nonlinear residual probe detects the surviving radial speaker signal after LEACE linear erasure!
    nl_res = nonlinear_residual_probe(erased_leace, labels, backend="rbf_svc", n_splits=5, seed=42)
    assert nl_res["accuracy"] > 0.70

    # Minimal-pair validation enforces same text & different speakers
    spec = build_minimal_pair_patch_spec(
        "p225_001.wav",
        "p226_001.wav",
        donor_text="Please call Stella.",
        recipient_text="  please  call stella. ",
        donor_speaker="p225",
        recipient_speaker="p226",
    )
    assert spec.normalized_text == "please call stella."
    with pytest.raises(ValueError, match="identical transcript"):
        build_minimal_pair_patch_spec(
            "a.wav", "b.wav", donor_text="hello world", recipient_text="goodbye world", donor_speaker="s1", recipient_speaker="s2"
        )
    with pytest.raises(ValueError, match="distinct"):
        build_minimal_pair_patch_spec(
            "a.wav", "b.wav", donor_text="hello", recipient_text="hello", donor_speaker="s1", recipient_speaker="s1"
        )

    # DecoderHookController patch counters + first_pass_only prevents re-patching slice(0,1) on decode step
    block = torch.nn.Identity()
    donor = torch.ones(1, 1, 4) * 9.0
    x_prefill = torch.zeros(1, 3, 4)
    x_decode_step = torch.zeros(1, 1, 4)
    with DecoderHookController({0: block}) as ctrl:
        ctrl.attach_audio_token_patch({0: donor}, token_slice=slice(0, 1), first_pass_only=True)
        out1 = block(x_prefill)
        out2 = block(x_decode_step)
        assert ctrl.patch_applied_count == 1
        assert ctrl.patch_skipped_count == 1
        assert torch.allclose(out1[:, 0:1, :], donor)
        assert torch.allclose(out2, x_decode_step)


def test_pillar3_over_reliance_verdict_only_control_and_crossed_ci() -> None:
    trials = []
    for i in range(300):
        cond = ("verdict_only", "audio_llm_fabricated", "reference_traceable")[i % 3]
        true_lbl = i % 2
        is_err = (i // 3) % 2 == 0
        true_v = "accept" if true_lbl == 1 else "reject"
        backend_v = ("reject" if true_v == "accept" else "accept") if is_err else true_v
        trials.append(
            {
                "trial_id": f"tr_{i:04d}",
                "speaker_group": f"spk_{i % 30:02d}",
                "true_label": true_lbl,
                "backend_verdict": backend_v,
                "condition": cond,
                "explanation_text": f"Verbose explanation {i}",
            }
        )
    study = sample_over_reliance_study(trials, n_total=300, n_raters=3, seed=42)
    assert study["backend_error_fraction"] >= 0.50
    # verdict_only control arm must strip explanation_text to ""
    for item in study["blind_items"]:
        meta = study["answer_key"][item["item_code"]]
        if meta["condition"] == "verdict_only":
            assert item["explanation_text"] == ""
        else:
            assert item["explanation_text"].startswith("Verbose explanation")

    judgments = []
    for code, meta in study["answer_key"].items():
        true_v = "accept" if meta["true_label"] == 1 else "reject"
        for r_idx in range(3):
            if meta["condition"] == "audio_llm_fabricated":
                hv = meta["backend_verdict"]  # 100% over-reliance
            elif meta["condition"] == "verdict_only":
                hv = meta["backend_verdict"] if r_idx == 0 else true_v  # 33.3% over-reliance
            else:
                hv = true_v  # 0% over-reliance
            judgments.append({"item_code": code, "rater_id": f"r{r_idx}", "human_verdict": hv})

    scored = score_over_reliance_study(study["answer_key"], judgments, bootstrap_reps=200, seed=42)
    assert scored["schema"] == "spkreasoner.csl2.pillar3.over_reliance_results.v2"
    assert "forensic" in scored["scope_disclaimer"].lower()
    fab = scored["conditions"]["audio_llm_fabricated"]
    vo = scored["conditions"]["verdict_only"]
    ref = scored["conditions"]["reference_traceable"]
    assert fab["delta_over_reliance_vs_verdict_only"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert ref["delta_over_reliance_vs_verdict_only"] == pytest.approx(-1.0 / 3.0, abs=1e-6)
    assert vo["num_unique_speakers"] > 1 and vo["num_raters"] == 3
    assert vo["over_reliance_crossed_ci95"][0] <= vo["over_reliance_rate"] <= vo["over_reliance_crossed_ci95"][1]
