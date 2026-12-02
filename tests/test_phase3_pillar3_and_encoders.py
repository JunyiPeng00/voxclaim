from __future__ import annotations

import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from spkreasoner.core.corpus import (
    AudioManifestResolver,
    UtteranceRecord,
    load_kaldi_trials,
    load_utterance_manifest,
)
from spkreasoner.encoder_probe.causal_probe import (
    DecoderHookController,
    control_task_selectivity,
    fit_leace_eraser,
    online_codelength_mdl,
)
from spkreasoner.encoder_probe.checkpoints import average_state_dicts, load_checkpoint_safe, save_checkpoint_atomic
from spkreasoner.encoder_probe.features import save_feature_shard
from spkreasoner.encoder_probe.heads import SVHead, collate_sequences, pool_mhfa, scheduled_aam_margin
from spkreasoner.encoder_probe.perlayer import cohort_stats_all_layers, cohort_stats_for_layer
from spkreasoner.io import write_jsonl
from spkreasoner.system2.over_reliance import fleiss_kappa, sample_over_reliance_study, score_over_reliance_study


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_encoder_probe_heads_checkpoints_and_perlayer_single_pass(tmp_path: Path) -> None:
    # 1. collate_sequences + pool_mhfa + SVHead
    items = [
        {"speaker_id": "s0", "sequence": torch.randn(2, 5, 4)},
        {"speaker_id": "s1", "sequence": torch.randn(2, 3, 4)},
    ]
    x, mask, labels = collate_sequences(items, {"s0": 0, "s1": 1}, torch.device("cpu"))
    assert x.shape == (2, 4, 5, 2)
    assert mask.shape == (2, 5, 2)
    assert labels.tolist() == [0, 1]

    class _DummyPool(torch.nn.Module):
        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return t.mean(dim=(2, 3))

    class _DummyCls(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 2)

        def forward(self, emb: torch.Tensor, _lbl: torch.Tensor) -> torch.Tensor:
            return self.lin(emb)

    pooled = pool_mhfa(_DummyPool(), x, mask)
    assert pooled.shape == (2, 4)
    head = SVHead(_DummyPool(), _DummyCls())
    logits, loss, emb = head(x, mask, labels)
    assert logits.shape == (2, 2)
    assert emb.shape == (2, 4)
    assert torch.isfinite(loss)

    # scheduled_aam_margin
    class _Args:
        aam_margin = 0.2
        aam_margin_start = 0.0
        aam_margin_start_degrees = None
        aam_margin_warmup_steps = 10

    assert scheduled_aam_margin(_Args(), 5) == pytest.approx(0.1)

    # 2. checkpoints atomic save + safe load + average_state_dicts (float + int buffer)
    sd1 = {"w": torch.tensor([1.0, 3.0]), "num_batches_tracked": torch.tensor(10)}
    sd2 = {"w": torch.tensor([3.0, 5.0]), "num_batches_tracked": torch.tensor(20)}
    avg = average_state_dicts([sd1, sd2])
    assert torch.allclose(avg["w"], torch.tensor([2.0, 4.0]))
    assert int(avg["num_batches_tracked"]) == 20
    ckpt_path = save_checkpoint_atomic(tmp_path / "ckpt.pt", {"state_dict": avg, "epoch": 2})
    loaded = load_checkpoint_safe(ckpt_path, weights_only=True)
    assert loaded["epoch"] == 2
    assert torch.allclose(loaded["state_dict"]["w"], torch.tensor([2.0, 4.0]))

    # 3. perlayer shard-major single-pass matches legacy per-layer cohort_stats_for_layer
    s0 = tmp_path / "shard_00_of_02.pt"
    s1 = tmp_path / "shard_01_of_02.pt"
    save_feature_shard(
        s0,
        encoder="dummy",
        split="vox2_cohort",
        shard_id=0,
        num_shards=2,
        records=[{"utt_id": "u1", "speaker_id": "spkA"}, {"utt_id": "u2", "speaker_id": "spkB"}],
        means=[torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]])],
        sequences=None,
        layer_names=["l0", "l1"],
        meta={},
    )
    save_feature_shard(
        s1,
        encoder="dummy",
        split="vox2_cohort",
        shard_id=1,
        num_shards=2,
        records=[{"utt_id": "u3", "speaker_id": "spkA"}],
        means=[torch.tensor([[9.0, 10.0], [11.0, 12.0]])],
        sequences=None,
        layer_names=["l0", "l1"],
        meta={},
    )
    all_layers = cohort_stats_all_layers([s0, s1])
    assert set(all_layers.keys()) == {0, 1}
    for li in (0, 1):
        spks_old, mat_old, mean_old, cnt_old = cohort_stats_for_layer([s0, s1], li)
        spks_new, mat_new, mean_new, cnt_new = all_layers[li]
        assert spks_new == spks_old
        assert cnt_new == cnt_old
        assert np.allclose(mat_new, mat_old, atol=1e-6)
        assert np.allclose(mean_new, mean_old, atol=1e-6)


def test_encoder_grad_coalesced_equivalence_via_pytest() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(root / "tests" / "test_encoder_batch_equiv.py"), "grad"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"grad equiv failed:\n{proc.stdout}\n{proc.stderr}"
    assert "grad_coalesced==perparam: PASS" in proc.stdout


def test_dataset_agnostic_non_celebrity_corpus_resolver(tmp_path: Path) -> None:
    wav_a = tmp_path / "non_celeb_01.wav"
    wav_b = tmp_path / "non_celeb_02.wav"
    t = np.linspace(0.0, 0.25, 4000, endpoint=False, dtype=np.float32)
    _write_pcm16_wav(wav_a, 0.5 * np.sin(2.0 * np.pi * 220.0 * t), sr=16000)
    _write_pcm16_wav(wav_b, 0.5 * np.sin(2.0 * np.pi * 440.0 * t[:2000]), sr=8000)

    manifest = tmp_path / "librispeech_subset.jsonl"
    write_jsonl(
        manifest,
        [
            {"utt_id": "ls_001", "speaker_id": "spk_01", "audio_path": str(wav_a), "corpus": "librispeech", "is_celebrity": False},
            {"utt_id": "ls_002", "speaker_id": "spk_02", "audio_path": str(wav_b), "corpus": "librispeech", "is_celebrity": False},
        ],
    )
    records = load_utterance_manifest(manifest, corpus="librispeech", is_celebrity=False)
    assert len(records) == 2
    assert all(not r.is_celebrity and r.corpus == "librispeech" for r in records)

    trials_file = tmp_path / "trials.kaldi"
    trials_file.write_text("1 ls_001 ls_001\n0 ls_001 ls_002\n", encoding="utf-8")
    trials = load_kaldi_trials(trials_file)
    assert [(tr.enroll_utt, tr.test_utt, tr.label) for tr in trials] == [
        ("ls_001", "ls_001", 1),
        ("ls_001", "ls_002", 0),
    ]

    with AudioManifestResolver(records) as resolver:
        sig_a, sr_a = resolver.load_audio("ls_001", target_sr=16000)
        sig_b, sr_b = resolver.load_audio("ls_002", target_sr=16000)
        assert sr_a == 16000 and sig_a.shape == (4000,)
        assert sr_b == 16000 and sig_b.shape == (4000,)  # resampled 8k -> 16k


def test_pillar3_control_task_mdl_leace_and_decoder_hooks() -> None:
    rng = np.random.default_rng(1234)
    n_per_class = 80
    n_classes = 4
    d = 12
    centers = rng.normal(0.0, 2.5, size=(n_classes, d))
    labels = np.repeat(np.arange(n_classes), n_per_class)
    reps = centers[labels] + 0.4 * rng.normal(size=(labels.size, d))
    noise_reps = rng.normal(size=(labels.size, d))

    # 1. Control-task selectivity: structured >> random noise
    sel_struct = control_task_selectivity(reps, labels, n_splits=5, seed=606060)
    sel_noise = control_task_selectivity(noise_reps, labels, n_splits=5, seed=606060)
    assert sel_struct["true_accuracy"] > 0.90
    assert sel_struct["selectivity"] > 0.50
    assert abs(sel_noise["selectivity"]) < 0.15

    # 2. Online MDL: structured achieves strong compression (> 2.0), noise stays near 1.0
    mdl_struct = online_codelength_mdl(reps, labels, seed=606060)
    mdl_noise = online_codelength_mdl(noise_reps, labels, seed=606060)
    assert mdl_struct["compression_ratio"] > 2.0
    assert mdl_noise["compression_ratio"] < 1.25

    # 3. Closed-form LEACE zero-covariance theorem: ||Cov(P(H), Z)||_inf < 1e-10 & idempotency
    eraser = fit_leace_eraser(reps, labels)
    erased = eraser.erase_numpy(reps)
    z = np.eye(n_classes)[labels]
    cov_after = ((erased - erased.mean(axis=0)).T @ (z - z.mean(axis=0))) / float(labels.size)
    assert float(np.max(np.abs(cov_after))) < 1e-10
    erased_twice = eraser.erase_numpy(erased)
    assert np.allclose(erased, erased_twice, atol=1e-10)
    # Linear separability collapses to near chance after LEACE erasure
    sel_after = control_task_selectivity(erased, labels, n_splits=5, seed=606060)
    assert sel_after["true_accuracy"] < 0.40

    # 3b. LEACE under genuine massive-activation outlier channel (signal std ~0.1 vs outlier std 3e3 -> eig ratio ~1e-9 < 1e-8)
    outlier_reps = 0.04 * reps.copy()
    outlier_reps[:, 0] = rng.normal(0.0, 3000.0, size=labels.size)
    er_out = fit_leace_eraser(outlier_reps, labels)
    erased_out = er_out.erase_numpy(outlier_reps)
    cov_out = ((erased_out - erased_out.mean(axis=0)).T @ (z - z.mean(axis=0))) / float(labels.size)
    assert float(np.max(np.abs(cov_out))) < 1e-10
    # Affine-equivariant diagonal preconditioning preserves exact erasure even at coarse eig_rel_tol=1e-8
    er_old = fit_leace_eraser(outlier_reps, labels, eig_rel_tol=1e-8)
    erased_old = er_old.erase_numpy(outlier_reps)
    cov_old = ((erased_old - erased_old.mean(axis=0)).T @ (z - z.mean(axis=0))) / float(labels.size)
    assert float(np.max(np.abs(cov_old))) < 1e-10

    # 4. DecoderHookController live capture, LEACE erasure, and audio-token patching on a 2-layer module
    class _ToyBlock(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(dim, dim, bias=False)
            torch.nn.init.eye_(self.lin.weight)

        def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, None]:
            return self.lin(h), None

    class _ToyDecoder(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([_ToyBlock(dim), _ToyBlock(dim)])

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                h, _ = layer(h)
            return h

    decoder = _ToyDecoder(d)
    layer_map = {0: decoder.layers[0], 1: decoder.layers[1]}
    x_recip = torch.tensor(reps[:2].reshape(1, 2, d), dtype=torch.float32)
    x_donor = torch.tensor(reps[-2:].reshape(1, 2, d), dtype=torch.float32)

    with DecoderHookController(layer_map) as ctrl:
        ctrl.attach_capture([0, 1])
        out_base = decoder(x_recip)
        assert set(ctrl.captured.keys()) == {0, 1}
        assert torch.allclose(ctrl.captured[1], out_base)

    # Live LEACE erasure on token 0 only
    with DecoderHookController(layer_map) as ctrl:
        ctrl.attach_leace_intervention({0: eraser}, token_slice=slice(0, 1))
        out_erased = decoder(x_recip)
        expected_tok0 = eraser.erase_torch(x_recip[:, 0:1, :])
        assert torch.allclose(out_erased[:, 0:1, :], expected_tok0, atol=1e-5)
        assert torch.allclose(out_erased[:, 1:2, :], x_recip[:, 1:2, :], atol=1e-5)

    # Live audio-token patching: replace token 0 with donor's layer-0 state
    with DecoderHookController(layer_map) as ctrl:
        ctrl.attach_capture([0])
        _ = decoder(x_donor)
        donor_l0 = ctrl.captured[0].clone()
    with DecoderHookController(layer_map) as ctrl:
        ctrl.attach_audio_token_patch({0: donor_l0}, token_slice=slice(0, 1))
        out_patched = decoder(x_recip)
        assert torch.allclose(out_patched[:, 0:1, :], x_donor[:, 0:1, :], atol=1e-5)
        assert torch.allclose(out_patched[:, 1:2, :], x_recip[:, 1:2, :], atol=1e-5)
        # Non-strict mode skips out-of-range slice safely; strict mode fails fast (verified in Phase 5)
        ctrl.remove()
        ctrl.attach_audio_token_patch({0: donor_l0}, token_slice=slice(5, 8), strict=False)
        x_step = torch.randn(1, 1, d)
        assert torch.allclose(decoder(x_step), x_step)


def test_pillar3_over_reliance_blind_export_and_fleiss_kappa() -> None:
    # Exact Fleiss' kappa checks
    perfect = np.asarray([[3, 0], [0, 3], [3, 0], [0, 3]], dtype=np.float64)
    assert fleiss_kappa(perfect) == pytest.approx(1.0, abs=1e-12)
    # Balanced split across raters: every item 2-1 -> P_bar = (4+1-3)/6 = 1/3, P_e = 0.5 -> kappa = -1/3
    split = np.asarray([[2, 1], [1, 2], [2, 1], [1, 2]], dtype=np.float64)
    assert fleiss_kappa(split) == pytest.approx((1.0 / 3.0 - 0.5) / 0.5, abs=1e-12)

    # Build 400 synthetic trials (200 per condition, 50% backend errors)
    trials = []
    for i in range(400):
        cond = "audio_llm_fabricated" if i < 200 else "reference_traceable"
        true_lbl = i % 2
        is_err = (i // 2) % 2 == 0
        true_v = "accept" if true_lbl == 1 else "reject"
        backend_v = ("reject" if true_v == "accept" else "accept") if is_err else true_v
        trials.append(
            {
                "trial_id": f"tr_{i:04d}",
                "true_label": true_lbl,
                "backend_verdict": backend_v,
                "condition": cond,
                "explanation_text": f"Explanation {i}",
                "enroll_audio_ref": f"vox1/id10{i:03d}/vidA/00001.wav",
                "test_audio_ref": f"vox1/id10{i:03d}/vidB/00002.wav",
            }
        )

    study = sample_over_reliance_study(
        trials,
        n_total=300,
        backend_error_min_fraction=0.40,
        audio_verify_fraction=0.25,
        n_raters=3,
        seed=606060,
    )
    assert study["num_items"] == 300
    assert study["backend_error_fraction"] >= 0.40
    assert study["audio_verify_count"] == 75
    # Verify ZERO leakage of ground-truth or real condition names into blind rater packets
    for item in study["blind_items"]:
        assert "true_label" not in item
        assert "backend_error" not in item
        assert "trial_id" not in item
        assert "condition" not in item
        assert item["condition_code"].startswith("COND_")
        if item["audio_listening_required"]:
            assert item["enroll_audio_ref"].startswith("blind_audio/OR_")
            assert "id10" not in item["enroll_audio_ref"]
            assert "id10" not in item["test_audio_ref"]

    # Simulate raters: blindly trust fabricated explanations on errors (over-reliance = 1.0),
    # catch errors under reference_traceable (over-reliance = 0.0)
    judgments = []
    for code, meta in study["answer_key"].items():
        true_v = "accept" if meta["true_label"] == 1 else "reject"
        for rater_i in range(3):
            if meta["condition"] == "audio_llm_fabricated":
                hv = meta["backend_verdict"]
            else:
                hv = true_v
            judgments.append({"item_code": code, "rater_id": f"r{rater_i}", "human_verdict": hv})

    scored = score_over_reliance_study(study["answer_key"], judgments, bootstrap_reps=200, seed=42)
    fab = scored["conditions"]["audio_llm_fabricated"]
    ref = scored["conditions"]["reference_traceable"]
    assert fab["over_reliance_rate"] == pytest.approx(1.0)
    assert ref["over_reliance_rate"] == pytest.approx(0.0)
    assert fab["fleiss_kappa"] == pytest.approx(1.0)
    assert ref["fleiss_kappa"] == pytest.approx(1.0)
    assert ref["overall_human_accuracy"] == pytest.approx(1.0)
