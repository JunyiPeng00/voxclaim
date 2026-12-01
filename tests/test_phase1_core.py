from __future__ import annotations

import ast
import concurrent.futures
import json
import math
from pathlib import Path

import numpy as np
import pytest

from spkreasoner.core.metrics import (
    cllr_from_loglr,
    eer,
    metric_block,
    min_cllr_from_scores,
    min_cllr_pav,
    min_dcf,
    pav_isotonic_loglr,
)
from spkreasoner.core.residual import fit_named_subspace, residualize
from spkreasoner.core.scores import asnorm_pair_scores, row_cosine, safe_l2_normalize, topn_side_stats
from spkreasoner.core.traits import t1_score, t1_score_v2, trait_card
from spkreasoner.io import iter_jsonl, load_jsonl, write_json, write_jsonl
from spkreasoner.paths import load_paths
from spkreasoner.system2.calibration import CalibrationBundle, LogisticHead
from spkreasoner.system2.trace_ops import calibrated_decisive_tier, conflict_flag, rendered_report


def test_atomic_io_concurrent_writes(tmp_path: Path) -> None:
    target = tmp_path / "shared.json"

    def worker(i: int) -> None:
        write_json(target, {"worker": i, "values": [i, i + 1]})

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(32)))

    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert isinstance(loaded["worker"], int)
    assert list(tmp_path.glob("*.tmp")) == []

    jl_path = tmp_path / "rows.jsonl"
    write_jsonl(jl_path, [{"id": 1}, {"id": 2}])
    assert load_jsonl(jl_path) == [{"id": 1}, {"id": 2}]
    assert list(iter_jsonl(jl_path)) == [{"id": 1}, {"id": 2}]


def test_paths_env_expansion_and_require_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_SPK_ROOT", str(tmp_path))
    real_file = tmp_path / "cards.jsonl"
    real_file.write_text("{}\n", encoding="utf-8")
    cfg = tmp_path / "paths.yaml"
    cfg.write_text(
        "voxprofile_root: ${TEST_SPK_ROOT}\ncards: ${voxprofile_root}/cards.jsonl\nlocal_outputs: outputs\n",
        encoding="utf-8",
    )
    resolved = load_paths(cfg, require_exists=True)
    assert resolved["voxprofile_root"] == str(tmp_path)
    assert resolved["cards"] == real_file
    assert resolved["local_outputs"] == "outputs"

    cfg_missing = tmp_path / "paths_missing.yaml"
    cfg_missing.write_text("voxprofile_root: ${TEST_SPK_ROOT}\nmissing: ${voxprofile_root}/nope.txt\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_paths(cfg_missing, require_exists=True)


def test_residualize_orthogonality_and_idempotency() -> None:
    rng = np.random.default_rng(42)
    concept = rng.normal(size=(80, 6))
    true_w = rng.normal(size=(6, 16))
    emb = concept @ true_w + 0.25 * rng.normal(size=(80, 16))
    fit = fit_named_subspace(concept, emb, ridge=1e-3)
    resid = residualize(emb, fit)
    # Orthogonal to fitted named subspace basis
    proj = resid @ fit["basis"]
    assert np.max(np.abs(proj)) < 1e-10
    # Idempotent when centered mean is zeroed
    fit_zero_mean = {**fit, "embedding_mean": np.zeros_like(fit["embedding_mean"])}
    resid_again = residualize(resid, fit_zero_mean)
    assert np.allclose(resid, resid_again, atol=1e-12)


def test_t1_score_v1_compat_and_v2_missing_unknown() -> None:
    empty_a = trait_card({"gender": "", "age_range": "", "accent": "", "pitch_level": ""})
    empty_b = trait_card({"gender": "", "age_range": "", "accent": "", "pitch_level": ""})
    # v1 compat preserves exact legacy behavior
    assert t1_score(empty_a, empty_b) == pytest.approx(1.0)
    # v2 never awards 1.0 for two missing values
    v2_empty = t1_score_v2(empty_a, empty_b)
    assert math.isnan(v2_empty["score"])
    assert v2_empty["known_weight_fraction"] == 0.0
    assert set(v2_empty["missing_traits"]) == {"gender", "age_range", "accent", "pitch_level"}

    # v2 supports extended age bins ("18-24", "36-45", "46-60", "under_18")
    young = trait_card({"gender": "male", "age_range": "18-24", "accent": "us", "pitch_level": "low"})
    mid = trait_card({"gender": "male", "age_range": "36-45", "accent": "us", "pitch_level": "low"})
    v2_known = t1_score_v2(young, mid)
    assert v2_known["known_weight_fraction"] == pytest.approx(1.0)
    # age distance is |1 - 3| = 2 -> 1 - 2/5 = 0.6; others = 1.0
    expected = (1.2 * 1.0 + 1.0 * 0.6 + 1.2 * 1.0 + 0.8 * 1.0) / 4.2
    assert v2_known["score"] == pytest.approx(expected, rel=1e-6)


def test_min_dcf_tie_permutation_invariance_and_nan_rejection() -> None:
    scores = np.asarray([0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.9, 0.9], dtype=np.float64)
    labels = np.asarray([1, 0, 1, 0, 0, 0, 1, 1], dtype=int)
    base_dcf = min_dcf(scores, labels, p_target=0.01)
    rng = np.random.default_rng(7)
    for _ in range(25):
        perm = rng.permutation(len(scores))
        assert min_dcf(scores[perm], labels[perm], p_target=0.01) == pytest.approx(base_dcf, abs=1e-12)

    with pytest.raises(ValueError, match="NaN"):
        min_dcf(np.asarray([0.1, np.nan, 0.5]), np.asarray([0, 1, 1]))


def test_pav_min_cllr_exact_and_bounds() -> None:
    # Perfectly separated scores -> PAV min_cllr is exactly 0.0
    sep_scores = np.asarray([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
    sep_labels = np.asarray([0, 0, 0, 1, 1, 1])
    assert min_cllr_pav(sep_scores, sep_labels) == pytest.approx(0.0, abs=1e-12)

    # Constant scores -> PAV min_cllr is exactly 1.0 bit
    const_scores = np.ones(6, dtype=np.float64)
    assert min_cllr_pav(const_scores, sep_labels) == pytest.approx(1.0, abs=1e-12)

    # Hand-computed single inversion: scores [0, 1, 2, 3], labels [0, 1, 0, 1]
    # Equal-prior masses: n_tar=2, n_non=2 -> w=0.25 per sample
    # Groups: (0: 0,1) -> 0; (1: 1,0) & (2: 0,1) pool to (1,1) -> llr=0; (3: 1,0) -> +inf
    # Pooled losses: 1 tar gets +inf (loss 0), 1 tar gets 0 (loss 1), 1 non gets -inf (loss 0), 1 non gets 0 (loss 1)
    # C_llr = 0.5 * (0.5 + 0.5) = 0.5 bits exactly!
    inv_scores = np.asarray([0.0, 1.0, 2.0, 3.0])
    inv_labels = np.asarray([0, 1, 0, 1])
    opt = pav_isotonic_loglr(inv_scores, inv_labels)
    assert opt[0] == -np.inf
    assert opt[1] == pytest.approx(0.0, abs=1e-12)
    assert opt[2] == pytest.approx(0.0, abs=1e-12)
    assert opt[3] == np.inf
    assert min_cllr_pav(inv_scores, inv_labels) == pytest.approx(0.5, abs=1e-12)

    # General random scores: min_cllr_pav <= parametric cllr_min and <= cllr_actual
    rng = np.random.default_rng(123)
    s = np.concatenate([rng.normal(1.2, 1.0, 200), rng.normal(-1.0, 1.0, 250)])
    y = np.concatenate([np.ones(200, dtype=int), np.zeros(250, dtype=int)])
    c_pav = min_cllr_pav(s, y)
    c_param = min_cllr_from_scores(s, y)
    c_act = cllr_from_loglr(s, y)
    assert 0.0 <= c_pav <= c_param + 1e-6
    assert c_pav <= c_act + 1e-6

    # Single-class handling does not crash and scores_are_loglr=False sets cllr_actual=None
    mb_single = metric_block(np.asarray([0.1, 0.2]), np.asarray([1, 1]), scores_are_loglr=False)
    assert math.isnan(float(mb_single["eer"]))
    assert math.isnan(float(mb_single["auc"]))
    assert math.isnan(float(mb_single["cllr_min_pav"]))
    assert mb_single["cllr_actual"] is None


def test_topn_side_stats_own_speaker_exclusion() -> None:
    cohort = safe_l2_normalize(np.eye(4, dtype=np.float32))
    utts = cohort.copy()
    speakers = ["s0", "s1", "s2", "s3"]
    # Without exclusion, top-1 is self (cosine 1.0)
    m_inc, _ = topn_side_stats(utts, cohort, top_n=1, verbose=False)
    assert np.allclose(m_inc, 1.0)
    # With own-speaker exclusion, top-1 is orthogonal other speaker (cosine 0.0)
    m_exc, _ = topn_side_stats(
        utts, cohort, top_n=1, utt_speakers=speakers, cohort_speakers=speakers, verbose=False
    )
    assert np.allclose(m_exc, 0.0)
    # With own-speaker exclusion across MULTIPLE rows per speaker, all own rows are excluded
    cohort_multi = safe_l2_normalize(np.vstack([cohort, cohort]))
    speakers_multi = speakers + speakers
    m_exc_multi, _ = topn_side_stats(
        utts,
        cohort_multi,
        top_n=1,
        utt_speakers=speakers,
        cohort_speakers=speakers_multi,
        verbose=False,
    )
    assert np.allclose(m_exc_multi, 0.0)
    base = row_cosine(utts, np.asarray([0, 1]), np.asarray([0, 2]))
    assert base[0] == pytest.approx(1.0) and base[1] == pytest.approx(0.0)
    normed = asnorm_pair_scores(base, np.asarray([0, 1]), np.asarray([0, 2]), m_exc, np.ones(4, dtype=np.float32))
    assert normed[0] == pytest.approx(1.0)


def test_no_circular_import_between_orchestrate_and_trace_eval() -> None:
    root = Path(__file__).resolve().parents[1]
    trace_eval_ast = ast.parse((root / "src/spkreasoner/system2/trace_eval.py").read_text(encoding="utf-8"))
    for node in ast.walk(trace_eval_ast):
        if isinstance(node, ast.ImportFrom) and node.module == "orchestrate":
            pytest.fail("trace_eval.py must not import from orchestrate.py")


def test_decisive_tier_and_conflict_parity_under_nonuniform_weights() -> None:
    # Realistic non-uniform weights mimicking T2=0.075 vs T3=0.984
    tier_heads = {t: LogisticHead(f"tier_{t}", (t,), (1.0,), 0.0, 10) for t in ("T1", "T2", "T3")}
    fusion_heads = {
        "T1": LogisticHead("f_T1", ("T1",), (1.0,), 0.0, 10),
        "T2": LogisticHead("f_T2", ("T2",), (1.0,), 0.0, 10),
        "T3": LogisticHead("f_T3", ("T3",), (1.0,), 0.0, 10),
        "T1+T2": LogisticHead("f_T1+T2", ("T1", "T2"), (0.1, 1.0), 0.0, 10),
        "T1+T3": LogisticHead("f_T1+T3", ("T1", "T3"), (0.01, 0.98), 0.0, 10),
        "T2+T3": LogisticHead("f_T2+T3", ("T2", "T3"), (0.075, 0.984), 0.0, 10),
        "T1+T2+T3": LogisticHead("f_T1+T2+T3", ("T1", "T2", "T3"), (0.001, 0.075, 0.984), 0.0, 10),
    }
    cal = CalibrationBundle("test", 606060, tier_heads, fusion_heads, "mem")
    # T1=+0.05, T2=-5.0 (fused T1+T2 = -4.995 < 0), T3=+1.0 (unweighted |T2|>|T3|, weighted |T3|>|T2|)
    evidence = [
        {"tier": "T1", "tool_name": "compare_T1", "score": 0.05, "log_lr": 0.05, "values": {}, "provenance": {}},
        {"tier": "T2", "tool_name": "compare_T2", "score": -5.0, "log_lr": -5.0, "values": {}, "provenance": {}},
        {"tier": "T3", "tool_name": "compare_T3", "score": 1.0, "log_lr": 1.0, "values": {}, "provenance": {}},
    ]
    assert conflict_flag(evidence, calibration=cal) is True
    trace = {
        "plan": {"revealed_tiers": ["T1", "T2", "T3"], "conflict_flag": True},
        "evidence": evidence,
        "decision": {"label": "accept", "log_lr": 0.609, "strength": "inconclusive"},
    }
    assert calibrated_decisive_tier(trace, cal) == "T3"
    report = rendered_report({}, trace, [], [], "", calibration=cal)
    assert "decisive tier by fusion-weighted contribution is T3" in report


def test_feature_shard_weights_only_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from spkreasoner.encoder_probe.features import (
        load_feature_shard,
        load_mean_embeddings_by_layer,
        save_feature_shard,
    )

    shard = tmp_path / "shard_00_of_01.pt"
    save_feature_shard(
        shard,
        encoder="dummy",
        split="vox1o",
        shard_id=0,
        num_shards=1,
        records=[{"utt_id": "u1", "speaker_id": "s1"}],
        means=[torch.ones(2, 4)],
        sequences=[torch.zeros(2, 5, 4)],
        layer_names=["l0", "l1"],
        meta={"ok": True},
    )
    loaded = load_feature_shard(shard, weights_only=True)
    assert loaded["utt_ids"] == ["u1"]
    assert torch.equal(loaded["means"], torch.ones(1, 2, 4))
    assert list(tmp_path.glob("*.tmp")) == []

    utt_ids, utt_to_spk, mat, layer_names = load_mean_embeddings_by_layer([shard])
    assert utt_ids == ["u1"]
    assert utt_to_spk == {"u1": "s1"}
    assert layer_names == ["l0", "l1"]
    assert mat.shape == (1, 2, 4)
    assert np.allclose(mat, np.ones((1, 2, 4), dtype=np.float32))


def test_rhythm_merge_shards_collects_worker_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from spkreasoner import rhythm

    fake_records = [
        {"utt_id": "u0", "speaker_id": "s0"},
        {"utt_id": "u1", "speaker_id": "s1"},
        {"utt_id": "u2", "speaker_id": "s2"},
        {"utt_id": "u3", "speaker_id": "s3"},
    ]
    monkeypatch.setattr(rhythm, "build_rhythm_records", lambda: fake_records)
    cache = tmp_path / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    # Shard 0 written as two worker files; shard 1 written as canonical file
    s0 = rhythm.shard_records(fake_records, 0, 2)
    s1 = rhythm.shard_records(fake_records, 1, 2)
    write_jsonl(cache / "rhythm.shard0.worker0.jsonl", s0[:1])
    write_jsonl(cache / "rhythm.shard0.worker1.jsonl", s0[1:])
    write_jsonl(cache / "rhythm.shard1.jsonl", s1)

    summary = rhythm.merge_shards(out_dir=tmp_path, num_nodes=2)
    assert summary["merged"] == 4
    merged = load_jsonl(cache / "rhythm.jsonl")
    assert [r["utt_id"] for r in merged] == ["u0", "u1", "u2", "u3"]
