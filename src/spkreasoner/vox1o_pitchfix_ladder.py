from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path
from typing import Any

import numpy as np

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .pitch_f0_fix import A5B_DIR, A5_DIR, OUT_DIR, TASKA_CACHE, pitch_distribution_healthy
from .vox1o_asnorm import asnorm_from_side_scores, centered_cosine_asnorm
from .vox1o_k10_full_ladder import (
    K_COHORT,
    TOP_N,
    cosine_sides,
    load_f0_rows,
    load_t1,
    load_vq_rows,
    onehot_traits,
    raw_t2_matrix,
    score_from_matrix,
    speaker_majority_t1,
    speaker_mean_matrix,
    t1_side_scores,
    t1_trial_scores,
)
from .vox1o_verbalizability import BALANCED_CKPT, BALANCED_CONFIG, metric_block, residualize


def fit_pitchfix_named_basis(out_cache: Path, taska_emb: np.ndarray) -> dict[str, Any]:
    fit_path = out_cache / "named_direction_fit_svfull.npz"
    taska_records = load_jsonl(TASKA_CACHE / "utterances.jsonl")
    utt_ids = [str(row["utt_id"]) for row in taska_records]
    taska_t1 = load_t1(out_cache / "taska_disjoint_raw/t1.jsonl")
    t1, t1_names = onehot_traits([taska_t1[utt_id] for utt_id in utt_ids])
    taska_vq, _labels = load_vq_rows(TASKA_CACHE / "vq25.jsonl")
    taska_f0 = load_f0_rows(out_cache / "taska_disjoint_raw/f0dyn.jsonl")
    t2_raw, _fill = raw_t2_matrix(utt_ids, taska_vq, taska_f0)
    t2 = (t2_raw - t2_raw.mean(axis=0)) / (t2_raw.std(axis=0) + 1e-8)
    concept = np.concatenate([t1, t2], axis=1)
    concept = (concept - concept.mean(axis=0)) / (concept.std(axis=0) + 1e-8)
    emb_mean = taska_emb.mean(axis=0)
    centered = taska_emb - emb_mean
    ridge = 1e-3
    coef = np.linalg.solve(concept.T @ concept + ridge * np.eye(concept.shape[1]), concept.T @ centered)
    u, singular, _vt = np.linalg.svd(coef.T, full_matrices=False)
    rank = int(max(1, np.sum(singular >= singular[0] * 1e-3))) if singular.size else 1
    rank = min(rank, taska_emb.shape[1], concept.shape[1])
    basis = u[:, :rank]
    np.savez_compressed(
        fit_path,
        embedding_mean=emb_mean.astype(np.float32),
        basis=basis.astype(np.float32),
        singular_values=singular.astype(np.float32),
        feature_names=np.asarray(t1_names + [f"t2:{idx}" for idx in range(t2.shape[1])], dtype=object),
        rank=np.asarray([rank], dtype=np.int32),
    )
    write_json(
        out_cache / "named_direction_fit_svfull.json",
        {
            "fit_source": "Task A disjoint utterances, SV-full embeddings, corrected multitool T1 pitch, VQ25+CREPE-F0",
            "num_utts": len(utt_ids),
            "rank": rank,
            "top_singular_values": [float(value) for value in singular[:20]],
        },
    )
    return {"embedding_mean": emb_mean, "basis": basis, "rank": rank}


def metric_delta(new: dict[str, Any], old: dict[str, Any]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for scorer, block in new.items():
        old_block = old.get(scorer, {})
        out[scorer] = {}
        for key, value in block.items():
            if isinstance(value, (int, float)) and key in old_block:
                out[scorer][key] = float(value) - float(old_block[key])
    return out


def run(args: argparse.Namespace) -> int:
    out_dir = args.out_dir
    out_cache = out_dir / "cache"
    out_cache.mkdir(parents=True, exist_ok=True)
    merge_summary = json.loads((out_cache / "merge_summary.json").read_text(encoding="utf-8"))
    if not pitch_distribution_healthy(merge_summary["pitch_distribution"]["combined_new"]):
        raise RuntimeError("pitch distribution sanity failed; refusing ladder")

    source_cache = A5B_DIR / "cache"
    trials = load_jsonl(A5_DIR / "cache/trials.jsonl")
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    trial_payload = np.load(source_cache / "vox1o_trial_svfull_embeddings.npz", allow_pickle=True)
    utt_ids = [str(item) for item in trial_payload["utt_ids"].tolist()]
    utt_index = {utt_id: idx for idx, utt_id in enumerate(utt_ids)}
    trial_emb = trial_payload["embeddings"].astype(np.float64)
    cohort_payload = np.load(source_cache / "voxceleb2_k10_svfull_cohort.npz", allow_pickle=True)
    speaker_ids = [str(item) for item in cohort_payload["speaker_ids"].tolist()]
    cohort_emb = cohort_payload["speaker_embeddings"].astype(np.float64)
    cohort_mean_vec = cohort_payload["mean_vec"].astype(np.float64)
    k10_records = load_jsonl(source_cache / "voxceleb2_k10_svfull_records.jsonl")
    taska_payload = np.load(source_cache / "taska_disjoint_svfull_embeddings.npz", allow_pickle=True)
    taska_emb = taska_payload["embeddings"].astype(np.float64)
    named_fit = fit_pitchfix_named_basis(out_cache, taska_emb)

    k10_raw_cache = source_cache / "voxceleb2_k10_raw"
    trial_t1 = load_t1(out_cache / "t1.jsonl")
    cohort_t1_utt = load_t1(k10_raw_cache / "t1.jsonl")
    cohort_t1_by_speaker = speaker_majority_t1(k10_records, cohort_t1_utt)
    cohort_t1 = [cohort_t1_by_speaker[speaker] for speaker in speaker_ids]
    s_t1_base = t1_trial_scores(trials, trial_t1)
    s_t1_side = t1_side_scores(utt_ids, trial_t1, cohort_t1)
    s_t1_norm, _t1_means, _t1_stds = asnorm_from_side_scores(trials, utt_index, s_t1_base, s_t1_side, TOP_N)

    trial_vq, trial_vq_labels = load_vq_rows(A5_DIR / "cache/vq25.jsonl")
    trial_f0 = load_f0_rows(out_cache / "f0dyn.jsonl")
    k10_vq, k10_vq_labels = load_vq_rows(k10_raw_cache / "vq25.jsonl")
    if trial_vq_labels != k10_vq_labels:
        raise ValueError("VQ25 label order mismatch between trial and K10 cohort")
    k10_f0 = load_f0_rows(k10_raw_cache / "f0dyn.jsonl")
    trial_t2_raw, f0_fill = raw_t2_matrix(utt_ids, trial_vq, trial_f0)
    k10_utt_ids = [str(row["utt_id"]) for row in k10_records]
    k10_t2_utt_raw, _ = raw_t2_matrix(k10_utt_ids, k10_vq, k10_f0, f0_fill=f0_fill)
    k10_t2_by_utt = {utt_id: k10_t2_utt_raw[idx] for idx, utt_id in enumerate(k10_utt_ids)}
    k10_t2_raw = speaker_mean_matrix(k10_records, speaker_ids, k10_t2_by_utt)
    scaler_mean = np.concatenate([trial_t2_raw, k10_t2_raw], axis=0).mean(axis=0)
    scaler_std = np.concatenate([trial_t2_raw, k10_t2_raw], axis=0).std(axis=0) + 1e-8
    trial_t2 = (trial_t2_raw - scaler_mean) / scaler_std
    k10_t2 = (k10_t2_raw - scaler_mean) / scaler_std
    s_t2_base = score_from_matrix(trials, utt_index, trial_t2)
    s_t2_side = cosine_sides(trial_t2, k10_t2)
    s_t2_norm, _t2_means, _t2_stds = asnorm_from_side_scores(trials, utt_index, s_t2_base, s_t2_side, TOP_N)

    t1_mu, t1_sigma = float(s_t1_base.mean()), float(s_t1_base.std() + 1e-8)
    t2_mu, t2_sigma = float(s_t2_base.mean()), float(s_t2_base.std() + 1e-8)
    s_t12_base = (s_t1_base - t1_mu) / t1_sigma + (s_t2_base - t2_mu) / t2_sigma
    s_t12_side = (s_t1_side - t1_mu) / t1_sigma + (s_t2_side - t2_mu) / t2_sigma
    s_t12_norm, _t12_means, _t12_stds = asnorm_from_side_scores(trials, utt_index, s_t12_base, s_t12_side, TOP_N)

    s_full = centered_cosine_asnorm(trials, utt_index, trial_emb, cohort_emb, cohort_mean_vec, TOP_N)
    trial_resid = residualize(trial_emb, named_fit)
    cohort_resid = residualize(cohort_emb, named_fit)
    resid_mean_vec = residualize(cohort_mean_vec.reshape(1, -1), named_fit)[0]
    s_resid = centered_cosine_asnorm(trials, utt_index, trial_resid, cohort_resid, resid_mean_vec, TOP_N)

    score_blocks = {
        "S_T1": {"base": s_t1_base, "norm": s_t1_norm},
        "S_T2": {"base": s_t2_base, "norm": s_t2_norm},
        "S_T12": {"base": s_t12_base, "norm": s_t12_norm},
        "S_full": {"base": s_full["base"], "norm": s_full["norm"]},
        "S_resid": {"base": s_resid["base"], "norm": s_resid["norm"]},
    }
    metrics = {name: metric_block(block["norm"], labels) for name, block in score_blocks.items()}
    base_metrics = {name: metric_block(score_blocks[name]["base"], labels) for name in ["S_full", "S_resid"]}
    old_payload = json.loads((A5B_DIR / "metrics_full_ladder.json").read_text(encoding="utf-8"))
    old_metrics = old_payload["score_metrics_asnorm"]
    deltas = metric_delta(metrics, old_metrics)
    ratios = {
        "one_minus_cllr_actual": float((1.0 - metrics["S_T12"]["cllr_actual"]) / max(1e-12, 1.0 - metrics["S_full"]["cllr_actual"])),
        "auc_excess": float((metrics["S_T12"]["auc"] - 0.5) / max(1e-12, metrics["S_full"]["auc"] - 0.5)),
        "eer_reduction_from_chance": float((0.5 - metrics["S_T12"]["eer"]) / max(1e-12, 0.5 - metrics["S_full"]["eer"])),
    }
    t2_delta = {
        "eer_delta_T12_minus_T1": float(metrics["S_T12"]["eer"] - metrics["S_T1"]["eer"]),
        "min_dcf_delta_T12_minus_T1": float(metrics["S_T12"]["min_dcf_0p01"] - metrics["S_T1"]["min_dcf_0p01"]),
        "cllr_actual_delta_T12_minus_T1": float(metrics["S_T12"]["cllr_actual"] - metrics["S_T1"]["cllr_actual"]),
        "auc_delta_T12_minus_T1": float(metrics["S_T12"]["auc"] - metrics["S_T1"]["auc"]),
    }
    full_ok = 0.0107 <= metrics["S_full"]["eer"] <= 0.0117
    named_weak = metrics["S_T1"]["eer"] > 0.10 and metrics["S_T1"]["min_dcf_0p01"] > 0.85
    t2_ok = t2_delta["eer_delta_T12_minus_T1"] < 0 and t2_delta["cllr_actual_delta_T12_minus_T1"] < 0
    operational = metrics["S_T12"]["eer"] > metrics["S_resid"]["eer"] and metrics["S_T12"]["min_dcf_0p01"] > metrics["S_resid"]["min_dcf_0p01"]
    status = "GREEN" if full_ok and named_weak and t2_ok and operational else "YELLOW"
    gate = (
        "GREEN: pitch distribution is healthy, S_full stays in the 1.07-1.17% fuse, named remains weak with honest pitch, T2 improves T1 on EER/Cllr while minDCF stays random, and residual remains the operational carrier."
        if status == "GREEN"
        else "YELLOW: at least one pitchfix gate condition is weak; inspect the table before using the headline."
    )
    headline = (
        f"Final honest-pitch VoxCeleb1-O SV-full K=10 AS-Norm: S_full leads at "
        f"{100.0 * metrics['S_full']['eer']:.2f}% EER / {metrics['S_full']['min_dcf_0p01']:.3f} minDCF / "
        f"{metrics['S_full']['cllr_actual']:.3f} Cllr; named+phonetic S_T12 reaches "
        f"{100.0 * metrics['S_T12']['eer']:.2f}% / {metrics['S_T12']['min_dcf_0p01']:.3f} / "
        f"{metrics['S_T12']['cllr_actual']:.3f}, while S_resid reaches "
        f"{100.0 * metrics['S_resid']['eer']:.2f}% / {metrics['S_resid']['min_dcf_0p01']:.3f} / "
        f"{metrics['S_resid']['cllr_actual']:.3f}. The verbalizability ratios diverge by metric, so no single AUC-style percentage is reported as the claim."
    )

    rows = []
    for idx, trial in enumerate(trials):
        row = dict(trial)
        for name, block in score_blocks.items():
            row[f"{name}_mean_norm_base"] = float(block["base"][idx])
            row[f"{name}_asnorm"] = float(block["norm"][idx])
        rows.append(row)
    write_jsonl(out_dir / "trial_scores_full_ladder.jsonl", rows)
    payload = {
        "schema": "spkreasoner.verbalizability_vox1o_pitchfix.full_ladder",
        "status": status,
        "environment": {
            "node": socket.gethostname(),
            "sif": os.environ.get("SIF"),
            "pythonpath": os.environ.get("PYTHONPATH"),
        },
        "sv_protocol": {
            "max_audio_seconds": None,
            "cohort": "voxceleb2",
            "cohort_utterances_per_speaker": K_COHORT,
            "top_n": TOP_N,
            "checkpoint": str(BALANCED_CKPT),
            "config": str(BALANCED_CONFIG),
            "embedding_cache_reused_from": str(source_cache),
        },
        "pitchfix": merge_summary,
        "trial_count": len(trials),
        "trial_utterances": len(utt_ids),
        "cohort_speakers": len(speaker_ids),
        "named_direction_rank": int(named_fit["rank"]),
        "score_metrics_asnorm": metrics,
        "score_metrics_mean_norm_base": base_metrics,
        "broken_a5b_metrics_asnorm": old_metrics,
        "delta_vs_broken_a5b": deltas,
        "verbalizability": ratios,
        "t2_delta": t2_delta,
        "headline": headline,
        "gate_decision": gate,
        "notes": [
            "T1 pitch_level for Vox1-O and Task-A disjoint utterances uses canonical multitool pitch; no probe_index multitool cache was present for these utterances.",
            "T2 F0 dynamics for Vox1-O and Task-A disjoint utterances use CREPE/torchcrepe-style robust contours at floor 75 Hz and ceiling 500 Hz, not Praat to_pitch.",
            "SV-full trial embeddings, Task-A SV-full embeddings, and VoxCeleb2 K=10 cohort embeddings are reused from A.5b.",
            "K=10 raw cohort T1/T2 side features are reused from A.5b; only embeddings were specified as existing cohort products, and extraction was limited to the requested 7,708 rows.",
            "AUC ratios are reported only as a divergence diagnostic; operational claims lead with EER/minDCF/Cllr.",
        ],
    }
    write_json(out_dir / "metrics_full_ladder.json", payload)
    write_report(out_dir / "report.md", payload)
    print((out_dir / "report.md").read_text(encoding="utf-8"), flush=True)
    return 0


def write_report(path: Path, payload: dict[str, Any]) -> None:
    metrics = payload["score_metrics_asnorm"]
    old = payload["broken_a5b_metrics_asnorm"]
    deltas = payload["delta_vs_broken_a5b"]
    ratios = payload["verbalizability"]
    pitch_dist = payload["pitchfix"]["pitch_distribution"]
    lines = [
        "# Vox1-O Pitchfix SV-Full K=10 AS-Norm Ladder",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Environment + Sanity",
        "",
        f"- Node: `{payload['environment']['node']}`",
        f"- SIF: `{payload['environment'].get('sif')}`",
        "- Embedding protocol: SV-full/full utterance (`sv_trials.max_audio_seconds = null`)",
        f"- Embedding/cohort cache reused from: `{payload['sv_protocol']['embedding_cache_reused_from']}`",
        f"- Cohort: VoxCeleb2 K={payload['sv_protocol']['cohort_utterances_per_speaker']} speaker mean; top_n={payload['sv_protocol']['top_n']}",
        f"- S_full AS-Norm EER: {100.0 * metrics['S_full']['eer']:.3f}%",
        f"- Named direction rank: {payload['named_direction_rank']}",
        f"- Robust F0 median over unique utterances: {payload['pitchfix'].get('robust_f0_median_hz'):.3f} Hz",
        "",
        "## Corrected Main Table",
        "",
        "| Scorer | EER % | minDCF(0.01) | Cllr min | Cllr actual | AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]:
        m = metrics[name]
        lines.append(f"| {name} | {100.0*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | {m['cllr_min']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f} |")
    lines += [
        "",
        "## Delta vs Broken-Pitch A.5b",
        "",
        "| Scorer | dEER pp | dminDCF | dCllr actual | dAUC | old Cllr actual | new Cllr actual |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]:
        d = deltas[name]
        lines.append(
            f"| {name} | {100.0*d.get('eer', 0.0):.3f} | {d.get('min_dcf_0p01', 0.0):.6f} | "
            f"{d.get('cllr_actual', 0.0):.6f} | {d.get('auc', 0.0):.6f} | "
            f"{old[name]['cllr_actual']:.6f} | {metrics[name]['cllr_actual']:.6f} |"
        )
    lines += [
        "",
        "## Pitch Distribution",
        "",
        "| Split | very_low | low | mid | high | very_high | high+very_high |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ["vox1o_old", "vox1o_new", "taska_old", "taska_new", "combined_old", "combined_new"]:
        frac = pitch_dist[split]["fractions"]
        highish = frac["high"] + frac["very_high"]
        lines.append(
            f"| {split} | {100*frac['very_low']:.2f} | {100*frac['low']:.2f} | {100*frac['mid']:.2f} | "
            f"{100*frac['high']:.2f} | {100*frac['very_high']:.2f} | {100*highish:.2f} |"
        )
    lines += [
        "",
        "## Verbalizability Ratios",
        "",
        "| Definition | Named+phonetic % | Residual/Gap % |",
        "| --- | ---: | ---: |",
    ]
    for key, value in ratios.items():
        lines.append(f"| {key} | {100.0*value:.2f} | {100.0*(1.0-value):.2f} |")
    d = payload["t2_delta"]
    lines += [
        "",
        "## T2 Delta",
        "",
        f"- EER delta T12-T1: {100.0*d['eer_delta_T12_minus_T1']:.3f} percentage points",
        f"- minDCF delta T12-T1: {d['min_dcf_delta_T12_minus_T1']:.6f}",
        f"- Cllr actual delta T12-T1: {d['cllr_actual_delta_T12_minus_T1']:.6f}",
        f"- AUC delta T12-T1: {d['auc_delta_T12_minus_T1']:.6f}",
        "",
        "## Operational Headline",
        "",
        payload["headline"],
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {note}" for note in payload["notes"])
    lines += [
        "",
        "## Artifacts",
        "",
        "- `outputs/verbalizability_vox1o_pitchfix/cache/pitch_f0_by_vox.jsonl`",
        "- `outputs/verbalizability_vox1o_pitchfix/cache/t1.jsonl`",
        "- `outputs/verbalizability_vox1o_pitchfix/cache/f0dyn.jsonl`",
        "- `outputs/verbalizability_vox1o_pitchfix/cache/taska_disjoint_raw/t1.jsonl`",
        "- `outputs/verbalizability_vox1o_pitchfix/cache/taska_disjoint_raw/f0dyn.jsonl`",
        "- `outputs/verbalizability_vox1o_pitchfix/cache/named_direction_fit_svfull.npz`",
        "- `outputs/verbalizability_vox1o_pitchfix/trial_scores_full_ladder.jsonl`",
        "- `outputs/verbalizability_vox1o_pitchfix/metrics_full_ladder.json`",
        "- `outputs/verbalizability_vox1o_pitchfix/report.md`",
        "",
        "## Gate Decision",
        "",
        payload["gate_decision"],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
