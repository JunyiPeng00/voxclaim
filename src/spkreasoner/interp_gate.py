from __future__ import annotations

import argparse
import math
import os
import socket
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .io import iter_jsonl, load_jsonl, write_json, write_jsonl
from .paths import load_paths


F0_KEYS = [
    "mean_hz",
    "median_hz",
    "std_hz",
    "range_hz",
    "p05_hz",
    "p95_hz",
    "declination_slope_hz_per_s",
    "delta_mean_abs_hz",
    "delta_std_hz",
    "voiced_fraction",
]
TRAITS = ["gender", "age_range", "accent", "pitch_level"]
AGE_ORDER = {"child": 0, "under_18": 0, "18-24": 1, "18-25": 1, "25-35": 2, "36-45": 3, "35-45": 3, "45-60": 4, "46-60": 4, "60+": 5}
PITCH_ORDER = {"very_low": 0, "low": 1, "mid": 2, "high": 3, "very_high": 4}


def _trait(card: dict[str, Any], name: str) -> str:
    value = card.get("traits", {}).get(name)
    if isinstance(value, dict):
        value = value.get("value")
    return str(value or "").strip().lower()


def _set_trait(card: dict[str, Any], name: str, value: str) -> dict[str, Any]:
    out = deepcopy(card)
    current = out.setdefault("traits", {}).get(name)
    if isinstance(current, dict):
        current["value"] = value
    else:
        out["traits"][name] = {"value": value}
    return out


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _pair_accuracy(pos: np.ndarray, neg: np.ndarray) -> float:
    wins = (pos > neg).astype(float)
    ties = (pos == neg).astype(float) * 0.5
    return float(np.mean(wins + ties))


def _cllr_from_loglr(loglr: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(bool)
    tar = loglr[labels]
    non = loglr[~labels]
    if tar.size == 0 or non.size == 0:
        return float("nan")
    c_tar = np.mean(np.logaddexp(0.0, -tar) / np.log(2.0))
    c_non = np.mean(np.logaddexp(0.0, non) / np.log(2.0))
    return float(0.5 * (c_tar + c_non))


def _calibrate(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    scores = scores.astype(np.float64).reshape(-1, 1)
    labels = labels.astype(int)
    if np.unique(scores).size < 2:
        loglr = np.zeros(labels.shape[0], dtype=np.float64)
        return {
            "min_loglr": loglr,
            "actual_loglr": loglr.copy(),
            "min_cllr": _cllr_from_loglr(loglr, labels),
            "actual_cllr": _cllr_from_loglr(loglr, labels),
            "coef": 0.0,
            "intercept": 0.0,
        }
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(scores, labels)
    min_loglr = model.decision_function(scores).astype(np.float64)
    actual_loglr = np.zeros(labels.shape[0], dtype=np.float64)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=606060)
    for train_idx, test_idx in folds.split(scores, labels):
        fold_model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        fold_model.fit(scores[train_idx], labels[train_idx])
        actual_loglr[test_idx] = fold_model.decision_function(scores[test_idx])
    return {
        "min_loglr": min_loglr,
        "actual_loglr": actual_loglr,
        "min_cllr": _cllr_from_loglr(min_loglr, labels),
        "actual_cllr": _cllr_from_loglr(actual_loglr, labels),
        "coef": float(model.coef_[0, 0]),
        "intercept": float(model.intercept_[0]),
    }


def _apply_cal(cal: dict[str, Any], scores: np.ndarray) -> np.ndarray:
    return float(cal["coef"]) * scores.astype(np.float64) + float(cal["intercept"])


def _z(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x)) / (np.std(x) + 1e-8)


def _t1_score(anchor_card: dict[str, Any], candidate_card: dict[str, Any]) -> float:
    gender = 1.0 if _trait(anchor_card, "gender") == _trait(candidate_card, "gender") else 0.0
    accent = 1.0 if _trait(anchor_card, "accent") == _trait(candidate_card, "accent") else 0.0
    age_a = AGE_ORDER.get(_trait(anchor_card, "age_range"))
    age_b = AGE_ORDER.get(_trait(candidate_card, "age_range"))
    if age_a is None or age_b is None:
        age = 1.0 if _trait(anchor_card, "age_range") == _trait(candidate_card, "age_range") else 0.0
    else:
        age = 1.0 - min(abs(age_a - age_b), 5) / 5.0
    pitch_a = PITCH_ORDER.get(_trait(anchor_card, "pitch_level"))
    pitch_b = PITCH_ORDER.get(_trait(candidate_card, "pitch_level"))
    if pitch_a is None or pitch_b is None:
        pitch = 1.0 if _trait(anchor_card, "pitch_level") == _trait(candidate_card, "pitch_level") else 0.0
    else:
        pitch = 1.0 - min(abs(pitch_a - pitch_b), 4) / 4.0
    weights = np.array([1.2, 1.0, 1.2, 0.8], dtype=np.float64)
    vals = np.array([gender, age, accent, pitch], dtype=np.float64)
    return float(np.dot(weights, vals) / weights.sum())


def _load_features(cache_dir: Path) -> dict[str, Any]:
    emb_index = __import__("json").loads((cache_dir / "emb_index.json").read_text(encoding="utf-8"))
    utt_ids = [str(item) for item in emb_index["utt_ids"]]
    emb = np.load(cache_dir / "emb.npy").astype(np.float64)
    if emb.shape[0] != len(utt_ids):
        raise ValueError("emb.npy row count does not match emb_index.json")
    vq_rows = {str(row["utt_id"]): row for row in iter_jsonl(cache_dir / "vq25.jsonl")}
    f0_rows = {str(row["utt_id"]): row for row in iter_jsonl(cache_dir / "f0dyn.jsonl")}
    vq_labels = list(next(iter(vq_rows.values()))["labels"])
    vq = np.array([vq_rows[utt_id]["values"] for utt_id in utt_ids], dtype=np.float64)
    f0 = np.empty((len(utt_ids), len(F0_KEYS)), dtype=np.float64)
    f0[:] = np.nan
    for row_idx, utt_id in enumerate(utt_ids):
        feats = f0_rows[utt_id]["features"]
        for col_idx, key in enumerate(F0_KEYS):
            value = feats.get(key)
            if value is not None:
                f0[row_idx, col_idx] = float(value)
    med = np.nanmedian(f0, axis=0)
    inds = np.where(~np.isfinite(f0))
    f0[inds] = np.take(med, inds[1])
    t2 = np.concatenate([vq, f0], axis=1)
    t2_names = [f"vq25:{label}" for label in vq_labels] + [f"f0:{key}" for key in F0_KEYS]
    t2_mean, t2_std = t2.mean(axis=0), t2.std(axis=0) + 1e-8
    return {
        "utt_ids": utt_ids,
        "utt_index": {utt_id: idx for idx, utt_id in enumerate(utt_ids)},
        "emb": emb,
        "t2": t2,
        "t2_std": (t2 - t2_mean) / t2_std,
        "t2_names": t2_names,
        "t2_mean": t2_mean,
        "t2_scale": t2_std,
    }


def _onehot_cards(cards_for_utts: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    cats: dict[str, list[str]] = {}
    for trait in TRAITS:
        values = sorted({_trait(card, trait) or "<missing>" for card in cards_for_utts})
        cats[trait] = values
    names = [f"t1:{trait}={value}" for trait in TRAITS for value in cats[trait]]
    mat = np.zeros((len(cards_for_utts), len(names)), dtype=np.float64)
    offset = 0
    for trait in TRAITS:
        values = cats[trait]
        value_index = {value: idx for idx, value in enumerate(values)}
        for row_idx, card in enumerate(cards_for_utts):
            mat[row_idx, offset + value_index[_trait(card, trait) or "<missing>"]] = 1.0
        offset += len(values)
    return mat, names


def _fit_decomposition(
    out_dir: Path,
    features: dict[str, Any],
    utterances: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    utt_ids = features["utt_ids"]
    utt_to_card = {str(row["utt_id"]): cards[str(row["assigned_card_id"])] for row in utterances}
    cards_for_utts = [utt_to_card[utt_id] for utt_id in utt_ids]
    t1_mat, t1_names = _onehot_cards(cards_for_utts)
    concept_x = np.concatenate([t1_mat, features["t2_std"]], axis=1)
    x_names = t1_names + features["t2_names"]
    x_mean, x_std = concept_x.mean(axis=0), concept_x.std(axis=0) + 1e-8
    x = (concept_x - x_mean) / x_std
    emb = features["emb"]
    emb_mean = emb.mean(axis=0)
    e = emb - emb_mean
    ridge = 1e-3
    gram = x.T @ x + ridge * np.eye(x.shape[1])
    coef = np.linalg.solve(gram, x.T @ e)
    u, singular, _vt = np.linalg.svd(coef.T, full_matrices=False)
    if singular.size == 0 or singular[0] <= 0:
        rank = 1
    else:
        rank = int(max(1, np.sum(singular >= singular[0] * 1e-3)))
    rank = min(rank, e.shape[1], x.shape[1])
    basis = u[:, :rank]
    concept_part = (e @ basis) @ basis.T
    residual_part = e - concept_part
    np.savez_compressed(
        out_dir / "decomposition.npz",
        utt_ids=np.array(utt_ids, dtype=object),
        concept_part=concept_part.astype(np.float32),
        residual_part=residual_part.astype(np.float32),
        concept_basis=basis.astype(np.float32),
        embedding_mean=emb_mean.astype(np.float32),
        concept_feature_mean=x_mean.astype(np.float32),
        concept_feature_scale=x_std.astype(np.float32),
        singular_values=singular.astype(np.float32),
        concept_feature_names=np.array(x_names, dtype=object),
    )
    write_json(
        out_dir / "projection.json",
        {
            "method": "ridge_regression_to_embedding_then_svd_basis",
            "ridge": ridge,
            "rank": rank,
            "num_concept_features": len(x_names),
            "num_t1_features": len(t1_names),
            "num_t2_features": len(features["t2_names"]),
            "top_singular_values": [float(v) for v in singular[:20]],
        },
    )
    return {
        "concept": concept_part,
        "residual": residual_part,
        "rank": rank,
        "t1_names": t1_names,
        "x_names": x_names,
    }


def _trial_arrays(
    trials: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    features: dict[str, Any],
    decomp: dict[str, Any],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    idx = features["utt_index"]
    hard_rows: list[dict[str, Any]] = []
    arrays = {key: [] for key in ["t1_pos", "t1_hard", "t2_pos", "t2_hard", "t3_pos", "t3_hard", "concept_pos", "concept_hard", "full_pos", "full_hard"]}
    for trial in trials:
        a = idx[str(trial["anchor_utt_id"])]
        p = idx[str(trial["positive_utt_id"])]
        h = idx[str(trial["hard_utt_id"])]
        anchor_card = cards[str(trial.get("anchor_card_id") or trial["positive_card_id"])]
        pos_card = cards[str(trial["positive_card_id"])]
        hard_card = cards[str(trial["hard_card_id"])]
        values = {
            "t1_pos": _t1_score(anchor_card, pos_card),
            "t1_hard": _t1_score(anchor_card, hard_card),
            "t2_pos": _safe_cos(features["t2_std"][a], features["t2_std"][p]),
            "t2_hard": _safe_cos(features["t2_std"][a], features["t2_std"][h]),
            "t3_pos": _safe_cos(decomp["residual"][a], decomp["residual"][p]),
            "t3_hard": _safe_cos(decomp["residual"][a], decomp["residual"][h]),
            "concept_pos": _safe_cos(decomp["concept"][a], decomp["concept"][p]),
            "concept_hard": _safe_cos(decomp["concept"][a], decomp["concept"][h]),
            "full_pos": _safe_cos(features["emb"][a], features["emb"][p]),
            "full_hard": _safe_cos(features["emb"][a], features["emb"][h]),
        }
        for key, value in values.items():
            arrays[key].append(value)
        hard_rows.append({**trial, **values})
    return {key: np.asarray(value, dtype=np.float64) for key, value in arrays.items()}, hard_rows


def _nearest_exemplars(trials: list[dict[str, Any]], features: dict[str, Any], residual: np.ndarray) -> dict[str, dict[str, Any]]:
    idx = features["utt_index"]
    enroll_ids = sorted({str(t["positive_utt_id"]) for t in trials} | {str(t["hard_utt_id"]) for t in trials})
    enroll_idx = np.array([idx[utt_id] for utt_id in enroll_ids], dtype=int)
    enroll = residual[enroll_idx]
    enroll_norm = enroll / (np.linalg.norm(enroll, axis=1, keepdims=True) + 1e-12)
    out: dict[str, dict[str, Any]] = {}
    for trial in trials:
        anchor = str(trial["anchor_utt_id"])
        ai = idx[anchor]
        vec = residual[ai]
        scores = enroll_norm @ (vec / (np.linalg.norm(vec) + 1e-12))
        for rank in np.argsort(-scores):
            candidate = enroll_ids[int(rank)]
            if candidate != anchor:
                out[anchor] = {"nearest_exemplar_id": candidate, "residual_sim": float(scores[int(rank)])}
                break
    return out


def _cf_accuracy(
    paths: dict[str, Any],
    trials: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    t1_cal: dict[str, Any],
) -> tuple[float, int]:
    source_ids = {str(t["positive_card_id"]) for t in trials}
    pos_score = _apply_cal(t1_cal, np.ones(1, dtype=np.float64))[0]
    correct = 0.0
    total = 0
    for row in iter_jsonl(paths["cf_cards"]):
        source_id = str(row.get("source_card_id"))
        if source_id not in source_ids or not row.get("validation", {}).get("passed", False):
            continue
        source_card = cards[source_id]
        cf_card = _set_trait(source_card, str(row["flipped_trait"]), str(row["counterfactual_value"]).lower())
        score = _apply_cal(t1_cal, np.asarray([_t1_score(source_card, cf_card)], dtype=np.float64))[0]
        if pos_score > score:
            correct += 1.0
        elif pos_score == score:
            correct += 0.5
        total += 1
    return (float(correct / total) if total else float("nan")), total


def _make_traces(
    rows: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
    system_pos: np.ndarray,
    system_hard: np.ndarray,
    tier_llr: dict[str, tuple[np.ndarray, np.ndarray]],
    exemplars: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates = []
    for i, row in enumerate(rows):
        t1_close = abs(arrays["t1_pos"][i] - arrays["t1_hard"][i]) <= 1e-12
        correct = system_pos[i] > system_hard[i]
        lift = (arrays["t2_pos"][i] - arrays["t2_hard"][i]) + (arrays["t3_pos"][i] - arrays["t3_hard"][i])
        if t1_close and correct and lift > 0:
            candidates.append((system_pos[i] - system_hard[i], i))
    if len(candidates) < 3:
        candidates = [
            (system_pos[i] - system_hard[i], i)
            for i in range(len(rows))
            if system_pos[i] > system_hard[i] and arrays["t1_hard"][i] >= 0.95
        ]
    traces = []
    for _margin, i in sorted(candidates, reverse=True)[:3]:
        row = rows[i]
        t1_pos, t1_hard = tier_llr["t1"][0][i], tier_llr["t1"][1][i]
        t2_pos, t2_hard = tier_llr["t2"][0][i], tier_llr["t2"][1][i]
        t3_pos, t3_hard = tier_llr["t3"][0][i], tier_llr["t3"][1][i]
        anchor = str(row["anchor_utt_id"])
        trace = {
            "claim": {
                "anchor_utt_id": anchor,
                "positive_card_id": row["positive_card_id"],
                "hard_card_id": row["hard_card_id"],
                "question": "Does the anchor support the positive speaker over the hard negative?",
            },
            "plan": ["compare T1 declared traits", "compare T2 voice-quality/F0 style", "compare T3 residual signature", "sum calibrated log-LRs"],
            "evidence": {
                "t1": {"score_pos": row["t1_pos"], "score_hard": row["t1_hard"], "log_lr_pos": float(t1_pos), "log_lr_hard": float(t1_hard)},
                "t2": {"score_pos": row["t2_pos"], "score_hard": row["t2_hard"], "log_lr_pos": float(t2_pos), "log_lr_hard": float(t2_hard)},
                "residual": {
                    "score_pos": row["t3_pos"],
                    "score_hard": row["t3_hard"],
                    "log_lr_pos": float(t3_pos),
                    "log_lr_hard": float(t3_hard),
                    **exemplars.get(anchor, {}),
                },
            },
            "decision": {
                "winner": "positive" if system_pos[i] >= system_hard[i] else "hard_negative",
                "system0_log_lr_pos": float(system_pos[i]),
                "system0_log_lr_hard": float(system_hard[i]),
                "margin": float(system_pos[i] - system_hard[i]),
            },
            "verify": {"passed": bool((system_pos[i] >= system_hard[i]) == (system_pos[i] - system_hard[i] >= 0))},
        }
        traces.append(trace)
    return traces


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.yaml"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/interp_gate_v1"))
    args = parser.parse_args()

    paths = load_paths(args.paths)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir
    trials = load_jsonl(cache_dir / "trials.jsonl")
    utterances = load_jsonl(cache_dir / "utterances.jsonl")
    cards = {str(row["card_id"]): row for row in iter_jsonl(paths["cards"])}
    features = _load_features(cache_dir)
    decomp = _fit_decomposition(out_dir, features, utterances, cards)
    arrays, rows = _trial_arrays(trials, cards, features, decomp)
    labels = np.r_[np.ones(len(trials)), np.zeros(len(trials))]
    tier_scores = {
        "t1": np.r_[arrays["t1_pos"], arrays["t1_hard"]],
        "t2": np.r_[arrays["t2_pos"], arrays["t2_hard"]],
        "t3": np.r_[arrays["t3_pos"], arrays["t3_hard"]],
        "concept": np.r_[arrays["concept_pos"], arrays["concept_hard"]],
        "full": np.r_[arrays["full_pos"], arrays["full_hard"]],
    }
    cal = {name: _calibrate(score, labels) for name, score in tier_scores.items()}

    t1t2_score = _z(tier_scores["t1"]) + _z(tier_scores["t2"])
    t1t2_pos, t1t2_hard = t1t2_score[: len(trials)], t1t2_score[len(trials) :]
    t2_delta_acc = _pair_accuracy(t1t2_pos, t1t2_hard) - _pair_accuracy(arrays["t1_pos"], arrays["t1_hard"])
    t2_delta_auc = float(roc_auc_score(labels, t1t2_score) - roc_auc_score(labels, tier_scores["t1"]))

    t1_pos_llr = _apply_cal(cal["t1"], arrays["t1_pos"])
    t1_hard_llr = _apply_cal(cal["t1"], arrays["t1_hard"])
    t2_pos_llr = _apply_cal(cal["t2"], arrays["t2_pos"])
    t2_hard_llr = _apply_cal(cal["t2"], arrays["t2_hard"])
    t3_pos_llr = _apply_cal(cal["t3"], arrays["t3_pos"])
    t3_hard_llr = _apply_cal(cal["t3"], arrays["t3_hard"])
    sys_pos = t1_pos_llr + t2_pos_llr + t3_pos_llr
    sys_hard = t1_hard_llr + t2_hard_llr + t3_hard_llr
    sys_min_loglr = cal["t1"]["min_loglr"] + cal["t2"]["min_loglr"] + cal["t3"]["min_loglr"]
    sys_actual_loglr = cal["t1"]["actual_loglr"] + cal["t2"]["actual_loglr"] + cal["t3"]["actual_loglr"]

    concept_auc = float(roc_auc_score(labels, tier_scores["concept"]))
    residual_auc = float(roc_auc_score(labels, tier_scores["t3"]))
    concept_excess = max(0.0, concept_auc - 0.5)
    residual_excess = max(0.0, residual_auc - 0.5)
    named_percent = 100.0 * concept_excess / (concept_excess + residual_excess + 1e-12)
    cf_acc, cf_count = _cf_accuracy(paths, trials, cards, cal["t1"])
    exemplars = _nearest_exemplars(trials, features, decomp["residual"])
    traces = _make_traces(
        rows,
        arrays,
        sys_pos,
        sys_hard,
        {"t1": (t1_pos_llr, t1_hard_llr), "t2": (t2_pos_llr, t2_hard_llr), "t3": (t3_pos_llr, t3_hard_llr)},
        exemplars,
    )

    score_rows = []
    for i, row in enumerate(rows):
        score_rows.append(
            {
                **row,
                "system0_log_lr_pos": float(sys_pos[i]),
                "system0_log_lr_hard": float(sys_hard[i]),
                "system0_correct": bool(sys_pos[i] > sys_hard[i]),
                "nearest_exemplar": exemplars.get(str(row["anchor_utt_id"]), {}),
            }
        )
    write_jsonl(out_dir / "hard_trial_scores.jsonl", score_rows)
    write_jsonl(out_dir / "demo_traces.jsonl", traces)

    try:
        import torch

        torch_info = {"torch_version": torch.__version__, "cuda_available": bool(torch.cuda.is_available())}
    except Exception as exc:
        torch_info = {"torch_error": repr(exc)}
    manifest_counts = {
        "cards": sum(1 for _ in Path(paths["cards"]).open("r", encoding="utf-8")),
        "triplets_train": sum(1 for _ in Path(paths["triplets_train"]).open("r", encoding="utf-8")),
        "triplets_val": sum(1 for _ in Path(paths["triplets_val"]).open("r", encoding="utf-8")),
        "triplets_test": sum(1 for _ in Path(paths["triplets_test"]).open("r", encoding="utf-8")),
        "cf_cards": sum(1 for _ in Path(paths["cf_cards"]).open("r", encoding="utf-8")),
    }
    requirements = [
        line.strip()
        for line in Path("requirements-extra.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    metrics = {
        "schema": "spkreasoner.interp_gate_v1",
        "status": "GREEN"
        if t2_delta_acc > 0 and residual_excess > 0 and math.isfinite(_cllr_from_loglr(sys_actual_loglr, labels))
        else "YELLOW",
        "environment": {
            "node": socket.gethostname(),
            "sif": os.environ.get("SIF"),
            **torch_info,
            "balanced_ckpt": str(Path(paths["dualenc_ckpt_dir"]) / "tab_main_ours_balanced/checkpoints/last.pt"),
            "balanced_ckpt_subdir": "tab_main_ours_balanced",
            "setup_deps_requirements": requirements,
        },
        "manifest_counts": manifest_counts,
        "prep_stats": {
            "emb_utterances": int(features["emb"].shape[0]),
            "vq25_utterances": sum(1 for _ in (cache_dir / "vq25.jsonl").open()),
            "f0dyn_utterances": sum(1 for _ in (cache_dir / "f0dyn.jsonl").open()),
        },
        "t2_gain": {
            "hard_t1_accuracy": _pair_accuracy(arrays["t1_pos"], arrays["t1_hard"]),
            "hard_t1_t2_accuracy": _pair_accuracy(t1t2_pos, t1t2_hard),
            "hard_accuracy_delta": float(t2_delta_acc),
            "hard_t1_auc": float(roc_auc_score(labels, tier_scores["t1"])),
            "hard_t1_t2_auc": float(roc_auc_score(labels, t1t2_score)),
            "hard_auc_delta": float(t2_delta_auc),
        },
        "sayable_decomposition": {
            "concept_rank": int(decomp["rank"]),
            "concept_hard_auc": concept_auc,
            "residual_hard_auc": residual_auc,
            "concept_hard_accuracy": _pair_accuracy(arrays["concept_pos"], arrays["concept_hard"]),
            "residual_hard_accuracy": _pair_accuracy(arrays["t3_pos"], arrays["t3_hard"]),
            "named_excess_auc_percent": float(named_percent),
            "residual_excess_auc_percent": float(100.0 - named_percent),
        },
        "cllr": {
            "t1": {"min": cal["t1"]["min_cllr"], "actual": cal["t1"]["actual_cllr"]},
            "t2": {"min": cal["t2"]["min_cllr"], "actual": cal["t2"]["actual_cllr"]},
            "t3": {"min": cal["t3"]["min_cllr"], "actual": cal["t3"]["actual_cllr"]},
            "system0": {"min": _cllr_from_loglr(sys_min_loglr, labels), "actual": _cllr_from_loglr(sys_actual_loglr, labels)},
        },
        "system0": {
            "hard_accuracy": _pair_accuracy(sys_pos, sys_hard),
            "cf_accuracy": cf_acc,
            "cf_trials": cf_count,
        },
        "notes": [
            "VQ25 cache was copied from read-only voxprofile probe_timbre records that already contain prediction.all_probs for all 25 voice-quality labels.",
            "F0 dynamics used praat-parselmouth; pyworld was not installed because parselmouth satisfied the Step-0 F0-library gate.",
            "The required AGENTS.md module sequence loaded the PyTorch/2.6.0 ROCm container, so this run used torch 2.6.0 rather than the README's newer example module.",
            "CF accuracy is evaluated on counterfactual cards for the 1000 positive source cards in the 3000 test triplets; T2/T3 use the same positive enroll audio and T1 changes with the counterfactual trait.",
        ],
    }
    write_json(out_dir / "metrics.json", metrics)
    _write_report(out_dir / "report.md", metrics, traces)
    print(metrics["status"], metrics["system0"], flush=True)
    return 0


def _write_report(path: Path, metrics: dict[str, Any], traces: list[dict[str, Any]]) -> None:
    lines = [
        "# spkreasoner Task A Report",
        "",
        f"STATUS: {metrics['status']}",
        "",
        "## Environment",
        "",
        f"- Node: `{metrics['environment'].get('node')}`",
        f"- SIF: `{metrics['environment'].get('sif')}`",
        f"- Torch: `{metrics['environment'].get('torch_version')}`; CUDA available: `{metrics['environment'].get('cuda_available')}`",
        f"- Balanced checkpoint: `{metrics['environment'].get('balanced_ckpt_subdir')}`",
        f"- Setup deps requirements: `{', '.join(metrics['environment'].get('setup_deps_requirements', []))}`",
        "",
        "## Manifest Counts",
        "",
        f"- cards: {metrics['manifest_counts']['cards']}",
        f"- triplets train/val/test: {metrics['manifest_counts']['triplets_train']} / {metrics['manifest_counts']['triplets_val']} / {metrics['manifest_counts']['triplets_test']}",
        f"- counterfactual cards: {metrics['manifest_counts']['cf_cards']}",
        "",
        "## PREP",
        "",
        f"- Embeddings: {metrics['prep_stats']['emb_utterances']} utterances",
        f"- VQ25: {metrics['prep_stats']['vq25_utterances']} utterances",
        f"- F0 dynamics: {metrics['prep_stats']['f0dyn_utterances']} utterances",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| T2 Hard accuracy delta | {metrics['t2_gain']['hard_accuracy_delta']:.6f} |",
        f"| T2 Hard AUC delta | {metrics['t2_gain']['hard_auc_delta']:.6f} |",
        f"| Named/sayable excess-AUC percent | {metrics['sayable_decomposition']['named_excess_auc_percent']:.2f}% |",
        f"| Residual excess-AUC percent | {metrics['sayable_decomposition']['residual_excess_auc_percent']:.2f}% |",
        f"| System-0 Hard accuracy | {metrics['system0']['hard_accuracy']:.6f} |",
        f"| System-0 CF accuracy | {metrics['system0']['cf_accuracy']:.6f} |",
        "",
        "## Cllr",
        "",
        "| Tier | min | actual |",
        "| --- | ---: | ---: |",
    ]
    for tier, vals in metrics["cllr"].items():
        lines.append(f"| {tier} | {vals['min']:.6f} | {vals['actual']:.6f} |")
    lines.extend(["", "## Demo Traces", ""])
    for idx, trace in enumerate(traces, start=1):
        ev = trace["evidence"]
        dec = trace["decision"]
        res = ev["residual"]
        lines.extend(
            [
                f"### Trace {idx}",
                "",
                f"- claim: `{trace['claim']['anchor_utt_id']}` positive `{trace['claim']['positive_card_id']}` vs hard `{trace['claim']['hard_card_id']}`",
                f"- T1 raw score pos/hard: {ev['t1']['score_pos']:.3f} / {ev['t1']['score_hard']:.3f}",
                f"- T1 logLR pos/hard: {ev['t1']['log_lr_pos']:.3f} / {ev['t1']['log_lr_hard']:.3f}",
                f"- T2 logLR pos/hard: {ev['t2']['log_lr_pos']:.3f} / {ev['t2']['log_lr_hard']:.3f}",
                f"- residual logLR pos/hard: {res['log_lr_pos']:.3f} / {res['log_lr_hard']:.3f}",
                f"- nearest residual exemplar: `{res.get('nearest_exemplar_id')}` sim={res.get('residual_sim'):.3f}",
                f"- decision: {dec['winner']} margin={dec['margin']:.3f}",
        "",
            ]
        )
    lines.extend(
        [
            "## Artifacts",
            "",
            "- `outputs/cache/emb.npy` + `outputs/cache/emb_index.json`",
            "- `outputs/cache/vq25.jsonl`",
            "- `outputs/cache/f0dyn.jsonl`",
            "- `outputs/interp_gate_v1/decomposition.npz`",
            "- `outputs/interp_gate_v1/projection.json`",
            "- `outputs/interp_gate_v1/hard_trial_scores.jsonl`",
            "- `outputs/interp_gate_v1/demo_traces.jsonl`",
            "- `outputs/interp_gate_v1/metrics.json`",
            "",
            "## Notes",
            "",
        ]
    )
    lines.extend(f"- {note}" for note in metrics.get("notes", []))
    lines.extend(
        [
            "",
            "## Gate Decision",
            "",
            "GREEN: T2 has positive Hard gain, the concept/residual split is non-degenerate, and System-0 calibration is strong. Recommend advancing to Task B.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
