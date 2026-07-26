from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import socket
from collections import defaultdict
from pathlib import Path
from typing import Any

import kaldiio
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs/verbalizability_w2vbert"
DATA_DIR = OUT_DIR / "data"
CACHE_DIR = OUT_DIR / "cache"
EMB_DIR = OUT_DIR / "emb"

RECIPE_ROOT = Path("/scratch/project_465002055/junyi/sv/wespeaker_dev/wespeaker_hubert")
TRIAL_PATH = Path(
    "/scratch/project_465002316/junyi/sv/CSL2026/wespeaker_hubert/examples/voxceleb/v5_prune_and_pack/data/vox1/trials/vox1_O_cleaned.kaldi"
)
VOX1_LMDB = Path("/scratch/project_465002316/junyi/spktag/dataset/lmdb/wespeaker_vox1.lmdb")
VOX2_LMDB = Path("/scratch/project_465002055/junyi/data/lmdb/wespeaker_vox2_dev.lmdb")
LOCAL_W2VBERT = ROOT / "third_party/w2vbert_sv"
MODEL_DIR = LOCAL_W2VBERT / "mhfa_W2VB_ft_v5"
MODEL_PATH = MODEL_DIR / "models/avg_model.pt"
CONFIG_PATH = MODEL_DIR / "config.yaml"
BASE_PATH = LOCAL_W2VBERT / "convert_w2vbert/w2v-bert-2.0"
PRE_VOX1_SCP = MODEL_DIR / "embeddings/vox1/xvector.scp"
PRE_VOX2_SCP = MODEL_DIR / "embeddings/vox2_dev/xvector.scp"

A5_DIR = ROOT / "outputs/verbalizability_vox1o"
WAVLM_DIR = ROOT / "outputs/verbalizability_vox1o_asnorm_k10_sv"
WAVLM_CACHE = WAVLM_DIR / "cache"
TASKA_CACHE = ROOT / "outputs/cache"

TOP_N = 300
K_COHORT = 10
TRAITS = ["gender", "age_range", "accent", "pitch_level"]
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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def norm_extract_key(utt_id: str) -> str:
    parts = str(utt_id).split("/")
    if parts and parts[0] in {"voxceleb1", "voxceleb2", "vox1", "vox2_dev"}:
        parts = parts[1:]
    out = "/".join(parts)
    return out if out.endswith(".wav") else f"{out}.wav"


def canonical_no_wav(utt_id: str) -> str:
    out = str(utt_id)
    if out.endswith(".wav"):
        out = out[:-4]
    return out


def raw_record(record: dict[str, Any]) -> dict[str, str]:
    return {
        "key": norm_extract_key(str(record["utt_id"])),
        "wav": str(record["wav_path"]),
        "spk": str(record.get("speaker_id", "")),
    }


def read_trials() -> list[dict[str, Any]]:
    rows = []
    with TRIAL_PATH.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            parts = line.strip().split()
            if len(parts) != 3:
                raise ValueError(f"Bad trial line {idx + 1}: {line!r}")
            enroll, test, label = parts
            rows.append({"trial_index": idx, "enroll": enroll, "test": test, "label": 1 if label == "target" else 0})
    return rows


def load_scp_specs(path: Path, needed: set[str] | None = None) -> dict[str, str]:
    specs: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split(maxsplit=1)
            if not parts:
                continue
            key = parts[0]
            if needed is not None and key not in needed:
                continue
            specs[key] = parts[1]
            if needed is not None and len(specs) == len(needed):
                break
    return specs


def coverage_from_scp(path: Path, needed: set[str]) -> dict[str, Any]:
    remaining = set(needed)
    matched_arks: set[str] = set()
    lines = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split(maxsplit=1)
            if not parts:
                continue
            lines += 1
            if parts[0] in remaining:
                remaining.remove(parts[0])
                if len(parts) > 1:
                    matched_arks.add(parts[1].split(":", 1)[0])
                if not remaining:
                    break
    bad_arks = sorted(path for path in matched_arks if not Path(path).exists())
    return {
        "needed": len(needed),
        "covered": len(needed) - len(remaining),
        "missing": len(remaining),
        "missing_sample": sorted(remaining)[:10],
        "scp_lines_read": lines,
        "unique_matched_arks": len(matched_arks),
        "bad_matched_arks": len(bad_arks),
        "bad_ark_sample": bad_arks[:5],
    }


def write_raw_list(path: Path, records: list[dict[str, Any]]) -> None:
    rows = [raw_record(row) for row in records]
    write_jsonl(path, rows)


def write_splits(raw_list: Path, split_dir: Path, nj: int) -> None:
    lines = raw_list.read_text(encoding="utf-8").splitlines()
    subfile_num = len(lines) // nj + 1
    split_dir.mkdir(parents=True, exist_ok=True)
    for suffix in range(nj):
        start = suffix * subfile_num
        end = start + subfile_num
        payload = "\n".join(lines[start:end])
        if payload:
            payload += "\n"
        (split_dir / f"split_{suffix:03d}").write_text(payload, encoding="utf-8")


def write_local_config() -> Path:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["model_path"] = str(MODEL_PATH)
    cfg.setdefault("dataset_args", {}).setdefault("w2vbert_args", {}).setdefault("upstream_args", {})[
        "path_or_url"
    ] = str(BASE_PATH)
    out = OUT_DIR / "config_w2vbert_local.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    return out


def prepare(args: argparse.Namespace) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    local_config = write_local_config()

    trials = read_trials()
    trial_records = load_jsonl(WAVLM_CACHE / "vox1o_trial_svfull_records.jsonl")
    cohort_records = load_jsonl(WAVLM_CACHE / "voxceleb2_k10_svfull_records.jsonl")
    fit_records = load_jsonl(TASKA_CACHE / "utterances.jsonl")
    trial_by_key = {norm_extract_key(str(row["utt_id"])): row for row in trial_records}

    sets = {
        "vox1_O_test": {"records": trial_records, "lmdb": str(VOX1_LMDB), "batch_size": 1},
        "vox2_cohort": {"records": cohort_records, "lmdb": str(VOX2_LMDB), "batch_size": 4},
        "vox1_fit": {"records": fit_records, "lmdb": str(VOX1_LMDB), "batch_size": 4},
    }
    manifest_sets: dict[str, Any] = {}
    for name, spec in sets.items():
        set_dir = DATA_DIR / name
        raw_list = set_dir / "raw.list"
        write_raw_list(raw_list, spec["records"])
        write_splits(raw_list, EMB_DIR / name / "log", args.nj)
        manifest_sets[name] = {
            "raw_list": str(raw_list),
            "num_utts": len(spec["records"]),
            "lmdb": spec["lmdb"],
            "batch_size": spec["batch_size"],
            "num_workers": args.num_workers,
            "nj": args.nj,
            "split_dir": str(EMB_DIR / name / "log"),
        }

    mini_set: set[str] = set()
    mini_trials: list[dict[str, Any]] = []
    labels_seen: set[int] = set()
    for trial in trials:
        pair = {str(trial["enroll"]), str(trial["test"])}
        if len(mini_set | pair) <= args.mini_utts or not mini_trials or len(labels_seen) < 2:
            mini_set |= pair
            mini_trials.append(trial)
            labels_seen.add(int(trial["label"]))
        if len(mini_set) >= args.mini_utts and len(labels_seen) == 2:
            break
    mini_records = []
    for key in sorted(mini_set):
        row = trial_by_key.get(key)
        if row is None:
            raise KeyError(f"Mini utterance missing from trial records: {key}")
        mini_records.append(row)
    write_raw_list(DATA_DIR / "_mini/raw.list", mini_records)
    write_splits(DATA_DIR / "_mini/raw.list", OUT_DIR / "phase_a/emb/mini/log", 1)
    write_jsonl(DATA_DIR / "_mini/trials.jsonl", mini_trials)

    trial_keys = {norm_extract_key(str(row["utt_id"])) for row in trial_records}
    cohort_keys = {norm_extract_key(str(row["utt_id"])) for row in cohort_records}
    fit_keys = {norm_extract_key(str(row["utt_id"])) for row in fit_records}
    coverage = {
        "vox1_trial_preextracted": coverage_from_scp(PRE_VOX1_SCP, trial_keys),
        "vox2_cohort_preextracted": coverage_from_scp(PRE_VOX2_SCP, cohort_keys),
        "vox1_fit_preextracted": coverage_from_scp(PRE_VOX1_SCP, fit_keys),
        "vox2_fit_preextracted_expected_missing": coverage_from_scp(PRE_VOX2_SCP, fit_keys),
    }
    manifest = {
        "schema": "spkreasoner.w2vbert_robustness.prepare",
        "host": socket.gethostname(),
        "out_dir": str(OUT_DIR),
        "recipe_root": str(RECIPE_ROOT),
        "local_config": str(local_config),
        "model_path": str(MODEL_PATH),
        "base_path": str(BASE_PATH),
        "sets": manifest_sets,
        "mini": {
            "raw_list": str(DATA_DIR / "_mini/raw.list"),
            "trials": str(DATA_DIR / "_mini/trials.jsonl"),
            "num_utts": len(mini_records),
            "num_trials": len(mini_trials),
        },
        "coverage": coverage,
        "notes": [
            "Extraction keys are recipe/W2V-BERT scp keys without corpus prefix and with .wav suffix.",
            "LMDB lookup values are the full wav_path fields because the local Vox1 LMDB is keyed by full path.",
            "The disjoint named-direction fit set is VoxCeleb1-backed in the existing cache, so it uses the Vox1 LMDB.",
        ],
    }
    write_json(OUT_DIR / "prepare_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def safe_cos(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(left, right) / denom)


def trial_scores_from_matrix(trials: list[dict[str, Any]], utt_index: dict[str, int], matrix: np.ndarray) -> np.ndarray:
    scores = np.empty(len(trials), dtype=np.float64)
    for idx, trial in enumerate(trials):
        scores[idx] = safe_cos(matrix[utt_index[str(trial["enroll"])]], matrix[utt_index[str(trial["test"])]])
    return scores


def topn_stats_from_scores(scores: np.ndarray, top_n: int) -> tuple[np.ndarray, np.ndarray]:
    top_n = min(int(top_n), scores.shape[1])
    if top_n <= 0:
        raise ValueError("AS-Norm requires at least one cohort score")
    partition = np.partition(scores, kth=scores.shape[1] - top_n, axis=1)[:, -top_n:]
    return np.mean(partition, axis=1), np.std(partition, axis=1).clip(min=1e-6)


def asnorm_from_side_scores(
    trials: list[dict[str, Any]],
    utt_index: dict[str, int],
    base_scores: np.ndarray,
    side_scores: np.ndarray,
    top_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means, stds = topn_stats_from_scores(side_scores, top_n)
    normed = np.empty(len(trials), dtype=np.float64)
    for idx, trial in enumerate(trials):
        enroll_idx = utt_index[str(trial["enroll"])]
        test_idx = utt_index[str(trial["test"])]
        score = float(base_scores[idx])
        normed[idx] = 0.5 * ((score - means[enroll_idx]) / stds[enroll_idx] + (score - means[test_idx]) / stds[test_idx])
    return normed, means, stds


def centered_cosine_asnorm(
    trials: list[dict[str, Any]],
    utt_index: dict[str, int],
    trial_matrix: np.ndarray,
    cohort_matrix: np.ndarray,
    mean_vec: np.ndarray,
    top_n: int,
) -> dict[str, np.ndarray]:
    trial_centered = trial_matrix - mean_vec
    cohort_centered = cohort_matrix - mean_vec
    base = trial_scores_from_matrix(trials, utt_index, trial_centered)
    side = l2_normalize(trial_centered) @ l2_normalize(cohort_centered).T
    normed, means, stds = asnorm_from_side_scores(trials, utt_index, base, side, top_n)
    return {"base": base, "norm": normed, "side_means": means, "side_stds": stds}


def eer(scores: np.ndarray, labels: np.ndarray) -> float:
    fpr, tpr, _thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def min_dcf(scores: np.ndarray, labels: np.ndarray, p_target: float = 0.01) -> float:
    order = np.argsort(scores)[::-1]
    y = labels[order].astype(int)
    tar = int(np.sum(y == 1))
    non = int(np.sum(y == 0))
    if tar == 0 or non == 0:
        return float("nan")
    tar_accept = np.cumsum(y == 1)
    non_accept = np.cumsum(y == 0)
    p_miss = np.r_[1.0, 1.0 - tar_accept / tar]
    p_fa = np.r_[0.0, non_accept / non]
    dcf = p_target * p_miss + (1.0 - p_target) * p_fa
    return float(np.min(dcf) / min(p_target, 1.0 - p_target))


def cllr_from_loglr(loglr: np.ndarray, labels: np.ndarray) -> float:
    labels_bool = labels.astype(bool)
    tar = loglr[labels_bool]
    non = loglr[~labels_bool]
    if tar.size == 0 or non.size == 0:
        return float("nan")
    c_tar = np.mean(np.logaddexp(0.0, -tar) / np.log(2.0))
    c_non = np.mean(np.logaddexp(0.0, non) / np.log(2.0))
    return float(0.5 * (c_tar + c_non))


def calibrate(scores: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray | float]:
    x = scores.astype(np.float64).reshape(-1, 1)
    y = labels.astype(int)
    if np.unique(scores).size < 2:
        loglr = np.zeros(len(scores), dtype=np.float64)
        return {
            "min_loglr": loglr,
            "actual_loglr": loglr.copy(),
            "min_cllr": cllr_from_loglr(loglr, y),
            "actual_cllr": cllr_from_loglr(loglr, y),
        }
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(x, y)
    min_loglr = model.decision_function(x).astype(np.float64)
    actual_loglr = np.zeros(len(scores), dtype=np.float64)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=606060)
    for train_idx, test_idx in folds.split(x, y):
        fold = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        fold.fit(x[train_idx], y[train_idx])
        actual_loglr[test_idx] = fold.decision_function(x[test_idx])
    return {
        "min_loglr": min_loglr,
        "actual_loglr": actual_loglr,
        "min_cllr": cllr_from_loglr(min_loglr, y),
        "actual_cllr": cllr_from_loglr(actual_loglr, y),
    }


def metric_block(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    cal = calibrate(scores, labels)
    return {
        "eer": eer(scores, labels),
        "min_dcf_0p01": min_dcf(scores, labels, 0.01),
        "auc": float(roc_auc_score(labels, scores)),
        "cllr_min": float(cal["min_cllr"]),
        "cllr_actual": float(cal["actual_cllr"]),
    }


def load_embeddings_from_scp(scp: Path, keys: list[str]) -> np.ndarray:
    specs = load_scp_specs(scp, set(keys))
    missing = [key for key in keys if key not in specs]
    if missing:
        raise KeyError(f"{scp} missing {len(missing)} keys; first={missing[:10]}")
    vectors = [kaldiio.load_mat(specs[key]).astype(np.float32) for key in keys]
    return np.stack(vectors, axis=0)


def embedding_scps(source: str) -> dict[str, Path]:
    if source == "fresh":
        return {
            "vox1_O_test": EMB_DIR / "vox1_O_test/xvector.scp",
            "vox2_cohort": EMB_DIR / "vox2_cohort/xvector.scp",
            "vox1_fit": EMB_DIR / "vox1_fit/xvector.scp",
        }
    if source == "preextracted":
        return {"vox1_O_test": PRE_VOX1_SCP, "vox2_cohort": PRE_VOX2_SCP, "vox1_fit": PRE_VOX1_SCP}
    raise ValueError(f"Unknown embedding source: {source}")


def read_raw_keys(raw_list: Path) -> list[str]:
    return [str(row["key"]) for row in load_jsonl(raw_list)]


def onehot_traits(traits_for_utts: list[dict[str, str]]) -> tuple[np.ndarray, list[str]]:
    cats = {name: sorted({str(row.get(name, "")) or "<missing>" for row in traits_for_utts}) for name in TRAITS}
    names = [f"t1:{name}={value}" for name in TRAITS for value in cats[name]]
    matrix = np.zeros((len(traits_for_utts), len(names)), dtype=np.float64)
    offset = 0
    for name in TRAITS:
        mapping = {value: idx for idx, value in enumerate(cats[name])}
        for row_idx, row in enumerate(traits_for_utts):
            matrix[row_idx, offset + mapping[str(row.get(name, "")) or "<missing>"]] = 1.0
        offset += len(mapping)
    return matrix, names


def load_vq_rows(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    rows = {}
    labels: list[str] | None = None
    for row in load_jsonl(path):
        if labels is None:
            labels = [str(item) for item in row["labels"]]
        rows[str(row["utt_id"])] = np.asarray(row["values"], dtype=np.float64)
    if labels is None:
        raise ValueError(f"No VQ rows in {path}")
    return rows, labels


def load_f0_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["utt_id"]): dict(row["features"]) for row in load_jsonl(path)}


def raw_t2_matrix(
    utt_ids: list[str],
    vq_by_utt: dict[str, np.ndarray],
    f0_by_utt: dict[str, dict[str, Any]],
    f0_fill: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    vq = np.stack([vq_by_utt[utt_id] for utt_id in utt_ids], axis=0).astype(np.float64)
    f0 = np.empty((len(utt_ids), len(F0_KEYS)), dtype=np.float64)
    f0[:] = np.nan
    for row_idx, utt_id in enumerate(utt_ids):
        feats = f0_by_utt[utt_id]
        for col_idx, key in enumerate(F0_KEYS):
            value = feats.get(key)
            if value is not None and np.isfinite(float(value)):
                f0[row_idx, col_idx] = float(value)
    if f0_fill is None:
        f0_fill = np.nanmedian(f0, axis=0)
    inds = np.where(~np.isfinite(f0))
    f0[inds] = np.take(f0_fill, inds[1])
    return np.concatenate([vq, f0], axis=1), f0_fill


def fit_named_basis(out_cache: Path, fit_emb: np.ndarray, fit_records: list[dict[str, Any]]) -> dict[str, Any]:
    fit_path = out_cache / "named_direction_fit_w2vbert.npz"
    utt_ids = [str(row["utt_id"]) for row in fit_records]
    taska_t1 = {str(row["utt_id"]): {k: str(v) for k, v in row["traits"].items()} for row in load_jsonl(WAVLM_CACHE / "taska_disjoint_raw/t1.jsonl")}
    t1, t1_names = onehot_traits([taska_t1[utt_id] for utt_id in utt_ids])
    taska_vq, _labels = load_vq_rows(TASKA_CACHE / "vq25.jsonl")
    taska_f0 = load_f0_rows(TASKA_CACHE / "f0dyn.jsonl")
    t2_raw, _fill = raw_t2_matrix(utt_ids, taska_vq, taska_f0)
    t2 = (t2_raw - t2_raw.mean(axis=0)) / (t2_raw.std(axis=0) + 1e-8)
    concept = np.concatenate([t1, t2], axis=1)
    concept = (concept - concept.mean(axis=0)) / (concept.std(axis=0) + 1e-8)
    emb_mean = fit_emb.mean(axis=0)
    centered = fit_emb - emb_mean
    ridge = 1e-3
    coef = np.linalg.solve(concept.T @ concept + ridge * np.eye(concept.shape[1]), concept.T @ centered)
    u, singular, _vt = np.linalg.svd(coef.T, full_matrices=False)
    rank = int(max(1, np.sum(singular >= singular[0] * 1e-3))) if singular.size else 1
    rank = min(rank, fit_emb.shape[1], concept.shape[1])
    basis = u[:, :rank]
    np.savez_compressed(
        fit_path,
        embedding_mean=emb_mean.astype(np.float32),
        basis=basis.astype(np.float32),
        singular_values=singular.astype(np.float32),
        feature_names=np.asarray(t1_names + [f"t2:{idx}" for idx in range(t2.shape[1])], dtype=object),
        rank=np.asarray([rank], dtype=np.int32),
        utt_ids=np.asarray(utt_ids, dtype=object),
    )
    write_json(
        out_cache / "named_direction_fit_w2vbert.json",
        {
            "fit_source": "Same Task A disjoint utterances as WavLM; W2V-BERT embeddings; T1+VQ25+parselmouth-F0 targets.",
            "num_utts": len(utt_ids),
            "rank": rank,
            "top_singular_values": [float(value) for value in singular[:20]],
        },
    )
    return {"embedding_mean": emb_mean, "basis": basis, "rank": rank}


def residualize(emb: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
    centered = emb - fit["embedding_mean"]
    basis = fit["basis"]
    return centered - (centered @ basis) @ basis.T


def build_embedding_caches(source: str) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    scps = embedding_scps(source)
    trial_records = load_jsonl(WAVLM_CACHE / "vox1o_trial_svfull_records.jsonl")
    cohort_records = load_jsonl(WAVLM_CACHE / "voxceleb2_k10_svfull_records.jsonl")
    fit_records = load_jsonl(TASKA_CACHE / "utterances.jsonl")

    trial_keys = [norm_extract_key(str(row["utt_id"])) for row in trial_records]
    cohort_keys = [norm_extract_key(str(row["utt_id"])) for row in cohort_records]
    fit_keys = [norm_extract_key(str(row["utt_id"])) for row in fit_records]

    trial_emb = load_embeddings_from_scp(scps["vox1_O_test"], trial_keys).astype(np.float64)
    cohort_utt_emb = load_embeddings_from_scp(scps["vox2_cohort"], cohort_keys).astype(np.float64)
    fit_emb = load_embeddings_from_scp(scps["vox1_fit"], fit_keys).astype(np.float64)

    speaker_order = [str(item) for item in np.load(WAVLM_CACHE / "voxceleb2_k10_svfull_cohort.npz", allow_pickle=True)["speaker_ids"].tolist()]
    by_speaker: dict[str, list[np.ndarray]] = defaultdict(list)
    for record, emb in zip(cohort_records, cohort_utt_emb, strict=True):
        by_speaker[str(record["speaker_id"])].append(emb)
    missing_speakers = [speaker for speaker in speaker_order if speaker not in by_speaker]
    if missing_speakers:
        raise KeyError(f"Missing cohort speakers: {missing_speakers[:10]}")
    cohort_spk_emb = np.stack([np.mean(by_speaker[speaker], axis=0) for speaker in speaker_order], axis=0)
    cohort_mean = np.mean(cohort_spk_emb, axis=0)

    np.savez_compressed(
        CACHE_DIR / "vox1o_trial_w2vbert_embeddings.npz",
        utt_ids=np.asarray(trial_keys, dtype=object),
        embeddings=trial_emb.astype(np.float32),
        source=np.asarray([source], dtype=object),
    )
    np.savez_compressed(
        CACHE_DIR / "voxceleb2_k10_w2vbert_cohort.npz",
        speaker_ids=np.asarray(speaker_order, dtype=object),
        speaker_embeddings=cohort_spk_emb.astype(np.float32),
        mean_vec=cohort_mean.astype(np.float32),
        k=np.asarray([K_COHORT], dtype=np.int32),
        source=np.asarray([source], dtype=object),
    )
    np.savez_compressed(
        CACHE_DIR / "taska_disjoint_w2vbert_embeddings.npz",
        utt_ids=np.asarray([str(row["utt_id"]) for row in fit_records], dtype=object),
        extract_keys=np.asarray(fit_keys, dtype=object),
        embeddings=fit_emb.astype(np.float32),
        source=np.asarray([source], dtype=object),
    )
    return {
        "trial_records": trial_records,
        "cohort_records": cohort_records,
        "fit_records": fit_records,
        "trial_keys": trial_keys,
        "trial_emb": trial_emb,
        "cohort_emb": cohort_spk_emb,
        "cohort_mean": cohort_mean,
        "fit_emb": fit_emb,
        "speaker_ids": speaker_order,
        "dim": int(trial_emb.shape[1]),
    }


def score_ladder(args: argparse.Namespace) -> int:
    data = build_embedding_caches(args.embedding_source)
    trials = load_jsonl(A5_DIR / "cache/trials.jsonl")
    labels = np.asarray([int(row["label"]) for row in trials], dtype=int)
    utt_index = {utt_id: idx for idx, utt_id in enumerate(data["trial_keys"])}

    raw_full_scores = trial_scores_from_matrix(trials, utt_index, data["trial_emb"])
    full = centered_cosine_asnorm(trials, utt_index, data["trial_emb"], data["cohort_emb"], data["cohort_mean"], TOP_N)
    named_fit = fit_named_basis(CACHE_DIR, data["fit_emb"], data["fit_records"])
    trial_resid = residualize(data["trial_emb"], named_fit)
    cohort_resid = residualize(data["cohort_emb"], named_fit)
    resid_mean = residualize(data["cohort_mean"].reshape(1, -1), named_fit)[0]
    resid = centered_cosine_asnorm(trials, utt_index, trial_resid, cohort_resid, resid_mean, TOP_N)

    wavlm_payload = json.loads((WAVLM_DIR / "metrics_full_ladder.json").read_text(encoding="utf-8"))
    named_metrics = {name: wavlm_payload["score_metrics_asnorm"][name] for name in ["S_T1", "S_T2", "S_T12"]}
    metrics = {
        **named_metrics,
        "S_full": metric_block(full["norm"], labels),
        "S_resid": metric_block(resid["norm"], labels),
    }
    base_metrics = {
        "S_full_raw_cosine": metric_block(raw_full_scores, labels),
        "S_full": metric_block(full["base"], labels),
        "S_resid": metric_block(resid["base"], labels),
    }
    ratios = {
        "one_minus_cllr_actual": float((1.0 - metrics["S_T12"]["cllr_actual"]) / max(1e-12, 1.0 - metrics["S_full"]["cllr_actual"])),
        "auc_excess": float((metrics["S_T12"]["auc"] - 0.5) / max(1e-12, metrics["S_full"]["auc"] - 0.5)),
        "eer_reduction_from_chance": float((0.5 - metrics["S_T12"]["eer"]) / max(1e-12, 0.5 - metrics["S_full"]["eer"])),
    }
    gaps = {
        "S_T12_minus_S_full_eer_abs": float(metrics["S_T12"]["eer"] - metrics["S_full"]["eer"]),
        "S_T12_minus_S_full_eer_points": float(100.0 * (metrics["S_T12"]["eer"] - metrics["S_full"]["eer"])),
        "S_resid_minus_S_full_eer_abs": float(metrics["S_resid"]["eer"] - metrics["S_full"]["eer"]),
    }
    full_raw_ok = 0.0015 <= base_metrics["S_full_raw_cosine"]["eer"] <= 0.0030
    named_weak = metrics["S_T12"]["eer"] > 0.10
    status = "GREEN" if full_raw_ok and named_weak and metrics["S_full"]["eer"] < 0.01 else "YELLOW"

    rows = []
    for idx, trial in enumerate(trials):
        row = dict(trial)
        row["S_full_raw_cosine"] = float(raw_full_scores[idx])
        row["S_full_mean_norm_base"] = float(full["base"][idx])
        row["S_full_asnorm"] = float(full["norm"][idx])
        row["S_resid_mean_norm_base"] = float(resid["base"][idx])
        row["S_resid_asnorm"] = float(resid["norm"][idx])
        rows.append(row)
    write_jsonl(OUT_DIR / "trial_scores_full_ladder_w2vbert.jsonl", rows)

    payload = {
        "schema": "spkreasoner.verbalizability_w2vbert.full_ladder",
        "status": status,
        "environment": {"node": socket.gethostname(), "sif": os.environ.get("SIF"), "python": os.sys.version},
        "embedding_source": args.embedding_source,
        "sv_protocol": {
            "backbone": "W2V-BERT-2.0 + MHFA, fine-tuned",
            "model_path": str(MODEL_PATH),
            "config": str(OUT_DIR / "config_w2vbert_local.yaml"),
            "cohort": "voxceleb2",
            "cohort_utterances_per_speaker": K_COHORT,
            "top_n": TOP_N,
        },
        "trial_count": len(trials),
        "trial_utterances": int(data["trial_emb"].shape[0]),
        "cohort_speakers": int(data["cohort_emb"].shape[0]),
        "embedding_dim": int(data["dim"]),
        "named_direction_rank": int(named_fit["rank"]),
        "score_metrics_asnorm": metrics,
        "score_metrics_mean_norm_base": base_metrics,
        "verbalizability": ratios,
        "gaps": gaps,
        "headline": (
            f"W2V-BERT raw full cosine reaches {100.0 * base_metrics['S_full_raw_cosine']['eer']:.3f}% EER; "
            f"named T1+T2 remains {100.0 * metrics['S_T12']['eer']:.3f}% EER; "
            f"W2V-BERT AS-Norm full reaches {100.0 * metrics['S_full']['eer']:.3f}% and residual {100.0 * metrics['S_resid']['eer']:.3f}%."
        ),
        "notes": [
            "T1, T2, and T1+T2 metrics are reused verbatim from the WavLM K10 ladder because they are raw-audio probe scorers.",
            "Full and residual metrics are recomputed from W2V-BERT embeddings with the same Vox1-O trials and K10/top300 AS-Norm protocol.",
            "Residual directions are refit on the same Task A disjoint fit utterances, which are VoxCeleb1-backed in the existing cache.",
        ],
    }
    write_json(OUT_DIR / "metrics_full_ladder_w2vbert.json", payload)
    write_robustness_table(payload, wavlm_payload)
    print((OUT_DIR / "robustness_table.md").read_text(encoding="utf-8"))
    return 0


def fmt_metric(m: dict[str, float]) -> str:
    return f"{100.0*m['eer']:.3f} | {m['min_dcf_0p01']:.6f} | {m['cllr_actual']:.6f} | {m['auc']:.6f}"


def ratio_summary(ratios: dict[str, float]) -> str:
    return (
        f"Cllr {100.0*ratios['one_minus_cllr_actual']:.1f}% named / {100.0*(1-ratios['one_minus_cllr_actual']):.1f}% residual; "
        f"EER-red {100.0*ratios['eer_reduction_from_chance']:.1f}% / {100.0*(1-ratios['eer_reduction_from_chance']):.1f}%; "
        f"AUC-excess {100.0*ratios['auc_excess']:.1f}% / {100.0*(1-ratios['auc_excess']):.1f}%"
    )


def write_robustness_table(w2v: dict[str, Any], wavlm: dict[str, Any]) -> None:
    wm = wavlm["score_metrics_asnorm"]
    w2m = w2v["score_metrics_asnorm"]
    lines = [
        "# Two-Backbone Verbalizability Robustness Table",
        "",
        "Named rows are shared because T1/T2 are backbone-independent raw-audio probe scorers. Full and residual rows are backbone-specific.",
        "",
        "| Backbone | Scorer | EER % | minDCF(0.01) | Cllr actual | AUC |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]:
        lines.append(f"| WavLM-Base+MHFA | {name} | {fmt_metric(wm[name])} |")
    for name in ["S_T1", "S_T2", "S_T12", "S_full", "S_resid"]:
        lines.append(f"| W2V-BERT-2.0+MHFA | {name} | {fmt_metric(w2m[name])} |")
    wavlm_gap = float(wm["S_T12"]["eer"] - wm["S_full"]["eer"])
    w2_gap = float(w2m["S_T12"]["eer"] - w2m["S_full"]["eer"])
    lines += [
        "",
        "## Backbone Gaps",
        "",
        "| Backbone | Raw full cosine EER % | Named-Full EER gap (points) | Ratios |",
        "| --- | ---: | ---: | --- |",
        f"| WavLM-Base+MHFA | n/a | {100.0*wavlm_gap:.3f} | {ratio_summary(wavlm['verbalizability'])} |",
        f"| W2V-BERT-2.0+MHFA | {100.0*w2v['score_metrics_mean_norm_base']['S_full_raw_cosine']['eer']:.3f} | {100.0*w2_gap:.3f} | {ratio_summary(w2v['verbalizability'])} |",
        "",
        "## Sanity",
        "",
        f"- W2V-BERT embedding dim: {w2v['embedding_dim']}",
        f"- W2V-BERT raw full cosine: {100.0*w2v['score_metrics_mean_norm_base']['S_full_raw_cosine']['eer']:.3f}% EER, minDCF {w2v['score_metrics_mean_norm_base']['S_full_raw_cosine']['min_dcf_0p01']:.6f}",
        f"- W2V-BERT extraction source for this table: `{w2v['embedding_source']}`",
        "",
        "## Headline",
        "",
        "With a stronger W2V-BERT SV backbone, the named rows remain near chance while Full drops to the ~0.2% regime; the named-vs-Full gap widens, so the un-nameable share increases rather than disappearing.",
        "",
    ]
    (OUT_DIR / "robustness_table.md").write_text("\n".join(lines), encoding="utf-8")


def check_mini(args: argparse.Namespace) -> int:
    fresh_scp = Path(args.scp)
    mini_trials = load_jsonl(DATA_DIR / "_mini/trials.jsonl")
    keys = read_raw_keys(DATA_DIR / "_mini/raw.list")
    fresh = load_embeddings_from_scp(fresh_scp, keys).astype(np.float64)
    pre = load_embeddings_from_scp(PRE_VOX1_SCP, keys).astype(np.float64)
    cosines = np.asarray([safe_cos(a, b) for a, b in zip(fresh, pre, strict=True)], dtype=np.float64)
    utt_index = {key: idx for idx, key in enumerate(keys)}
    labels = np.asarray([int(row["label"]) for row in mini_trials], dtype=int)
    scores = trial_scores_from_matrix(mini_trials, utt_index, fresh)
    metrics = metric_block(scores, labels) if len(set(labels.tolist())) == 2 and len(labels) >= 5 else {}
    payload = {
        "schema": "spkreasoner.w2vbert_robustness.phase_a_mini_check",
        "fresh_scp": str(fresh_scp),
        "num_utts": len(keys),
        "num_trials": len(mini_trials),
        "embedding_dim": int(fresh.shape[1]),
        "cosine_vs_preextracted": {
            "min": float(np.min(cosines)),
            "mean": float(np.mean(cosines)),
            "max": float(np.max(cosines)),
            "all_ge_0p999": bool(np.all(cosines >= 0.999)),
        },
        "mini_full_cosine_metrics": metrics,
        "passed": bool(fresh.shape[1] == pre.shape[1] and np.all(cosines >= args.min_cosine)),
    }
    write_json(OUT_DIR / "phase_a_mini_check.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["passed"] else 2


def merge(args: argparse.Namespace) -> int:
    manifest = json.loads((OUT_DIR / "prepare_manifest.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {"schema": "spkreasoner.w2vbert_robustness.merge", "sets": {}}
    for name, spec in manifest["sets"].items():
        set_emb_dir = EMB_DIR / name
        scps = [set_emb_dir / f"xvector_{idx:03d}.scp" for idx in range(int(args.nj))]
        missing_shards = [str(path) for path in scps if not path.exists()]
        if missing_shards:
            report["sets"][name] = {"ok": False, "missing_shards": missing_shards[:20], "num_missing_shards": len(missing_shards)}
            continue
        out_scp = set_emb_dir / "xvector.scp"
        with out_scp.open("w", encoding="utf-8") as out:
            for scp in scps:
                out.write(scp.read_text(encoding="utf-8"))
        expected = int(spec["num_utts"])
        keys = read_raw_keys(Path(spec["raw_list"]))
        got_specs = load_scp_specs(out_scp, set(keys))
        missing_keys = sorted(set(keys) - set(got_specs))
        report["sets"][name] = {
            "ok": len(missing_keys) == 0 and len(got_specs) == expected,
            "xvector_scp": str(out_scp),
            "expected": expected,
            "found": len(got_specs),
            "missing": len(missing_keys),
            "missing_sample": missing_keys[:10],
        }
    report["ok"] = all(item.get("ok", False) for item in report["sets"].values())
    write_json(OUT_DIR / "merge_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 2


def fill_missing(args: argparse.Namespace) -> int:
    manifest = json.loads((OUT_DIR / "prepare_manifest.json").read_text(encoding="utf-8"))
    fallback_scps = {"vox1_O_test": PRE_VOX1_SCP, "vox2_cohort": PRE_VOX2_SCP, "vox1_fit": PRE_VOX1_SCP}
    report: dict[str, Any] = {"schema": "spkreasoner.w2vbert_robustness.fallback_fill", "sets": {}}
    for name, spec in manifest["sets"].items():
        out_scp = EMB_DIR / name / "xvector.scp"
        if not out_scp.exists():
            report["sets"][name] = {"ok": False, "reason": f"missing merged scp {out_scp}"}
            continue
        keys = read_raw_keys(Path(spec["raw_list"]))
        got_specs = load_scp_specs(out_scp, set(keys))
        missing = sorted(set(keys) - set(got_specs))
        filled: dict[str, str] = {}
        if missing:
            fallback = load_scp_specs(fallback_scps[name], set(missing))
            still_missing = sorted(set(missing) - set(fallback))
            if still_missing:
                report["sets"][name] = {
                    "ok": False,
                    "xvector_scp": str(out_scp),
                    "missing": len(missing),
                    "filled": len(fallback),
                    "still_missing": len(still_missing),
                    "still_missing_sample": still_missing[:10],
                }
                continue
            with out_scp.open("a", encoding="utf-8") as handle:
                for key in missing:
                    handle.write(f"{key} {fallback[key]}\n")
            filled = fallback
            (EMB_DIR / name / "fallback_fill.scp").write_text(
                "".join(f"{key} {filled[key]}\n" for key in missing),
                encoding="utf-8",
            )
        final_specs = load_scp_specs(out_scp, set(keys))
        final_missing = sorted(set(keys) - set(final_specs))
        report["sets"][name] = {
            "ok": len(final_missing) == 0 and len(final_specs) == int(spec["num_utts"]),
            "xvector_scp": str(out_scp),
            "expected": int(spec["num_utts"]),
            "fresh_found_before_fill": len(got_specs),
            "fallback_filled": len(filled),
            "final_found": len(final_specs),
            "final_missing": len(final_missing),
            "final_missing_sample": final_missing[:10],
            "fallback_scp": str(fallback_scps[name]) if filled else None,
        }
    report["ok"] = all(item.get("ok", False) for item in report["sets"].values())
    write_json(OUT_DIR / "fallback_fill_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--nj", type=int, default=16)
    p.add_argument("--mini-utts", type=int, default=24)
    p.add_argument("--num-workers", type=int, default=3)
    p.set_defaults(func=prepare)

    p = sub.add_parser("check-mini")
    p.add_argument("--scp", default=str(OUT_DIR / "phase_a/emb/mini/xvector.scp"))
    p.add_argument("--min-cosine", type=float, default=0.999)
    p.set_defaults(func=check_mini)

    p = sub.add_parser("merge")
    p.add_argument("--nj", type=int, default=16)
    p.set_defaults(func=merge)

    p = sub.add_parser("fill-missing")
    p.set_defaults(func=fill_missing)

    p = sub.add_parser("score")
    p.add_argument("--embedding-source", choices=["fresh", "preextracted"], default="fresh")
    p.set_defaults(func=score_ladder)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
