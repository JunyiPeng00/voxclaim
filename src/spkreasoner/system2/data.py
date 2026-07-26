from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .core import TIERS

DEFAULT_MAIN_REPO = Path(os.environ.get("SPKREASONER_MAIN_REPO", "/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner"))
DEFAULT_OUT_DIR = Path("outputs/system2")
SEED = 606060
TOP_N = 300
TRAITS = ("gender", "age_range", "accent", "pitch_level")
AGE_ORDER = {"18-25": 0, "25-35": 1, "35-45": 2, "45-60": 3, "60+": 4}
PITCH_ORDER = {"very_low": 0, "low": 1, "mid": 2, "high": 3, "very_high": 4}
T1_WEIGHTS = np.asarray([1.2, 1.0, 1.2, 0.8], dtype=np.float32)
LTF_STATS = ("mean_hz", "std_hz", "median_hz", "p10_hz", "p90_hz", "iqr_hz")
LTF_KEYS = [f"ltf_f{formant}_{stat}" for formant in range(1, 5) for stat in LTF_STATS]


@dataclass(frozen=True)
class SubstratePaths:
    main_repo: Path = DEFAULT_MAIN_REPO

    @property
    def outputs(self) -> Path:
        return self.main_repo / "outputs"

    @property
    def a5(self) -> Path:
        return self.outputs / "verbalizability_vox1o"

    @property
    def k10(self) -> Path:
        return self.outputs / "verbalizability_vox1o_asnorm_k10_sv"

    @property
    def pitchfix(self) -> Path:
        return self.outputs / "verbalizability_vox1o_pitchfix"

    @property
    def ltf_ltas(self) -> Path:
        return self.outputs / "verbalizability_vox1o_ltf_ltas"


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def require_files(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing required System 2 substrate files: {missing}")


def load_t1(path: Path) -> dict[str, dict[str, str]]:
    return {str(row["utt_id"]): {key: str(value) for key, value in row["traits"].items()} for row in iter_jsonl(path)}


def trait_card(traits: dict[str, str]) -> dict[str, Any]:
    return {"traits": {name: {"value": str(traits.get(name, ""))} for name in TRAITS}}


def _trait(card: dict[str, Any], key: str) -> str:
    value = (card.get("traits") or {}).get(key)
    if isinstance(value, dict):
        value = value.get("value")
    return str(value or "")


def t1_score(left: dict[str, Any], right: dict[str, Any]) -> float:
    gender = 1.0 if _trait(left, "gender") == _trait(right, "gender") else 0.0
    accent = 1.0 if _trait(left, "accent") == _trait(right, "accent") else 0.0
    age_a = AGE_ORDER.get(_trait(left, "age_range"))
    age_b = AGE_ORDER.get(_trait(right, "age_range"))
    age = 1.0 - min(abs(age_a - age_b), 5) / 5.0 if age_a is not None and age_b is not None else float(_trait(left, "age_range") == _trait(right, "age_range"))
    pitch_a = PITCH_ORDER.get(_trait(left, "pitch_level"))
    pitch_b = PITCH_ORDER.get(_trait(right, "pitch_level"))
    pitch = 1.0 - min(abs(pitch_a - pitch_b), 4) / 4.0 if pitch_a is not None and pitch_b is not None else float(_trait(left, "pitch_level") == _trait(right, "pitch_level"))
    values = np.asarray([gender, age, accent, pitch], dtype=np.float32)
    return float(np.dot(T1_WEIGHTS, values) / T1_WEIGHTS.sum())


def load_vq_rows(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    rows: dict[str, np.ndarray] = {}
    labels: list[str] | None = None
    for row in iter_jsonl(path):
        if labels is None:
            labels = [str(item) for item in row["labels"]]
        rows[str(row["utt_id"])] = np.asarray(row["values"], dtype=np.float32)
    if labels is None:
        raise ValueError(f"no VQ rows in {path}")
    return rows, labels


def load_feature_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["utt_id"]): row for row in iter_jsonl(path)}


def raw_vq_f0_matrix(utt_ids: list[str], vq_by_utt: dict[str, np.ndarray], f0_by_utt: dict[str, dict[str, Any]], fill: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    f0_keys = (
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
    )
    vq = np.stack([vq_by_utt[utt_id] for utt_id in utt_ids], axis=0).astype(np.float32)
    f0 = np.full((len(utt_ids), len(f0_keys)), np.nan, dtype=np.float32)
    for row_idx, utt_id in enumerate(utt_ids):
        feats = f0_by_utt[utt_id]
        for col_idx, key in enumerate(f0_keys):
            value = feats.get(key)
            try:
                value_f = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value_f):
                f0[row_idx, col_idx] = value_f
    if fill is None:
        fill = np.nanmedian(f0, axis=0).astype(np.float32)
        fill = np.where(np.isfinite(fill), fill, 0.0).astype(np.float32)
    missing = np.where(~np.isfinite(f0))
    if missing[0].size:
        f0[missing] = np.take(fill, missing[1])
    return np.concatenate([vq, f0], axis=1).astype(np.float32), fill


def raw_ltf_matrix(rows_by_utt: dict[str, dict[str, Any]], utt_ids: list[str], fill: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    mat = np.full((len(utt_ids), len(LTF_KEYS)), np.nan, dtype=np.float32)
    for row_idx, utt_id in enumerate(utt_ids):
        row = rows_by_utt.get(utt_id) or {}
        feats = row.get("features") or {}
        for col_idx, key in enumerate(LTF_KEYS):
            try:
                value = float(feats.get(key))
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                mat[row_idx, col_idx] = value
    if fill is None:
        fill = np.nanmedian(mat, axis=0).astype(np.float32)
        fill = np.where(np.isfinite(fill), fill, 0.0).astype(np.float32)
    missing = np.where(~np.isfinite(mat))
    if missing[0].size:
        mat[missing] = np.take(fill, missing[1])
    return mat.astype(np.float32), fill


def safe_l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = matrix.astype(np.float32, copy=False)
    denom = np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    return (matrix / denom).astype(np.float32)


def row_cosine(normed: np.ndarray, left_idx: np.ndarray, right_idx: np.ndarray) -> np.ndarray:
    return np.sum(normed[left_idx] * normed[right_idx], axis=1).astype(np.float32)


def topn_side_stats(normed: np.ndarray, cohort_normed: np.ndarray, top_n: int = TOP_N, chunk_size: int = 1024, label: str = "side") -> tuple[np.ndarray, np.ndarray]:
    means = np.empty(normed.shape[0], dtype=np.float32)
    stds = np.empty(normed.shape[0], dtype=np.float32)
    k = min(int(top_n), cohort_normed.shape[0])
    kth = cohort_normed.shape[0] - k
    for start in range(0, normed.shape[0], chunk_size):
        end = min(start + chunk_size, normed.shape[0])
        scores = normed[start:end] @ cohort_normed.T
        top = np.partition(scores, kth=kth, axis=1)[:, -k:]
        means[start:end] = top.mean(axis=1)
        stds[start:end] = np.maximum(top.std(axis=1), 1e-6)
        if end == normed.shape[0] or end % (chunk_size * 10) == 0:
            print(f"[system2] {label} side stats {end}/{normed.shape[0]}", flush=True)
    return means, stds


def asnorm_pair_scores(base: np.ndarray, left_idx: np.ndarray, right_idx: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    return (0.5 * ((base - means[left_idx]) / stds[left_idx] + (base - means[right_idx]) / stds[right_idx])).astype(np.float32)


def read_memmap_embeddings(json_path: Path) -> np.memmap:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    dat = Path(meta["dat"])
    if not dat.is_absolute():
        dat = json_path.parent / dat.name
    return np.memmap(dat, mode="r", dtype=np.float32, shape=(int(meta["num_records"]), int(meta["dim"])))


def load_vox1_scores(paths: SubstratePaths) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    score_path = paths.ltf_ltas / "trial_scores_full_ladder.jsonl"
    require_files([score_path, paths.pitchfix / "cache/t1.jsonl"])
    rows = load_jsonl(score_path)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
    scores = {
        "T1": np.asarray([float(row["S_T1_asnorm"]) for row in rows], dtype=np.float64),
        "T2": np.asarray([float(row["S_T2_plus_LTF_asnorm"]) for row in rows], dtype=np.float64),
        "T3": np.asarray([float(row["S_full_asnorm"]) for row in rows], dtype=np.float64),
    }
    aux = {
        "T2_no_ltf": np.asarray([float(row["S_T2_asnorm"]) for row in rows], dtype=np.float64),
        "T3_residual": np.asarray([float(row["S_resid_asnorm"]) for row in rows], dtype=np.float64),
    }
    return rows, labels, scores, aux


def speaker_from_utt(utt_id: str) -> str:
    return "/".join(str(utt_id).split("/")[:1])
