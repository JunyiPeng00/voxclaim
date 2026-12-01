from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from spkreasoner.core.scores import asnorm_pair_scores, row_cosine, safe_l2_normalize, topn_side_stats
from spkreasoner.core.traits import (
    AGE_ORDER,
    AGE_ORDER_V2,
    PITCH_ORDER,
    T1_WEIGHTS,
    TRAITS,
    extract_trait as _trait,
    t1_score,
    t1_score_v2,
    trait_card,
)
from spkreasoner.io import iter_jsonl, load_jsonl, write_json, write_jsonl

from .core import TIERS

DEFAULT_MAIN_REPO = Path(os.environ.get("SPKREASONER_MAIN_REPO", "/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner"))
DEFAULT_OUT_DIR = Path("outputs/system2")
SEED = 606060
TOP_N = 300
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


def require_files(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing required System 2 substrate files: {missing}")


def load_t1(path: Path) -> dict[str, dict[str, str]]:
    return {str(row["utt_id"]): {key: str(value) for key, value in row["traits"].items()} for row in iter_jsonl(path)}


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


def read_memmap_embeddings(json_path: Path) -> np.memmap:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    dat = Path(meta["dat"])
    if not dat.is_absolute():
        rel_candidate = json_path.parent / dat
        dat = rel_candidate if rel_candidate.exists() else (json_path.parent / dat.name)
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
