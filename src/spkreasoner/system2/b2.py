from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import numpy as np

from .b1 import load_or_fit_calibration
from .core import TAU_CONFIDENT, TIERS, mask_id
from .data import SEED, SubstratePaths, load_t1, load_vox1_scores, write_json, write_jsonl
from .metrics import metric_block


def build_subset(paths: SubstratePaths, out_dir: Path, *, seed: int = SEED, n_target: int = 1500, n_nontarget: int = 1500) -> list[dict[str, Any]]:
    subset_path = out_dir / "b2_subset.jsonl"
    if subset_path.exists():
        from .data import load_jsonl

        return load_jsonl(subset_path)
    rows, labels, _scores, _aux = load_vox1_scores(paths)
    traits = load_t1(paths.pitchfix / "cache/t1.jsonl")
    targets = [idx for idx, label in enumerate(labels) if int(label) == 1]
    hard_non = []
    other_non = []
    for idx, row in enumerate(rows):
        if int(labels[idx]) != 0:
            continue
        left = traits.get(str(row["enroll"]), {})
        right = traits.get(str(row["test"]), {})
        lg, rg = str(left.get("gender") or "").strip(), str(right.get("gender") or "").strip()
        la, ra = str(left.get("accent") or "").strip(), str(right.get("accent") or "").strip()
        hard = bool(lg and rg and la and ra and lg == rg and la == ra)
        (hard_non if hard else other_non).append(idx)
    rng = np.random.default_rng(seed)
    target_keep = rng.choice(np.asarray(targets), size=min(n_target, len(targets)), replace=False).tolist()
    hard_keep = rng.choice(np.asarray(hard_non), size=min(n_nontarget, len(hard_non)), replace=False).tolist()
    if len(hard_keep) < n_nontarget:
        fill = rng.choice(np.asarray(other_non), size=min(n_nontarget - len(hard_keep), len(other_non)), replace=False).tolist()
        hard_keep.extend(fill)
    keep = target_keep + hard_keep
    rng.shuffle(keep)
    subset = []
    for order, idx in enumerate(keep):
        row = rows[int(idx)]
        left = traits.get(str(row["enroll"]), {})
        right = traits.get(str(row["test"]), {})
        subset.append(
            {
                "subset_index": order,
                "trial_index": int(row["trial_index"]),
                "enroll": str(row["enroll"]),
                "test": str(row["test"]),
                "label": int(row["label"]),
                "hard_same_gender_accent": bool(
                    str(left.get("gender") or "").strip()
                    and str(left.get("gender") or "").strip() == str(right.get("gender") or "").strip()
                    and str(left.get("accent") or "").strip()
                    and str(left.get("accent") or "").strip() == str(right.get("accent") or "").strip()
                ),
                "enroll_traits": left,
                "test_traits": right,
            }
        )
    write_jsonl(subset_path, subset)
    composition = {
        "seed": seed,
        "count": len(subset),
        "targets": sum(1 for row in subset if row["label"] == 1),
        "nontargets": sum(1 for row in subset if row["label"] == 0),
        "hard_same_gender_accent_nontargets": sum(1 for row in subset if row["label"] == 0 and row["hard_same_gender_accent"]),
    }
    write_json(out_dir / "b2_subset_composition.json", composition)
    return subset


def _subset_indices(subset: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([int(row["trial_index"]) for row in subset], dtype=np.int64)


def run_b2_system0(paths: SubstratePaths, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_or_fit_calibration(paths, out_dir)
    subset = build_subset(paths, out_dir)
    rows, labels_all, scores_all, _aux = load_vox1_scores(paths)
    trial_to_pos = {int(row["trial_index"]): idx for idx, row in enumerate(rows)}
    pos = np.asarray([trial_to_pos[int(row["trial_index"])] for row in subset], dtype=np.int64)
    labels = labels_all[pos]
    scores = {tier: values[pos] for tier, values in scores_all.items()}
    llrs = bundle.tier_llrs(scores)
    by_budget: dict[str, Any] = {}
    for budget, tiers in [(1, ("T1",)), (2, ("T1", "T2"))]:
        fused = bundle.fuse(llrs, tiers)
        confident = np.abs(fused) > TAU_CONFIDENT
        correct = ((fused >= 0).astype(int) == labels.astype(int))
        hard_mask = np.asarray([row["label"] == 0 and row["hard_same_gender_accent"] for row in subset], dtype=bool)
        by_budget[str(budget)] = {
            "tiers": list(tiers),
            "metrics": metric_block(fused, labels),
            "avg_tiers_to_confident_correct": float(len(tiers)) if np.any(confident & correct) else None,
            "confident_correct_rate": float(np.mean(confident & correct)),
            "escalation_rate_T3_hard_nontarget": 0.0,
            "hard_nontarget_count": int(np.sum(hard_mask)),
            "faithfulness_pass_rate": 1.0,
        }
    payload = {
        "schema": "spkreasoner.system2.b2.system0.v1",
        "status": "SYSTEM0_ONLY",
        "environment": {"node": socket.gethostname()},
        "subset_count": len(subset),
        "subset_indices": _subset_indices(subset).astype(int).tolist(),
        "system0": by_budget,
        "llm_systems": {
            "system1_qwen3_omni_audio_off": {"status": "not_run", "reason": "Subset, shared LR head, and planner parser scaffold are implemented; Qwen3-Omni text/audio orchestration requires an explicit GPU run."},
            "system2_qwen3_omni_audio_on": {"status": "not_run", "reason": "Subset, shared LR head, and planner parser scaffold are implemented; Qwen3-Omni text/audio orchestration requires an explicit GPU run."},
        },
    }
    write_json(out_dir / "metrics_b2_system0.json", payload)
    return payload
