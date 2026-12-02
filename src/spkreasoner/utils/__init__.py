"""Layer-0 WeSpeaker-style utilities: atomic I/O, paths, calibration, score normalization, and metrics.

Strict layering invariant: `spkreasoner.utils` depends ONLY on Layer-0 primitives (`io`, `paths`,
`core.*`) and never imports from `system2`, `encoder_probe`, `models`, `bin`, `examples`, or `tools`.
"""
from __future__ import annotations

from spkreasoner.core.calibration import CalibrationBundle, LogisticHead, fit_bundle, fit_logistic_head
from spkreasoner.core.metrics import (
    cllr_from_loglr,
    eer,
    eer_nearest_point,
    json_float_dict,
    metric_block,
    min_cllr_from_scores,
    min_cllr_pav,
    min_dcf,
    pav_isotonic_loglr,
    summarize_by_mask,
)
from spkreasoner.core.residual import fit_named_subspace, residualize
from spkreasoner.core.scores import asnorm_pair_scores, row_cosine, safe_l2_normalize, topn_side_stats
from spkreasoner.core.traits import t1_score, t1_score_v2, trait_card
from spkreasoner.io import atomic_torch_save, iter_jsonl, load_jsonl, safe_torch_load, write_json, write_jsonl
from spkreasoner.paths import load_paths

__all__ = [
    "CalibrationBundle",
    "LogisticHead",
    "asnorm_pair_scores",
    "atomic_torch_save",
    "cllr_from_loglr",
    "eer",
    "eer_nearest_point",
    "fit_bundle",
    "fit_logistic_head",
    "fit_named_subspace",
    "iter_jsonl",
    "json_float_dict",
    "load_jsonl",
    "load_paths",
    "metric_block",
    "min_cllr_from_scores",
    "min_cllr_pav",
    "min_dcf",
    "pav_isotonic_loglr",
    "residualize",
    "row_cosine",
    "safe_l2_normalize",
    "safe_torch_load",
    "summarize_by_mask",
    "t1_score",
    "t1_score_v2",
    "topn_side_stats",
    "trait_card",
    "write_json",
    "write_jsonl",
]
