"""Pure, dependency-light core mathematical and domain primitives for spkreasoner."""
from __future__ import annotations

from .metrics import (
    cllr_from_loglr,
    eer,
    json_float_dict,
    metric_block,
    min_cllr_from_scores,
    min_cllr_pav,
    min_dcf,
    pav_isotonic_loglr,
    summarize_by_mask,
)
from .residual import fit_named_subspace, residualize
from .scores import asnorm_pair_scores, row_cosine, safe_l2_normalize, topn_side_stats
from .traits import (
    AGE_ORDER,
    AGE_ORDER_V2,
    PITCH_ORDER,
    T1_WEIGHTS,
    TRAITS,
    t1_score,
    t1_score_v2,
    trait_card,
)

__all__ = [
    "AGE_ORDER",
    "AGE_ORDER_V2",
    "PITCH_ORDER",
    "T1_WEIGHTS",
    "TRAITS",
    "asnorm_pair_scores",
    "cllr_from_loglr",
    "eer",
    "fit_named_subspace",
    "json_float_dict",
    "metric_block",
    "min_cllr_from_scores",
    "min_cllr_pav",
    "min_dcf",
    "pav_isotonic_loglr",
    "residualize",
    "row_cosine",
    "safe_l2_normalize",
    "summarize_by_mask",
    "t1_score",
    "t1_score_v2",
    "topn_side_stats",
    "trait_card",
]
