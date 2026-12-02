"""Layer-1 WeSpeaker-style acoustic/verbalizable feature & residual decomposition namespace.

Shared cleanly across ICASSP v1 reproduction recipes and CSL 2.0 journal recipes:
- T1 categorical voice traits (`trait_card`, `t1_score`, `t1_score_v2`)
- T3 orthogonal residual subspace (`fit_named_subspace`, `residualize`)
- Adaptive cohort normalization & cosine scoring (`safe_l2_normalize`, `topn_side_stats`, `asnorm_pair_scores`)
"""
from __future__ import annotations

from spkreasoner.core.residual import fit_named_subspace, residualize
from spkreasoner.core.scores import asnorm_pair_scores, row_cosine, safe_l2_normalize, topn_side_stats
from spkreasoner.core.traits import AGE_ORDER, AGE_ORDER_V2, PITCH_ORDER, TRAITS, t1_score, t1_score_v2, trait_card

__all__ = [
    "AGE_ORDER",
    "AGE_ORDER_V2",
    "PITCH_ORDER",
    "TRAITS",
    "asnorm_pair_scores",
    "fit_named_subspace",
    "residualize",
    "row_cosine",
    "safe_l2_normalize",
    "t1_score",
    "t1_score_v2",
    "topn_side_stats",
    "trait_card",
]
