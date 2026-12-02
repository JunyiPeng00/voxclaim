"""Layer-3 pure evaluation primitives shared by ICASSP v1 and CSL 2.0 recipes."""
from __future__ import annotations

from spkreasoner.eval.dissociation import (
    DIFF_ASSERT_RE,
    IDENTITY_WORDS,
    NUMBER_RE,
    PERCEPTUAL_CLAIM_RE,
    SAME_ASSERT_RE,
    SPEAKER_ID_RE,
    STOPWORDS,
    WORD_RE,
    ground_content_claim,
    normalize_text,
    significant_tokens,
    supporting_span,
    trial_content_verdict,
    wilson,
)

__all__ = [
    "DIFF_ASSERT_RE",
    "IDENTITY_WORDS",
    "NUMBER_RE",
    "PERCEPTUAL_CLAIM_RE",
    "SAME_ASSERT_RE",
    "SPEAKER_ID_RE",
    "STOPWORDS",
    "WORD_RE",
    "ground_content_claim",
    "normalize_text",
    "significant_tokens",
    "supporting_span",
    "trial_content_verdict",
    "wilson",
]
