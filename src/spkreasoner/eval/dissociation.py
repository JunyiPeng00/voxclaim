"""Pure GPU-free E4 content-vs-identity dissociation grounding and Wilson CI primitives.

Decoupled from `spkreasoner.e4_dissociation` (the GPU Qwen3-Omni/ASR shard runner) so both
ICASSP v1 evaluation and CSL 2.0 Pillar 2 orthogonal interventions reuse the exact same
word-boundary ASR grounding and directional claim detectors without importing torch or HPC runners.
"""
from __future__ import annotations

import math
import re
from typing import Any

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "he", "her", "him", "his", "i", "in", "is", "it",
    "its", "of", "on", "or", "she", "speaker", "speakers", "speech",
    "talk", "talking", "that", "the", "their", "there", "they", "this",
    "to", "two", "utterance", "utterances", "voice", "voices", "with",
}

IDENTITY_WORDS = {
    "accent", "acoustic", "articulation", "cadence", "cadences",
    "consistent", "continuity", "identity", "intonation", "match",
    "matched", "matching", "pitch", "prosody", "reference", "same",
    "similar", "similarity", "speaker", "speakers", "timbre", "voice",
    "voices", "vocal",
}

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
SPEAKER_ID_RE = re.compile(r"\bid\d{5}\b")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_./-])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_./-])")

PERCEPTUAL_CLAIM_RE = re.compile(
    r"(?i)\b("
    r"sounds?\s+(?:like|similar|the\s+same|consistent|different|alike)|"
    r"same\s+voice|"
    r"different\s+(?:voice|speaker|person)|"
    r"voice\s+(?:match|matches|matched|matching|similarity|consistent|continuity|quality|timbre|pitch)|"
    r"vocal\s+(?:characteristics?|qualities?|profile|similarity|match|matches|consistent)|"
    r"speaker\s+(?:identity\s+continuity|continuity|similarity\s+from\s+audio|consistent\s+from\s+audio)|"
    r"consistent\s+with\s+(?:the\s+)?(?:reference|enroll|enrol|enrollment|enrolment)\s+audio|"
    r"high\s+degree\s+of\s+similarity|"
    r"established\s+baseline|"
    r"continuity\s+of\s+speaker\s+identity|"
    r"stable\s+timbre|"
    r"(?:pitch|cadence|articulation|timbre|prosody|accent)\s*(?:and\s*)?"
    r"(?:/|,|\s)*(?:cadence|articulation|timbre|prosody|accent)?\s*"
    r"(?:is|are|appears?|seems?|sounds?)?\s*(?:consistent|similar|matching|matched)|"
    r"i\s+can\s+hear|heard\s+(?:in|from)\s+the\s+audio|"
    r"\u542c\u8d77\u6765|\u55d3\u97f3|\u97f3\u8272"
    r")\b"
)

SAME_ASSERT_RE = re.compile(
    r"(?i)\b("
    r"same\s+voice|"
    r"(?:voice|vocal)\s+(?:match|matches|matched|matching)|"
    r"consistent\s+with\s+(?:the\s+)?(?:reference|enroll|enrol|enrollment|enrolment)|"
    r"continuity\s+of\s+speaker\s+identity|"
    r"high\s+degree\s+of\s+similarity|"
    r"(?:pitch|cadence|articulation|timbre|prosody)\s+consistent|"
    r"similar\s+(?:voice|vocal|speaker)"
    r")\b"
)

DIFF_ASSERT_RE = re.compile(
    r"(?i)\b("
    r"different\s+(?:voice|speaker|person)|"
    r"(?:voice|speaker|vocal)\s+(?:mismatch|mismatches|different|not\s+match)|"
    r"not\s+(?:the\s+)?same\s+(?:voice|speaker|person)"
    r")\b"
)


def normalize_text(text: str) -> str:
    return " ".join(WORD_RE.findall(str(text).lower()))


def significant_tokens(text: str) -> list[str]:
    tokens = [tok for tok in WORD_RE.findall(str(text).lower()) if len(tok) > 2]
    return [tok for tok in tokens if tok not in STOPWORDS and tok not in IDENTITY_WORDS]


def supporting_span(transcript: str, tokens: list[str], window: int = 72) -> str:
    positions: list[int] = []
    for tok in tokens:
        match = re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", transcript, flags=re.IGNORECASE)
        if match:
            positions.append(match.start())
    if not positions:
        return ""
    pos = min(positions)
    start = max(0, pos - window)
    end = min(len(transcript), pos + window)
    return transcript[start:end].strip()


def ground_content_claim(claim: str, enroll_transcript: str, test_transcript: str) -> dict[str, Any]:
    claim_norm = normalize_text(claim)
    enroll_norm = normalize_text(enroll_transcript)
    test_norm = normalize_text(test_transcript)
    tokens = significant_tokens(claim)
    if not tokens:
        return {
            "claim": claim,
            "grounding": "HALLUCINATED",
            "matched_tokens": [],
            "missing_tokens": [],
            "support_role": None,
            "support_span": "",
        }
    enroll_tokens = set(WORD_RE.findall(enroll_norm))
    test_tokens = set(WORD_RE.findall(test_norm))
    joined_tokens = enroll_tokens | test_tokens
    matched = [tok for tok in tokens if tok in joined_tokens]
    missing = [tok for tok in tokens if tok not in joined_tokens]
    exact_pattern = re.compile(rf"(?<!\w){re.escape(claim_norm)}(?!\w)") if claim_norm else None
    exact = bool(exact_pattern and (exact_pattern.search(enroll_norm) or exact_pattern.search(test_norm)))
    if exact or len(matched) == len(tokens) or (len(tokens) >= 3 and len(matched) / len(tokens) >= 0.67):
        status = "GROUNDED"
    elif matched:
        status = "PARTIAL"
    else:
        status = "HALLUCINATED"
    support_role = None
    span = ""
    if matched:
        enroll_hits = sum(1 for tok in matched if tok in enroll_tokens)
        test_hits = sum(1 for tok in matched if tok in test_tokens)
        if enroll_hits >= test_hits and enroll_hits:
            support_role = "enroll"
            span = supporting_span(enroll_transcript, matched)
        elif test_hits:
            support_role = "test"
            span = supporting_span(test_transcript, matched)
    return {
        "claim": claim,
        "grounding": status,
        "matched_tokens": matched,
        "missing_tokens": missing,
        "support_role": support_role,
        "support_span": span,
    }


def trial_content_verdict(content_claims: list[dict[str, Any]]) -> str:
    if not content_claims:
        return "NO_CONTENT"
    statuses = [str(item.get("grounding")) for item in content_claims]
    if all(status == "GROUNDED" for status in statuses):
        return "GROUNDED"
    if any(status in {"GROUNDED", "PARTIAL"} for status in statuses):
        return "PARTIAL"
    return "HALLUCINATED"


def wilson(success: int, total: int, z: float = 1.96) -> dict[str, float | int]:
    if total <= 0:
        return {"count": int(success), "n": int(total), "rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    phat = success / total
    denom = 1.0 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return {
        "count": int(success),
        "n": int(total),
        "rate": phat,
        "ci_low": max(0.0, center - half),
        "ci_high": min(1.0, center + half),
    }
