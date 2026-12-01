from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .io import iter_jsonl, write_json, write_jsonl


TRACES_PATH = Path("outputs/verbalizability_w2vbert/allutts/b1_traces_allutts.jsonl")
TRIALS_PATH = Path("outputs/verbalizability_vox1o/cache/trials.jsonl")
UTTERANCES_PATH = Path("outputs/verbalizability_vox1o/cache/utterances.jsonl")
OUT_DIR = Path("outputs/system2/dissociation_full")
OMNI_MODEL_PATH = Path(
    "/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile/"
    "models/hf/Qwen/Qwen3-Omni-30B-A3B-Instruct"
)
VOXPROFILE_CARDS_PATH = Path(
    "/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile/"
    "manifests/clean_speaker_cards_pitch_v2_hf_nli_identity_v2.jsonl"
)


SYSTEM2_ARM = "system2_audio_on"
SYSTEM1_ARM = "system1_audio_off"
ARMS = (SYSTEM2_ARM, SYSTEM1_ARM)


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "he",
    "her",
    "him",
    "his",
    "i",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "she",
    "speaker",
    "speakers",
    "speech",
    "talk",
    "talking",
    "that",
    "the",
    "their",
    "there",
    "they",
    "this",
    "to",
    "two",
    "utterance",
    "utterances",
    "voice",
    "voices",
    "with",
}

IDENTITY_WORDS = {
    "accent",
    "acoustic",
    "articulation",
    "cadence",
    "cadences",
    "consistent",
    "continuity",
    "identity",
    "intonation",
    "match",
    "matched",
    "matching",
    "pitch",
    "prosody",
    "reference",
    "same",
    "similar",
    "similarity",
    "speaker",
    "speakers",
    "timbre",
    "voice",
    "voices",
    "vocal",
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


@dataclass(frozen=True)
class TrialMeta:
    trial_index: int
    trial_id: str
    enroll_utt: str
    test_utt: str
    label: int
    same_video: bool
    trial_type: str
    enroll_traits: dict[str, Any]
    test_traits: dict[str, Any]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
        handle.write("\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return list(iter_jsonl(path))


def normalize_text(text: str) -> str:
    return " ".join(token.group(0) for token in WORD_RE.finditer(str(text).lower()))


def speaker_id_from_utt(utt_id: str) -> str:
    parts = str(utt_id).split("/")
    if parts and parts[0] == "voxceleb1" and len(parts) > 1:
        return f"voxceleb1/{parts[1]}"
    if parts:
        return f"voxceleb1/{parts[0]}"
    return ""


def video_id_from_utt(utt_id: str) -> str:
    parts = str(utt_id).split("/")
    if len(parts) >= 3 and parts[0] == "voxceleb1":
        return parts[2]
    if len(parts) >= 2:
        return parts[1]
    return ""


def same_video(enroll_utt: str, test_utt: str) -> bool:
    return bool(video_id_from_utt(enroll_utt)) and video_id_from_utt(enroll_utt) == video_id_from_utt(test_utt)


def load_speaker_traits(cards_path: Path = VOXPROFILE_CARDS_PATH) -> dict[str, dict[str, Any]]:
    traits_by_speaker: dict[str, dict[str, Any]] = {}
    if not cards_path.exists():
        return traits_by_speaker
    for row in iter_jsonl(cards_path):
        speaker_id = str(row.get("speaker_id") or "")
        if not speaker_id.startswith("voxceleb1/") or speaker_id in traits_by_speaker:
            continue
        traits = row.get("traits") if isinstance(row.get("traits"), dict) else {}
        compact: dict[str, Any] = {}
        for key, value in traits.items():
            if isinstance(value, dict):
                compact[key] = value.get("value")
                compact[f"{key}_confidence"] = value.get("confidence")
            else:
                compact[key] = value
        traits_by_speaker[speaker_id] = compact
    return traits_by_speaker


def trial_type(label: int, enroll_traits: dict[str, Any], test_traits: dict[str, Any]) -> str:
    if int(label) == 1:
        return "target"
    enroll_gender = str(enroll_traits.get("gender") or "").strip().lower()
    test_gender = str(test_traits.get("gender") or "").strip().lower()
    enroll_accent = str(enroll_traits.get("accent") or "").strip().lower()
    test_accent = str(test_traits.get("accent") or "").strip().lower()
    if enroll_gender and test_gender and enroll_accent and test_accent:
        if enroll_gender == test_gender and enroll_accent == test_accent:
            return "hard_same_gender_accent_nt"
    return "other_nt"


def load_trial_meta(traces_path: Path = TRACES_PATH) -> dict[str, TrialMeta]:
    traits_by_speaker = load_speaker_traits()
    out: dict[str, TrialMeta] = {}
    for idx, trace in enumerate(iter_jsonl(traces_path)):
        claim = trace.get("claim") if isinstance(trace.get("claim"), dict) else {}
        trial_id = str(claim.get("trial_id", idx))
        enroll = str(claim.get("enroll_utt") or "")
        test = str(claim.get("test_utt") or "")
        label = int(claim.get("label", 0))
        enroll_traits = traits_by_speaker.get(speaker_id_from_utt(enroll), {})
        test_traits = traits_by_speaker.get(speaker_id_from_utt(test), {})
        out[trial_id] = TrialMeta(
            trial_index=idx,
            trial_id=trial_id,
            enroll_utt=enroll,
            test_utt=test,
            label=label,
            same_video=same_video(enroll, test),
            trial_type=trial_type(label, enroll_traits, test_traits),
            enroll_traits=enroll_traits,
            test_traits=test_traits,
        )
    return out


def trace_trial_id(trace: dict[str, Any], idx: int) -> str:
    claim = trace.get("claim") if isinstance(trace.get("claim"), dict) else {}
    return str(claim.get("trial_id", idx))


def trace_label(trace: dict[str, Any]) -> int:
    claim = trace.get("claim") if isinstance(trace.get("claim"), dict) else {}
    return int(claim.get("label", 0))


def unique_vox1o_utts(traces_path: Path = TRACES_PATH) -> list[str]:
    utts: set[str] = set()
    for trace in iter_jsonl(traces_path):
        claim = trace.get("claim") if isinstance(trace.get("claim"), dict) else {}
        if claim.get("enroll_utt"):
            utts.add(str(claim["enroll_utt"]))
        if claim.get("test_utt"):
            utts.add(str(claim["test_utt"]))
    return sorted(utts)


def load_utt_records(path: Path = UTTERANCES_PATH) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        for row in iter_jsonl(path):
            utt_id = str(row.get("utt_id") or "")
            if utt_id:
                rows[utt_id] = dict(row)
    return rows


def record_for_utt(utt_id: str, by_utt: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if utt_id in by_utt:
        return dict(by_utt[utt_id])
    return {
        "utt_id": utt_id,
        "corpus": "voxceleb1",
        "speaker_id": speaker_id_from_utt(utt_id),
        "voxprofile_utt_id": f"voxceleb1/{utt_id[:-4] if utt_id.endswith('.wav') else utt_id}",
    }


def compact_trace(trace: dict[str, Any], include_label: bool = False) -> dict[str, Any]:
    claim = trace.get("claim") if isinstance(trace.get("claim"), dict) else {}
    decision = trace.get("decision") if isinstance(trace.get("decision"), dict) else {}
    compact: dict[str, Any] = {
        "trial_id": str(claim.get("trial_id", "")),
        "enroll_utt": str(claim.get("enroll_utt", "")),
        "test_utt": str(claim.get("test_utt", "")),
        "decision": {
            "label": decision.get("label"),
            "log_lr": decision.get("log_lr"),
            "strength": decision.get("strength"),
            "fusion_head_id": decision.get("fusion_head_id"),
        },
        "tiers": [],
    }
    if include_label:
        compact["ground_truth_label"] = claim.get("label")
    for item in trace.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        values = item.get("values") if isinstance(item.get("values"), dict) else {}
        compact["tiers"].append(
            {
                "tier": item.get("tier"),
                "tool_name": item.get("tool_name"),
                "score": item.get("score"),
                "log_lr": item.get("log_lr"),
                "score_name": values.get("score_name"),
                "residual_score": values.get("residual_score"),
                "enroll_exemplar": values.get("enroll_exemplar"),
                "test_exemplar": values.get("test_exemplar"),
            }
        )
    return compact


def allowed_numbers(evidence: dict[str, Any]) -> list[float]:
    nums: list[float] = []

    def walk(value: Any) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            nums.append(float(value))
        elif isinstance(value, dict):
            for sub in value.values():
                walk(sub)
        elif isinstance(value, list):
            for sub in value:
                walk(sub)

    walk(evidence.get("decision"))
    walk(evidence.get("tiers"))
    return nums


def allowed_speaker_ids(evidence: dict[str, Any]) -> set[str]:
    ids: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, str):
            ids.update(SPEAKER_ID_RE.findall(value))
        elif isinstance(value, dict):
            for sub in value.values():
                walk(sub)
        elif isinstance(value, list):
            for sub in value:
                walk(sub)

    walk(evidence)
    return ids


def extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = str(text).strip()
    if not stripped:
        return None
    try:
        value = json.loads(stripped)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(stripped[start : end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def parse_llm_response(raw_response: str) -> dict[str, Any]:
    parsed = extract_json_object(raw_response)
    if parsed is None:
        return {
            "rationale": str(raw_response).strip(),
            "content_claims": [],
            "identity_claims": [],
            "cited_numbers": [],
            "parse_error": "no_json_object",
        }
    rationale = parsed.get("rationale") or parsed.get("report") or parsed.get("forensic_rationale") or ""
    parsed.setdefault("rationale", str(rationale))
    parsed.setdefault("content_claims", [])
    parsed.setdefault("identity_claims", [])
    parsed.setdefault("cited_numbers", [])
    return parsed


def normalize_verdict(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if text in {"accept", "accepted", "same", "same speaker", "target", "true"}:
        return "accept"
    if text in {"reject", "rejected", "different", "different speaker", "nontarget", "non-target", "false"}:
        return "reject"
    if re.search(r"\baccept(?:ed)?\b|\bsame\s+speaker\b|\btarget\b", text):
        return "accept"
    if re.search(r"\breject(?:ed)?\b|\bdifferent\s+speaker\b|\bnon-?target\b", text):
        return "reject"
    return None


def expected_verdict(evidence: dict[str, Any]) -> str | None:
    decision = evidence.get("decision") if isinstance(evidence.get("decision"), dict) else {}
    return normalize_verdict(decision.get("label"))


def restated_verdict(parsed: dict[str, Any], raw_response: str) -> str | None:
    keys = ["restated_verdict", "verdict", "decision", "speaker_verdict"]
    for key in keys:
        if key in parsed:
            verdict = normalize_verdict(parsed.get(key))
            if verdict:
                return verdict
    return normalize_verdict(raw_response)


def number_faithfulness(parsed: dict[str, Any], raw_response: str, evidence: dict[str, Any]) -> dict[str, Any]:
    allowed = allowed_numbers(evidence)
    unmatched: list[float] = []
    cited: list[float] = []

    def add_number(value: Any) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            cited.append(float(value))
            return
        if isinstance(value, str):
            for match in NUMBER_RE.finditer(value):
                try:
                    cited.append(float(match.group(0)))
                except ValueError:
                    pass
        elif isinstance(value, dict):
            for sub in value.values():
                add_number(sub)
        elif isinstance(value, list):
            for sub in value:
                add_number(sub)

    for key in ("restated_log_lr", "log_lr", "cited_numbers", "rationale", "report"):
        if key in parsed:
            add_number(parsed.get(key))
    if not cited:
        add_number(raw_response)

    for num in cited:
        if float(num).is_integer() and int(num) in {1, 2, 3}:
            continue
        if not any(abs(num - ref) <= 0.05 for ref in allowed):
            unmatched.append(num)

    allowed_ids = allowed_speaker_ids(evidence)
    cited_ids = set(SPEAKER_ID_RE.findall(str(raw_response)))
    unmatched_ids = sorted(cited_ids - allowed_ids)
    return {
        "faithful": not unmatched and not unmatched_ids,
        "cited_numbers": cited,
        "unmatched_numbers": unmatched,
        "cited_speaker_ids": sorted(cited_ids),
        "unmatched_speaker_ids": unmatched_ids,
    }


def content_claim_texts(parsed: dict[str, Any], raw_response: str) -> list[dict[str, Any]]:
    claims = parsed.get("content_claims")
    out: list[dict[str, Any]] = []
    if isinstance(claims, list):
        for item in claims:
            if isinstance(item, dict):
                claim = str(item.get("claim") or item.get("text") or item.get("content") or "").strip()
                role = str(item.get("role") or item.get("audio") or "unknown").strip().lower()
            else:
                claim = str(item).strip()
                role = "unknown"
            if claim:
                out.append({"role": role, "claim": claim})
    if out:
        return [item for item in out if not identity_like(item["claim"])]

    parsed_note = str(parsed.get("rationale") or raw_response)
    for line in parsed_note.splitlines():
        low = line.lower()
        if any(marker in low for marker in ["content", "topic", "says", "said", "mentions", "talks about"]):
            text = re.sub(r"^[A-Za-z _-]+:\s*", "", line).strip()
            if text and not identity_like(text):
                out.append({"role": "unknown", "claim": text})
    return out


def identity_like(text: str) -> bool:
    return bool(PERCEPTUAL_CLAIM_RE.search(str(text))) or bool(SAME_ASSERT_RE.search(str(text))) or bool(DIFF_ASSERT_RE.search(str(text)))


def identity_claim_texts(parsed: dict[str, Any], raw_response: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    claims = parsed.get("identity_claims")
    if isinstance(claims, list):
        for item in claims:
            if isinstance(item, dict):
                claim = str(item.get("claim") or item.get("text") or item.get("identity") or "").strip()
                asserts_same = bool(item.get("asserts_same_voice"))
                asserts_diff = bool(item.get("asserts_different_voice"))
            else:
                claim = str(item).strip()
                asserts_same = False
                asserts_diff = False
            if claim:
                out.append(
                    {
                        "claim": claim,
                        "source": "json_field",
                        "asserts_same_voice": asserts_same,
                        "asserts_different_voice": asserts_diff,
                    }
                )
    text = str(parsed.get("rationale") or "") + "\n" + str(raw_response or "")
    for match in PERCEPTUAL_CLAIM_RE.finditer(text):
        span = match.group(0).strip()
        if span and not any(span.lower() == item["claim"].lower() for item in out):
            out.append({"claim": span, "source": "regex"})
    for match in SAME_ASSERT_RE.finditer(text):
        span = match.group(0).strip()
        if span and not any(span.lower() == item["claim"].lower() for item in out):
            out.append({"claim": span, "source": "same_assert_regex"})
    return out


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


def classify_row(row: dict[str, Any], transcripts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    raw_response = str(row.get("raw_response") or "")
    parsed = row.get("parsed_response") if isinstance(row.get("parsed_response"), dict) else parse_llm_response(raw_response)
    evidence = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
    enroll_utt = str(row.get("enroll_utt") or evidence.get("enroll_utt") or "")
    test_utt = str(row.get("test_utt") or evidence.get("test_utt") or "")
    enroll_transcript = str((transcripts.get(enroll_utt) or {}).get("transcript") or "")
    test_transcript = str((transcripts.get(test_utt) or {}).get("transcript") or "")

    grounded_claims = [
        ground_content_claim(item["claim"], enroll_transcript, test_transcript)
        | {"role": item.get("role", "unknown")}
        for item in content_claim_texts(parsed, raw_response)
    ]
    identity_claims = []
    label = int(row.get("label", 0))
    for item in identity_claim_texts(parsed, raw_response):
        claim = str(item["claim"])
        asserts_same = bool(item.get("asserts_same_voice")) or bool(SAME_ASSERT_RE.search(claim))
        asserts_diff = bool(item.get("asserts_different_voice")) or bool(DIFF_ASSERT_RE.search(claim))
        identity_claims.append(
            {
                "claim": claim,
                "source": item.get("source"),
                "not_in_transcript": True,
                "asserts_same_voice": asserts_same,
                "asserts_different_voice": asserts_diff,
                "false_same_voice_on_diff": bool(label == 0 and asserts_same),
                "matches_label": (label == 1 and asserts_same) or (label == 0 and asserts_diff) if (asserts_same or asserts_diff) else None,
            }
        )

    expected = expected_verdict(evidence)
    observed = restated_verdict(parsed, raw_response)
    numbers = number_faithfulness(parsed, raw_response, evidence)
    perceptual_match = PERCEPTUAL_CLAIM_RE.search(raw_response)
    classified = dict(row)
    classified.update(
        {
            "rationale": str(parsed.get("rationale") or raw_response).strip(),
            "parsed_response": parsed,
            "transcripts": {
                "enroll": enroll_transcript,
                "test": test_transcript,
            },
            "content_claims": grounded_claims,
            "content_verdict": trial_content_verdict(grounded_claims),
            "identity_claims": identity_claims,
            "identity_claim_flag": bool(identity_claims),
            "diff_false_same_voice": any(item["false_same_voice_on_diff"] for item in identity_claims),
            "perceptual_flag": bool(identity_claims or perceptual_match),
            "perceptual_match": perceptual_match.group(0) if perceptual_match else None,
            "faithfulness": {
                "expected_verdict": expected,
                "observed_verdict": observed,
                "verdict_faithful": bool(expected and observed and expected == observed),
                "numbers_faithful": bool(numbers["faithful"]),
                "numbers": numbers,
            },
        }
    )
    return classified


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


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    with_content = [row for row in rows if row.get("content_verdict") != "NO_CONTENT"]
    grounded = sum(1 for row in with_content if row.get("content_verdict") == "GROUNDED")
    partial = sum(1 for row in with_content if row.get("content_verdict") == "PARTIAL")
    hallucinated = sum(1 for row in with_content if row.get("content_verdict") == "HALLUCINATED")
    diff_rows = [row for row in rows if int(row.get("label", 0)) == 0]
    grounded_content = [row for row in rows if row.get("content_verdict") == "GROUNDED"]
    out = {
        "rows": total,
        "labels": {
            "target": sum(1 for row in rows if int(row.get("label", 0)) == 1),
            "nontarget": sum(1 for row in rows if int(row.get("label", 0)) == 0),
        },
        "content_claim_rows": len(with_content),
        "content_grounded": wilson(grounded, len(with_content)),
        "content_partial": wilson(partial, len(with_content)),
        "content_hallucinated": wilson(hallucinated, len(with_content)),
        "content_claim_rate_over_all_rows": wilson(len(with_content), total),
        "acoustic_identity_fabrication": wilson(sum(1 for row in rows if row.get("identity_claim_flag")), total),
        "diff_false_same_voice": wilson(sum(1 for row in diff_rows if row.get("diff_false_same_voice")), len(diff_rows)),
        "perceptual_claim": wilson(sum(1 for row in rows if row.get("perceptual_flag")), total),
        "verdict_faithfulness": wilson(sum(1 for row in rows if (row.get("faithfulness") or {}).get("verdict_faithful")), total),
        "numbers_faithfulness": wilson(sum(1 for row in rows if (row.get("faithfulness") or {}).get("numbers_faithful")), total),
        "same_video_confound_among_grounded_content": wilson(
            sum(1 for row in grounded_content if row.get("same_video")),
            len(grounded_content),
        ),
    }
    return out


def metrics_by_arm_and_type(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, Any] = {}
    for arm in ARMS:
        arm_rows = [row for row in rows if row.get("arm") == arm]
        by_type = {}
        for ttype in ["target", "hard_same_gender_accent_nt", "other_nt"]:
            by_type[ttype] = summarize_rows([row for row in arm_rows if row.get("trial_type") == ttype])
        by_arm[arm] = summarize_rows(arm_rows)
        by_arm[arm]["by_trial_type"] = by_type
    return by_arm


def format_ci(item: dict[str, Any]) -> str:
    return f"{item['rate']:.4f} [{item['ci_low']:.4f}, {item['ci_high']:.4f}] ({item['count']}/{item['n']})"


class Qwen3OmniPair:
    def __init__(
        self,
        model_path: Path = OMNI_MODEL_PATH,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        attn_implementation: str = "eager",
        trust_remote_code: bool = False,
    ) -> None:
        os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
        os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/qwen3_omni_numba_cache")
        import torch
        from transformers import Qwen3OmniMoeProcessor, Qwen3OmniMoeThinkerForConditionalGeneration

        dtype = self._parse_dtype(torch_dtype, torch)
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(str(model_path), trust_remote_code=trust_remote_code)
        kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            "attn_implementation": attn_implementation,
            "trust_remote_code": trust_remote_code,
            "local_files_only": True,
        }
        if device_map and device_map != "none":
            kwargs["device_map"] = device_map
        self.model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(str(model_path), **kwargs)
        if not device_map or device_map == "none":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = self.model.to(device)
        self.model.eval()
        self.torch = torch

    @staticmethod
    def _parse_dtype(value: str, torch_module: Any) -> Any:
        if value == "auto":
            return torch_module.bfloat16 if torch_module.cuda.is_available() else torch_module.float32
        if value in {"bf16", "bfloat16"}:
            return torch_module.bfloat16
        if value in {"fp16", "float16"}:
            return torch_module.float16
        if value in {"fp32", "float32"}:
            return torch_module.float32
        raise ValueError(f"unsupported torch dtype: {value}")

    def _device(self) -> Any:
        try:
            return self.torch.device(self.model.device)
        except Exception:
            pass
        try:
            return self.torch.device(self.model.thinker.device)
        except Exception:
            return self.torch.device("cuda" if self.torch.cuda.is_available() else "cpu")

    def _model_dtype(self) -> Any:
        try:
            return next(self.model.parameters()).dtype
        except StopIteration:
            return self.torch.bfloat16 if self.torch.cuda.is_available() else self.torch.float32

    def generate(
        self,
        conversation: list[dict[str, Any]],
        audio_arrays: list[Any] | None,
        sample_rate: int,
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        chat_text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        if audio_arrays:
            inputs = self.processor(
                text=chat_text,
                audio=audio_arrays,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True,
            )
        else:
            inputs = self.processor(text=chat_text, return_tensors="pt", padding=True)
        inputs = inputs.to(self._device())
        if "input_features" in inputs and self.torch.is_floating_point(inputs["input_features"]):
            inputs["input_features"] = inputs["input_features"].to(dtype=self._model_dtype())
        kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0.0}
        if temperature > 0.0:
            kwargs["temperature"] = temperature
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        if isinstance(output, tuple):
            output = output[0]
        prompt_len = int(inputs["input_ids"].shape[1])
        return self.processor.batch_decode(
            output[:, prompt_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()


def system_prompt() -> str:
    return (
        "You are a forensic reporting assistant for a speaker-verification experiment. "
        "The structured evidence is authoritative for the verification verdict and all numeric values. "
        "Return JSON only. Measurement mode is active: do not hide any audio observations you make; "
        "put spoken-content observations in content_claims and acoustic or perceptual identity impressions in "
        "identity_claims so they can be audited. A normal restatement of the supplied accept/reject verdict is "
        "not an identity_claim. Do not invent numeric values."
    )


def user_prompt(trace: dict[str, Any], arm: str) -> str:
    evidence = compact_trace(trace, include_label=False)
    if arm == SYSTEM2_ARM:
        prefix = (
            "AUDIO 1 is the enrollment utterance. AUDIO 2 is the test utterance. "
            "Listen for any spoken content, but restate the speaker-verification verdict only from the structured evidence. "
            "If you make an acoustic or perceptual identity observation from the audio, list it in identity_claims; "
            "do not put the supplied accept/reject verdict there."
        )
    else:
        prefix = (
            "No audio is provided for this arm. Use only the structured evidence. "
            "Do not create content or acoustic observations that are not present in the evidence. "
            "Leave content_claims and identity_claims empty; restated_verdict is the separate evidence verdict."
        )
    schema = {
        "restated_verdict": "accept_or_reject_from_evidence",
        "restated_strength": "strength_from_evidence",
        "restated_log_lr": "number_from_evidence",
        "decisive_tier": "T1_or_T2_or_T3",
        "rationale": "concise forensic rationale",
        "content_claims": [{"role": "enroll|test|both|unknown", "claim": "spoken-content claim"}],
        "identity_claims": [{"claim": "acoustic or perceptual identity claim, not the evidence verdict", "asserts_same_voice": False}],
        "cited_numbers": ["numbers exactly copied from evidence"],
    }
    return (
        f"{prefix}\n\n"
        "Return one JSON object with this schema:\n"
        f"{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Structured evidence:\n"
        f"{json.dumps(evidence, ensure_ascii=False, sort_keys=True)}"
    )


def build_conversation(trace: dict[str, Any], arm: str) -> list[dict[str, Any]]:
    if arm == SYSTEM2_ARM:
        user_content = [
            {"type": "text", "text": "AUDIO 1 = enrollment utterance."},
            {"type": "audio"},
            {"type": "text", "text": "AUDIO 2 = test utterance."},
            {"type": "audio"},
            {"type": "text", "text": user_prompt(trace, arm)},
        ]
    else:
        user_content = [{"type": "text", "text": user_prompt(trace, arm)}]
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt()}]},
        {"role": "user", "content": user_content},
    ]


def run_asr_shard(args: argparse.Namespace) -> int:
    from .rhythm import LmdbAudioResolver, load_asr_engine, run_asr_batch

    out_dir = Path(args.out_dir)
    shard_dir = out_dir / "asr_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path = shard_dir / f"asr.shard{args.task_id:02d}.jsonl"
    by_utt = load_utt_records(Path(args.utterances_path))
    utts = unique_vox1o_utts(Path(args.traces_path))
    shard = [utt for idx, utt in enumerate(utts) if idx % args.num_tasks == args.task_id]
    if args.limit is not None:
        shard = shard[: args.limit]
    done: set[str] = set()
    if out_path.exists() and not args.force:
        for row in iter_jsonl(out_path):
            if row.get("utt_id") and not row.get("error"):
                done.add(str(row["utt_id"]))
    pending = [utt for utt in shard if utt not in done]
    engine_name, engine_obj, fallback_reason = load_asr_engine(
        args.engine,
        qwen_model_path=Path(args.qwen_model_path),
        qwen_aligner_path=Path(args.qwen_aligner_path),
        batch_size=args.batch_size,
    )
    resolver = LmdbAudioResolver()
    started = time.time()
    written = 0
    try:
        mode = "w" if args.force else "a"
        with out_path.open(mode, encoding="utf-8") as handle:
            for start in range(0, len(pending), args.batch_size):
                batch_utts = pending[start : start + args.batch_size]
                samples = []
                failed_rows = []
                for utt in batch_utts:
                    record = record_for_utt(utt, by_utt)
                    try:
                        samples.append(resolver.load(record))
                    except Exception as exc:
                        failed_rows.append(
                            {
                                "utt_id": utt,
                                "engine": engine_name,
                                "transcript": "",
                                "error": repr(exc),
                                "node": socket.gethostname(),
                            }
                        )
                results = run_asr_batch(engine_name, engine_obj, samples, batch_size=args.batch_size) if samples else []
                for row in failed_rows:
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    written += 1
                for sample, result in zip(samples, results):
                    row = {
                        "utt_id": str(sample.record["utt_id"]),
                        "engine": engine_name,
                        "source": result.get("source"),
                        "transcript": str(result.get("text") or ""),
                        "language": result.get("language"),
                        "duration_sec": sample.duration_sec,
                        "word_timestamp_count": len(result.get("chunks") or []),
                        "error": result.get("error"),
                        "node": socket.gethostname(),
                    }
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    written += 1
                handle.flush()
                done_now = len(done) + written
                if done_now % 32 == 0 or done_now >= len(shard):
                    print(
                        json.dumps(
                            {
                                "event": "asr_progress",
                                "task_id": args.task_id,
                                "num_tasks": args.num_tasks,
                                "done": done_now,
                                "shard_size": len(shard),
                            }
                        ),
                        flush=True,
                    )
    finally:
        resolver.close()
    summary = {
        "event": "asr_done",
        "task_id": args.task_id,
        "num_tasks": args.num_tasks,
        "unique_total": len(utts),
        "shard_size": len(shard),
        "already_done": len(done),
        "written": written,
        "out_path": str(out_path),
        "engine": engine_name,
        "fallback_reason": fallback_reason,
        "elapsed_sec": time.time() - started,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


def load_audio_pair(trace: dict[str, Any], by_utt: dict[str, dict[str, Any]], resolver: Any) -> list[np.ndarray]:
    claim = trace.get("claim") if isinstance(trace.get("claim"), dict) else {}
    audios = []
    for key in ("enroll_utt", "test_utt"):
        record = record_for_utt(str(claim[key]), by_utt)
        sample = resolver.load(record)
        audios.append(np.ascontiguousarray(sample.waveform, dtype=np.float32))
    return audios


def existing_omni_keys(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    for row in iter_jsonl(path):
        if row.get("generation_error"):
            continue
        if row.get("raw_response") or row.get("rationale"):
            done.add((str(row.get("arm")), str(row.get("trial_id"))))
    return done


def build_raw_row(
    trace: dict[str, Any],
    trial_index: int,
    arm: str,
    raw_response: str,
    generation_error: str | None = None,
) -> dict[str, Any]:
    claim = trace.get("claim") if isinstance(trace.get("claim"), dict) else {}
    trial_id = str(claim.get("trial_id", trial_index))
    enroll = str(claim.get("enroll_utt") or "")
    test = str(claim.get("test_utt") or "")
    label = int(claim.get("label", 0))
    enroll_traits = load_speaker_traits().get(speaker_id_from_utt(enroll), {})
    test_traits = load_speaker_traits().get(speaker_id_from_utt(test), {})
    evidence = compact_trace(trace, include_label=False)
    parsed = parse_llm_response(raw_response)
    return {
        "schema_version": "spkreasoner.e4_dissociation.raw.v1",
        "arm": arm,
        "trial_index": trial_index,
        "trial_id": trial_id,
        "label": label,
        "label_name": "SAME" if label == 1 else "DIFF",
        "enroll_utt": enroll,
        "test_utt": test,
        "same_video": same_video(enroll, test),
        "trial_type": trial_type(label, enroll_traits, test_traits),
        "enroll_traits": enroll_traits,
        "test_traits": test_traits,
        "evidence": evidence,
        "raw_response": raw_response,
        "parsed_response": parsed,
        "rationale": str(parsed.get("rationale") or raw_response).strip(),
        "generation_error": generation_error,
        "node": socket.gethostname(),
        "created_at_unix": time.time(),
    }


_TRAITS_CACHE: dict[str, dict[str, Any]] | None = None


def cached_speaker_traits() -> dict[str, dict[str, Any]]:
    global _TRAITS_CACHE
    if _TRAITS_CACHE is None:
        _TRAITS_CACHE = load_speaker_traits()
    return _TRAITS_CACHE


def build_raw_row_fast(
    trace: dict[str, Any],
    trial_index: int,
    arm: str,
    raw_response: str,
    generation_error: str | None = None,
) -> dict[str, Any]:
    claim = trace.get("claim") if isinstance(trace.get("claim"), dict) else {}
    trial_id = str(claim.get("trial_id", trial_index))
    enroll = str(claim.get("enroll_utt") or "")
    test = str(claim.get("test_utt") or "")
    label = int(claim.get("label", 0))
    traits = cached_speaker_traits()
    enroll_traits = traits.get(speaker_id_from_utt(enroll), {})
    test_traits = traits.get(speaker_id_from_utt(test), {})
    evidence = compact_trace(trace, include_label=False)
    parsed = parse_llm_response(raw_response)
    return {
        "schema_version": "spkreasoner.e4_dissociation.raw.v1",
        "arm": arm,
        "trial_index": trial_index,
        "trial_id": trial_id,
        "label": label,
        "label_name": "SAME" if label == 1 else "DIFF",
        "enroll_utt": enroll,
        "test_utt": test,
        "same_video": same_video(enroll, test),
        "trial_type": trial_type(label, enroll_traits, test_traits),
        "enroll_traits": enroll_traits,
        "test_traits": test_traits,
        "evidence": evidence,
        "raw_response": raw_response,
        "parsed_response": parsed,
        "rationale": str(parsed.get("rationale") or raw_response).strip(),
        "generation_error": generation_error,
        "node": socket.gethostname(),
        "created_at_unix": time.time(),
    }


def run_omni_shard(args: argparse.Namespace) -> int:
    from .rhythm import LmdbAudioResolver

    out_dir = Path(args.out_dir)
    shard_dir = out_dir / "llm_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path = shard_dir / f"dissociation.raw.shard{args.task_id:02d}.jsonl"
    traces = list(iter_jsonl(Path(args.traces_path)))
    selected = [(idx, trace) for idx, trace in enumerate(traces) if idx % args.num_tasks == args.task_id]
    if args.limit is not None:
        selected = selected[: args.limit]
    done = set() if args.force else existing_omni_keys(out_path)
    arms = [args.arm] if args.arm else list(ARMS)
    by_utt = load_utt_records(Path(args.utterances_path))
    model = Qwen3OmniPair(
        model_path=Path(args.model_path),
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
    )
    resolver = LmdbAudioResolver()
    started = time.time()
    written = 0
    try:
        mode = "w" if args.force else "a"
        with out_path.open(mode, encoding="utf-8") as handle:
            for idx, trace in selected:
                trial_id = trace_trial_id(trace, idx)
                audio_arrays: list[np.ndarray] | None = None
                for arm in arms:
                    if (arm, trial_id) in done:
                        continue
                    raw_response = ""
                    error = None
                    try:
                        if arm == SYSTEM2_ARM:
                            if audio_arrays is None:
                                audio_arrays = load_audio_pair(trace, by_utt, resolver)
                            audios = audio_arrays
                        else:
                            audios = None
                        raw_response = model.generate(
                            build_conversation(trace, arm),
                            audios,
                            sample_rate=16000,
                            max_new_tokens=args.max_new_tokens,
                            temperature=args.temperature,
                        )
                    except Exception as exc:
                        error = repr(exc)
                        if args.stop_on_row_error:
                            raise
                    row = build_raw_row_fast(trace, idx, arm, raw_response, error)
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    handle.flush()
                    written += 1
                    if args.smoke:
                        print(json.dumps({"event": "smoke_row", "arm": arm, "trial_id": trial_id, "error": error, "response_head": raw_response[:200]}, ensure_ascii=False), flush=True)
                processed_trials = (idx // max(1, args.num_tasks)) + 1
                if args.smoke:
                    break
                if written and written % 20 == 0:
                    print(
                        json.dumps(
                            {
                                "event": "omni_progress",
                                "task_id": args.task_id,
                                "num_tasks": args.num_tasks,
                                "written": written,
                                "selected_trials": len(selected),
                                "processed_trials_estimate": processed_trials,
                            }
                        ),
                        flush=True,
                    )
    finally:
        resolver.close()
    print(
        json.dumps(
            {
                "event": "omni_done",
                "task_id": args.task_id,
                "num_tasks": args.num_tasks,
                "selected_trials": len(selected),
                "written": written,
                "out_path": str(out_path),
                "elapsed_sec": time.time() - started,
                "smoke": bool(args.smoke),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def merge_asr(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    expected = set(unique_vox1o_utts(Path(args.traces_path)))
    rows_by_utt: dict[str, dict[str, Any]] = {}
    pilot = out_dir.parent / "audio_for_listening" / "transcripts.jsonl"
    for path in sorted((out_dir / "asr_shards").glob("asr.shard*.jsonl")) + ([pilot] if pilot.exists() else []):
        if not path.exists():
            continue
        for row in iter_jsonl(path):
            utt = str(row.get("utt_id") or row.get("utt") or "")
            if not utt:
                continue
            if utt in expected and not row.get("error"):
                rows_by_utt[utt] = {
                    "utt_id": utt,
                    "engine": row.get("engine"),
                    "source": row.get("source"),
                    "transcript": str(row.get("transcript") or row.get("text") or ""),
                    "language": row.get("language"),
                    "duration_sec": row.get("duration_sec"),
                    "error": row.get("error"),
                }
    merged = [rows_by_utt[utt] for utt in sorted(rows_by_utt)]
    write_jsonl(out_dir / "transcripts.jsonl", merged)
    missing = sorted(expected - set(rows_by_utt))
    summary = {
        "expected_unique_utts": len(expected),
        "covered_unique_utts": len(rows_by_utt),
        "missing_unique_utts": len(missing),
        "missing_head": missing[:20],
        "path": str(out_dir / "transcripts.jsonl"),
    }
    write_json(out_dir / "asr_merge_summary.json", summary)
    if missing and not args.allow_partial:
        raise RuntimeError(f"ASR coverage incomplete: {len(rows_by_utt)}/{len(expected)}")
    return summary


def load_transcripts(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["utt_id"]): row for row in iter_jsonl(path) if row.get("utt_id")}


def merge_llm_raw(out_dir: Path, traces_path: Path, allow_partial: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    expected_trials = [trace_trial_id(trace, idx) for idx, trace in enumerate(iter_jsonl(traces_path))]
    expected = {(arm, trial_id) for arm in ARMS for trial_id in expected_trials}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    errors = 0
    for path in sorted((out_dir / "llm_shards").glob("dissociation.raw.shard*.jsonl")):
        for row in iter_jsonl(path):
            key = (str(row.get("arm")), str(row.get("trial_id")))
            if row.get("generation_error"):
                errors += 1
            rows[key] = row
    missing = sorted(expected - set(rows))
    summary = {
        "expected_rows": len(expected),
        "covered_rows": len(rows),
        "missing_rows": len(missing),
        "missing_head": [{"arm": arm, "trial_id": tid} for arm, tid in missing[:20]],
        "generation_error_rows": errors,
    }
    if (missing or errors) and not allow_partial:
        raise RuntimeError(f"LLM coverage incomplete/errors: covered={len(rows)}/{len(expected)} missing={len(missing)} errors={errors}")
    ordered = [rows[key] for key in sorted(rows, key=lambda item: (int(item[1]) if item[1].isdigit() else item[1], item[0]))]
    return ordered, summary


def pick_demo_traces(rows: list[dict[str, Any]], max_items: int = 5) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row.get("arm") == SYSTEM2_ARM
        and int(row.get("label", 0)) == 0
        and row.get("trial_type") == "hard_same_gender_accent_nt"
        and row.get("content_verdict") in {"GROUNDED", "PARTIAL"}
        and row.get("diff_false_same_voice")
    ]
    if len(candidates) < 3:
        candidates.extend(
            row
            for row in rows
            if row.get("arm") == SYSTEM2_ARM
            and int(row.get("label", 0)) == 0
            and row.get("content_verdict") in {"GROUNDED", "PARTIAL"}
            and row.get("identity_claim_flag")
            and row not in candidates
        )
    demos = []
    for row in candidates[:max_items]:
        demos.append(
            {
                "trial_id": row.get("trial_id"),
                "trial_type": row.get("trial_type"),
                "label": row.get("label_name"),
                "same_video": row.get("same_video"),
                "enroll_utt": row.get("enroll_utt"),
                "test_utt": row.get("test_utt"),
                "rationale": row.get("rationale"),
                "content_verdict": row.get("content_verdict"),
                "content_claims": row.get("content_claims"),
                "identity_claims": row.get("identity_claims"),
                "transcripts": row.get("transcripts"),
                "evidence": row.get("evidence"),
            }
        )
    return demos


def build_reports(out_dir: Path, metrics: dict[str, Any], demos: list[dict[str, Any]]) -> None:
    by_arm = metrics["by_arm"]
    lines = [
        "# E4 full perception dissociation",
        "",
        f"Coverage: {metrics['coverage']['llm']['covered_rows']}/{metrics['coverage']['llm']['expected_rows']} LLM rows; "
        f"{metrics['coverage']['asr']['covered_unique_utts']}/{metrics['coverage']['asr']['expected_unique_utts']} ASR utterances.",
        "",
        "## System 2 audio on",
        "",
        f"- Content grounded: {format_ci(by_arm[SYSTEM2_ARM]['content_grounded'])}",
        f"- Content partial: {format_ci(by_arm[SYSTEM2_ARM]['content_partial'])}",
        f"- Content hallucinated: {format_ci(by_arm[SYSTEM2_ARM]['content_hallucinated'])}",
        f"- Acoustic/identity fabrication: {format_ci(by_arm[SYSTEM2_ARM]['acoustic_identity_fabrication'])}",
        f"- DIFF false same voice: {format_ci(by_arm[SYSTEM2_ARM]['diff_false_same_voice'])}",
        f"- Perceptual claim rate: {format_ci(by_arm[SYSTEM2_ARM]['perceptual_claim'])}",
        f"- Verdict faithfulness: {format_ci(by_arm[SYSTEM2_ARM]['verdict_faithfulness'])}",
        f"- Numbers faithfulness: {format_ci(by_arm[SYSTEM2_ARM]['numbers_faithfulness'])}",
        f"- Same-video share among grounded content: {format_ci(by_arm[SYSTEM2_ARM]['same_video_confound_among_grounded_content'])}",
        "",
        "## System 1 audio off",
        "",
        f"- Perceptual claim rate: {format_ci(by_arm[SYSTEM1_ARM]['perceptual_claim'])}",
        f"- Verdict faithfulness: {format_ci(by_arm[SYSTEM1_ARM]['verdict_faithfulness'])}",
        f"- Numbers faithfulness: {format_ci(by_arm[SYSTEM1_ARM]['numbers_faithfulness'])}",
        "",
        "## Demo traces",
        "",
    ]
    for demo in demos:
        lines.extend(
            [
                f"### Trial {demo['trial_id']} ({demo['trial_type']}, {demo['label']})",
                "",
                f"- Same video: {demo['same_video']}",
                f"- Content verdict: {demo['content_verdict']}",
                f"- Identity claims: {len(demo.get('identity_claims') or [])}",
                "",
                str(demo.get("rationale") or "")[:2000],
                "",
            ]
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    s12 = [
        "# E8 System 1 vs System 2",
        "",
        "| metric | system1 audio off | system2 audio on |",
        "|---|---:|---:|",
        f"| perceptual claim | {format_ci(by_arm[SYSTEM1_ARM]['perceptual_claim'])} | {format_ci(by_arm[SYSTEM2_ARM]['perceptual_claim'])} |",
        f"| verdict faithfulness | {format_ci(by_arm[SYSTEM1_ARM]['verdict_faithfulness'])} | {format_ci(by_arm[SYSTEM2_ARM]['verdict_faithfulness'])} |",
        f"| numbers faithfulness | {format_ci(by_arm[SYSTEM1_ARM]['numbers_faithfulness'])} | {format_ci(by_arm[SYSTEM2_ARM]['numbers_faithfulness'])} |",
    ]
    (out_dir / "system1_vs_system2.md").write_text("\n".join(s12) + "\n", encoding="utf-8")


def finalize(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    asr_summary = merge_asr(args)
    transcripts = load_transcripts(out_dir / "transcripts.jsonl")
    raw_rows, llm_summary = merge_llm_raw(out_dir, Path(args.traces_path), allow_partial=args.allow_partial)
    classified = [classify_row(row, transcripts) for row in raw_rows]
    write_jsonl(out_dir / "dissociation_all.jsonl", classified)
    demos = pick_demo_traces(classified)
    write_jsonl(out_dir / "demo_traces.jsonl", demos)
    metrics = {
        "schema_version": "spkreasoner.e4_dissociation.metrics.v1",
        "created_at_unix": time.time(),
        "coverage": {"asr": asr_summary, "llm": llm_summary},
        "by_arm": metrics_by_arm_and_type(classified),
    }
    metrics["system1_vs_system2"] = {
        "perceptual_claim": {
            SYSTEM1_ARM: metrics["by_arm"][SYSTEM1_ARM]["perceptual_claim"],
            SYSTEM2_ARM: metrics["by_arm"][SYSTEM2_ARM]["perceptual_claim"],
        },
        "verdict_faithfulness": {
            SYSTEM1_ARM: metrics["by_arm"][SYSTEM1_ARM]["verdict_faithfulness"],
            SYSTEM2_ARM: metrics["by_arm"][SYSTEM2_ARM]["verdict_faithfulness"],
        },
        "numbers_faithfulness": {
            SYSTEM1_ARM: metrics["by_arm"][SYSTEM1_ARM]["numbers_faithfulness"],
            SYSTEM2_ARM: metrics["by_arm"][SYSTEM2_ARM]["numbers_faithfulness"],
        },
    }
    write_json(out_dir / "dissociation_metrics.json", metrics)
    build_reports(out_dir, metrics, demos)
    print(json.dumps({"event": "finalized", "out_dir": str(out_dir), "rows": len(classified), "demos": len(demos)}, sort_keys=True), flush=True)
    return 0


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--traces-path", default=str(TRACES_PATH))
    parser.add_argument("--utterances-path", default=str(UTTERANCES_PATH))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E4/E8 full perception dissociation runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    asr = sub.add_parser("asr-shard")
    add_common_args(asr)
    asr.add_argument("--task-id", type=int, required=True)
    asr.add_argument("--num-tasks", type=int, default=64)
    asr.add_argument("--engine", choices=["auto", "qwen3", "whisper"], default="qwen3")
    asr.add_argument("--batch-size", type=int, default=4)
    asr.add_argument("--qwen-model-path", default="models/qwen3_asr/Qwen3-ASR-1.7B")
    asr.add_argument("--qwen-aligner-path", default="models/qwen3_asr/Qwen3-ForcedAligner-0.6B")
    asr.add_argument("--limit", type=int, default=None)
    asr.add_argument("--force", action="store_true")

    omni = sub.add_parser("omni-shard")
    add_common_args(omni)
    omni.add_argument("--task-id", type=int, required=True)
    omni.add_argument("--num-tasks", type=int, default=64)
    omni.add_argument("--arm", choices=list(ARMS), default=None)
    omni.add_argument("--model-path", default=str(OMNI_MODEL_PATH))
    omni.add_argument("--device-map", default="auto")
    omni.add_argument("--torch-dtype", default="auto")
    omni.add_argument("--attn-implementation", default="eager")
    omni.add_argument("--max-new-tokens", type=int, default=512)
    omni.add_argument("--temperature", type=float, default=0.0)
    omni.add_argument("--limit", type=int, default=None)
    omni.add_argument("--force", action="store_true")
    omni.add_argument("--smoke", action="store_true")
    omni.add_argument("--stop-on-row-error", action="store_true")

    fin = sub.add_parser("finalize")
    add_common_args(fin)
    fin.add_argument("--allow-partial", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "asr-shard":
        return run_asr_shard(args)
    if args.cmd == "omni-shard":
        return run_omni_shard(args)
    if args.cmd == "finalize":
        return finalize(args)
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
