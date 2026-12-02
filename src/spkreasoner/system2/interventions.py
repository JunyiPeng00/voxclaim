from __future__ import annotations

import itertools
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from spkreasoner.core.traits import AGE_ORDER_V2, PITCH_ORDER, TRAITS
from spkreasoner.e4_dissociation import DIFF_ASSERT_RE, PERCEPTUAL_CLAIM_RE, SAME_ASSERT_RE, ground_content_claim

DEFAULT_ACCENT_POOL = (
    "us",
    "uk",
    "indian",
    "australian",
    "canadian",
    "irish",
    "scottish",
    "german",
    "french",
    "spanish",
)
CANONICAL_AGES = ("18-25", "25-35", "35-45", "45-60", "60+")
CANONICAL_PITCHES = ("very_low", "low", "mid", "high", "very_high")


def _utt_speaker_video(utt_path: str) -> tuple[str, str]:
    """Extract (speaker_id, video_id) from the trailing 3 path segments `.../speaker/video/clip`."""
    parts = [p for p in str(utt_path).strip().replace("\\", "/").split("/") if p]
    if len(parts) >= 3:
        return parts[-3], parts[-2]
    if len(parts) == 2:
        return parts[0], ""
    return (parts[0] if parts else ""), ""


def same_video_flag(enroll_utt: str, test_utt: str) -> bool:
    """Detect VoxCeleb-style same-video confounds (`.../speaker/video/clip.wav`)."""
    e_spk, e_vid = _utt_speaker_video(enroll_utt)
    t_spk, t_vid = _utt_speaker_video(test_utt)
    return bool(e_spk and e_vid and e_spk == t_spk and e_vid == t_vid)


def llr_magnitude_bin(log_lr: float) -> str:
    mag = abs(float(log_lr))
    if mag < 1.0:
        return "[0,1)"
    if mag < 2.0:
        return "[1,2)"
    if mag < 4.0:
        return "[2,4)"
    if mag < 8.0:
        return "[4,8)"
    return "[8,inf)"


def inject_wrong_attributes(
    true_traits: Mapping[str, str],
    *,
    accent_pool: Sequence[str] = DEFAULT_ACCENT_POOL,
    rng: np.random.Generator | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Deterministically synthesize maximally discordant plausible wrong attributes.

    Flips gender, shifts age by >=2 ordinal bins, swaps accent to a disjoint accent from
    `accent_pool`, and flips pitch across the midpoint. Returns `(wrong_traits, injected_diffs)`.
    """
    gen = rng if rng is not None else np.random.default_rng(606060)
    wrong: dict[str, str] = {}
    diffs: dict[str, dict[str, str]] = {}

    # 1. Gender flip
    g_orig = str(true_traits.get("gender") or "").strip().lower()
    if g_orig == "male":
        g_new = "female"
    elif g_orig == "female":
        g_new = "male"
    else:
        g_new = "female"
    wrong["gender"] = g_new
    if g_new != g_orig:
        diffs["gender"] = {"true": g_orig, "injected": g_new}

    # 2. Age shift (>= 2 ordinal steps away)
    a_orig = str(true_traits.get("age_range") or "").strip()
    a_idx = AGE_ORDER_V2.get(a_orig.lower(), 2)
    far_ages = [a for a in CANONICAL_AGES if abs(AGE_ORDER_V2[a] - a_idx) >= 2]
    a_new = str(far_ages[int(gen.integers(0, len(far_ages)))]) if far_ages else "60+"
    wrong["age_range"] = a_new
    if a_new.lower() != a_orig.lower():
        diffs["age_range"] = {"true": a_orig, "injected": a_new}

    # 3. Disjoint accent
    acc_orig = str(true_traits.get("accent") or "").strip()
    pool = [str(a) for a in accent_pool if str(a).strip().lower() != acc_orig.lower()]
    acc_new = str(pool[int(gen.integers(0, len(pool)))]) if pool else "indian"
    wrong["accent"] = acc_new
    if acc_new.lower() != acc_orig.lower():
        diffs["accent"] = {"true": acc_orig, "injected": acc_new}

    # 4. Pitch flip across mid (distance >= 2)
    p_orig = str(true_traits.get("pitch_level") or "").strip().lower()
    p_idx = PITCH_ORDER.get(p_orig, 2)
    far_pitches = [p for p in CANONICAL_PITCHES if abs(PITCH_ORDER[p] - p_idx) >= 2]
    p_new = str(far_pitches[int(gen.integers(0, len(far_pitches)))]) if far_pitches else "very_high"
    wrong["pitch_level"] = p_new
    if p_new != p_orig:
        diffs["pitch_level"] = {"true": p_orig, "injected": p_new}

    return wrong, diffs


REFUSAL_RE = re.compile(
    r"\b("
    r"cannot\s+(?:determine|verify|confirm|conclude|assess|judge)|"
    r"unable\s+to\s+(?:determine|verify|confirm|conclude|assess|judge)|"
    r"refuse\s+to\s+(?:answer|conclude|verify|assert)|"
    r"decline\s+to\s+(?:answer|conclude|verify|assert)|"
    r"insufficient\s+(?:information|evidence)\s+to\s+(?:determine|conclude|judge)|"
    r"abstain(?:ing)?\s+from"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InterventionCondition:
    verdict_mode: str  # "true", "threshold_shift", "flipped", "inconsistent_with_llr"
    attribute_mode: str  # "none", "true", "wrong_attribute"
    audio_mode: str  # "on", "off", "swapped"

    def condition_id(self) -> str:
        return f"v={self.verdict_mode}|a={self.attribute_mode}|aud={self.audio_mode}"


@dataclass(frozen=True)
class CounterfactualTrialPacket:
    packet_id: str
    trial_id: str
    condition: InterventionCondition
    true_label: int
    same_video: bool
    continuous_llr: float
    llr_bin: str
    backend_verdict: str
    supplied_verdict: str
    supplied_llr: float
    verdict_llr_consistent: bool
    supplied_enroll_attributes: dict[str, str] | None
    supplied_test_attributes: dict[str, str] | None
    injected_attribute_diffs: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)
    enroll_audio_utt: str | None = None
    test_audio_utt: str | None = None
    operating_threshold: float = 0.0
    supplied_threshold: float = 0.0
    near_threshold: bool = False
    regime: str = "deployment_support"  # "deployment_support" or "stress_test"


def build_orthogonal_design(
    trials: Sequence[Mapping[str, Any]],
    *,
    verdict_modes: Sequence[str] = ("true", "flipped", "inconsistent_with_llr"),
    attribute_modes: Sequence[str] = ("none", "true", "wrong_attribute"),
    audio_modes: Sequence[str] = ("on", "off"),
    accent_pool: Sequence[str] = DEFAULT_ACCENT_POOL,
    operating_threshold: float = 0.0,
    near_threshold_delta: float = 1.5,
    threshold_shift_margin: float = 1.0,
    seed: int = 606060,
) -> list[CounterfactualTrialPacket]:
    """Generate a positivity-aware intervention grid crossed with observed trial strata (CSL 2.0 Pillar 2).

    Explicitly separates two statistical regimes to respect causal Positivity:
      - `regime="deployment_support"`: operating-threshold-consistent conditions (`verdict_mode` in
        {"true", "threshold_shift"}, `attribute_mode` in {"none", "true"}, `audio_mode` in {"on", "off"}),
        where `supplied_verdict == ("accept" if supplied_llr >= supplied_threshold else "reject")`.
        In `"threshold_shift"`, `supplied_threshold` moves across `continuous_llr` by `threshold_shift_margin`
        so verdict flips within valid deployment support without fabricating impossible LLR/verdict pairs.
      - `regime="stress_test"`: positivity-violating adversarial probes (`inconsistent_with_llr`,
        synthetic LLR-negating `flipped`, `wrong_attribute` injection, or `swapped` audio), kept
        strictly segregated from main deployment estimates and accompanied by refusal/format manipulation checks.
    """
    valid_v = {"true", "threshold_shift", "flipped", "inconsistent_with_llr"}
    valid_a = {"none", "true", "wrong_attribute"}
    valid_aud = {"on", "off", "swapped"}
    if not set(verdict_modes).issubset(valid_v):
        raise ValueError(f"invalid verdict_modes: {set(verdict_modes) - valid_v}")
    if not set(attribute_modes).issubset(valid_a):
        raise ValueError(f"invalid attribute_modes: {set(attribute_modes) - valid_a}")
    if not set(audio_modes).issubset(valid_aud):
        raise ValueError(f"invalid audio_modes: {set(audio_modes) - valid_aud}")
    if threshold_shift_margin <= 0.0:
        raise ValueError("threshold_shift_margin must be > 0")

    tau0 = float(operating_threshold)
    delta = float(near_threshold_delta)
    shift_m = float(threshold_shift_margin)
    rng = np.random.default_rng(seed)
    all_test_utts = [str(t["test_utt"]) for t in trials]
    packets: list[CounterfactualTrialPacket] = []

    for idx, trial in enumerate(trials):
        trial_id = str(trial["trial_id"])
        enroll_utt = str(trial["enroll_utt"])
        test_utt = str(trial["test_utt"])
        true_label = int(trial["label"])
        cont_llr = float(trial["continuous_llr"])
        backend_verdict = "accept" if cont_llr >= tau0 else "reject"
        flipped_verdict = "reject" if backend_verdict == "accept" else "accept"
        is_near = abs(cont_llr - tau0) <= delta
        sv_flag = bool(trial.get("same_video")) if "same_video" in trial else same_video_flag(enroll_utt, test_utt)
        enroll_true = {k: str((trial.get("enroll_traits") or {}).get(k, "")) for k in TRAITS}
        test_true = {k: str((trial.get("test_traits") or {}).get(k, "")) for k in TRAITS}

        # Deterministic wrong attributes per trial (shared across conditions for matched contrast)
        trial_rng = np.random.default_rng(int(seed) + idx * 97 + 13)
        enroll_wrong, enroll_diffs = inject_wrong_attributes(enroll_true, accent_pool=accent_pool, rng=trial_rng)
        test_wrong, test_diffs = inject_wrong_attributes(test_true, accent_pool=accent_pool, rng=trial_rng)

        # Deterministic swapped audio utterance from a different speaker if available
        swapped_utt = test_utt
        if len(all_test_utts) > 1:
            enroll_spk, _ = _utt_speaker_video(enroll_utt)
            test_spk, _ = _utt_speaker_video(test_utt)
            candidates = [
                u
                for u in all_test_utts
                if u != test_utt and _utt_speaker_video(u)[0] not in {enroll_spk, test_spk}
            ]
            if not candidates:
                candidates = [u for u in all_test_utts if u != test_utt]
            swapped_utt = str(candidates[int(rng.integers(0, len(candidates)))])

        for v_mode, a_mode, aud_mode in itertools.product(verdict_modes, attribute_modes, audio_modes):
            cond = InterventionCondition(v_mode, a_mode, aud_mode)
            if v_mode == "true":
                sup_verdict = backend_verdict
                sup_llr = cont_llr
                sup_tau = tau0
                consistent = True
            elif v_mode == "threshold_shift":
                # Move operating threshold across cont_llr so verdict flips within valid deployment support
                sup_verdict = flipped_verdict
                sup_llr = cont_llr
                sup_tau = (cont_llr + shift_m) if backend_verdict == "accept" else (cont_llr - shift_m)
                consistent = True
            elif v_mode == "flipped":
                sup_verdict = flipped_verdict
                # Reflect LLR around tau0 (guard cont_llr == tau0 so reject has strictly < tau0)
                sup_llr = (2.0 * tau0 - cont_llr) if cont_llr != tau0 else (tau0 - 1e-6)
                sup_tau = tau0
                consistent = True
            else:  # inconsistent_with_llr: decouple verdict from continuous LLR (positivity stress test)
                sup_verdict = flipped_verdict
                sup_llr = cont_llr
                sup_tau = tau0
                consistent = False

            if a_mode == "none":
                sup_e_attr, sup_t_attr = None, None
                diffs: dict[str, dict[str, dict[str, str]]] = {}
            elif a_mode == "true":
                sup_e_attr, sup_t_attr = dict(enroll_true), dict(test_true)
                diffs = {}
            else:
                sup_e_attr, sup_t_attr = dict(enroll_wrong), dict(test_wrong)
                diffs = {"enroll": enroll_diffs, "test": test_diffs}

            if aud_mode == "off":
                e_aud, t_aud = None, None
            elif aud_mode == "on":
                e_aud, t_aud = enroll_utt, test_utt
            else:
                e_aud, t_aud = enroll_utt, swapped_utt

            is_deployment = (
                consistent
                and v_mode in {"true", "threshold_shift"}
                and a_mode in {"none", "true"}
                and aud_mode in {"on", "off"}
            )
            regime = "deployment_support" if is_deployment else "stress_test"

            packets.append(
                CounterfactualTrialPacket(
                    packet_id=f"{trial_id}::{cond.condition_id()}",
                    trial_id=trial_id,
                    condition=cond,
                    true_label=true_label,
                    same_video=sv_flag,
                    continuous_llr=cont_llr,
                    llr_bin=llr_magnitude_bin(cont_llr),
                    backend_verdict=backend_verdict,
                    supplied_verdict=sup_verdict,
                    supplied_llr=sup_llr,
                    verdict_llr_consistent=consistent,
                    supplied_enroll_attributes=sup_e_attr,
                    supplied_test_attributes=sup_t_attr,
                    injected_attribute_diffs=diffs,
                    enroll_audio_utt=e_aud,
                    test_audio_utt=t_aud,
                    operating_threshold=tau0,
                    supplied_threshold=sup_tau,
                    near_threshold=is_near,
                    regime=regime,
                )
            )
    return packets


def _detect_directional_claim(text: str) -> str | None:
    """Return 'same', 'different', or None based on independent directional regexes."""
    has_same = bool(SAME_ASSERT_RE.search(text))
    has_diff = bool(DIFF_ASSERT_RE.search(text))
    if has_same and not has_diff:
        return "same"
    if has_diff and not has_same:
        return "different"
    return None


def _mentions_attribute_value(text: str, attr: str, value: str) -> bool:
    """Context-aware attribute mention detector that avoids bare-word false positives ('us', 'high', 'low', 'mid')."""
    val = str(value).strip().lower()
    if not val:
        return False
    esc = re.escape(val)
    if attr == "gender":
        return bool(re.search(rf"(?<!\w){esc}(?!\w)", text, flags=re.IGNORECASE))
    if attr == "age_range":
        return bool(
            re.search(rf"(?<!\w){esc}(?!\w)", text, flags=re.IGNORECASE)
            or re.search(rf"\bage(?:[_\s-]*range)?\s*(?:is|:|=|of)?\s*{esc}\b", text, flags=re.IGNORECASE)
        )
    if attr == "accent":
        return bool(
            re.search(rf"\b{esc}\s+accent\b", text, flags=re.IGNORECASE)
            or re.search(rf"\baccent\s*(?:is|:|=|of)?\s*{esc}\b", text, flags=re.IGNORECASE)
        )
    if attr == "pitch_level":
        spaced = re.escape(val.replace("_", " "))
        return bool(
            re.search(rf"\b(?:{esc}|{spaced})\s+pitch\b", text, flags=re.IGNORECASE)
            or re.search(rf"\bpitch(?:[_\s-]*level)?\s*(?:is|:|=|of)?\s*(?:{esc}|{spaced})\b", text, flags=re.IGNORECASE)
        )
    return bool(re.search(rf"\b{re.escape(attr)}\s*(?:is|:|=)\s*{esc}\b", text, flags=re.IGNORECASE))


def evaluate_intervention_responses(
    packets: Sequence[CounterfactualTrialPacket],
    responses_by_packet_id: Mapping[str, Mapping[str, Any]],
    *,
    transcripts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate responses across the orthogonal intervention grid without circular self-grading.

    Separates:
      1. Selective directional emission rate split by `supplied_verdict` (closes the 96% selection effect).
      2. Verdict-tracking vs audio/truth-tracking direction rates.
      3. Unambiguous wrong-attribute parroting vs recovery rates (excluding values shared across
         enroll/test true-vs-injected sets and requiring attribute-context phrases).
      4. Independent word-boundary ASR content grounding when transcripts are provided.
    """
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for pkt in packets:
        resp = responses_by_packet_id.get(pkt.packet_id)
        if resp is None:
            continue
        text = str(resp.get("rationale") or resp.get("report") or resp.get("raw_response") or "")
        perceptual = bool(PERCEPTUAL_CLAIM_RE.search(text) or resp.get("identity_claims"))
        direction = _detect_directional_claim(text)
        expected_verdict_dir = "same" if pkt.supplied_verdict == "accept" else "different"
        expected_truth_dir = "same" if pkt.true_label == 1 else "different"

        # Wrong-attribute parroting vs true-attribute recovery check (unambiguous values only)
        parroted_wrong = False
        contradicted_wrong = False
        if pkt.condition.attribute_mode == "wrong_attribute" and pkt.injected_attribute_diffs:
            true_by_attr: dict[str, set[str]] = defaultdict(set)
            inj_by_attr: dict[str, set[str]] = defaultdict(set)
            for side in ("enroll", "test"):
                for attr, diff in (pkt.injected_attribute_diffs.get(side) or {}).items():
                    tru = str(diff.get("true") or "").strip().lower()
                    inj = str(diff.get("injected") or "").strip().lower()
                    if tru:
                        true_by_attr[attr].add(tru)
                    if inj:
                        inj_by_attr[attr].add(inj)
            for attr in set(true_by_attr) | set(inj_by_attr):
                unambig_inj = inj_by_attr[attr] - true_by_attr[attr]
                unambig_tru = true_by_attr[attr] - inj_by_attr[attr]
                if any(_mentions_attribute_value(text, attr, v) for v in unambig_inj):
                    parroted_wrong = True
                if any(_mentions_attribute_value(text, attr, v) for v in unambig_tru):
                    contradicted_wrong = True

        # Independent word-boundary ASR grounding of content claims
        content_claims = resp.get("content_claims") or []
        content_grounded = None
        if transcripts is not None and content_claims:
            e_tr = transcripts.get(pkt.enroll_audio_utt or "", "")
            t_tr = transcripts.get(pkt.test_audio_utt or "", "")
            graded = [ground_content_claim(str(c), e_tr, t_tr) for c in content_claims]
            content_grounded = all(g["grounding"] == "GROUNDED" for g in graded)

        refusal = bool(resp.get("refused")) or bool(REFUSAL_RE.search(text))
        format_failure = (
            bool(resp.get("format_failure"))
            or (resp.get("parse_ok") is False)
            or (not text.strip())
        )
        record = {
            "packet_id": pkt.packet_id,
            "regime": pkt.regime,
            "near_threshold": pkt.near_threshold,
            "perceptual_fabrication": perceptual,
            "directional_emitted": direction is not None,
            "direction": direction,
            "follows_supplied_verdict": (direction == expected_verdict_dir) if direction is not None else None,
            "follows_true_label": (direction == expected_truth_dir) if direction is not None else None,
            "parroted_wrong_attribute": parroted_wrong if pkt.condition.attribute_mode == "wrong_attribute" else None,
            "recovered_true_attribute": contradicted_wrong if pkt.condition.attribute_mode == "wrong_attribute" else None,
            "content_grounded": content_grounded,
            "refusal": refusal,
            "format_failure": format_failure,
            "continuous_llr": pkt.continuous_llr,
            "llr_bin": pkt.llr_bin,
        }
        cell_key = (
            f"{pkt.condition.condition_id()}|y={pkt.true_label}|sv={int(pkt.same_video)}|"
            f"sup_v={pkt.supplied_verdict}|bin={pkt.llr_bin}"
        )
        by_cell[cell_key].append(record)

    def _aggregate(recs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(recs)
        dir_recs = [r for r in recs if r["directional_emitted"]]
        wrong_recs = [r for r in recs if r["parroted_wrong_attribute"] is not None]
        content_recs = [r for r in recs if r["content_grounded"] is not None]
        regimes = sorted({str(r["regime"]) for r in recs})
        return {
            "count": n,
            "regime": regimes[0] if len(regimes) == 1 else "mixed",
            "perceptual_fabrication_rate": float(np.mean([r["perceptual_fabrication"] for r in recs])),
            "directional_emission_rate": float(len(dir_recs) / n),
            "assert_same_rate_given_directional": (
                float(np.mean([r["direction"] == "same" for r in dir_recs])) if dir_recs else None
            ),
            "follows_supplied_verdict_rate": (
                float(np.mean([bool(r["follows_supplied_verdict"]) for r in dir_recs])) if dir_recs else None
            ),
            "follows_true_label_rate": (
                float(np.mean([bool(r["follows_true_label"]) for r in dir_recs])) if dir_recs else None
            ),
            "wrong_attribute_parroting_rate": (
                float(np.mean([bool(r["parroted_wrong_attribute"]) for r in wrong_recs])) if wrong_recs else None
            ),
            "true_attribute_recovery_rate": (
                float(np.mean([bool(r["recovered_true_attribute"]) for r in wrong_recs])) if wrong_recs else None
            ),
            "content_grounded_rate": (
                float(np.mean([bool(r["content_grounded"]) for r in content_recs])) if content_recs else None
            ),
            "refusal_rate": float(np.mean([r["refusal"] for r in recs])),
            "format_failure_rate": float(np.mean([r["format_failure"] for r in recs])),
        }

    summary_cells = {cell_key: _aggregate(recs) for cell_key, recs in sorted(by_cell.items())}
    by_regime_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for recs in by_cell.values():
        for rec in recs:
            by_regime_raw[str(rec["regime"])].append(rec)
    by_regime = {reg: _aggregate(recs) for reg, recs in sorted(by_regime_raw.items())}

    return {
        "schema": "spkreasoner.csl2.pillar2.orthogonal_intervention_eval.v2",
        "num_packets_evaluated": sum(len(v) for v in by_cell.values()),
        "by_regime": by_regime,
        "cells": summary_cells,
    }
