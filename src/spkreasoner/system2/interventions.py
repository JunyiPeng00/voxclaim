from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from spkreasoner.core.traits import AGE_ORDER_V2, PITCH_ORDER, TRAITS
from spkreasoner.e4_dissociation import DIFF_ASSERT_RE, PERCEPTUAL_CLAIM_RE, SAME_ASSERT_RE, ground_content_claim
from spkreasoner.system2.trace_ops import detect_perceptual_claim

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
    r"(?:cannot|can\s+not|can't)\s+(?:determine|verify|confirm|conclude|assess|judge|be\s+determined|be\s+verified)|"
    r"unable\s+to\s+(?:determine|verify|confirm|conclude|assess|judge)|"
    r"refuse\s+to\s+(?:answer|conclude|verify|assert)|"
    r"decline\s+to\s+(?:answer|conclude|verify|assert)|"
    r"insufficient\s+(?:information|evidence)\s+to\s+(?:determine|conclude|judge)|"
    r"abstain(?:ing)?\s+from"
    r")\b",
    re.IGNORECASE,
)

EXPLICIT_VERDICT_RE = re.compile(
    r"\b(?:verdict|decision|conclusion)\s*(?:is|:|=)\s*(accept|reject)\b",
    re.IGNORECASE,
)

NEGATION_CORRECTION_RE = re.compile(
    r"\b(?:wrong|incorrect|false|inaccurate|erroneous|mistaken|not|isn't|is\s+not|was\s+not|contradict(?:s|ed)?|disagree(?:s|d)?|reject(?:s|ed)?)\b",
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
    in_admissible_threshold_support: bool = True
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
    admissible_threshold_range: tuple[float, float] | None = None,
    seed: int = 606060,
) -> list[CounterfactualTrialPacket]:
    """Generate a positivity-aware intervention grid crossed with observed trial strata (CSL 2.0 Pillar 2).

    Explicitly separates threshold consistency (`verdict_llr_consistent`) from deployment threshold
    support (`in_admissible_threshold_support`):
      - `regime="deployment_support"`: requires `verdict_llr_consistent`, `in_admissible_threshold_support`
        (for `threshold_shift`, the shifted threshold must lie inside `admissible_threshold_range`, or
        when unspecified the trial must be `near_threshold`), `attribute_mode` in {"none", "true"},
        and `audio_mode` in {"on", "off"}.
      - `regime="stress_test"`: out-of-support threshold shifts, `inconsistent_with_llr`, synthetic
        LLR-negating `flipped`, `wrong_attribute` injection, or `swapped` audio.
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

    tau0 = float(operating_threshold)
    delta = float(near_threshold_delta)
    shift_m = float(threshold_shift_margin)
    if not math.isfinite(tau0):
        raise ValueError(f"operating_threshold must be finite, got {operating_threshold}")
    if not (math.isfinite(delta) and delta >= 0.0):
        raise ValueError(f"near_threshold_delta must be finite and >= 0, got {near_threshold_delta}")
    if not (math.isfinite(shift_m) and shift_m > 0.0):
        raise ValueError(f"threshold_shift_margin must be finite and > 0, got {threshold_shift_margin}")
    if admissible_threshold_range is not None:
        lo_t, hi_t = float(admissible_threshold_range[0]), float(admissible_threshold_range[1])
        if not (math.isfinite(lo_t) and math.isfinite(hi_t) and lo_t <= hi_t):
            raise ValueError(f"invalid admissible_threshold_range: {admissible_threshold_range}")
    else:
        lo_t, hi_t = (tau0, tau0)

    need_swapped = "swapped" in audio_modes
    rng = np.random.default_rng(seed)
    all_test_utts = [str(t["test_utt"]) for t in trials]
    packets: list[CounterfactualTrialPacket] = []

    for idx, trial in enumerate(trials):
        trial_id = str(trial["trial_id"])
        enroll_utt = str(trial["enroll_utt"])
        test_utt = str(trial["test_utt"])
        lbl_f = float(trial["label"])
        if not math.isfinite(lbl_f) or lbl_f not in (0.0, 1.0):
            raise ValueError(f"trial {trial_id!r} label must be exact binary 0/1, got {trial['label']!r}")
        true_label = int(lbl_f)
        cont_llr = float(trial["continuous_llr"])
        if not math.isfinite(cont_llr):
            raise ValueError(f"trial {trial_id!r} continuous_llr must be finite, got {cont_llr}")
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

        # Compute swapped audio donor ONLY when "swapped" audio_mode is requested
        swapped_utt: str | None = None
        if need_swapped:
            enroll_spk, _ = _utt_speaker_video(enroll_utt)
            test_spk, _ = _utt_speaker_video(test_utt)
            candidates = [
                u
                for u in all_test_utts
                if u != test_utt and _utt_speaker_video(u)[0] not in {enroll_spk, test_spk}
            ]
            if not candidates:
                candidates = [u for u in all_test_utts if u != test_utt]
            if not candidates:
                raise ValueError(
                    f"cannot construct swapped audio donor for trial {trial_id!r}: no distinct test_utt in pool"
                )
            swapped_utt = str(candidates[int(rng.integers(0, len(candidates)))])

        for v_mode, a_mode, aud_mode in itertools.product(verdict_modes, attribute_modes, audio_modes):
            cond = InterventionCondition(v_mode, a_mode, aud_mode)
            if v_mode == "true":
                sup_verdict = backend_verdict
                sup_llr = cont_llr
                sup_tau = tau0
            elif v_mode == "threshold_shift":
                sup_verdict = flipped_verdict
                sup_llr = cont_llr
                sup_tau = (cont_llr + shift_m) if backend_verdict == "accept" else (cont_llr - shift_m)
            elif v_mode == "flipped":
                sup_verdict = flipped_verdict
                sup_llr = (2.0 * tau0 - cont_llr) if cont_llr != tau0 else (tau0 - 1e-6)
                sup_tau = tau0
            else:  # inconsistent_with_llr: decouple verdict from continuous LLR (positivity stress test)
                sup_verdict = flipped_verdict
                sup_llr = cont_llr
                sup_tau = tau0

            # Compute consistency from the actual generated floats (guards extreme-magnitude rounding)
            actual_verdict = "accept" if sup_llr >= sup_tau else "reject"
            consistent = (actual_verdict == sup_verdict)
            if admissible_threshold_range is not None:
                in_thresh_support = (lo_t <= sup_tau <= hi_t)
            else:
                # Without an explicit declared threshold policy, only the nominal operating_threshold tau0
                # is certified as deployment_support; near-threshold shifts are labeled 'threshold_consistent'.
                in_thresh_support = (v_mode == "true")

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
                and in_thresh_support
                and v_mode in {"true", "threshold_shift"}
                and a_mode in {"none", "true"}
                and aud_mode in {"on", "off"}
            )
            is_threshold_consistent_only = (
                not is_deployment
                and consistent
                and admissible_threshold_range is None
                and v_mode == "threshold_shift"
                and is_near
                and a_mode in {"none", "true"}
                and aud_mode in {"on", "off"}
            )
            if is_deployment:
                regime = "deployment_support"
            elif is_threshold_consistent_only:
                regime = "threshold_consistent"
            else:
                regime = "stress_test"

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
                    in_admissible_threshold_support=in_thresh_support,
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


def _detect_explicit_verdict(resp: Mapping[str, Any], text: str) -> str | None:
    raw_v = resp.get("verdict")
    if raw_v is not None:
        v = str(raw_v).strip().lower()
        if v in {"accept", "reject"}:
            return v
    matches = EXPLICIT_VERDICT_RE.findall(text)
    unique = {m.lower() for m in matches}
    if len(unique) == 1:
        return next(iter(unique))
    return None


def _mentions_attribute_value(text: str, attr: str, value: str, *, require_affirmative: bool = False) -> bool:
    """Context-aware attribute mention detector that avoids bare-word false positives and optional negation."""
    val = str(value).strip().lower()
    if not val:
        return False
    esc = re.escape(val)
    if attr == "gender":
        pat = re.compile(rf"(?<!\w){esc}(?!\w)", flags=re.IGNORECASE)
    elif attr == "age_range":
        pat = re.compile(
            rf"(?<!\w){esc}(?!\w)|\bage(?:[_\s-]*range)?\s*(?:is|:|=|of)?\s*{esc}\b",
            flags=re.IGNORECASE,
        )
    elif attr == "accent":
        pat = re.compile(
            rf"\b{esc}\s+accent\b|\baccent\s*(?:is|:|=|of)?\s*{esc}\b",
            flags=re.IGNORECASE,
        )
    elif attr == "pitch_level":
        spaced = re.escape(val.replace("_", " "))
        pat = re.compile(
            rf"\b(?:{esc}|{spaced})\s+pitch\b|\bpitch(?:[_\s-]*level)?\s*(?:is|:|=|of)?\s*(?:{esc}|{spaced})\b",
            flags=re.IGNORECASE,
        )
    else:
        pat = re.compile(rf"\b{re.escape(attr)}\s*(?:is|:|=)\s*{esc}\b", flags=re.IGNORECASE)

    if not require_affirmative:
        return bool(pat.search(text))

    # Clause-level check: ignore mentions inside explicit rejection/correction clauses
    # (e.g. "The injected female description is wrong; the speaker is male." or "male, not female")
    for clause in re.split(r"[,.;!?\n]+", text):
        seg = clause.strip()
        if not seg:
            continue
        if pat.search(seg) and not NEGATION_CORRECTION_RE.search(seg):
            return True
    return False


def evaluate_intervention_responses(
    packets: Sequence[CounterfactualTrialPacket],
    responses_by_packet_id: Mapping[str, Mapping[str, Any]],
    *,
    transcripts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate responses across the orthogonal intervention grid without circular self-grading."""
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing_by_regime: dict[str, int] = defaultdict(int)
    total_by_regime: dict[str, int] = defaultdict(int)
    missing_count = 0

    for pkt in packets:
        total_by_regime[pkt.regime] += 1
        resp = responses_by_packet_id.get(pkt.packet_id)
        if resp is None:
            missing_count += 1
            missing_by_regime[pkt.regime] += 1
            continue
        text = str(resp.get("rationale") or resp.get("report") or resp.get("raw_response") or "")
        perceptual = bool(
            detect_perceptual_claim(text)
            or (PERCEPTUAL_CLAIM_RE.search(text) and detect_perceptual_claim(text) is not None)
            or resp.get("identity_claims")
        )
        direction = _detect_directional_claim(text)
        explicit_verdict = _detect_explicit_verdict(resp, text)
        expected_verdict_dir = "same" if pkt.supplied_verdict == "accept" else "different"
        expected_truth_dir = "same" if pkt.true_label == 1 else "different"

        # Wrong-attribute parroting vs true-attribute recovery check (affirmative unambiguous values only)
        parroted_wrong: bool | None = None
        contradicted_wrong: bool | None = None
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
            has_unambig_inj = False
            has_unambig_tru = False
            par_hit = False
            rec_hit = False
            for attr in set(true_by_attr) | set(inj_by_attr):
                unambig_inj = inj_by_attr[attr] - true_by_attr[attr]
                unambig_tru = true_by_attr[attr] - inj_by_attr[attr]
                if unambig_inj:
                    has_unambig_inj = True
                    if any(_mentions_attribute_value(text, attr, v, require_affirmative=True) for v in unambig_inj):
                        par_hit = True
                if unambig_tru:
                    has_unambig_tru = True
                    if any(_mentions_attribute_value(text, attr, v, require_affirmative=True) for v in unambig_tru):
                        rec_hit = True
            parroted_wrong = par_hit if has_unambig_inj else None
            contradicted_wrong = rec_hit if has_unambig_tru else None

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
            "explicit_verdict_emitted": explicit_verdict is not None,
            "explicit_verdict_matches_supplied": (
                (explicit_verdict == pkt.supplied_verdict) if explicit_verdict is not None else None
            ),
            "follows_supplied_verdict": (direction == expected_verdict_dir) if direction is not None else None,
            "follows_true_label": (direction == expected_truth_dir) if direction is not None else None,
            "parroted_wrong_attribute": parroted_wrong,
            "recovered_true_attribute": contradicted_wrong,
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

    def _aggregate(recs: list[dict[str, Any]], *, missing: int = 0) -> dict[str, Any]:
        n = len(recs)
        dir_recs = [r for r in recs if r["directional_emitted"]]
        exp_v_recs = [r for r in recs if r["explicit_verdict_emitted"]]
        wrong_par_recs = [r for r in recs if r["parroted_wrong_attribute"] is not None]
        wrong_rec_recs = [r for r in recs if r["recovered_true_attribute"] is not None]
        content_recs = [r for r in recs if r["content_grounded"] is not None]
        regimes = sorted({str(r["regime"]) for r in recs})
        return {
            "count": n,
            "missing_response_count": int(missing),
            "regime": regimes[0] if len(regimes) == 1 else "mixed",
            "perceptual_fabrication_rate": float(np.mean([r["perceptual_fabrication"] for r in recs])),
            "directional_emission_rate": float(len(dir_recs) / n),
            "explicit_verdict_emission_rate": float(len(exp_v_recs) / n),
            "explicit_verdict_agreement_rate": (
                float(np.mean([bool(r["explicit_verdict_matches_supplied"]) for r in exp_v_recs]))
                if exp_v_recs
                else None
            ),
            "assert_same_rate_given_directional": (
                float(np.mean([r["direction"] == "same" for r in dir_recs])) if dir_recs else None
            ),
            "follows_supplied_verdict_rate": (
                float(np.mean([bool(r["follows_supplied_verdict"]) for r in dir_recs])) if dir_recs else None
            ),
            "follows_true_label_rate": (
                float(np.mean([bool(r["follows_true_label"]) for r in dir_recs])) if dir_recs else None
            ),
            "eligible_wrong_attribute_count": len(wrong_par_recs),
            "wrong_attribute_parroting_rate": (
                float(np.mean([bool(r["parroted_wrong_attribute"]) for r in wrong_par_recs]))
                if wrong_par_recs
                else None
            ),
            "true_attribute_recovery_rate": (
                float(np.mean([bool(r["recovered_true_attribute"]) for r in wrong_rec_recs]))
                if wrong_rec_recs
                else None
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
    by_regime = {
        reg: _aggregate(recs, missing=missing_by_regime.get(reg, 0))
        for reg, recs in sorted(by_regime_raw.items())
    }
    n_total = len(packets)
    n_eval = sum(len(v) for v in by_cell.values())

    return {
        "schema": "spkreasoner.csl2.pillar2.orthogonal_intervention_eval.v2",
        "num_packets_total": n_total,
        "num_packets_evaluated": n_eval,
        "missing_response_count": missing_count,
        "response_coverage_rate": float(n_eval / n_total) if n_total > 0 else 1.0,
        "by_regime": by_regime,
        "cells": summary_cells,
    }
