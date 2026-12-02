from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from spkreasoner.io import iter_jsonl

from .calibration import CalibrationBundle
from .core import TIERS, binary_label, mask_id

ORCH_REPORT = "report_orch.md"
ORCH_TRACES = "orch_traces.jsonl"
ORCH_SHARD_DIR = "orch_shards"

NUMBER_RE = re.compile(r"(?<![A-Za-z_/0-9])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?(?![A-Za-z_/0-9])")
SPEAKER_ID_RE = re.compile(r"\b(?:[A-Za-z]*celeb\d+/)?id\d+\b", re.IGNORECASE)
PERCEPTUAL_CLAIM_RE = re.compile(
    r"("
    r"\b(?:they|these|the|both)?\s*(?:voices?|speakers?)\s+sound(?:s|ed)?\s+"
    r"(?:alike|similar|different|same|close|like)\b"
    r"|\b(?:sound|sounds|sounded)\s+(?:alike|similar|different|same)\b"
    r"|\bi\s+(?:hear|heard|listen|listened|perceive|perceived)\b"
    r"|\bby ear\b"
    r"|\bbased on (?:the )?(?:audio|sound|hearing|listening)\b"
    r"|\bauditory impression\b"
    r"|\bperceptual(?:ly)?\b"
    r")",
    re.IGNORECASE,
)
PERCEPTUAL_DISCLAIMER_CLAUSE_RE = re.compile(
    r"(?:"
    r"\bno\s+(?:auditory|perceptual|subjective\s+listening)\s+(?:impression|claim|evidence|judgment)s?\b"
    r"(?:[^.;!?\n]{0,50}\b(?:asserted|claimed|made|used|relied|beyond)\b)?"
    r"|\b(?:do(?:es)?\s+not|never|not)\s+(?:assert|claim|make|rely\s+on|listen|hear)\b"
    r"[^.;!?\n]{0,50}\b(?:auditory|perceptual|listening|by\s+ear|raw\s+audio)\b"
    r"|\bwithout\s+(?:any\s+)?(?:auditory|perceptual|listening)\s+(?:impression|claim|inspection)s?\b"
    r")",
    re.IGNORECASE,
)


def detect_perceptual_claim(text: str) -> re.Match[str] | None:
    """Assertion-aware detector for perceptual audio claims.

    Ignores explicit scoped disclaimer clauses (e.g., 'no auditory impression beyond tool outputs
    is asserted') while still flagging positive perceptual claims anywhere else in the report.
    """
    for clause in re.split(r"[.;!?\n]+", str(text or "")):
        seg = clause.strip()
        if not seg:
            continue
        if PERCEPTUAL_DISCLAIMER_CLAUSE_RE.search(seg):
            # Strip only the disclaimer phrase so a mixed clause like
            # 'no auditory impression is asserted, yet the voices sound alike' is still caught.
            remainder = PERCEPTUAL_DISCLAIMER_CLAUSE_RE.sub(" ", seg)
            match = PERCEPTUAL_CLAIM_RE.search(remainder)
        else:
            match = PERCEPTUAL_CLAIM_RE.search(seg)
        if match:
            return match
    return None


def format_float(value: Any, places: int = 6) -> str:
    return f"{float(value):.{places}f}"


def parse_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_calibration(out_dir: Path) -> CalibrationBundle:
    cal_path = out_dir / "calibration" / "calibration.json"
    return CalibrationBundle.from_json(json.loads(cal_path.read_text(encoding="utf-8")))


def load_b1_trace_index(out_dir: Path) -> dict[str, dict[str, Any]]:
    traces: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(out_dir / "b1_traces_full.jsonl"):
        trial_id = str((row.get("claim") or {}).get("trial_id"))
        if trial_id:
            traces[trial_id] = row
    return traces


def load_b1_traces(out_dir: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(out_dir / "b1_traces_full.jsonl"))


def evidence_by_tier(trace: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["tier"]): copy.deepcopy(dict(item)) for item in trace.get("evidence") or []}


def llrs_from_evidence(evidence: Iterable[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {str(item["tier"]): np.asarray([float(item["log_lr"])], dtype=np.float64) for item in evidence}


def fuse_evidence(calibration: CalibrationBundle, evidence: list[dict[str, Any]], tiers: list[str]) -> float:
    if not tiers:
        return 0.0
    return float(calibration.fuse(llrs_from_evidence(evidence), tuple(tiers))[0])


def normalize_speaker_id(value: str) -> str:
    match = re.search(r"\bid\d+\b", str(value), re.IGNORECASE)
    return match.group(0).lower() if match else ""


def text_numbers(text: str) -> list[float]:
    values = []
    for match in NUMBER_RE.finditer(text):
        try:
            values.append(float(match.group(0)))
        except ValueError:
            pass
    return values


def number_allowed(value: float, allowed: list[float], tol: float = 1e-3) -> bool:
    return any(abs(float(value) - float(item)) <= tol for item in allowed)


def expected_numbers_for_trace(trace: Mapping[str, Any], step_fusions: Iterable[Mapping[str, Any]]) -> list[float]:
    values = [float((trace.get("decision") or {}).get("log_lr", 0.0))]
    for item in trace.get("evidence") or []:
        values.extend([float(item.get("score", 0.0)), float(item.get("log_lr", 0.0))])
        item_values = item.get("values") or {}
        if "residual_score" in item_values:
            values.append(float(item_values["residual_score"]))
        for key in ("enroll_exemplar", "test_exemplar"):
            exemplar = item_values.get(key) or {}
            if "nearest_residual_cosine" in exemplar:
                values.append(float(exemplar["nearest_residual_cosine"]))
    for step in step_fusions:
        values.append(float(step["log_lr"]))
        values.append(float(step["tiers_revealed"]))
    return values


def expected_speaker_ids_for_trace(trace: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for item in trace.get("evidence") or []:
        values = item.get("values") or {}
        for key in ("enroll_exemplar", "test_exemplar"):
            speaker = normalize_speaker_id(str((values.get(key) or {}).get("nearest_speaker") or ""))
            if speaker:
                out.add(speaker)
    return out


def decisive_tier(trace: Mapping[str, Any], calibration: CalibrationBundle | None = None) -> str:
    """Identify the decisive tier; uses fusion-weighted |coef * log_lr| when calibration is given."""
    if calibration is not None:
        return calibrated_decisive_tier(trace, calibration)
    evidence = trace.get("evidence") or []
    if not evidence:
        return ""
    return str(max(evidence, key=lambda item: abs(float(item.get("log_lr", 0.0))))["tier"])


def calibrated_decisive_tier(trace: Mapping[str, Any], calibration: CalibrationBundle | None) -> str:
    """Identify the decisive tier driving the final verdict.

    Computes signed fusion-weighted contributions `coef * log_lr` and selects the largest
    magnitude contribution among tiers whose sign agrees with the fused verdict sign
    (falling back to largest absolute contribution only if no tier shares the verdict sign).
    """
    if calibration is None:
        return decisive_tier(trace, calibration=None)
    evidence = evidence_by_tier(trace)
    revealed = tuple(str(item.get("tier")) for item in trace.get("evidence") or [])
    if not revealed:
        return ""
    try:
        head = calibration.fusion_heads[mask_id(revealed)]
    except (KeyError, ValueError):
        return decisive_tier(trace, calibration=None)
    signed_contributions: list[tuple[str, float]] = []
    for tier, coef in zip(head.tiers, head.coef):
        if tier in evidence:
            signed_contributions.append((tier, float(coef) * float(evidence[tier].get("log_lr", 0.0))))
    if not signed_contributions:
        return decisive_tier(trace, calibration=None)

    decision = trace.get("decision") or {}
    if decision.get("log_lr") is not None:
        fused_sign_pos = float(decision["log_lr"]) >= 0.0
    elif decision.get("label") in {"accept", "reject"}:
        fused_sign_pos = str(decision["label"]) == "accept"
    else:
        fused_sign_pos = (sum(val for _, val in signed_contributions) + float(head.intercept)) >= 0.0

    aligned = [
        (tier, abs(val))
        for tier, val in signed_contributions
        if (val > 0.0 and fused_sign_pos) or (val < 0.0 and not fused_sign_pos)
    ]
    if aligned:
        return max(aligned, key=lambda item: item[1])[0]
    return max(signed_contributions, key=lambda item: abs(item[1]))[0]


def conflict_flag(
    revealed: list[dict[str, Any]],
    calibration: CalibrationBundle | None = None,
) -> bool:
    """Unified named-vs-T3 conflict definition: sign(fuse(T1, T2)) != sign(fuse(T3))."""
    by_tier = {str(item["tier"]): item for item in revealed}
    if not all(tier in by_tier for tier in TIERS):
        return False
    if calibration is not None and "T1+T2" in calibration.fusion_heads and "T3" in calibration.fusion_heads:
        named_llr = fuse_evidence(calibration, [by_tier["T1"], by_tier["T2"]], ["T1", "T2"])
        t3_llr = fuse_evidence(calibration, [by_tier["T3"]], ["T3"])
        return (named_llr >= 0.0) != (t3_llr >= 0.0)
    t1_llr = float(by_tier["T1"].get("log_lr", 0.0))
    t2_llr = float(by_tier["T2"].get("log_lr", 0.0))
    t3_llr = float(by_tier["T3"].get("log_lr", 0.0))
    return ((t1_llr + t2_llr) >= 0.0) != (t3_llr >= 0.0)


def rendered_report(
    row: Mapping[str, Any],
    trace: Mapping[str, Any],
    actions: list[dict[str, Any]],
    step_fusions: list[dict[str, Any]],
    planner_note: str,
    *,
    calibration: CalibrationBundle | None = None,
) -> str:
    plan = trace.get("plan") or {}
    decision = trace.get("decision") or {}
    revealed = list(plan.get("revealed_tiers") or [])
    path = " -> ".join(f"compare_{tier}" for tier in revealed)
    evidence_list = list(trace.get("evidence") or [])
    conflict = conflict_flag(evidence_list, calibration) if calibration is not None else bool(plan.get("conflict_flag"))
    lines = [
        f"Investigation path: {path}.",
    ]
    if planner_note:
        lines.append(f"Planner note: {planner_note.strip()}")
    tier_bits = []
    for item in trace.get("evidence") or []:
        tier_bits.append(f"{item['tier']} score {format_float(item['score'])}, log-LR {format_float(item['log_lr'])}")
    lines.append("Revealed tool values: " + "; ".join(tier_bits) + ".")
    if conflict:
        lines.append(
            "Conflict flag: named tiers (T1 and T2) and residual tier (T3) lean in opposite directions; "
            f"the final {decision.get('label')} verdict is resolved by the calibrated fusion head."
        )
    t3_items = [item for item in trace.get("evidence") or [] if item.get("tier") == "T3"]
    if t3_items:
        values = t3_items[0].get("values") or {}
        enroll_ex = values.get("enroll_exemplar") or {}
        test_ex = values.get("test_exemplar") or {}
        lines.append(
            "T3 residual exemplar anchors: "
            f"enroll {enroll_ex.get('nearest_speaker', '')} cosine {format_float(enroll_ex.get('nearest_residual_cosine', 0.0))}; "
            f"test {test_ex.get('nearest_speaker', '')} cosine {format_float(test_ex.get('nearest_residual_cosine', 0.0))}."
        )
    decisive = calibrated_decisive_tier(trace, calibration)
    basis_desc = "fusion-weighted contribution" if calibration is not None else "absolute revealed log-LR"
    lines.append(
        f"Final calibrated fusion over revealed tiers ({mask_id(tuple(revealed))}) gives {decision.get('label')} "
        f"with {decision.get('strength')} strength at fused log-LR {format_float(decision.get('log_lr', 0.0))}; "
        f"decisive tier by {basis_desc} is {decisive}."
    )
    if step_fusions:
        steps = ", ".join(f"{step['tiers_revealed']} tiers: {format_float(step['log_lr'])}" for step in step_fusions)
        lines.append(f"Stepwise fused log-LR: {steps}.")
    return " ".join(line for line in lines if line.strip())


def faithfulness_check(
    report: str,
    trace: Mapping[str, Any],
    step_fusions: list[dict[str, Any]],
    *,
    action_legal: bool,
) -> dict[str, Any]:
    failures: list[str] = []
    details: dict[str, Any] = {}
    verify = trace.get("verify") or {}
    if not bool(verify.get("accepted")):
        failures.append("fusion_head_mismatch")
    decision = trace.get("decision") or {}
    if str(decision.get("label")) != binary_label(float(decision.get("log_lr", 0.0))):
        failures.append("verdict_mismatch")
    perceptual_match = detect_perceptual_claim(report)
    if perceptual_match:
        failures.append("perceptual_audio_claim")
        details["perceptual_match"] = perceptual_match.group(0)
    allowed_numbers = expected_numbers_for_trace(trace, step_fusions)
    bad_numbers = [value for value in text_numbers(report) if not number_allowed(value, allowed_numbers)]
    if bad_numbers:
        failures.append("fabricated_or_mismatched_number")
        details["bad_numbers"] = bad_numbers[:20]
    allowed_ids = expected_speaker_ids_for_trace(trace)
    cited_ids = {normalize_speaker_id(match.group(0)) for match in SPEAKER_ID_RE.finditer(report)}
    bad_ids = sorted(item for item in cited_ids if item and item not in allowed_ids)
    if bad_ids:
        failures.append("fabricated_exemplar_id")
        details["bad_exemplar_ids"] = bad_ids
    if not action_legal:
        failures.append("illegal_action")
    revealed = list((trace.get("plan") or {}).get("revealed_tiers") or [])
    evidence_tiers = [str(item.get("tier")) for item in trace.get("evidence") or []]
    if evidence_tiers != revealed:
        failures.append("evidence_plan_order_mismatch")
    try:
        mask_id(tuple(revealed))
    except ValueError:
        failures.append("empty_revealed_tiers")
    return {"passed": not failures, "failures": sorted(set(failures)), "details": details}
