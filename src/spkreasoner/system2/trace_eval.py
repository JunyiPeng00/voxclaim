from __future__ import annotations

import argparse
import json
import math
import re
import socket
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .calibration import CalibrationBundle
from .core import TIERS, binary_label, mask_id
from .data import SEED, SubstratePaths, load_jsonl, write_json
from .trace_ops import (
    ORCH_REPORT,
    ORCH_TRACES,
    PERCEPTUAL_CLAIM_RE,
    calibrated_decisive_tier,
    conflict_flag,
    decisive_tier,
    evidence_by_tier,
    expected_numbers_for_trace,
    expected_speaker_ids_for_trace,
    faithfulness_check,
    format_float,
    fuse_evidence,
    load_b1_traces,
    load_calibration,
    normalize_speaker_id,
    number_allowed,
    rendered_report,
    text_numbers,
)

TRACE_EVAL_SCHEMA = "spkreasoner.system2.trace_eval.v1"
TRACE_EVAL_METRICS = "trace_eval_metrics.json"
TRACE_EVAL_SIDEBYSIDE = "trace_eval_sidebyside.md"
MATERIAL_CONFLICT_DELTA = 0.05

RUBRIC_TEXT = """- RED (broken): floor fails — faithfulness pass rate < 0.95, OR any perceptual/audio claim, OR actions-legal < 1.0,
  OR decisive-tier localization accuracy < 0.98. (The LLM is corrupting evidence; orchestration unusable.)
- MEDIOCRE (cut LLM orchestration to TASLP; ICASSP keeps only C1 + deterministic reasoner + System-0 curve +
  encoder-probe): floor passes BUT the agency/trace adds nothing measurable — i.e. ANY of:
    * path adaptivity is vacuous (>= 90% of trials take the SAME revealed-tier path, e.g. all reveal-all or all
      go-straight-to-T3), OR
    * difficulty-conditioned escalation is flat (T3-escalation on hard same-gender/accent nontargets is not
      materially higher than on easy trials; < 1.2x), OR
    * grounded value-add over template == 0 (no grounded statement in the LLM narration that the deterministic
      template lacks) AND conflict-articulation rate on conflict cases is not materially above the template's.
- STUNNING (keep + develop in ICASSP): floor passes AND difficulty-conditioned escalation is clearly higher on hard
  cases (>= 1.5x) AND conflict-articulation rate on the conflict subset is high (>= 0.7) AND the human side-by-side
  spot-check (below) judges the LLM trace clearly more legible/forensically useful than the template.
(Thresholds are deliberate stakes-in-the-ground; if you think one is wrong, REPORT it — do not silently change it.)"""

TIER_TOKEN_RE = re.compile(r"\bT[1-3]\b")
SPEAKER_TOKEN_RE = re.compile(r"\b(?:[A-Za-z]*celeb\d+/)?id\d+\b", re.IGNORECASE)
DECISIVE_TIER_PATTERNS = (
    re.compile(r"\bdecisive\s+tier\b[^.:\n]*(?:is|=|:)\s*(T[1-3])\b", re.IGNORECASE),
    re.compile(r"\b(T[1-3])\b[^.:\n]{0,80}\b(?:is|was)\b[^.:\n]{0,40}\bdecisive\b", re.IGNORECASE),
    re.compile(r"\bdecisive\b[^.:\n]{0,80}\b(T[1-3])\b", re.IGNORECASE),
)
VERDICT_WORDS = {"accept", "reject"}
STRENGTH_WORDS = {"inconclusive", "weak", "moderate", "strong", "very_strong", "very strong"}
CONFLICT_WORD_RE = re.compile(r"\b(?:conflict|conflicting|conflicted|opposite|oppose|opposes|lean in opposite)\b", re.IGNORECASE)
NEGATED_CONFLICT_RE = re.compile(
    r"\b(?:no|not|without|never|neither|none|lack(?:s|ing)?|absence\s+of|free\s+of)\s+"
    r"(?:any\s+|apparent\s+|clear\s+|significant\s+)?"
    r"(?:conflict|conflicting|conflicted|opposite|opposition|disagreement)\b"
    r"|\bdo(?:es)?\s+not\s+(?:conflict|oppose|lean\s+in\s+opposite)\b",
    re.IGNORECASE,
)


def has_affirmative_conflict_mention(text: str) -> bool:
    """Return True iff text asserts a conflict rather than negating one ('no conflict')."""
    if not text:
        return False
    scrubbed = NEGATED_CONFLICT_RE.sub(" ", text)
    return bool(CONFLICT_WORD_RE.search(scrubbed))
NAMED_WORD_RE = re.compile(r"\b(?:named|T1\s*(?:\+|and)\s*T2|T1|T2)\b", re.IGNORECASE)
RESIDUAL_WORD_RE = re.compile(r"\b(?:residual|T3)\b", re.IGNORECASE)
RESOLUTION_WORD_RE = re.compile(r"\b(?:resolve|resolved|resolution|decisive|final|verdict|fusion|overrid|carrier)\w*\b", re.IGNORECASE)


def parse_arms(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        parts = value.split(",")
    else:
        parts = list(value)
    out = []
    for item in parts:
        arm = str(item).strip()
        if arm and arm not in out:
            out.append(arm)
    return out


def row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("arm", "")),
        str(row.get("policy", "")),
        str(row.get("trial_id", row.get("trial_index", ""))),
        tuple(str(tier) for tier in row.get("revealed_tiers") or []),
    )


def load_orch_rows(out_dir: Path, *, num_tasks: int | None = None) -> list[dict[str, Any]]:
    rows_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    trace_path = out_dir / ORCH_TRACES
    if trace_path.exists():
        for row in load_jsonl(trace_path):
            rows_by_key[row_key(row)] = row

    shard_dir = out_dir / "orch_shards"
    if shard_dir.exists():
        shard_paths: list[Path] = []
        if num_tasks is None:
            for arm in ("system1", "system2"):
                shard_paths.extend(sorted(shard_dir.glob(f"{arm}.jsonl")))
                shard_paths.extend(sorted(shard_dir.glob(f"{arm}.shard*.jsonl")))
        else:
            for arm in ("system1", "system2"):
                shard_paths.extend(shard_dir / f"{arm}.shard{task_id}.jsonl" for task_id in range(int(num_tasks)))
        for path in shard_paths:
            if path.exists():
                for row in load_jsonl(path):
                    rows_by_key[row_key(row)] = row
    return list(rows_by_key.values())


def narration_text(row: Mapping[str, Any]) -> str:
    narration = row.get("narration")
    if isinstance(narration, Mapping):
        for key in ("report", "text", "narration"):
            value = narration.get(key)
            if value:
                return str(value)
        return ""
    return str(narration or "")


def actions_for_row(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    trace = row.get("trace") or {}
    plan = trace.get("plan") or {}
    actions = plan.get("actions") or []
    return [dict(action) for action in actions if isinstance(action, Mapping)]


def deterministic_template(
    row: Mapping[str, Any],
    *,
    calibration: CalibrationBundle | None = None,
) -> str:
    trace = row.get("trace") or {}
    return rendered_report(
        row,
        trace,
        actions_for_row(row),
        list(row.get("step_fusions") or []),
        "",
        calibration=calibration,
    )


def canonical_number(value: float, allowed_numbers: list[float]) -> str | None:
    for allowed in allowed_numbers:
        if number_allowed(value, [allowed]):
            return f"{float(allowed):.6f}"
    return None


def allowed_grounded_mentions(
    trace: Mapping[str, Any],
    step_fusions: Sequence[Mapping[str, Any]],
) -> dict[str, set[str]]:
    decision = trace.get("decision") or {}
    revealed = {str(item.get("tier")) for item in trace.get("evidence") or []}
    conflict_allowed = bool((trace.get("plan") or {}).get("conflict_flag"))
    return {
        "tier": revealed,
        "number": {f"{float(value):.6f}" for value in expected_numbers_for_trace(trace, step_fusions)},
        "speaker_id": expected_speaker_ids_for_trace(trace),
        "verdict": {str(decision.get("label", "")).lower()},
        "strength": {str(decision.get("strength", "")).lower().replace("-", "_").replace(" ", "_")},
        "conflict_flag": {"true"} if conflict_allowed else set(),
    }


def extract_grounding_mentions(
    text: str,
    trace: Mapping[str, Any],
    step_fusions: Sequence[Mapping[str, Any]],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    allowed = allowed_grounded_mentions(trace, step_fusions)
    allowed_numbers = [float(value) for value in expected_numbers_for_trace(trace, step_fusions)]
    grounded: set[tuple[str, str]] = set()
    ungrounded: set[tuple[str, str]] = set()

    for match in TIER_TOKEN_RE.finditer(text):
        tier = match.group(0).upper()
        (grounded if tier in allowed["tier"] else ungrounded).add(("tier", tier))

    for value in text_numbers(text):
        canon = canonical_number(value, allowed_numbers)
        if canon is None:
            ungrounded.add(("number", f"{float(value):.6f}"))
        else:
            grounded.add(("number", canon))

    for match in SPEAKER_TOKEN_RE.finditer(text):
        speaker_id = normalize_speaker_id(match.group(0))
        (grounded if speaker_id in allowed["speaker_id"] else ungrounded).add(("speaker_id", speaker_id))

    lowered = text.lower()
    for verdict in VERDICT_WORDS:
        if re.search(rf"\b{verdict}\b", lowered):
            (grounded if verdict in allowed["verdict"] else ungrounded).add(("verdict", verdict))

    strength_text = lowered.replace("-", "_")
    for strength in STRENGTH_WORDS:
        normalized = strength.replace(" ", "_")
        pattern = strength if " " in strength else normalized
        if re.search(rf"\b{re.escape(pattern)}\b", strength_text):
            (grounded if normalized in allowed["strength"] else ungrounded).add(("strength", normalized))

    if has_affirmative_conflict_mention(text):
        (grounded if allowed["conflict_flag"] else ungrounded).add(("conflict_flag", "true"))
    return grounded, ungrounded


def grounded_content_delta(
    narration: str,
    template: str,
    trace: Mapping[str, Any],
    step_fusions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    llm_grounded, llm_ungrounded = extract_grounding_mentions(narration, trace, step_fusions)
    template_grounded, _template_ungrounded = extract_grounding_mentions(template, trace, step_fusions)
    delta = sorted(llm_grounded - template_grounded)
    ungrounded_delta = sorted(llm_ungrounded)
    return {
        "grounded_mentions_llm_only": [{"kind": kind, "value": value} for kind, value in delta],
        "ungrounded_mentions_llm_only": [{"kind": kind, "value": value} for kind, value in ungrounded_delta],
        "grounded_delta_count": len(delta),
        "ungrounded_delta_count": len(ungrounded_delta),
    }


def stated_decisive_tier(text: str) -> str:
    for pattern in DECISIVE_TIER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).upper()
    return ""


def conflict_subset_index(out_dir: Path, calibration: CalibrationBundle) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for trace in load_b1_traces(out_dir):
        claim = trace.get("claim") or {}
        trial_id = str(claim.get("trial_id"))
        evidence = evidence_by_tier(trace)
        if not all(tier in evidence for tier in TIERS):
            continue
        named = fuse_evidence(calibration, [evidence["T1"], evidence["T2"]], ["T1", "T2"])
        residual = fuse_evidence(calibration, [evidence["T3"]], ["T3"])
        out[trial_id] = {
            "trial_id": trial_id,
            "fused_t1_t2_log_lr": named,
            "t3_log_lr": residual,
            "conflict": (named >= 0.0) != (residual >= 0.0),
        }
    return out


def articulates_named_residual_conflict(text: str, *, final_label: str) -> bool:
    if not text:
        return False
    has_conflict = has_affirmative_conflict_mention(text)
    has_named = bool(NAMED_WORD_RE.search(text))
    has_residual = bool(RESIDUAL_WORD_RE.search(text))
    has_resolution = bool(RESOLUTION_WORD_RE.search(text))
    has_final_label = bool(re.search(rf"\b{re.escape(str(final_label).lower())}\b", text.lower()))
    decisive_t3 = bool(re.search(r"\b(?:decisive[^.:\n]{0,80}T3|T3[^.:\n]{0,80}decisive)\b", text, re.IGNORECASE))
    return has_conflict and has_named and has_residual and (has_resolution or decisive_t3) and has_final_label


def evaluate_trace_row(
    row: Mapping[str, Any],
    *,
    calibration: CalibrationBundle | None,
    conflict_index: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    trace = row.get("trace") or {}
    step_fusions = list(row.get("step_fusions") or [])
    text = narration_text(row)
    template = deterministic_template(row, calibration=calibration)
    action_legal = bool(row.get("actions_legal", False))
    if trace:
        faithfulness = faithfulness_check(text, trace, step_fusions, action_legal=action_legal)
    else:
        faithfulness = {"passed": False, "failures": ["missing_trace"], "details": {}}
    delta = grounded_content_delta(text, template, trace, step_fusions) if trace else {
        "grounded_mentions_llm_only": [],
        "ungrounded_mentions_llm_only": [],
        "grounded_delta_count": 0,
        "ungrounded_delta_count": 0,
    }
    failures = set(str(item) for item in faithfulness.get("failures") or [])
    if delta["ungrounded_delta_count"] > 0:
        failures.add("ungrounded_llm_only_token")
    perceptual_match = PERCEPTUAL_CLAIM_RE.search(text)
    expected_decisive = calibrated_decisive_tier(trace, calibration) if trace else ""
    stated_decisive = stated_decisive_tier(text)
    decisive_correct = bool(expected_decisive and stated_decisive and expected_decisive == stated_decisive)
    conflict_info = conflict_index.get(str(row.get("trial_id", row.get("trial_index", "")))) or {}
    conflict_subset = bool(conflict_info.get("conflict"))
    final_label = str((trace.get("decision") or {}).get("label", row.get("verdict", "")))
    llm_articulates = articulates_named_residual_conflict(text, final_label=final_label) if conflict_subset else False
    template_articulates = articulates_named_residual_conflict(template, final_label=final_label) if conflict_subset else False
    return {
        "trial_id": str(row.get("trial_id", row.get("trial_index", ""))),
        "arm": str(row.get("arm", "")),
        "policy": str(row.get("policy", "")),
        "path": list(row.get("revealed_tiers") or []),
        "faithfulness": {
            "passed": not failures,
            "failures": sorted(failures),
            "base_passed": bool(faithfulness.get("passed")),
            "base_failures": list(faithfulness.get("failures") or []),
            "details": dict(faithfulness.get("details") or {}),
        },
        "perceptual_claim": {
            "present": bool(perceptual_match),
            "match": perceptual_match.group(0) if perceptual_match else None,
        },
        "actions_legal": action_legal,
        "decisive_tier": {
            "expected": expected_decisive,
            "stated": stated_decisive,
            "correct": decisive_correct,
        },
        "value_add": delta,
        "conflict": {
            "subset": conflict_subset,
            "fused_t1_t2_log_lr": conflict_info.get("fused_t1_t2_log_lr"),
            "t3_log_lr": conflict_info.get("t3_log_lr"),
            "llm_articulates": llm_articulates,
            "template_articulates": template_articulates,
        },
        "template": template,
        "narration": text,
    }


def shannon_entropy(paths: Counter[tuple[str, ...]], total: int) -> float:
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in paths.values():
        prob = float(count) / float(total)
        entropy -= prob * math.log(prob, 2)
    return float(entropy)


def rate(values: Iterable[bool]) -> float | None:
    values = list(values)
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=bool)))


def path_distribution(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counter = Counter(tuple(str(tier) for tier in row.get("revealed_tiers") or []) for row in rows)
    total = len(rows)
    modal_path, modal_count = ((), 0)
    if counter:
        modal_path, modal_count = counter.most_common(1)[0]
    return {
        "paths": {"->".join(path) if path else "<empty>": count for path, count in sorted(counter.items())},
        "shannon_entropy": shannon_entropy(counter, total),
        "modal_path": list(modal_path),
        "modal_path_fraction": float(modal_count / total) if total else None,
        "fraction_deviate_from_reveal_all": float(
            sum(tuple(row.get("revealed_tiers") or []) != tuple(TIERS) for row in rows) / total
        )
        if total
        else None,
    }


def t3_escalation(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    hard_mask = [
        int(row.get("label", 0)) == 0 and bool(row.get("hard_same_gender_accent", False))
        for row in rows
    ]
    hard_rows = [row for row, is_hard in zip(rows, hard_mask) if is_hard]
    easy_rows = [row for row, is_hard in zip(rows, hard_mask) if not is_hard]
    hard_rate = rate(bool(row.get("t3_revealed", "T3" in (row.get("revealed_tiers") or []))) for row in hard_rows)
    easy_rate = rate(bool(row.get("t3_revealed", "T3" in (row.get("revealed_tiers") or []))) for row in easy_rows)
    ratio: float | None
    if hard_rate is None or easy_rate is None:
        ratio = None
    elif easy_rate == 0.0:
        ratio = float("inf") if hard_rate > 0.0 else None
    else:
        ratio = float(hard_rate / easy_rate)
    return {
        "hard_same_gender_accent_nontarget_count": len(hard_rows),
        "easy_count": len(easy_rows),
        "p_t3_given_hard_same_gender_accent_nontarget": hard_rate,
        "p_t3_given_easy": easy_rate,
        "hard_vs_easy_ratio": ratio,
    }


def summarize_arm(
    arm: str,
    rows: Sequence[dict[str, Any]],
    row_evals: Sequence[dict[str, Any]],
    *,
    apply_verdict: bool,
    human_sidebyside: str,
) -> dict[str, Any]:
    if not rows:
        return {"status": "no_rows", "trial_count": 0}
    faith_values = [bool(item["faithfulness"]["passed"]) for item in row_evals]
    actions = [bool(item["actions_legal"]) for item in row_evals]
    decisive = [bool(item["decisive_tier"]["correct"]) for item in row_evals]
    perceptual = [bool(item["perceptual_claim"]["present"]) for item in row_evals]
    failure_counts = Counter(
        failure
        for item in row_evals
        for failure in item["faithfulness"]["failures"]
    )
    conflict_rows = [item for item in row_evals if bool(item["conflict"]["subset"])]
    conflict_llm_values = [bool(item["conflict"]["llm_articulates"]) for item in conflict_rows]
    conflict_template_values = [bool(item["conflict"]["template_articulates"]) for item in conflict_rows]
    value_add_total = int(sum(int(item["value_add"]["grounded_delta_count"]) for item in row_evals))
    ungrounded_total = int(sum(int(item["value_add"]["ungrounded_delta_count"]) for item in row_evals))
    summary = {
        "status": "ok",
        "trial_count": len(rows),
        "floor": {
            "faithfulness_pass_rate": float(np.mean(faith_values)),
            "faithfulness_failure_breakdown": dict(sorted(failure_counts.items())),
            "perceptual_claim_count": int(sum(perceptual)),
            "actions_legal_rate": float(np.mean(actions)),
            "decisive_tier_localization_accuracy": float(np.mean(decisive)),
            "decisive_tier_failures": [
                {
                    "trial_id": item["trial_id"],
                    "expected": item["decisive_tier"]["expected"],
                    "stated": item["decisive_tier"]["stated"],
                }
                for item in row_evals
                if not bool(item["decisive_tier"]["correct"])
            ][:20],
        },
        "adaptivity": {
            "revealed_path_distribution": path_distribution(rows),
            "t3_escalation": t3_escalation(rows),
        },
        "value_add_vs_template": {
            "grounded_content_delta_total": value_add_total,
            "grounded_content_delta_rate": float(value_add_total / len(rows)),
            "ungrounded_llm_only_token_total": ungrounded_total,
            "rows_with_grounded_delta": int(sum(int(item["value_add"]["grounded_delta_count"]) > 0 for item in row_evals)),
            "rows_with_ungrounded_delta": int(sum(int(item["value_add"]["ungrounded_delta_count"]) > 0 for item in row_evals)),
            "conflict_subset_count": len(conflict_rows),
            "conflict_articulation_rate_llm": rate(conflict_llm_values),
            "conflict_articulation_rate_template": rate(conflict_template_values),
            "material_conflict_delta_threshold": MATERIAL_CONFLICT_DELTA,
            "grounded_delta_examples": [
                {
                    "trial_id": item["trial_id"],
                    "grounded_mentions_llm_only": item["value_add"]["grounded_mentions_llm_only"],
                    "ungrounded_mentions_llm_only": item["value_add"]["ungrounded_mentions_llm_only"],
                }
                for item in row_evals
                if item["value_add"]["grounded_delta_count"] or item["value_add"]["ungrounded_delta_count"]
            ][:20],
        },
    }
    if apply_verdict:
        summary["rubric"] = apply_rubric(summary, human_sidebyside=human_sidebyside)
    return summary


def material_conflict_above_template(value_add: Mapping[str, Any]) -> bool:
    llm = value_add.get("conflict_articulation_rate_llm")
    template = value_add.get("conflict_articulation_rate_template")
    if llm is None or template is None:
        return False
    return float(llm) - float(template) > MATERIAL_CONFLICT_DELTA


def apply_rubric(summary: Mapping[str, Any], *, human_sidebyside: str = "pending") -> dict[str, Any]:
    floor = summary.get("floor") or {}
    adaptivity = summary.get("adaptivity") or {}
    paths = (adaptivity.get("revealed_path_distribution") or {})
    escalation = (adaptivity.get("t3_escalation") or {})
    value_add = summary.get("value_add_vs_template") or {}

    deciding: list[str] = []
    if float(floor.get("faithfulness_pass_rate", 0.0)) < 0.95:
        deciding.append("floor: faithfulness pass rate < 0.95")
    if int(floor.get("perceptual_claim_count", 0)) > 0:
        deciding.append("floor: perceptual/audio claim present")
    if float(floor.get("actions_legal_rate", 0.0)) < 1.0:
        deciding.append("floor: actions-legal < 1.0")
    if float(floor.get("decisive_tier_localization_accuracy", 0.0)) < 0.98:
        deciding.append("floor: decisive-tier localization accuracy < 0.98")
    if deciding:
        return {"verdict": "RED", "deciding_components": deciding, "human_sidebyside": human_sidebyside}

    mediocre: list[str] = []
    modal = paths.get("modal_path_fraction")
    if modal is not None and float(modal) >= 0.90:
        mediocre.append("path adaptivity is vacuous: modal revealed-tier path fraction >= 0.90")
    ratio = escalation.get("hard_vs_easy_ratio")
    ratio_ok = ratio is not None
    ratio_value = float(ratio) if ratio_ok else None
    if ratio_value is None or ratio_value < 1.2:
        mediocre.append("difficulty-conditioned escalation is flat or unavailable: hard/easy T3 ratio < 1.2")
    grounded_delta_total = int(value_add.get("grounded_content_delta_total", 0))
    conflict_above = material_conflict_above_template(value_add)
    if grounded_delta_total == 0 and not conflict_above:
        mediocre.append("grounded value-add over template == 0 and conflict articulation is not materially above template")
    if mediocre:
        return {"verdict": "MEDIOCRE", "deciding_components": mediocre, "human_sidebyside": human_sidebyside}

    stunning_missing: list[str] = []
    if ratio_value is None or ratio_value < 1.5:
        stunning_missing.append("difficulty-conditioned escalation ratio < 1.5")
    conflict_rate = value_add.get("conflict_articulation_rate_llm")
    if conflict_rate is None or float(conflict_rate) < 0.7:
        stunning_missing.append("conflict-articulation rate on conflict subset < 0.7")
    if human_sidebyside != "clearly_better":
        stunning_missing.append("human side-by-side spot-check is not marked clearly_better")
    if stunning_missing:
        return {"verdict": "MEDIOCRE", "deciding_components": stunning_missing, "human_sidebyside": human_sidebyside}
    return {
        "verdict": "STUNNING",
        "deciding_components": [
            "floor passes",
            "difficulty-conditioned escalation ratio >= 1.5",
            "conflict-articulation rate >= 0.7",
            "human side-by-side spot-check marked clearly_better",
        ],
        "human_sidebyside": human_sidebyside,
    }


def path_divergence(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_arm: dict[str, dict[str, tuple[str, ...]]] = {"system1": {}, "system2": {}}
    for row in rows:
        arm = str(row.get("arm", ""))
        if arm in by_arm:
            by_arm[arm][str(row.get("trial_id", row.get("trial_index", "")))] = tuple(str(tier) for tier in row.get("revealed_tiers") or [])
    shared = sorted(set(by_arm["system1"]) & set(by_arm["system2"]))
    differing = [trial_id for trial_id in shared if by_arm["system1"][trial_id] != by_arm["system2"][trial_id]]
    return {
        "shared_trial_count": len(shared),
        "path_divergence_fraction": float(len(differing) / len(shared)) if shared else None,
        "differing_trial_ids": differing[:50],
    }


def choose_sidebyside_rows(
    arm_rows: Sequence[dict[str, Any]],
    row_evals: Mapping[tuple[Any, ...], dict[str, Any]],
    *,
    seed: int,
    sample_sidebyside: int,
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    keyed = [(row, row_evals[row_key(row)]) for row in arm_rows if row_key(row) in row_evals]
    showcase_candidates = [
        (row, evaluation)
        for row, evaluation in keyed
        if bool(evaluation["conflict"]["subset"])
        or (int(row.get("label", 0)) == 0 and bool(row.get("hard_same_gender_accent")) and "T3" in (row.get("revealed_tiers") or []))
    ]
    showcase_candidates = sorted(
        showcase_candidates,
        key=lambda item: (
            not bool(item[1]["conflict"]["subset"]),
            -abs(float(item[0].get("fused_log_lr", 0.0))),
            str(item[0].get("trial_id", "")),
        ),
    )
    selected: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("showcase", row, evaluation) for row, evaluation in showcase_candidates[:5]
    ]
    selected_keys = {row_key(row) for _tag, row, _evaluation in selected}
    remaining = [(row, evaluation) for row, evaluation in keyed if row_key(row) not in selected_keys]
    rng = np.random.default_rng(seed)
    if remaining and sample_sidebyside > 0:
        count = min(int(sample_sidebyside), len(remaining))
        for idx in rng.choice(np.arange(len(remaining)), size=count, replace=False):
            row, evaluation = remaining[int(idx)]
            selected.append(("random", row, evaluation))
    return selected


def quote_block(text: str) -> list[str]:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ["> "]
    return [f"> {line}" if line else ">" for line in cleaned.splitlines()]


def write_sidebyside(
    path: Path,
    *,
    selected: Mapping[str, Sequence[tuple[str, dict[str, Any], dict[str, Any]]]],
    seed: int,
    sample_sidebyside: int,
) -> None:
    lines = [
        "# Trace-Quality Side-by-Side Spot Check",
        "",
        f"- Seed: `{seed}`",
        f"- Random sample per populated LLM arm: `{sample_sidebyside}`",
        "- Human instruction: judge whether the LLM trace is clearly more legible/forensically useful than the deterministic template.",
        "",
    ]
    if not any(selected.values()):
        lines += [
            "No LLM rows are available yet. The evaluator is wired and will populate this file after `system1`/`system2` rows land.",
            "",
        ]
    for arm, rows in selected.items():
        lines += [f"## {arm}", ""]
        if not rows:
            lines += ["No rows for this arm.", ""]
            continue
        for idx, (tag, row, evaluation) in enumerate(rows, start=1):
            lines += [
                f"### {idx}. {tag} trial {row.get('trial_id', row.get('trial_index', ''))}",
                "",
                f"- Label: `{row.get('label')}`",
                f"- Fused log-LR: `{format_float(row.get('fused_log_lr', 0.0))}`",
                f"- Revealed path: `{' -> '.join(str(tier) for tier in row.get('revealed_tiers') or [])}`",
                f"- Conflict subset: `{bool(evaluation['conflict']['subset'])}`",
                "",
                "**LLM narration**",
                "",
            ]
            lines.extend(quote_block(evaluation["narration"]))
            lines += ["", "**Deterministic template**", ""]
            lines.extend(quote_block(evaluation["template"]))
            lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def markdown_rate(value: Any, *, percent: bool = True) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isinf(number):
        return "inf"
    return f"{100.0 * number:.2f}%" if percent else f"{number:.3f}"


def trace_eval_report_section(metrics: Mapping[str, Any]) -> str:
    lines = [
        "## Trace-Quality Eval",
        "",
        "### Pre-Registered Rubric",
        "",
        "```text",
        RUBRIC_TEXT,
        "```",
        "",
        "### Verdict",
        "",
        f"- Overall trace-quality verdict: `{metrics.get('verdict', 'unknown')}`",
        f"- Primary arm: `{metrics.get('primary_arm', 'n/a')}`",
        f"- Deciding component(s): `{'; '.join(metrics.get('deciding_components') or ['n/a'])}`",
        f"- Human side-by-side status: `{metrics.get('human_sidebyside', 'pending')}`",
        "",
        "Operational note: `materially above template` is reported as an absolute conflict-articulation improvement > "
        f"{MATERIAL_CONFLICT_DELTA:.2f}; this operationalization is explicit and not hidden in a score.",
        "",
        "### Components",
        "",
        "| Arm | Rows | Verdict | Faithful | Perceptual claims | Legal actions | Decisive tier | Modal path | Hard/easy T3 ratio | Grounded delta | Conflict articulation LLM/template |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, summary in (metrics.get("llm_arms") or {}).items():
        if summary.get("status") != "ok":
            lines.append(f"| {arm} | 0 | no rows | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        floor = summary["floor"]
        paths = summary["adaptivity"]["revealed_path_distribution"]
        escalation = summary["adaptivity"]["t3_escalation"]
        value_add = summary["value_add_vs_template"]
        rubric = summary.get("rubric") or {}
        conflict_pair = (
            f"{markdown_rate(value_add.get('conflict_articulation_rate_llm'))}/"
            f"{markdown_rate(value_add.get('conflict_articulation_rate_template'))}"
        )
        lines.append(
            f"| {arm} | {summary['trial_count']} | {rubric.get('verdict', 'n/a')} | "
            f"{markdown_rate(floor.get('faithfulness_pass_rate'))} | {floor.get('perceptual_claim_count')} | "
            f"{markdown_rate(floor.get('actions_legal_rate'))} | {markdown_rate(floor.get('decisive_tier_localization_accuracy'))} | "
            f"{markdown_rate(paths.get('modal_path_fraction'))} | {markdown_rate(escalation.get('hard_vs_easy_ratio'), percent=False)} | "
            f"{value_add.get('grounded_content_delta_total')} | {conflict_pair} |"
        )
    lines += [
        "",
        "### System-0 Reference",
        "",
    ]
    system0 = metrics.get("system0_reference") or {}
    if not system0:
        lines.append("No deterministic System-0 rows were present in `orch_traces.jsonl`.")
    else:
        lines += [
            "| Policy | Rows | Faithful | Legal actions | Modal path | Conflict articulation template |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for policy, summary in (system0.get("by_policy") or {}).items():
            floor = summary["floor"]
            paths = summary["adaptivity"]["revealed_path_distribution"]
            value_add = summary["value_add_vs_template"]
            lines.append(
                f"| {policy} | {summary['trial_count']} | {markdown_rate(floor.get('faithfulness_pass_rate'))} | "
                f"{markdown_rate(floor.get('actions_legal_rate'))} | {markdown_rate(paths.get('modal_path_fraction'))} | "
                f"{markdown_rate(value_add.get('conflict_articulation_rate_template'))} |"
            )
    cross = metrics.get("cross_arm") or {}
    lines += [
        "",
        "### Cross-Arm Path Divergence",
        "",
        f"- Shared system1/system2 trials: `{cross.get('shared_trial_count', 0)}`",
        f"- Path divergence fraction: `{markdown_rate(cross.get('path_divergence_fraction'))}`",
        "",
        "### Artifacts",
        "",
        f"- `{metrics.get('artifacts', {}).get('metrics', '')}`",
        f"- `{metrics.get('artifacts', {}).get('sidebyside', '')}`",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


def append_trace_eval_report(report_path: Path, section: str) -> None:
    if report_path.exists():
        text = report_path.read_text(encoding="utf-8")
    else:
        text = "# ICASSP System 2 Agentic Orchestration\n\n"
    marker = "\n## Trace-Quality Eval\n"
    start = text.find(marker)
    if start == -1 and text.startswith("## Trace-Quality Eval\n"):
        start = 0
    if start != -1:
        branch = text.find("\n## Branch\n", start + 1)
        end = branch if branch != -1 else len(text)
        text = text[:start].rstrip() + "\n\n" + text[end:].lstrip()
    branch = text.find("\n## Branch\n")
    if branch != -1:
        text = text[:branch].rstrip() + "\n\n" + section.rstrip() + "\n\n" + text[branch:].lstrip()
    else:
        text = text.rstrip() + "\n\n" + section.rstrip() + "\n"
    report_path.write_text(text.rstrip() + "\n", encoding="utf-8")


def summarize_system0_reference(
    system0_rows: Sequence[dict[str, Any]],
    row_evals_by_key: Mapping[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    if not system0_rows:
        return {}
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for row in system0_rows:
        by_policy.setdefault(str(row.get("policy", "system0")), []).append(row)
    return {
        "trial_count": len(system0_rows),
        "by_policy": {
            policy: summarize_arm(
                "system0",
                rows,
                [row_evals_by_key[row_key(row)] for row in rows],
                apply_verdict=False,
                human_sidebyside="not_applicable",
            )
            for policy, rows in sorted(by_policy.items())
        },
    }


def choose_primary_verdict(llm_summaries: Mapping[str, Mapping[str, Any]]) -> tuple[str, str, list[str]]:
    populated = {arm: summary for arm, summary in llm_summaries.items() if summary.get("status") == "ok"}
    if not populated:
        return "NO_LLM_ROWS_YET", "n/a", ["system1/system2 rows are not present yet"]
    primary = "system2" if "system2" in populated else sorted(populated)[0]
    rubric = populated[primary].get("rubric") or {}
    return str(rubric.get("verdict", "unknown")), primary, list(rubric.get("deciding_components") or [])


def run_trace_eval(
    *,
    out_dir: Path,
    arms: Sequence[str] | str = ("system1", "system2"),
    seed: int = SEED,
    sample_sidebyside: int = 15,
    num_tasks: int | None = None,
    human_sidebyside: str = "pending",
    append_report: bool = True,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    arms = parse_arms(arms)
    rows = load_orch_rows(out_dir, num_tasks=num_tasks)
    calibration = load_calibration(out_dir)
    conflict_index = conflict_subset_index(out_dir, calibration)

    evaluated: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        evaluated[row_key(row)] = evaluate_trace_row(row, calibration=calibration, conflict_index=conflict_index)

    llm_summaries: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_rows = [row for row in rows if str(row.get("arm")) == arm]
        arm_evals = [evaluated[row_key(row)] for row in arm_rows]
        llm_summaries[arm] = summarize_arm(arm, arm_rows, arm_evals, apply_verdict=True, human_sidebyside=human_sidebyside)

    system0_rows = [row for row in rows if str(row.get("arm")) == "system0"]
    selected_sidebyside = {
        arm: choose_sidebyside_rows(
            [row for row in rows if str(row.get("arm")) == arm],
            evaluated,
            seed=seed,
            sample_sidebyside=sample_sidebyside,
        )
        for arm in arms
    }
    sidebyside_path = out_dir / TRACE_EVAL_SIDEBYSIDE
    write_sidebyside(sidebyside_path, selected=selected_sidebyside, seed=seed, sample_sidebyside=sample_sidebyside)

    verdict, primary_arm, deciding_components = choose_primary_verdict(llm_summaries)
    metrics = {
        "schema": TRACE_EVAL_SCHEMA,
        "node": socket.gethostname(),
        "seed": int(seed),
        "arms_requested": list(arms),
        "human_sidebyside": human_sidebyside,
        "pre_registered_rubric": RUBRIC_TEXT,
        "verdict": verdict,
        "primary_arm": primary_arm,
        "deciding_components": deciding_components,
        "llm_arms": llm_summaries,
        "system0_reference": summarize_system0_reference(system0_rows, evaluated),
        "cross_arm": path_divergence(rows),
        "artifacts": {
            "metrics": str(out_dir / TRACE_EVAL_METRICS),
            "sidebyside": str(sidebyside_path),
            "report": str(out_dir / ORCH_REPORT),
        },
    }
    write_json(out_dir / TRACE_EVAL_METRICS, metrics)
    section = trace_eval_report_section(metrics)
    if append_report:
        append_trace_eval_report(out_dir / ORCH_REPORT, section)
    return metrics


def add_trace_eval_subcommand(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("orch-trace-eval", help="Evaluate LLM orchestration trace quality against the deterministic template.")
    parser.add_argument("--arms", default="system1,system2")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--sample-sidebyside", type=int, default=15)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument(
        "--human-sidebyside",
        choices=["pending", "clearly_better", "not_clearly_better"],
        default="pending",
        help="Manual Principal spot-check outcome; default keeps STUNNING unavailable.",
    )
    parser.add_argument("--no-append-report", action="store_true")


def handle_trace_eval_command(args: argparse.Namespace, _paths: SubstratePaths, out_dir: Path) -> int | None:
    if args.cmd != "orch-trace-eval":
        return None
    metrics = run_trace_eval(
        out_dir=out_dir,
        arms=parse_arms(args.arms),
        seed=args.seed,
        sample_sidebyside=args.sample_sidebyside,
        num_tasks=args.num_tasks,
        human_sidebyside=args.human_sidebyside,
        append_report=not args.no_append_report,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    print(trace_eval_report_section(metrics), flush=True)
    print("Branch: system2", flush=True)
    return 0 if metrics.get("verdict") != "RED" else 2
