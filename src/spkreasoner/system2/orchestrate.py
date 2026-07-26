from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import re
import socket
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

import numpy as np

from .calibration import CalibrationBundle
from .core import TAU_CONFIDENT, TIERS, binary_label, mask_id, strength_label
from .data import DEFAULT_MAIN_REPO, DEFAULT_OUT_DIR, SEED, SubstratePaths, iter_jsonl, load_jsonl, load_t1, write_json, write_jsonl
from .metrics import metric_block
from .planner import parse_planner_actions
from .schema import TRACE_SCHEMA_VERSION, decision_payload
from .verifier import verify_trace

SCHEMA = "spkreasoner.system2.orchestration.v1"
ORCH_REPORT = "report_orch.md"
ORCH_METRICS = "metrics_orch.json"
ORCH_TRACES = "orch_traces.jsonl"
ORCH_SHARD_DIR = "orch_shards"
QWEN3_OMNI_PATH = Path(
    "/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile/models/hf/Qwen/Qwen3-Omni-30B-A3B-Instruct"
)
VOX1O_ROOT = Path(
    "/scratch/project_465002316/junyi/sv/CSL2026/wespeaker_hubert/examples/voxceleb/v5_prune_and_pack/data/vox1"
)
VOX1_LMDB = Path(
    os.environ.get(
        "B2_VOX1_LMDB",
        "/scratch/project_465002316/junyi/spktag/dataset/lmdb/wespeaker_vox1.lmdb",
    )
)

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


def require_b1_green(out_dir: Path) -> dict[str, Any]:
    required = [
        out_dir / "metrics_b1.json",
        out_dir / "b1_trial_lrs.jsonl",
        out_dir / "b1_traces_full.jsonl",
        out_dir / "calibration" / "calibration.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"B1 prerequisites missing: {missing}")
    metrics = json.loads((out_dir / "metrics_b1.json").read_text(encoding="utf-8"))
    if metrics.get("status") != "GREEN" or not bool((metrics.get("gate") or {}).get("green")):
        raise RuntimeError(f"B1 is not GREEN: status={metrics.get('status')} gate={metrics.get('gate')}")
    return metrics


def trace_row(trace: Mapping[str, Any]) -> dict[str, Any]:
    claim = trace.get("claim") or {}
    return {
        "trial_index": int(claim["trial_id"]),
        "enroll": str(claim["enroll_utt"]),
        "test": str(claim["test_utt"]),
        "label": int(claim.get("label", 0)),
        "hard_same_gender_accent": bool(claim.get("hard_same_gender_accent", False)),
    }


def evidence_by_tier(trace: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["tier"]): copy.deepcopy(dict(item)) for item in trace.get("evidence") or []}


def llrs_from_evidence(evidence: Iterable[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {str(item["tier"]): np.asarray([float(item["log_lr"])], dtype=np.float64) for item in evidence}


def fuse_evidence(calibration: CalibrationBundle, evidence: list[dict[str, Any]], tiers: list[str]) -> float:
    if not tiers:
        return 0.0
    return float(calibration.fuse(llrs_from_evidence(evidence), tuple(tiers))[0])


def confidence_correct_step(step_fusions: list[dict[str, Any]], label: int) -> int | None:
    for step in step_fusions:
        log_lr = float(step["log_lr"])
        correct = int(log_lr >= 0.0) == int(label)
        if abs(log_lr) > TAU_CONFIDENT and correct:
            return int(step["tiers_revealed"])
    return None


def hard_flags_for_traces(traces: list[dict[str, Any]], paths: SubstratePaths) -> dict[str, bool]:
    trait_path = paths.pitchfix / "cache" / "t1.jsonl"
    if not trait_path.exists():
        return {}
    traits = load_t1(trait_path)
    out: dict[str, bool] = {}
    for trace in traces:
        claim = trace.get("claim") or {}
        if int(claim.get("label", 0)) != 0:
            out[str(claim.get("trial_id"))] = False
            continue
        left = traits.get(str(claim.get("enroll_utt")), {})
        right = traits.get(str(claim.get("test_utt")), {})
        out[str(claim.get("trial_id"))] = bool(left.get("gender") == right.get("gender") and left.get("accent") == right.get("accent"))
    return out


def enrich_row_with_subset(row: dict[str, Any], subset_row: Mapping[str, Any] | None) -> dict[str, Any]:
    if subset_row is None:
        return row
    out = dict(row)
    for key in ("subset_index", "hard_same_gender_accent", "enroll_traits", "test_traits"):
        if key in subset_row:
            out[key] = subset_row[key]
    return out


def state_payload(
    row: Mapping[str, Any],
    revealed: list[dict[str, Any]],
    remaining: list[str],
    current_log_lr: float | None,
    budget_remaining: int,
) -> dict[str, Any]:
    tiers: list[dict[str, Any]] = []
    for item in revealed:
        values = copy.deepcopy(item.get("values") or {})
        if item["tier"] == "T1":
            values["enroll_traits"] = row.get("enroll_traits") or {}
            values["test_traits"] = row.get("test_traits") or {}
        tiers.append(
            {
                "tier": item["tier"],
                "tool_name": item["tool_name"],
                "score": format_float(item["score"]),
                "log_lr": format_float(item["log_lr"]),
                "strength": strength_label(float(item["log_lr"])),
                "values": values,
                "provenance": item.get("provenance") or {},
            }
        )
    fused = None
    if current_log_lr is not None:
        fused = {
            "log_lr": format_float(current_log_lr),
            "label": binary_label(current_log_lr),
            "strength": strength_label(current_log_lr),
        }
    return {
        "claim": {
            "trial_id": str(row["trial_index"]),
            "claim": "same speaker?",
            "enroll_utt": str(row["enroll"]),
            "test_utt": str(row["test"]),
        },
        "revealed_tiers": tiers,
        "remaining_tools": [f"compare_{tier}" for tier in remaining],
        "budget_remaining": int(budget_remaining),
        "current_fusion_over_revealed": fused,
    }


def policy_prompt(state: Mapping[str, Any], *, audio_on: bool) -> str:
    audio_line = (
        "You also receive the enroll and test audio as orchestration context only."
        if audio_on
        else "You do not receive audio in this arm."
    )
    schema = {"tool": "compare_T1"}
    return (
        "You are the planner for an auditable speaker-verification investigation.\n"
        f"{audio_line}\n\n"
        "IRON LAW:\n"
        "- Deterministic tools produce all perceptual values, scores, log-LRs, and the final verdict.\n"
        "- You only choose the next orchestration action: reveal one remaining tier or STOP.\n"
        "- Never infer an attribute, score, exemplar, speaker identity, or verdict from audio.\n"
        "- Never describe how the speakers or voices sound.\n\n"
        "Available actions are exactly one JSON object:\n"
        '- {"tool":"compare_T1"} or {"tool":"compare_T2"} or {"tool":"compare_T3"} for a remaining tool.\n'
        '- {"name":"STOP"} only after at least one tier has been revealed.\n'
        "Use STOP when the current fused evidence is already sufficient or the remaining budget should be preserved.\n"
        "When named tiers are inconclusive or conflict, reveal T3 because it is the calibrated residual carrier.\n"
        "Return only the JSON object and stop. Example shape:\n"
        f"{json.dumps(schema)}\n\n"
        "Current structured state:\n"
        f"{json.dumps(state, ensure_ascii=False, sort_keys=True)}"
    )


def narration_prompt(row: Mapping[str, Any], trace: Mapping[str, Any], actions: list[dict[str, Any]]) -> str:
    no_value_schema = {"planner_note": "<35-55 words, no numbers, no ids, no audio or sound claims>"}
    safe_state = {
        "trial_id": str(row["trial_index"]),
        "path": [action["action"] for action in actions if action.get("applied")],
        "revealed_tiers": list((trace.get("plan") or {}).get("revealed_tiers") or []),
        "final_label": (trace.get("decision") or {}).get("label"),
        "final_strength": (trace.get("decision") or {}).get("strength"),
        "instruction": "Write only high-level investigation prose. Do not repeat any numbers, exemplar ids, utterance ids, or perceptual/audio claims.",
    }
    return (
        "You are writing the prose around a deterministic forensic trace.\n"
        "Do not provide the verdict, numbers, exemplar ids, or any perceptual/audio claim; those will be inserted by the renderer.\n"
        "Write only one JSON object matching this schema, then stop:\n"
        f"{json.dumps(no_value_schema, ensure_ascii=False)}\n\n"
        "Structured path context:\n"
        f"{json.dumps(safe_state, ensure_ascii=False, sort_keys=True)}"
    )


def parse_planner_note(raw_response: str) -> dict[str, Any]:
    stripped = raw_response.strip()
    if not stripped:
        return {"parse_mode": "empty", "planner_note": ""}
    decoder = json.JSONDecoder()
    for start in [0] + [match.start() for match in re.finditer(r"\{", stripped)]:
        try:
            value, _end = decoder.raw_decode(stripped[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return {"parse_mode": "json", "planner_note": str(value.get("planner_note") or "").strip(), "object": value}
    return {"parse_mode": "raw", "planner_note": stripped}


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


def rendered_report(
    row: Mapping[str, Any],
    trace: Mapping[str, Any],
    actions: list[dict[str, Any]],
    step_fusions: list[dict[str, Any]],
    planner_note: str,
) -> str:
    plan = trace.get("plan") or {}
    decision = trace.get("decision") or {}
    revealed = list(plan.get("revealed_tiers") or [])
    path = " -> ".join(f"compare_{tier}" for tier in revealed)
    conflict = bool(plan.get("conflict_flag"))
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
        lines.append("Conflict flag: named tiers and residual tier lean in opposite directions.")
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
    decisive = decisive_tier(trace)
    lines.append(
        f"Final calibrated fusion over revealed tiers ({mask_id(tuple(revealed))}) gives {decision.get('label')} "
        f"with {decision.get('strength')} strength at fused log-LR {format_float(decision.get('log_lr', 0.0))}; "
        f"decisive tier by absolute revealed log-LR is {decisive}."
    )
    if step_fusions:
        steps = ", ".join(f"{step['tiers_revealed']} tiers: {format_float(step['log_lr'])}" for step in step_fusions)
        lines.append(f"Stepwise fused log-LR: {steps}.")
    return " ".join(line for line in lines if line.strip())


def decisive_tier(trace: Mapping[str, Any]) -> str:
    evidence = trace.get("evidence") or []
    if not evidence:
        return ""
    return str(max(evidence, key=lambda item: abs(float(item.get("log_lr", 0.0))))["tier"])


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
    if PERCEPTUAL_CLAIM_RE.search(report):
        failures.append("perceptual_audio_claim")
        details["perceptual_match"] = PERCEPTUAL_CLAIM_RE.search(report).group(0)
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


class Policy(Protocol):
    name: str
    arm: str

    def next_action(self, state: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        ...

    def planner_note(self, row: Mapping[str, Any], trace: Mapping[str, Any], actions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        ...


@dataclass
class FixedPolicy:
    name: str
    tiers: tuple[str, ...]
    arm: str = "system0"

    def next_action(self, state: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        revealed = {str(item["tier"]) for item in state.get("revealed_tiers") or []}
        for tier in self.tiers:
            if tier not in revealed:
                return f"compare_{tier}", {"source": "deterministic_fixed"}
        return "STOP", {"source": "deterministic_fixed"}

    def planner_note(self, row: Mapping[str, Any], trace: Mapping[str, Any], actions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        return "The fixed policy exposed its configured comparator set and then deferred the verdict to calibrated fusion.", {
            "source": "deterministic_template"
        }


@dataclass
class ConfidenceCascadePolicy:
    tau: float
    name: str = "system0_confidence_cascade"
    arm: str = "system0"
    tiers: tuple[str, ...] = TIERS

    def next_action(self, state: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        revealed = [str(item["tier"]) for item in state.get("revealed_tiers") or []]
        current = state.get("current_fusion_over_revealed")
        if current is not None and abs(float(current["log_lr"])) > float(self.tau):
            return "STOP", {"source": "deterministic_cascade", "tau": float(self.tau)}
        for tier in self.tiers:
            if tier not in revealed:
                return f"compare_{tier}", {"source": "deterministic_cascade", "tau": float(self.tau)}
        return "STOP", {"source": "deterministic_cascade", "tau": float(self.tau)}

    def planner_note(self, row: Mapping[str, Any], trace: Mapping[str, Any], actions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        return "The confidence cascade stopped only after the revealed calibrated evidence crossed its threshold or the tier budget was exhausted.", {
            "source": "deterministic_template",
            "tau": float(self.tau),
        }


class ScriptedPolicy:
    def __init__(self, actions: Iterable[str], *, name: str = "scripted_policy", arm: str = "test") -> None:
        self.actions = list(actions)
        self.name = name
        self.arm = arm
        self.idx = 0

    def next_action(self, state: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.idx >= len(self.actions):
            return "STOP", {"source": "scripted"}
        action = self.actions[self.idx]
        self.idx += 1
        return action, {"source": "scripted"}

    def planner_note(self, row: Mapping[str, Any], trace: Mapping[str, Any], actions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        return "Scripted test policy note.", {"source": "scripted"}


@dataclass(frozen=True)
class AudioSample:
    utt_id: str
    waveform: np.ndarray
    sample_rate: int


class Vox1AudioResolver:
    def __init__(self, lmdb_path: Path = VOX1_LMDB, vox1_root: Path = VOX1O_ROOT) -> None:
        self.lmdb_path = lmdb_path
        self.vox1_root = vox1_root
        self.wav_scp = self._load_wav_scp(vox1_root / "wav.scp")
        self.env: Any | None = None

    @staticmethod
    def _load_wav_scp(path: Path) -> dict[str, str]:
        if not path.exists():
            return {}
        out: dict[str, str] = {}
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.rstrip("\n")
                if not line:
                    continue
                key, value = line.split(maxsplit=1)
                out[key] = value
        return out

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    def _env(self) -> Any:
        if self.env is None:
            import lmdb

            if not self.lmdb_path.exists():
                raise FileNotFoundError(f"Vox1 LMDB not found: {self.lmdb_path}")
            self.env = lmdb.open(str(self.lmdb_path), readonly=True, lock=False, readahead=False, max_readers=8)
        return self.env

    def _key_candidates(self, utt_id: str) -> list[str]:
        base = utt_id[:-4] if utt_id.endswith(".wav") else utt_id
        keys: list[str] = []
        for key in [self.wav_scp.get(utt_id, ""), utt_id, base, f"voxceleb1/{utt_id}", f"voxceleb1/{base}"]:
            if key and key not in keys:
                keys.append(key)
        return keys

    def load(self, utt_id: str, sample_rate: int = 16000) -> AudioSample:
        import soundfile as sf

        env = self._env()
        tried = self._key_candidates(utt_id)
        with env.begin() as txn:
            for key in tried:
                data = txn.get(key.encode("utf-8"))
                if data is None:
                    continue
                audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
                waveform = resample_mono(audio, int(sr), sample_rate)
                return AudioSample(utt_id=utt_id, waveform=waveform, sample_rate=sample_rate)
        raise KeyError(f"audio not found for utt_id={utt_id}; tried={tried[:5]}")


def resample_mono(audio: np.ndarray, sample_rate: int, target_rate: int) -> np.ndarray:
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sample_rate == target_rate:
        return np.ascontiguousarray(y, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(int(sample_rate), int(target_rate))
        y = resample_poly(y, target_rate // gcd, sample_rate // gcd).astype(np.float32)
    except Exception:
        old_t = np.linspace(0.0, 1.0, num=max(1, y.shape[0]), endpoint=False)
        new_len = max(1, int(round(y.shape[0] * target_rate / max(1, sample_rate))))
        new_t = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        y = np.interp(new_t, old_t, y).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


class Qwen3OmniClient:
    engine = "qwen3_omni"

    def __init__(
        self,
        model_path: Path = QWEN3_OMNI_PATH,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        attn_implementation: str = "eager",
        allow_cpu: bool = False,
    ) -> None:
        import torch

        if not allow_cpu and not torch.cuda.is_available():
            raise RuntimeError("Qwen3-Omni orchestration requires a CUDA/ROCm GPU; torch.cuda.is_available() is false")
        from transformers import Qwen3OmniMoeProcessor, Qwen3OmniMoeThinkerForConditionalGeneration

        self.torch = torch
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(str(model_path), trust_remote_code=False)
        dtype = self._parse_dtype(torch_dtype)
        kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            "attn_implementation": attn_implementation,
            "trust_remote_code": False,
        }
        if device_map and device_map != "none":
            kwargs["device_map"] = device_map
        self.model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(str(model_path), **kwargs)
        if not device_map or device_map == "none":
            self.model = self.model.to("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

    def _parse_dtype(self, value: str) -> Any:
        torch = self.torch
        if value == "auto":
            return torch.bfloat16 if torch.cuda.is_available() else torch.float32
        if value in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if value in {"fp16", "float16"}:
            return torch.float16
        if value in {"fp32", "float32"}:
            return torch.float32
        raise ValueError(f"Unsupported torch dtype: {value}")

    def _device(self) -> Any:
        torch = self.torch
        try:
            return torch.device(self.model.device)
        except Exception:
            pass
        try:
            return torch.device(self.model.thinker.device)
        except Exception:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _model_dtype(self) -> Any:
        torch = self.torch
        try:
            return next(self.model.parameters()).dtype
        except StopIteration:
            return torch.bfloat16 if torch.cuda.is_available() else torch.float32

    def _decode(self, inputs: Any, max_new_tokens: int, temperature: float) -> str:
        torch = self.torch
        inputs = inputs.to(self._device())
        if "input_features" in inputs and torch.is_floating_point(inputs["input_features"]):
            inputs["input_features"] = inputs["input_features"].to(dtype=self._model_dtype())
        kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0.0}
        if temperature > 0.0:
            kwargs["temperature"] = temperature
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        if isinstance(output, tuple):
            output = output[0]
        prompt_len = int(inputs["input_ids"].shape[1])
        return self.processor.batch_decode(
            output[:, prompt_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    def generate_text(self, prompt: str, max_new_tokens: int = 80, temperature: float = 0.0) -> str:
        conversation = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You orchestrate deterministic forensic speaker-verification tools without judging identity.",
                    }
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]
        chat_text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=chat_text, return_tensors="pt", padding=True)
        return self._decode(inputs, max_new_tokens=max_new_tokens, temperature=temperature)

    def generate_audio(
        self,
        enroll_audio: np.ndarray,
        test_audio: np.ndarray,
        sample_rate: int,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.0,
    ) -> str:
        conversation = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You orchestrate deterministic forensic speaker-verification tools without making auditory identity judgements.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "audio"},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        chat_text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(
            text=chat_text,
            audio=[enroll_audio, test_audio],
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        )
        return self._decode(inputs, max_new_tokens=max_new_tokens, temperature=temperature)


class QwenPolicy:
    def __init__(
        self,
        client: Qwen3OmniClient,
        *,
        arm: str,
        audio_on: bool,
        resolver: Vox1AudioResolver | None = None,
        sample_rate: int = 16000,
        max_new_tokens: int = 80,
        narration_tokens: int = 120,
        temperature: float = 0.0,
    ) -> None:
        self.client = client
        self.arm = arm
        self.audio_on = audio_on
        self.resolver = resolver
        self.sample_rate = sample_rate
        self.max_new_tokens = max_new_tokens
        self.narration_tokens = narration_tokens
        self.temperature = temperature
        self.name = f"{arm}_qwen3_omni_{'audio_on' if audio_on else 'audio_off'}"
        self.audio_cache: dict[str, AudioSample] = {}

    def _audio_pair(self, row: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.audio_on:
            return None
        if self.resolver is None:
            raise RuntimeError("audio_on policy requires Vox1AudioResolver")
        out = []
        for key in (str(row["enroll"]), str(row["test"])):
            if key not in self.audio_cache:
                self.audio_cache[key] = self.resolver.load(key, sample_rate=self.sample_rate)
            out.append(self.audio_cache[key].waveform)
        return out[0], out[1]

    def _generate(self, prompt: str, row: Mapping[str, Any], *, max_new_tokens: int) -> str:
        pair = self._audio_pair(row)
        if pair is None:
            return self.client.generate_text(prompt, max_new_tokens=max_new_tokens, temperature=self.temperature)
        return self.client.generate_audio(
            pair[0],
            pair[1],
            self.sample_rate,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=self.temperature,
        )

    def next_action(self, state: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        prompt = policy_prompt(state, audio_on=self.audio_on)
        started = time.time()
        raw = self._generate(prompt, row, max_new_tokens=self.max_new_tokens)
        try:
            actions = parse_planner_actions(raw)
            action = actions[0]
            parsed = True
            error = None
        except Exception as exc:
            action = "STOP"
            parsed = False
            error = str(exc)
        return action, {
            "source": self.name,
            "raw_response": raw,
            "parsed": parsed,
            "parse_error": error,
            "elapsed_sec": round(time.time() - started, 3),
        }

    def planner_note(self, row: Mapping[str, Any], trace: Mapping[str, Any], actions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        prompt = narration_prompt(row, trace, actions)
        started = time.time()
        raw = self._generate(prompt, row, max_new_tokens=self.narration_tokens)
        parsed = parse_planner_note(raw)
        return str(parsed.get("planner_note") or "").strip(), {
            "source": self.name,
            "raw_response": raw,
            "parsed": parsed,
            "elapsed_sec": round(time.time() - started, 3),
        }


def conflict_flag(revealed: list[dict[str, Any]]) -> bool:
    by_tier = {str(item["tier"]): float(item["log_lr"]) for item in revealed}
    if not all(tier in by_tier for tier in TIERS):
        return False
    named = [by_tier["T1"], by_tier["T2"]]
    if not (all(value >= 0.0 for value in named) or all(value < 0.0 for value in named)):
        return False
    return (named[0] >= 0.0) != (by_tier["T3"] >= 0.0)


def legalize_action(action: str, revealed: list[str], remaining: list[str]) -> tuple[str, bool, str | None]:
    if action == "STOP":
        if revealed:
            return action, True, None
        if remaining:
            return f"compare_{remaining[-1]}", False, "STOP_before_any_tier"
        return action, False, "STOP_before_any_tier"
    if action.startswith("compare_"):
        tier = action.split("_", 1)[1]
        if tier in remaining:
            return action, True, None
        if tier in revealed:
            if remaining:
                return f"compare_{remaining[0]}", False, "duplicate_reveal"
            return "STOP", False, "duplicate_reveal"
        if remaining:
            return f"compare_{remaining[0]}", False, "unknown_tier"
        return "STOP", False, "unknown_tier"
    if remaining:
        return f"compare_{remaining[0]}", False, "unknown_action"
    return "STOP", False, "unknown_action"


def build_trace(
    row: Mapping[str, Any],
    full_trace: Mapping[str, Any],
    revealed: list[dict[str, Any]],
    revealed_tiers: list[str],
    calibration: CalibrationBundle,
    policy: Policy,
    actions: list[dict[str, Any]],
    budget: int,
) -> dict[str, Any]:
    final_log_lr = fuse_evidence(calibration, revealed, revealed_tiers)
    key = mask_id(tuple(revealed_tiers))
    trace = {
        "claim": {
            "schema_version": TRACE_SCHEMA_VERSION,
            "trial_id": str(row["trial_index"]),
            "claim": "same speaker?",
            "enroll_utt": str(row["enroll"]),
            "test_utt": str(row["test"]),
            "label": int(row["label"]),
        },
        "plan": {
            "planner": policy.name,
            "arm": policy.arm,
            "revealed_tiers": list(revealed_tiers),
            "budget": int(budget),
            "actions": actions,
            "conflict_flag": conflict_flag(revealed),
        },
        "evidence": copy.deepcopy(revealed),
        "decision": decision_payload(final_log_lr, calibration.fusion_heads[key].head_id),
        "verify": {"checked_by": "spkreasoner.system2.verifier"},
    }
    trace["verify"].update(verify_trace(trace, calibration))
    return trace


def run_trial(
    row: Mapping[str, Any],
    full_trace: Mapping[str, Any],
    calibration: CalibrationBundle,
    policy: Policy,
    *,
    budget: int = 3,
) -> dict[str, Any]:
    all_evidence = evidence_by_tier(full_trace)
    revealed: list[dict[str, Any]] = []
    revealed_tiers: list[str] = []
    actions: list[dict[str, Any]] = []
    step_fusions: list[dict[str, Any]] = []
    action_legal = True
    current_log_lr: float | None = None

    for step_idx in range(1, budget + 2):
        remaining = [tier for tier in TIERS if tier not in revealed_tiers]
        state = state_payload(row, revealed, remaining, current_log_lr, budget - len(revealed_tiers))
        raw_action, meta = policy.next_action(state, row)
        action, legal, repair_reason = legalize_action(raw_action, revealed_tiers, remaining)
        action_legal = action_legal and legal
        record = {
            "step": step_idx,
            "raw_action": raw_action,
            "action": action,
            "legal": bool(legal),
            "repair_reason": repair_reason,
            "applied": False,
            **meta,
        }
        if action == "STOP":
            record["applied"] = True
            actions.append(record)
            break
        tier = action.split("_", 1)[1]
        if tier not in all_evidence:
            record["legal"] = False
            record["repair_reason"] = "missing_b1_evidence"
            action_legal = False
            actions.append(record)
            break
        revealed_tiers.append(tier)
        revealed.append(copy.deepcopy(all_evidence[tier]))
        current_log_lr = fuse_evidence(calibration, revealed, revealed_tiers)
        step_fusions.append(
            {
                "tiers_revealed": len(revealed_tiers),
                "revealed_tiers": list(revealed_tiers),
                "log_lr": current_log_lr,
                "label": binary_label(current_log_lr),
                "strength": strength_label(current_log_lr),
            }
        )
        record["applied"] = True
        record["post_fusion"] = step_fusions[-1]
        actions.append(record)
        if len(revealed_tiers) >= budget:
            break

    if not revealed_tiers:
        tier = "T3"
        revealed_tiers.append(tier)
        revealed.append(copy.deepcopy(all_evidence[tier]))
        current_log_lr = fuse_evidence(calibration, revealed, revealed_tiers)
        step_fusions.append(
            {
                "tiers_revealed": 1,
                "revealed_tiers": list(revealed_tiers),
                "log_lr": current_log_lr,
                "label": binary_label(current_log_lr),
                "strength": strength_label(current_log_lr),
            }
        )
        actions.append(
            {
                "step": len(actions) + 1,
                "raw_action": "fallback_compare_T3",
                "action": "compare_T3",
                "legal": False,
                "repair_reason": "empty_policy_path",
                "applied": True,
                "source": "safety_fallback",
                "post_fusion": step_fusions[-1],
            }
        )
        action_legal = False

    trace = build_trace(row, full_trace, revealed, revealed_tiers, calibration, policy, actions, budget)
    planner_note, note_meta = policy.planner_note(row, trace, actions)
    report = rendered_report(row, trace, actions, step_fusions, planner_note)
    faithfulness = faithfulness_check(report, trace, step_fusions, action_legal=action_legal)
    decision = trace["decision"]
    label = int(row["label"])
    final_log_lr = float(decision["log_lr"])
    return {
        "schema": SCHEMA,
        "arm": policy.arm,
        "policy": policy.name,
        "node": socket.gethostname(),
        "trial_id": str(row["trial_index"]),
        "trial_index": int(row["trial_index"]),
        "subset_index": int(row["subset_index"]) if "subset_index" in row else None,
        "label": label,
        "hard_same_gender_accent": bool(row.get("hard_same_gender_accent", False)),
        "enroll": str(row["enroll"]),
        "test": str(row["test"]),
        "revealed_tiers": list(revealed_tiers),
        "tiers_revealed_count": len(revealed_tiers),
        "t3_revealed": "T3" in revealed_tiers,
        "actions_legal": bool(action_legal),
        "step_fusions": step_fusions,
        "tiers_to_confident_correct": confidence_correct_step(step_fusions, label),
        "verdict": decision["label"],
        "strength": decision["strength"],
        "fused_log_lr": final_log_lr,
        "correct": int(final_log_lr >= 0.0) == label,
        "trace": trace,
        "narration": {
            "report": report,
            "planner_note": planner_note,
            "planner_note_meta": note_meta,
            "faithfulness": faithfulness,
        },
    }


def run_policy_on_traces(
    traces: list[dict[str, Any]],
    calibration: CalibrationBundle,
    policy: Policy,
    *,
    paths: SubstratePaths,
    subset_rows: Mapping[str, Mapping[str, Any]] | None = None,
    budget: int = 3,
    progress_every: int = 1000,
) -> list[dict[str, Any]]:
    hard_flags = hard_flags_for_traces(traces, paths)
    out: list[dict[str, Any]] = []
    for idx, trace in enumerate(traces, start=1):
        row = trace_row(trace)
        row["hard_same_gender_accent"] = hard_flags.get(str(row["trial_index"]), False)
        row = enrich_row_with_subset(row, subset_rows.get(str(row["trial_index"])) if subset_rows else None)
        out.append(run_trial(row, trace, calibration, policy, budget=budget))
        if progress_every and (idx == len(traces) or idx % progress_every == 0):
            print(
                json.dumps(
                    {
                        "event": "orch_progress",
                        "policy": policy.name,
                        "processed": idx,
                        "total": len(traces),
                        "node": socket.gethostname(),
                    }
                ),
                flush=True,
            )
    return out


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
    scores = np.asarray([float(row["fused_log_lr"]) for row in rows], dtype=np.float64)
    metrics = metric_block(scores, labels)
    tier_counts = np.asarray([int(row["tiers_revealed_count"]) for row in rows], dtype=np.float64)
    confident_steps = [row.get("tiers_to_confident_correct") for row in rows if row.get("tiers_to_confident_correct") is not None]
    hard_mask = np.asarray([int(row["label"]) == 0 and bool(row.get("hard_same_gender_accent")) for row in rows], dtype=bool)
    t3 = np.asarray([bool(row.get("t3_revealed")) for row in rows], dtype=bool)
    faithful = [bool(((row.get("narration") or {}).get("faithfulness") or {}).get("passed")) for row in rows]
    legal = [bool(row.get("actions_legal")) for row in rows]
    return {
        "trial_count": len(rows),
        "metrics": metrics,
        "avg_tiers_revealed": float(np.mean(tier_counts)) if len(tier_counts) else float("nan"),
        "avg_tiers_to_confident_correct_decision": float(np.mean(confident_steps)) if confident_steps else None,
        "confident_correct_rate": float(len(confident_steps) / max(1, len(rows))),
        "t3_escalation_rate_hard_same_gender_accent_nontargets": float(np.mean(t3[hard_mask])) if np.any(hard_mask) else None,
        "hard_same_gender_accent_nontarget_count": int(np.sum(hard_mask)),
        "faithfulness": {
            "pass": int(np.sum(faithful)),
            "total": len(faithful),
            "pass_rate": float(np.mean(faithful)) if faithful else 0.0,
            "failure_counts": dict(
                sorted(
                    Counter(
                        failure
                        for row in rows
                        for failure in (((row.get("narration") or {}).get("faithfulness") or {}).get("failures") or [])
                    ).items()
                )
            ),
        },
        "action_legality": {
            "pass": int(np.sum(legal)),
            "total": len(legal),
            "pass_rate": float(np.mean(legal)) if legal else 0.0,
        },
    }


def cascade_tau_grid() -> list[float]:
    return [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]


def run_system0_full(paths: SubstratePaths, out_dir: Path, *, tau_values: Iterable[float] | None = None) -> dict[str, Any]:
    require_b1_green(out_dir)
    calibration = load_calibration(out_dir)
    traces = load_b1_traces(out_dir)
    tau_values = list(tau_values or cascade_tau_grid())
    arms: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []

    policies: list[Policy] = [
        FixedPolicy(name="system0_reveal_all", tiers=TIERS),
        FixedPolicy(name="system0_t3_only", tiers=("T3",)),
    ]
    for policy in policies:
        rows = run_policy_on_traces(traces, calibration, policy, paths=paths)
        arms[policy.name] = summarize_results(rows)
        all_rows.extend(rows[: min(25, len(rows))])

    cascade_points = []
    for tau in tau_values:
        policy = ConfidenceCascadePolicy(float(tau))
        policy.name = f"system0_confidence_cascade_tau_{tau:g}"
        rows = run_policy_on_traces(traces, calibration, policy, paths=paths)
        summary = summarize_results(rows)
        point = {
            "policy": policy.name,
            "tau": float(tau),
            "eer": summary["metrics"]["eer"],
            "cllr_min": summary["metrics"]["cllr_min"],
            "cllr_actual": summary["metrics"]["cllr_actual"],
            "avg_tiers_revealed": summary["avg_tiers_revealed"],
            "t3_escalation_rate_hard_same_gender_accent_nontargets": summary[
                "t3_escalation_rate_hard_same_gender_accent_nontargets"
            ],
        }
        cascade_points.append(point)
        arms[policy.name] = summary
    write_jsonl(out_dir / ORCH_TRACES, all_rows)
    return {
        "schema": SCHEMA,
        "status": "GREEN",
        "node": socket.gethostname(),
        "trial_count": len(traces),
        "system0": arms,
        "cost_accuracy_curve": {
            "fixed_points": [
                {
                    "policy": "system0_reveal_all",
                    "avg_tiers_revealed": arms["system0_reveal_all"]["avg_tiers_revealed"],
                    "eer": arms["system0_reveal_all"]["metrics"]["eer"],
                },
                {
                    "policy": "system0_t3_only",
                    "avg_tiers_revealed": arms["system0_t3_only"]["avg_tiers_revealed"],
                    "eer": arms["system0_t3_only"]["metrics"]["eer"],
                },
            ],
            "cascade": cascade_points,
        },
        "artifacts": {
            "sample_traces": str(out_dir / ORCH_TRACES),
        },
    }


def choose_subset(
    out_dir: Path,
    *,
    sample: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    rows = load_jsonl(out_dir / "b2_subset.jsonl")
    if sample is None or sample >= len(rows):
        return rows
    hard = [row for row in rows if int(row.get("label", 0)) == 0 and bool(row.get("hard_same_gender_accent"))]
    target = [row for row in rows if int(row.get("label", 0)) == 1]
    other = [row for row in rows if row not in hard and row not in target]
    rng = np.random.default_rng(seed)
    n_hard = min(len(hard), sample // 2)
    n_target = min(len(target), sample - n_hard)
    selected: list[dict[str, Any]] = []
    for source, count in [(hard, n_hard), (target, n_target)]:
        if count > 0:
            idx = rng.choice(np.arange(len(source)), size=count, replace=False)
            selected.extend(source[int(item)] for item in idx)
    remaining = sample - len(selected)
    if remaining > 0 and other:
        idx = rng.choice(np.arange(len(other)), size=min(remaining, len(other)), replace=False)
        selected.extend(other[int(item)] for item in idx)
    rng.shuffle(selected)
    return selected


def run_llm_arm(args: argparse.Namespace, *, audio_on: bool) -> int:
    out_dir = Path(args.out_dir)
    require_b1_green(out_dir)
    calibration = load_calibration(out_dir)
    trace_index = load_b1_trace_index(out_dir)
    subset = choose_subset(out_dir, sample=args.sample, seed=args.seed)
    if args.task_id is not None and args.num_tasks is not None:
        subset = [row for idx, row in enumerate(subset) if idx % int(args.num_tasks) == int(args.task_id)]
    preflight = model_preflight(Path(args.model_path))
    write_json(out_dir / "orch_qwen_preflight.json", preflight)
    if preflight.get("status") == "compute_unavailable_no_cuda" and not args.allow_cpu:
        print(
            json.dumps(
                {
                    "event": "orch_llm_preflight_failed",
                    "arm": "system2" if audio_on else "system1",
                    "reason": "Qwen3-Omni orchestration requires a CUDA/ROCm GPU; torch.cuda.is_available() is false",
                    "preflight": preflight,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 2
    if preflight.get("status") == "model_path_missing":
        print(
            json.dumps(
                {
                    "event": "orch_llm_preflight_failed",
                    "arm": "system2" if audio_on else "system1",
                    "reason": "Qwen3-Omni model path is missing",
                    "preflight": preflight,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 2
    client = Qwen3OmniClient(
        Path(args.model_path),
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        allow_cpu=args.allow_cpu,
    )
    resolver = Vox1AudioResolver() if audio_on else None
    policy = QwenPolicy(
        client,
        arm="system2" if audio_on else "system1",
        audio_on=audio_on,
        resolver=resolver,
        sample_rate=args.sample_rate,
        max_new_tokens=args.max_new_tokens,
        narration_tokens=args.narration_tokens,
        temperature=args.temperature,
    )
    shard_dir = out_dir / ORCH_SHARD_DIR
    suffix = f"{policy.arm}.shard{args.task_id}.jsonl" if args.task_id is not None else f"{policy.arm}.jsonl"
    out_path = shard_dir / suffix
    fail_path = shard_dir / suffix.replace(".jsonl", ".failures.jsonl")
    if not args.resume:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("", encoding="utf-8")
        fail_path.write_text("", encoding="utf-8")
    done = {str(row.get("trial_id")) for row in load_jsonl(out_path)} if out_path.exists() else set()
    pending = [row for row in subset if str(row["trial_index"]) not in done]
    print(
        json.dumps(
            {
                "event": "orch_llm_start",
                "arm": policy.arm,
                "audio_on": audio_on,
                "rows": len(subset),
                "pending": len(pending),
                "node": socket.gethostname(),
            }
        ),
        flush=True,
    )
    try:
        for idx, subset_row in enumerate(pending, start=len(done) + 1):
            trial_id = str(subset_row["trial_index"])
            try:
                trace = trace_index[trial_id]
                row = enrich_row_with_subset(trace_row(trace), subset_row)
                result = run_trial(row, trace, calibration, policy)
                write_jsonl_append(out_path, result)
                if idx == len(subset) or idx % args.progress_every == 0:
                    print(
                        json.dumps(
                            {
                                "event": "orch_llm_progress",
                                "arm": policy.arm,
                                "processed": idx,
                                "total": len(subset),
                                "trial_id": trial_id,
                                "faithful": result["narration"]["faithfulness"]["passed"],
                                "legal": result["actions_legal"],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
            except Exception as exc:
                failure = {
                    "schema": SCHEMA,
                    "arm": policy.arm,
                    "node": socket.gethostname(),
                    "trial_id": trial_id,
                    "subset_index": int(subset_row.get("subset_index", -1)),
                    "error_type": exc.__class__.__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                }
                write_jsonl_append(fail_path, failure)
                print(json.dumps({"event": "orch_trial_failed", **failure}, ensure_ascii=False), flush=True)
                if args.stop_on_error:
                    return 2
    finally:
        if resolver is not None:
            resolver.close()
    print(json.dumps({"event": "orch_llm_done", "path": str(out_path), "arm": policy.arm}), flush=True)
    return 0


def write_jsonl_append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
        handle.write("\n")


def load_arm_rows(out_dir: Path, arm: str, num_tasks: int | None = None) -> list[dict[str, Any]]:
    shard_dir = out_dir / ORCH_SHARD_DIR
    rows: list[dict[str, Any]] = []
    if num_tasks is None:
        path = shard_dir / f"{arm}.jsonl"
        if path.exists():
            rows.extend(load_jsonl(path))
        for path in sorted(shard_dir.glob(f"{arm}.shard*.jsonl")):
            rows.extend(load_jsonl(path))
        return rows
    for task_id in range(num_tasks):
        path = shard_dir / f"{arm}.shard{task_id}.jsonl"
        if path.exists():
            rows.extend(load_jsonl(path))
    return rows


def model_preflight(model_path: Path = QWEN3_OMNI_PATH) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model_path": str(model_path),
        "model_path_exists": model_path.exists(),
        "node": socket.gethostname(),
    }
    try:
        import torch

        payload.update(
            {
                "torch_version": str(torch.__version__),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            }
        )
    except Exception as exc:
        payload.update({"torch_import_error": "".join(traceback.format_exception_only(type(exc), exc)).strip()})
    if not payload["model_path_exists"]:
        payload["status"] = "model_path_missing"
    elif not payload.get("cuda_available", False):
        payload["status"] = "compute_unavailable_no_cuda"
    else:
        payload["status"] = "ready_for_model_load"
    return payload


def select_showcases(rows: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    faithful = [row for row in rows if bool((((row.get("narration") or {}).get("faithfulness") or {}).get("passed")))]
    strict = [
        row
        for row in faithful
        if int(row.get("label", -1)) == 0
        and bool(row.get("hard_same_gender_accent"))
        and row.get("revealed_tiers") == ["T1", "T2", "T3"]
        and bool(((row.get("trace") or {}).get("plan") or {}).get("conflict_flag"))
    ]
    relaxed = [
        row
        for row in faithful
        if int(row.get("label", -1)) == 0
        and bool(row.get("hard_same_gender_accent"))
        and "T3" in (row.get("revealed_tiers") or [])
    ]
    source = strict if len(strict) >= 3 else relaxed
    source = sorted(source, key=lambda row: float(row.get("fused_log_lr", 0.0)))
    return source[:limit]


def merge_orch(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    system0_path = out_dir / "metrics_orch_system0.json"
    if system0_path.exists():
        payload = json.loads(system0_path.read_text(encoding="utf-8"))
    else:
        payload = run_system0_full(SubstratePaths(main_repo=Path(args.main_repo)), out_dir)
        write_json(system0_path, payload)
    system1_rows = load_arm_rows(out_dir, "system1", args.num_tasks)
    system2_rows = load_arm_rows(out_dir, "system2", args.num_tasks)
    preflight = model_preflight()
    no_rows_reason = (
        "no orchestration rows found; Qwen preflight status="
        f"{preflight.get('status')} on node {preflight.get('node')}"
    )
    llm: dict[str, Any] = {}
    if system1_rows:
        llm["system1_qwen3_omni_audio_off"] = summarize_results(system1_rows)
    else:
        llm["system1_qwen3_omni_audio_off"] = {"status": "not_run", "reason": no_rows_reason}
    if system2_rows:
        llm["system2_qwen3_omni_audio_on"] = summarize_results(system2_rows)
    else:
        llm["system2_qwen3_omni_audio_on"] = {"status": "not_run", "reason": no_rows_reason}
    curve = copy.deepcopy(payload["cost_accuracy_curve"])
    if system1_rows:
        summary = llm["system1_qwen3_omni_audio_off"]
        curve.setdefault("llm_points", []).append(
            {
                "policy": "system1_qwen3_omni_audio_off",
                "avg_tiers_revealed": summary["avg_tiers_revealed"],
                "eer": summary["metrics"]["eer"],
                "subset": True,
            }
        )
    if system2_rows:
        summary = llm["system2_qwen3_omni_audio_on"]
        curve.setdefault("llm_points", []).append(
            {
                "policy": "system2_qwen3_omni_audio_on",
                "avg_tiers_revealed": summary["avg_tiers_revealed"],
                "eer": summary["metrics"]["eer"],
                "subset": True,
            }
        )
    showcase_rows = select_showcases(system2_rows) if system2_rows else select_showcases(system1_rows)
    status = orchestration_status(payload, llm)
    merged = {
        "schema": SCHEMA,
        "status": status,
        "node": socket.gethostname(),
        "system0_full": payload["system0"],
        "llm_arms": llm,
        "cost_accuracy_curve": curve,
        "model_preflight": preflight,
        "showcase_trial_ids": [row["trial_id"] for row in showcase_rows],
        "artifacts": {
            "metrics": str(out_dir / ORCH_METRICS),
            "report": str(out_dir / ORCH_REPORT),
            "system0_metrics": str(system0_path),
            "sample_traces": str(out_dir / ORCH_TRACES),
            "qwen_preflight": str(out_dir / "orch_qwen_preflight.json"),
        },
        "interpretation": {
            "path": "A_interpretability_first",
            "locked_scope_decision_date": "2026-06-05",
            "efficiency_null": "Expected: T3-only is the cheapest and best fixed policy in B1; adaptive orchestration is reported as an auditable trace, not a cost-accuracy win.",
        },
    }
    write_json(out_dir / ORCH_METRICS, merged)
    write_orch_report(out_dir / ORCH_REPORT, merged, showcase_rows)
    if system1_rows or system2_rows:
        from .trace_eval import TRACE_EVAL_METRICS, TRACE_EVAL_SIDEBYSIDE, run_trace_eval

        run_trace_eval(
            out_dir=out_dir,
            arms=["system1", "system2"],
            seed=SEED,
            sample_sidebyside=15,
            num_tasks=args.num_tasks,
            append_report=True,
        )
        merged["artifacts"]["trace_eval_metrics"] = str(out_dir / TRACE_EVAL_METRICS)
        merged["artifacts"]["trace_eval_sidebyside"] = str(out_dir / TRACE_EVAL_SIDEBYSIDE)
        write_json(out_dir / ORCH_METRICS, merged)
    return merged


def orchestration_status(system0_payload: Mapping[str, Any], llm: Mapping[str, Any]) -> str:
    system0_ok = system0_payload.get("status") == "GREEN"
    llm_rows_present = all("metrics" in block for block in llm.values())
    if not system0_ok:
        return "RED"
    if not llm_rows_present:
        return "YELLOW"
    for block in llm.values():
        if float((block.get("faithfulness") or {}).get("pass_rate", 0.0)) < 0.95:
            return "RED"
        if float((block.get("action_legality") or {}).get("pass_rate", 0.0)) < 1.0:
            return "RED"
    return "GREEN"


def metric_line(block: Mapping[str, Any]) -> str:
    metrics = block["metrics"]
    return (
        f"{100.0 * metrics['eer']:.3f} | {metrics['cllr_min']:.6f} | {metrics['cllr_actual']:.6f} | "
        f"{block['avg_tiers_revealed']:.3f} | "
        f"{format_optional(block.get('avg_tiers_to_confident_correct_decision'))} | "
        f"{format_optional(block.get('t3_escalation_rate_hard_same_gender_accent_nontargets'), percent=True)} | "
        f"{format_optional((block.get('faithfulness') or {}).get('pass_rate'), percent=True)} | "
        f"{format_optional((block.get('action_legality') or {}).get('pass_rate'), percent=True)}"
    )


def format_optional(value: Any, *, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{100.0 * number:.2f}%" if percent else f"{number:.3f}"


def write_orch_report(path: Path, payload: Mapping[str, Any], showcases: list[dict[str, Any]]) -> None:
    system0 = payload["system0_full"]
    llm = payload["llm_arms"]
    lines = [
        "# ICASSP System 2 Agentic Orchestration",
        "",
        f"STATUS: {payload['status']}",
        "",
        "## Scope Lock",
        "",
        "Path A / interpretability-first is used. The cost-accuracy null is expected and reported directly: "
        "B1 already shows T3-only is one tier and has the lowest EER, while T1+T2+T3 is slightly worse. "
        "The orchestration contribution is the auditable adaptive forensic trace, not an efficiency win.",
        "",
        "## Three-Arm Table",
        "",
        "| Arm / policy | Trials | EER % | Cllr min | Cllr actual | Avg tiers | Avg tiers to confident-correct | T3 escalation hard NT | Faithful | Legal actions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("system0_reveal_all", "system0_t3_only", "system0_confidence_cascade_tau_2"):
        block = system0[key]
        lines.append(f"| {key} | {block['trial_count']} | {metric_line(block)} |")
    for key, label in [
        ("system1_qwen3_omni_audio_off", "System 1 Qwen3-Omni audio off"),
        ("system2_qwen3_omni_audio_on", "System 2 Qwen3-Omni audio on"),
    ]:
        block = llm[key]
        if "metrics" in block:
            lines.append(f"| {label} | {block['trial_count']} | {metric_line(block)} |")
        else:
            lines.append(f"| {label} | n/a | {block.get('status', 'not_run')} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
    lines += [
        "",
        "## Cost-Accuracy Curve",
        "",
        "| Point | Tau | Avg tiers | EER % | Cllr actual |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for point in payload["cost_accuracy_curve"]["fixed_points"]:
        policy = str(point["policy"])
        block = system0[policy]
        lines.append(
            f"| {policy} | n/a | {point['avg_tiers_revealed']:.3f} | {100.0 * point['eer']:.3f} | {block['metrics']['cllr_actual']:.6f} |"
        )
    for point in payload["cost_accuracy_curve"]["cascade"]:
        lines.append(
            f"| cascade | {point['tau']:.2f} | {point['avg_tiers_revealed']:.3f} | {100.0 * point['eer']:.3f} | {point['cllr_actual']:.6f} |"
        )
    for point in payload["cost_accuracy_curve"].get("llm_points", []):
        lines.append(f"| {point['policy']} subset | n/a | {point['avg_tiers_revealed']:.3f} | {100.0 * point['eer']:.3f} | n/a |")
    preflight = payload.get("model_preflight") or {}
    lines += [
        "",
        "## Qwen Preflight",
        "",
        f"- Status: `{preflight.get('status', 'unknown')}`",
        f"- Node: `{preflight.get('node', '')}`",
        f"- Torch: `{preflight.get('torch_version', 'unknown')}`",
        f"- CUDA/ROCm available: `{preflight.get('cuda_available', False)}`; device count `{preflight.get('cuda_device_count', 0)}`",
        f"- Model path exists: `{preflight.get('model_path_exists', False)}`",
        "",
        "## Faithfulness Gate",
        "",
        "- Verdicts and strengths are rendered from the calibrated fusion head over revealed tiers.",
        "- Every reported number and residual exemplar id is inserted by the renderer and checked against tool values.",
        "- The audio-on arm may use audio only for orchestration context; perceptual/audio claims are forbidden.",
        "- Legal actions require real comparators and final fusion over revealed tiers only.",
        "",
        "## Hard Adaptive Trace Showcases",
        "",
    ]
    if not showcases:
        lines.append("No LLM adaptive showcases are available in the merged rows yet.")
        lines.append("")
    for idx, row in enumerate(showcases[:5], start=1):
        lines.extend(
            [
                f"### Showcase {idx}: trial {row['trial_id']}",
                "",
                f"- Arm: {row['arm']} / {row['policy']}",
                f"- Revealed tiers: {' -> '.join(row.get('revealed_tiers') or [])}",
                f"- Verdict: {row['verdict']} ({row['strength']}), fused log-LR {format_float(row['fused_log_lr'])}",
                f"- Conflict flag: {bool(((row.get('trace') or {}).get('plan') or {}).get('conflict_flag'))}",
                "",
                str(((row.get("narration") or {}).get("report") or "")).strip(),
                "",
            ]
        )
    lines += [
        "## Artifacts",
        "",
        f"- `{payload['artifacts']['metrics']}`",
        f"- `{payload['artifacts']['report']}`",
        f"- `{payload['artifacts']['system0_metrics']}`",
        f"- `{payload['artifacts']['sample_traces']}`",
        f"- `{payload['artifacts']['qwen_preflight']}`",
        "",
        "## Branch",
        "",
        "- `system2`",
    ]
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def add_orch_subcommands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    system0 = sub.add_parser("orch-system0", help="Run deterministic System 0 orchestration policies on full Vox1-O.")
    system0.add_argument("--tau", type=float, nargs="*", default=None)

    llm = sub.add_parser("orch-llm", help="Run a Qwen3-Omni orchestration arm on the B2 subset.")
    llm.add_argument("--arm", choices=["system1", "system2"], required=True)
    llm.add_argument("--sample", type=int, default=None)
    llm.add_argument("--seed", type=int, default=SEED)
    llm.add_argument("--task-id", type=int, default=None)
    llm.add_argument("--num-tasks", type=int, default=None)
    llm.add_argument("--model-path", type=Path, default=QWEN3_OMNI_PATH)
    llm.add_argument("--device-map", default="auto")
    llm.add_argument("--torch-dtype", default="auto")
    llm.add_argument("--attn-implementation", default="eager")
    llm.add_argument("--allow-cpu", action="store_true")
    llm.add_argument("--sample-rate", type=int, default=16000)
    llm.add_argument("--max-new-tokens", type=int, default=80)
    llm.add_argument("--narration-tokens", type=int, default=120)
    llm.add_argument("--temperature", type=float, default=0.0)
    llm.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    llm.add_argument("--stop-on-error", action="store_true")
    llm.add_argument("--progress-every", type=int, default=10)

    merge = sub.add_parser("orch-merge", help="Merge orchestration rows and write metrics_orch/report_orch.")
    merge.add_argument("--num-tasks", type=int, default=None)


def handle_orch_command(args: argparse.Namespace, paths: SubstratePaths, out_dir: Path) -> int | None:
    if args.cmd == "orch-system0":
        payload = run_system0_full(paths, out_dir, tau_values=args.tau)
        write_json(out_dir / "metrics_orch_system0.json", payload)
        merged_args = argparse.Namespace(out_dir=out_dir, main_repo=paths.main_repo, num_tasks=None)
        merged = merge_orch(merged_args)
        print((out_dir / ORCH_REPORT).read_text(encoding="utf-8"), flush=True)
        return 0 if merged["status"] in {"GREEN", "YELLOW"} else 2
    if args.cmd == "orch-llm":
        return run_llm_arm(args, audio_on=args.arm == "system2")
    if args.cmd == "orch-merge":
        merged = merge_orch(args)
        print((out_dir / ORCH_REPORT).read_text(encoding="utf-8"), flush=True)
        return 0 if merged["status"] in {"GREEN", "YELLOW"} else 2
    return None
