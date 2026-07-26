from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import socket
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", f"/tmp/{os.environ.get('USER', 'spk')}-qwen3-omni-numba")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import lmdb
import numpy as np
import soundfile as sf


REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs/system2"
SHARD_DIR = OUT_DIR / "b2_shards"
QWEN3_OMNI_PATH = Path(
    "/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile/models/hf/Qwen/Qwen3-Omni-30B-A3B-Instruct"
)
QWEN2_AUDIO_PATH = Path(
    "/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile/models/hf/Qwen/Qwen2-Audio-7B-Instruct"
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
SCHEMA = "spkreasoner.system2.b2.qwen3omni.v1"
TIERS = ("T1", "T2", "T3")
NUMERIC_TOL = 1e-3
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
NUMBER_RE = re.compile(r"(?<![A-Za-z_/0-9])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?(?![A-Za-z_/0-9])")
EXEMPLAR_RE = re.compile(r"\b[A-Za-z]*celeb\d+/id\d+\b")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
        handle.write("\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def format_float(value: Any, places: int = 6) -> str:
    return f"{float(value):.{places}f}"


def parse_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def strength_phrase(verdict: str, strength: str) -> str:
    side = "same-speaker proposition" if verdict == "accept" else "different-speaker proposition"
    return f"B1 calibrated fusion supports the {side} with {strength.replace('_', ' ')} strength."


def require_b1_green(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    required = [
        out_dir / "metrics_b1.json",
        out_dir / "b1_trial_lrs.jsonl",
        out_dir / "b1_traces_full.jsonl",
        out_dir / "b2_subset.jsonl",
        out_dir / "b2_subset_composition.json",
        out_dir / "calibration",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"B1/B2 prerequisite artifacts missing: {missing}")
    metrics = json.loads((out_dir / "metrics_b1.json").read_text(encoding="utf-8"))
    if metrics.get("status") != "GREEN" or not bool((metrics.get("gate") or {}).get("green")):
        raise RuntimeError(f"B1 is not GREEN: status={metrics.get('status')} gate={metrics.get('gate')}")
    return metrics


def load_trace_index(out_dir: Path = OUT_DIR) -> dict[str, dict[str, Any]]:
    traces: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(out_dir / "b1_traces_full.jsonl"):
        trial_id = str((row.get("claim") or {}).get("trial_id"))
        if trial_id:
            traces[trial_id] = row
    return traces


def load_subset(out_dir: Path = OUT_DIR) -> list[dict[str, Any]]:
    subset = load_jsonl(out_dir / "b2_subset.jsonl")
    if len(subset) != 3000:
        raise RuntimeError(f"Expected 3000 B2 subset rows, found {len(subset)}")
    return subset


def fusion_coefficients(metrics: dict[str, Any]) -> dict[str, float]:
    head = (((metrics.get("calibration") or {}).get("fusion_heads") or {}).get("T1+T2+T3") or {})
    coefs = head.get("coef") or []
    if len(coefs) != 3:
        return {"T1": 0.0, "T2": 0.0, "T3": 1.0}
    return {tier: float(coefs[idx]) for idx, tier in enumerate(TIERS)}


def build_evidence(row: dict[str, Any], trace: dict[str, Any], coefs: dict[str, float]) -> dict[str, Any]:
    evidence_by_tier = {str(item["tier"]): item for item in trace["evidence"]}
    decision = trace["decision"]
    tier_payload: dict[str, dict[str, Any]] = {}
    contributions: dict[str, float] = {}
    for tier in TIERS:
        item = evidence_by_tier[tier]
        log_lr = float(item["log_lr"])
        contributions[tier] = float(coefs.get(tier, 0.0) * log_lr)
        values = item.get("values") or {}
        tier_payload[tier] = {
            "tool_name": f"compare_{tier}",
            "score_name": values.get("score_name"),
            "score": format_float(item["score"]),
            "log_lr": format_float(log_lr),
            "provenance": item.get("provenance") or {},
        }
        if tier == "T1":
            tier_payload[tier]["enroll_traits"] = row.get("enroll_traits") or {}
            tier_payload[tier]["test_traits"] = row.get("test_traits") or {}
        if tier == "T3":
            tier_payload[tier]["residual_score"] = format_float(values.get("residual_score", 0.0))
            tier_payload[tier]["enroll_exemplar"] = values.get("enroll_exemplar") or {}
            tier_payload[tier]["test_exemplar"] = values.get("test_exemplar") or {}
    decisive_tier = max(TIERS, key=lambda tier: abs(contributions[tier]))
    verdict = str(decision["label"])
    strength = str(decision["strength"])
    return {
        "trial_id": str(row["trial_index"]),
        "enroll_utt": str(row["enroll"]),
        "test_utt": str(row["test"]),
        "tiers": tier_payload,
        "fusion": {
            "verdict": verdict,
            "fused_log_lr": format_float(decision["log_lr"]),
            "strength": strength,
            "fusion_head_id": decision.get("fusion_head_id"),
            "rule": decision.get("rule"),
            "verbal_strength_statement": strength_phrase(verdict, strength),
        },
        "decisive": {
            "tier": decisive_tier,
            "contribution": format_float(contributions[decisive_tier]),
            "all_contributions": {tier: format_float(contributions[tier]) for tier in TIERS},
            "rule": "largest absolute calibrated fusion contribution",
        },
    }


def prompt_for_evidence(evidence: dict[str, Any]) -> str:
    expected = {
        "verdict": evidence["fusion"]["verdict"],
        "fused_log_lr": evidence["fusion"]["fused_log_lr"],
        "strength": evidence["fusion"]["strength"],
        "decisive_tier": evidence["decisive"]["tier"],
        "tier_lrs": {tier: evidence["tiers"][tier]["log_lr"] for tier in TIERS},
        "report": "<court-style forensic report, 70-110 words>",
    }
    return (
        "You are writing an evidence-grounded speaker verification forensic report.\n"
        "You receive enroll audio and test audio only as context. Do not use the audio to judge identity.\n"
        "The decision, calibrated scores, tier values, and exemplar ids are fixed by deterministic tools below.\n\n"
        "IRON LAW:\n"
        "- Copy the verdict, strength, LR values, decisive tier, and exemplar ids from the evidence only.\n"
        "- State the verdict as the B1 calibrated fusion verdict, not as your own auditory judgement.\n"
        "- Do not invent, round differently, or add any number that is not in the evidence.\n"
        "- Never write that the speakers/voices sound alike, sound similar, sound different, or that you hear a match.\n\n"
        "Write ONLY one valid JSON object with exactly these keys and values shaped like this schema. "
        "After the closing brace, stop immediately; do not write alternatives, 'or', code fences, or a second object:\n"
        f"{json.dumps(expected, ensure_ascii=False)}\n\n"
        "In report, mention: compared tiers T1/T2/T3, each tier log-LR, the decisive tier, the full T3 nearest_speaker exemplar ids, "
        "and the verbal strength statement. Avoid trial ids and any extra numeric counts.\n\n"
        "Structured B1 evidence to narrate:\n"
        f"{json.dumps(evidence, ensure_ascii=False, sort_keys=True)}"
    )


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
        self.env: lmdb.Environment | None = None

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

    def _env(self) -> lmdb.Environment:
        if self.env is None:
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


class Qwen3OmniNarrator:
    engine = "qwen3_omni"

    def __init__(
        self,
        model_path: Path = QWEN3_OMNI_PATH,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        attn_implementation: str = "sdpa",
    ) -> None:
        import torch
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

    def generate(
        self,
        enroll_audio: np.ndarray,
        test_audio: np.ndarray,
        sample_rate: int,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        torch = self.torch
        conversation = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You narrate deterministic forensic speaker-verification tool evidence without making auditory identity judgements.",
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


class Qwen2AudioNarrator:
    engine = "qwen2_audio_fallback"

    def __init__(self, model_path: Path = QWEN2_AUDIO_PATH, device_map: str = "auto", torch_dtype: str = "auto") -> None:
        import torch
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=False)
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch_dtype == "auto" else torch.float32
        if torch_dtype in {"bf16", "bfloat16"}:
            dtype = torch.bfloat16
        if torch_dtype in {"fp16", "float16"}:
            dtype = torch.float16
        kwargs: dict[str, Any] = {"torch_dtype": dtype, "low_cpu_mem_usage": True, "trust_remote_code": False}
        if device_map and device_map != "none":
            kwargs["device_map"] = device_map
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(str(model_path), **kwargs)
        if not device_map or device_map == "none":
            self.model = self.model.to("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

    def _device(self) -> Any:
        torch = self.torch
        try:
            return torch.device(self.model.device)
        except Exception:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def generate(
        self,
        enroll_audio: np.ndarray,
        test_audio: np.ndarray,
        sample_rate: int,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        torch = self.torch
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": "enroll.wav"},
                    {"type": "audio", "audio_url": "test.wav"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        try:
            inputs = self.processor(
                text=text,
                audios=[enroll_audio, test_audio],
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True,
            )
        except TypeError:
            inputs = self.processor(
                text=text,
                audio=[enroll_audio, test_audio],
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True,
            )
        inputs = inputs.to(self._device())
        kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0.0}
        if temperature > 0.0:
            kwargs["temperature"] = temperature
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        prompt_len = int(inputs["input_ids"].shape[1])
        return self.processor.batch_decode(output[:, prompt_len:], skip_special_tokens=True)[0].strip()


def load_narrator(args: argparse.Namespace) -> Any:
    qwen3_error: str | None = None
    try:
        print(json.dumps({"event": "model_load_start", "engine": "qwen3_omni", "path": str(args.model_path)}), flush=True)
        return Qwen3OmniNarrator(
            Path(args.model_path),
            device_map=args.device_map,
            torch_dtype=args.torch_dtype,
            attn_implementation=args.attn_implementation,
        )
    except Exception as exc:
        qwen3_error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        print(json.dumps({"event": "qwen3_omni_load_failed", "error": qwen3_error}, ensure_ascii=False), flush=True)
        if not args.allow_fallback:
            raise
    print(json.dumps({"event": "model_load_start", "engine": "qwen2_audio_fallback", "path": str(args.fallback_model_path)}), flush=True)
    try:
        fallback = Qwen2AudioNarrator(Path(args.fallback_model_path), device_map=args.device_map, torch_dtype=args.torch_dtype)
        fallback.qwen3_error = qwen3_error
        return fallback
    except Exception as exc:
        fallback_error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        raise RuntimeError(f"Qwen3-Omni failed ({qwen3_error}); fallback Qwen2-Audio failed ({fallback_error})") from exc


def extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    decoder = json.JSONDecoder()
    try:
        value = json.loads(stripped)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    for match in re.finditer(r"\{", stripped):
        try:
            value, _end = decoder.raw_decode(stripped[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_response(raw_response: str) -> dict[str, Any]:
    obj = extract_json_object(raw_response)
    if obj is None:
        text = raw_response.strip()
        verdict = None
        if re.search(r"\baccept\b", text, re.IGNORECASE):
            verdict = "accept"
        if re.search(r"\breject\b", text, re.IGNORECASE):
            verdict = "reject"
        tier_match = re.search(r"\b(T[123])\b", text)
        return {
            "parse_mode": "regex_fallback",
            "verdict": verdict,
            "fused_log_lr": None,
            "strength": None,
            "decisive_tier": tier_match.group(1) if tier_match else None,
            "tier_lrs": {},
            "report": text,
        }
    return {
        "parse_mode": "json",
        "verdict": obj.get("verdict"),
        "fused_log_lr": obj.get("fused_log_lr"),
        "strength": obj.get("strength"),
        "decisive_tier": obj.get("decisive_tier"),
        "tier_lrs": obj.get("tier_lrs") if isinstance(obj.get("tier_lrs"), dict) else {},
        "report": str(obj.get("report") or raw_response).strip(),
        "object": obj,
    }


def expected_numbers(evidence: dict[str, Any]) -> list[float]:
    values: list[float] = []
    values.append(float(evidence["fusion"]["fused_log_lr"]))
    values.append(float(evidence["decisive"]["contribution"]))
    for value in evidence["decisive"]["all_contributions"].values():
        values.append(float(value))
    for tier in TIERS:
        tier_ev = evidence["tiers"][tier]
        values.append(float(tier_ev["score"]))
        values.append(float(tier_ev["log_lr"]))
        if tier == "T3":
            values.append(float(tier_ev["residual_score"]))
            for key in ("enroll_exemplar", "test_exemplar"):
                ex = tier_ev.get(key) or {}
                if "nearest_residual_cosine" in ex:
                    values.append(float(ex["nearest_residual_cosine"]))
    return values


def number_is_allowed(value: float, allowed: list[float], tol: float = NUMERIC_TOL) -> bool:
    return any(abs(value - item) <= tol for item in allowed)


def text_numbers(text: str) -> list[float]:
    out: list[float] = []
    for match in NUMBER_RE.finditer(text):
        raw = match.group(0)
        try:
            value = float(raw)
        except ValueError:
            continue
        out.append(value)
    return out


def faithfulness_check(parsed: dict[str, Any], raw_response: str, evidence: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []
    details: dict[str, Any] = {}
    expected_verdict = evidence["fusion"]["verdict"]
    expected_strength = evidence["fusion"]["strength"]
    expected_decisive = evidence["decisive"]["tier"]
    expected_fused = float(evidence["fusion"]["fused_log_lr"])
    expected_lrs = {tier: float(evidence["tiers"][tier]["log_lr"]) for tier in TIERS}

    if not parsed.get("report"):
        failures.append("empty_report")
    if parsed.get("verdict") != expected_verdict:
        failures.append("verdict_mismatch")
        details["expected_verdict"] = expected_verdict
        details["parsed_verdict"] = parsed.get("verdict")
    if parsed.get("strength") != expected_strength:
        failures.append("strength_mismatch")
    if parsed.get("decisive_tier") != expected_decisive:
        failures.append("decisive_tier_mismatch")
    fused = parse_float(parsed.get("fused_log_lr"))
    if fused is None or abs(fused - expected_fused) > NUMERIC_TOL:
        failures.append("fused_log_lr_mismatch")
    tier_lrs = parsed.get("tier_lrs") or {}
    for tier, expected in expected_lrs.items():
        got = parse_float(tier_lrs.get(tier))
        if got is None or abs(got - expected) > NUMERIC_TOL:
            failures.append(f"{tier}_lr_mismatch")

    report_text = str(parsed.get("report") or "")
    checked_text = report_text
    if isinstance(parsed.get("object"), dict):
        checked_text = json.dumps(parsed["object"], ensure_ascii=False, sort_keys=True)
    perceptual_match = PERCEPTUAL_CLAIM_RE.search(checked_text) or PERCEPTUAL_CLAIM_RE.search(report_text)
    if perceptual_match:
        failures.append("perceptual_audio_claim")
        details["perceptual_match"] = perceptual_match.group(0)

    allowed = expected_numbers(evidence)
    cited = text_numbers(checked_text)
    bad_numbers = [value for value in cited if not number_is_allowed(value, allowed)]
    if bad_numbers:
        failures.append("fabricated_or_mismatched_number")
        details["bad_numbers"] = bad_numbers[:20]
    allowed_exemplars = {
        str((evidence["tiers"]["T3"].get("enroll_exemplar") or {}).get("nearest_speaker") or ""),
        str((evidence["tiers"]["T3"].get("test_exemplar") or {}).get("nearest_speaker") or ""),
    }
    cited_exemplars = set(EXEMPLAR_RE.findall(checked_text))
    bad_exemplars = sorted(item for item in cited_exemplars if item not in allowed_exemplars)
    if bad_exemplars:
        failures.append("fabricated_exemplar_id")
        details["bad_exemplars"] = bad_exemplars
    return {
        "passed": not failures,
        "failures": sorted(set(failures)),
        "details": details,
        "parse_mode": parsed.get("parse_mode"),
    }


def run_one_trial(
    row: dict[str, Any],
    trace: dict[str, Any],
    coefs: dict[str, float],
    resolver: Vox1AudioResolver,
    narrator: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    evidence = build_evidence(row, trace, coefs)
    prompt = prompt_for_evidence(evidence)
    enroll = resolver.load(str(row["enroll"]), sample_rate=args.sample_rate)
    test = resolver.load(str(row["test"]), sample_rate=args.sample_rate)
    started = time.time()
    raw_response = narrator.generate(
        enroll.waveform,
        test.waveform,
        args.sample_rate,
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    parsed = parse_response(raw_response)
    faithfulness = faithfulness_check(parsed, raw_response, evidence)
    tier_lrs = {tier: float(evidence["tiers"][tier]["log_lr"]) for tier in TIERS}
    return {
        "schema": SCHEMA,
        "engine": narrator.engine,
        "node": socket.gethostname(),
        "task_id": args.task_id,
        "num_tasks": args.num_tasks,
        "subset_index": int(row["subset_index"]),
        "trial_id": str(row["trial_index"]),
        "trial_index": int(row["trial_index"]),
        "label": int(row["label"]),
        "hard_same_gender_accent": bool(row.get("hard_same_gender_accent")),
        "enroll": str(row["enroll"]),
        "test": str(row["test"]),
        "b1_verdict": evidence["fusion"]["verdict"],
        "b1_strength": evidence["fusion"]["strength"],
        "b1_fused_log_lr": float(evidence["fusion"]["fused_log_lr"]),
        "b1_decisive_tier": evidence["decisive"]["tier"],
        "b1_tier_lrs": tier_lrs,
        "b1_evidence": evidence,
        "llm_report": str(parsed.get("report") or "").strip(),
        "raw_response": raw_response,
        "parsed": parsed,
        "faithfulness": faithfulness,
        "elapsed_sec": round(time.time() - started, 3),
    }


def shard_rows(subset: list[dict[str, Any]], task_id: int, num_tasks: int) -> list[dict[str, Any]]:
    return [row for idx, row in enumerate(subset) if idx % num_tasks == task_id]


def run_shard(args: argparse.Namespace) -> int:
    metrics = require_b1_green()
    subset = load_subset()
    traces = load_trace_index()
    coefs = fusion_coefficients(metrics)
    rows = shard_rows(subset, args.task_id, args.num_tasks)
    out_path = SHARD_DIR / f"b2.shard{args.task_id}.jsonl"
    fail_path = SHARD_DIR / f"b2.shard{args.task_id}.failures.jsonl"
    if not args.resume:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("", encoding="utf-8")
        fail_path.write_text("", encoding="utf-8")
    done = {str(row.get("trial_id")) for row in load_jsonl(out_path)} if out_path.exists() else set()
    pending = [row for row in rows if str(row["trial_index"]) not in done]
    print(
        json.dumps(
            {
                "event": "shard_start",
                "task_id": args.task_id,
                "num_tasks": args.num_tasks,
                "total": len(rows),
                "done": len(done),
                "pending": len(pending),
                "node": socket.gethostname(),
            }
        ),
        flush=True,
    )
    narrator = load_narrator(args)
    resolver = Vox1AudioResolver()
    try:
        for local_idx, row in enumerate(pending, start=len(done) + 1):
            trial_id = str(row["trial_index"])
            try:
                trace = traces[trial_id]
                result = run_one_trial(row, trace, coefs, resolver, narrator, args)
                append_jsonl(out_path, result)
                if local_idx == len(rows) or local_idx % args.progress_every == 0:
                    print(
                        json.dumps(
                            {
                                "event": "progress",
                                "task_id": args.task_id,
                                "processed": local_idx,
                                "total": len(rows),
                                "trial_id": trial_id,
                                "faithful": result["faithfulness"]["passed"],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
            except Exception as exc:
                failure = {
                    "schema": SCHEMA,
                    "engine": getattr(narrator, "engine", "unknown"),
                    "node": socket.gethostname(),
                    "task_id": args.task_id,
                    "trial_id": trial_id,
                    "subset_index": int(row["subset_index"]),
                    "error_type": exc.__class__.__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                }
                append_jsonl(fail_path, failure)
                print(json.dumps({"event": "trial_failed", **failure}, ensure_ascii=False), flush=True)
                if args.stop_on_error:
                    return 2
    finally:
        resolver.close()
    print(json.dumps({"event": "shard_done", "task_id": args.task_id, "path": str(out_path)}), flush=True)
    return 0


def run_smoke(args: argparse.Namespace) -> int:
    args.task_id = 0
    args.num_tasks = 1
    metrics = require_b1_green()
    subset = load_subset()
    traces = load_trace_index()
    coefs = fusion_coefficients(metrics)
    row = subset[0]
    narrator = load_narrator(args)
    resolver = Vox1AudioResolver()
    try:
        result = run_one_trial(row, traces[str(row["trial_index"])], coefs, resolver, narrator, args)
    finally:
        resolver.close()
    smoke_path = OUT_DIR / "b2_smoke.json"
    write_json(smoke_path, result)
    ok = bool(result["llm_report"]) and bool(result["faithfulness"]["passed"])
    print(json.dumps({"event": "smoke_done", "ok": ok, "engine": result["engine"], "path": str(smoke_path)}, ensure_ascii=False), flush=True)
    print(json.dumps(result["faithfulness"], ensure_ascii=False, sort_keys=True), flush=True)
    if not ok:
        print(result["raw_response"], flush=True)
        return 2
    return 0


def coverage_summary(rows: list[dict[str, Any]], subset: list[dict[str, Any]]) -> dict[str, Any]:
    expected = [str(row["trial_index"]) for row in subset]
    expected_set = set(expected)
    counts = Counter(str(row.get("trial_id")) for row in rows)
    got_set = set(counts)
    dup = sorted(trial_id for trial_id, count in counts.items() if count > 1)
    missing = sorted(expected_set - got_set, key=lambda item: int(item))
    extra = sorted(got_set - expected_set, key=lambda item: int(item) if item.isdigit() else item)
    return {
        "expected": len(expected),
        "rows": len(rows),
        "unique": len(got_set),
        "duplicates": dup,
        "missing": missing,
        "extra": extra,
        "complete": len(rows) == len(expected) and not dup and not missing and not extra,
    }


def select_demos(rows: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    faithful = [row for row in rows if bool((row.get("faithfulness") or {}).get("passed"))]
    strict = [
        row
        for row in faithful
        if int(row.get("label", -1)) == 0
        and bool(row.get("hard_same_gender_accent"))
        and row.get("b1_decisive_tier") == "T3"
        and float((row.get("b1_tier_lrs") or {}).get("T1", 0.0)) > 0.0
        and float((row.get("b1_tier_lrs") or {}).get("T2", 0.0)) > 0.0
        and float((row.get("b1_tier_lrs") or {}).get("T3", 0.0)) < 0.0
    ]
    relaxed = [
        row
        for row in faithful
        if int(row.get("label", -1)) == 0
        and bool(row.get("hard_same_gender_accent"))
        and row.get("b1_decisive_tier") == "T3"
        and float((row.get("b1_tier_lrs") or {}).get("T3", 0.0)) < 0.0
    ]
    source = strict if len(strict) >= 3 else relaxed
    full_exemplar_source = [row for row in source if len(EXEMPLAR_RE.findall(str(row.get("llm_report") or ""))) >= 2]
    if len(full_exemplar_source) >= 3:
        source = full_exemplar_source
    source = sorted(source, key=lambda row: float((row.get("b1_tier_lrs") or {}).get("T3", 0.0)))
    return source[:limit]


def write_b2_report(path: Path, metrics: dict[str, Any], demos: list[dict[str, Any]]) -> None:
    lines = [
        "# System 2 B2 Qwen3-Omni Forensic Explanation Pass",
        "",
        f"STATUS: {metrics['status']}",
        "",
        "## Gate",
        "",
        f"- Engine: {metrics['engine_used']}",
        f"- Coverage: {metrics['coverage']['rows']}/{metrics['coverage']['expected']} rows, complete={metrics['coverage']['complete']}",
        f"- Faithfulness pass rate: {100.0 * metrics['faithfulness']['pass_rate']:.2f}%",
        f"- Failures: {json.dumps(metrics['faithfulness']['failure_counts'], sort_keys=True)}",
        "",
        "## Shards",
        "",
        "| Shard | Node | Rows | Faithful | Engine |",
        "| ---: | --- | ---: | ---: | --- |",
    ]
    for shard in metrics["shards"]:
        lines.append(
            f"| {shard['task_id']} | {shard.get('node', '')} | {shard['rows']} | {shard['faithful']} | {shard.get('engine', '')} |"
        )
    lines += [
        "",
        "## Verbalizability Headline",
        "",
        "The forensic narrative keeps the calibrated decision in the deterministic B1 fusion head. "
        "The demo cases show the useful pattern: named/phonetic tiers can be weak or ambiguous while the residual T3 carrier, "
        "made inspectable through nearest exemplars, supplies the decisive calibrated contribution.",
        "",
        "## Hard Demo Traces",
        "",
    ]
    for idx, row in enumerate(demos, start=1):
        lrs = row.get("b1_tier_lrs") or {}
        lines += [
            f"### Demo {idx}: trial {row['trial_id']}",
            "",
            f"- B1 verdict: {row['b1_verdict']} ({row['b1_strength']}), fused log-LR {row['b1_fused_log_lr']:.6f}",
            f"- Tier log-LRs: T1 {float(lrs.get('T1', 0.0)):.6f}, T2 {float(lrs.get('T2', 0.0)):.6f}, T3 {float(lrs.get('T3', 0.0)):.6f}",
            "",
            row.get("llm_report", "").strip(),
            "",
        ]
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def merge_shards(args: argparse.Namespace) -> int:
    subset = load_subset()
    all_rows: list[dict[str, Any]] = []
    shards = []
    for task_id in range(args.num_tasks):
        path = SHARD_DIR / f"b2.shard{task_id}.jsonl"
        if not path.exists():
            shards.append({"task_id": task_id, "path": str(path), "rows": 0, "faithful": 0, "missing": True})
            continue
        rows = load_jsonl(path)
        for row in rows:
            if isinstance(row.get("parsed"), dict) and isinstance(row.get("b1_evidence"), dict):
                row["faithfulness"] = faithfulness_check(row["parsed"], str(row.get("raw_response") or ""), row["b1_evidence"])
        all_rows.extend(rows)
        faithful = sum(1 for row in rows if bool((row.get("faithfulness") or {}).get("passed")))
        engines = sorted({str(row.get("engine")) for row in rows})
        nodes = sorted({str(row.get("node")) for row in rows})
        shards.append(
            {
                "task_id": task_id,
                "path": str(path),
                "rows": len(rows),
                "faithful": faithful,
                "engine": ",".join(engines),
                "node": ",".join(nodes),
                "missing": False,
            }
        )
    coverage = coverage_summary(all_rows, subset)
    all_path = OUT_DIR / "b2_all.jsonl"
    all_rows = sorted(all_rows, key=lambda row: int(row["subset_index"]))
    all_path.write_text("", encoding="utf-8")
    for row in all_rows:
        append_jsonl(all_path, row)
    failure_counts: Counter[str] = Counter()
    for row in all_rows:
        if not bool((row.get("faithfulness") or {}).get("passed")):
            for failure in (row.get("faithfulness") or {}).get("failures") or ["unknown"]:
                failure_counts[str(failure)] += 1
    pass_count = sum(1 for row in all_rows if bool((row.get("faithfulness") or {}).get("passed")))
    total = len(all_rows)
    pass_rate = pass_count / max(1, total)
    engines = sorted({str(row.get("engine")) for row in all_rows})
    demos = select_demos(all_rows)
    qwen3_only = engines == ["qwen3_omni"]
    status = "GREEN"
    if not coverage["complete"] or any(shard.get("missing") for shard in shards):
        status = "RED"
    elif not qwen3_only or pass_rate < 0.95 or len(demos) < 3:
        status = "YELLOW"
    if any(PERCEPTUAL_CLAIM_RE.search(row.get("llm_report", "")) for row in demos):
        status = "YELLOW" if status == "GREEN" else status
    metrics = {
        "schema": SCHEMA,
        "status": status,
        "engine_used": ",".join(engines) if engines else "none",
        "node": socket.gethostname(),
        "coverage": coverage,
        "faithfulness": {
            "pass": pass_count,
            "total": total,
            "pass_rate": pass_rate,
            "failure_counts": dict(sorted(failure_counts.items())),
        },
        "shards": shards,
        "artifacts": {
            "all": str(all_path),
            "report": str(OUT_DIR / "report_b2.md"),
            "metrics": str(OUT_DIR / "metrics_b2.json"),
        },
        "demo_trial_ids": [row["trial_id"] for row in demos],
        "gate": {
            "green_condition": "Qwen3-Omni engine, full 3000-row coverage, faithfulness >=95%, 3+ coherent hard demos, zero perceptual claims",
            "qwen3_only": qwen3_only,
            "target_pass_rate": 0.95,
        },
    }
    write_json(OUT_DIR / "metrics_b2.json", metrics)
    write_b2_report(OUT_DIR / "report_b2.md", metrics, demos)
    print((OUT_DIR / "report_b2.md").read_text(encoding="utf-8"), flush=True)
    return 0 if status == "GREEN" else 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B2 Qwen3-Omni forensic explanation sharding and merge.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--num-tasks", type=int, default=12)
    parser.add_argument("--model-path", type=Path, default=QWEN3_OMNI_PATH)
    parser.add_argument("--fallback-model-path", type=Path, default=QWEN2_AUDIO_PATH)
    parser.add_argument("--allow-fallback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-new-tokens", type=int, default=260)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args(argv)
    if args.num_tasks < 1:
        raise ValueError("--num-tasks must be >= 1")
    if args.task_id < 0 or args.task_id >= args.num_tasks:
        raise ValueError("--task-id must satisfy 0 <= task-id < num-tasks")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        return run_smoke(args)
    if args.merge:
        return merge_shards(args)
    return run_shard(args)


if __name__ == "__main__":
    raise SystemExit(main())
