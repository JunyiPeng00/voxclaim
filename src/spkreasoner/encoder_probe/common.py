from __future__ import annotations

import json
import os
import random
import socket
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VOXPROFILE_ROOT = Path("/scratch/project_465002316/junyi/spktag/voxprofile")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "encoder_probe"
DEFAULT_STAGE6_CONFIG = DEFAULT_VOXPROFILE_ROOT / "configs" / "stage6.yaml"
DEFAULT_REFERENCE_CONFIG = DEFAULT_VOXPROFILE_ROOT / "configs" / "stage6_mhfa_wespeaker_sv_v4ft_head_only.yaml"
DEFAULT_REFERENCE_METRICS_CACHE = PROJECT_ROOT / "outputs" / "verbalizability_vox1o_asnorm_k10_sv" / "metrics.json"
DEFAULT_REFERENCE_EER = 1.165


@dataclass(frozen=True)
class ModelSpec:
    name: str
    adapter: str
    model_path: str
    external_repo: str | None = None
    tokenizer_path: str | None = None
    extra: dict[str, Any] | None = None


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen2_audio": ModelSpec(
        name="qwen2_audio",
        adapter="qwen2_audio",
        model_path="models/hf/Qwen/Qwen2-Audio-7B-Instruct",
        extra={"torch_dtype": "auto", "attn_implementation": "sdpa", "trust_remote_code": False},
    ),
    "audio_flamingo_3": ModelSpec(
        name="audio_flamingo_3",
        adapter="audio_flamingo_3",
        model_path="models/hf/nvidia/audio-flamingo-3-hf",
        extra={"torch_dtype": "auto"},
    ),
    "mimo_audio": ModelSpec(
        name="mimo_audio",
        adapter="mimo_audio",
        model_path="models/hf/XiaomiMiMo/MiMo-Audio-7B-Instruct",
        external_repo="models/external/MiMo-Audio",
        tokenizer_path="models/hf/XiaomiMiMo/MiMo-Audio-Tokenizer",
    ),
    "kimi_audio": ModelSpec(
        name="kimi_audio",
        adapter="kimi_audio",
        model_path="models/hf/moonshotai/Kimi-Audio-7B-Instruct",
        external_repo="models/external/Kimi-Audio",
        extra={"load_detokenizer": False},
    ),
    "qwen3_omni": ModelSpec(
        name="qwen3_omni",
        adapter="qwen3_omni",
        model_path="models/hf/Qwen/Qwen3-Omni-30B-A3B-Instruct",
        extra={"torch_dtype": "auto", "attn_implementation": "sdpa", "trust_remote_code": False},
    ),
    "salmonn": ModelSpec(
        name="salmonn",
        adapter="salmonn",
        model_path="models/hf/tsinghua-ee/SALMONN/salmonn_v1.pth",
        external_repo="models/external/SALMONN",
        extra={
            "whisper_path": "models/hf/openai/whisper-large-v2",
            "beats_path": "models/external/BEATs/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
            "vicuna_path": "models/hf/lmsys/vicuna-13b-v1.1",
            "lora_alpha": 32,
            "low_resource": False,
        },
    ),
}


def resolve_voxprofile_root(value: str | Path | None = None) -> Path:
    return Path(value or os.environ.get("VOXPROFILE_ROOT", DEFAULT_VOXPROFILE_ROOT)).expanduser().resolve()


def resolve_output_dir(value: str | Path | None = None) -> Path:
    return Path(value or DEFAULT_OUTPUT_DIR).expanduser().resolve()


def add_voxprofile_to_path(voxprofile_root: Path | None = None) -> None:
    root = resolve_voxprofile_root(voxprofile_root)
    src = root / "src"
    if src.exists() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def resolve_model_path(spec: ModelSpec, value: str | None, voxprofile_root: Path) -> Path:
    raw = Path(value or spec.model_path).expanduser()
    return raw if raw.is_absolute() else (voxprofile_root / raw).resolve()


def resolve_optional_path(value: str | None, voxprofile_root: Path) -> Path | None:
    if value is None:
        return None
    raw = Path(value).expanduser()
    return raw if raw.is_absolute() else (voxprofile_root / raw).resolve()


def configure_job_caches(label: str, root: Path | None = None) -> Path:
    base = root or Path("/tmp") / "spkreasoner_encoder_probe"
    slug = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in label)
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_STEP_ID") or str(os.getpid())
    cache_root = (base / f"{job}_{slug}").resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    env_paths = {
        "HOME": cache_root / "home",
        "AITER_CACHE_DIR": cache_root / "aiter",
        "TRITON_CACHE_DIR": cache_root / "triton",
        "TORCHINDUCTOR_CACHE_DIR": cache_root / "torchinductor",
        "MIOPEN_USER_DB_PATH": cache_root / "miopen_user_db",
        "MIOPEN_CUSTOM_CACHE_DIR": cache_root / "miopen_custom",
        "PYTORCH_KERNEL_CACHE_PATH": cache_root / "pytorch_kernel",
        "NUMBA_CACHE_DIR": cache_root / "numba",
    }
    for key, path in env_paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return cache_root


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=json_default), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=json_default) + "\n")


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def environment_block() -> dict[str, Any]:
    return {
        "host": socket.gethostname(),
        "cwd": str(Path.cwd()),
        "sif": os.environ.get("SIF"),
        "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES"),
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_version": getattr(torch, "__version__", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
