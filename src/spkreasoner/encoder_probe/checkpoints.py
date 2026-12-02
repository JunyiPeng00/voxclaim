from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from spkreasoner.io import atomic_torch_save, safe_torch_load


def save_checkpoint_atomic(path: Path | str, payload: Mapping[str, Any]) -> Path:
    out = Path(path)
    atomic_torch_save(out, dict(payload))
    return out


def load_checkpoint_safe(
    path: Path | str,
    *,
    map_location: Any = "cpu",
    weights_only: bool = True,
) -> dict[str, Any]:
    payload = safe_torch_load(path, map_location=map_location, weights_only=weights_only)
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint at {path} is not a dict payload")
    return payload


def average_state_dicts(state_dicts: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Average floating-point tensors across checkpoints; copy non-float buffers from the final checkpoint."""
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    keys = list(state_dicts[0].keys())
    for sd in state_dicts[1:]:
        if set(sd.keys()) != set(keys):
            raise ValueError("checkpoint state_dict key mismatch during averaging")
    avg: dict[str, torch.Tensor] = {}
    n = float(len(state_dicts))
    for key in keys:
        tensors = [sd[key].detach().cpu() for sd in state_dicts]
        ref_shape = tuple(tensors[0].shape)
        ref_dtype = tensors[0].dtype
        for idx, tensor in enumerate(tensors[1:], start=1):
            if tuple(tensor.shape) != ref_shape:
                raise ValueError(
                    f"checkpoint tensor shape mismatch for {key!r}: index 0 has {ref_shape}, index {idx} has {tuple(tensor.shape)}"
                )
            if tensor.dtype != ref_dtype:
                raise ValueError(
                    f"checkpoint tensor dtype mismatch for {key!r}: index 0 has {ref_dtype}, index {idx} has {tensor.dtype}"
                )
        if tensors[0].is_floating_point():
            acc = torch.zeros_like(tensors[0], dtype=torch.float64)
            for tensor in tensors:
                acc += tensor.to(dtype=torch.float64)
            avg[key] = (acc / n).to(dtype=ref_dtype)
        else:
            avg[key] = tensors[-1].clone()
    return avg
