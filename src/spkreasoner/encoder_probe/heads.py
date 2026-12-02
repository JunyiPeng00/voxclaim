from __future__ import annotations

import argparse
import math
from typing import Any

import torch
import torch.nn.functional as F


def collate_sequences(
    items: list[dict[str, Any]],
    label_map: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not items:
        raise ValueError("empty batch")
    first = items[0]["sequence"]
    layer_count, _frames, feat_dim = first.shape
    max_frames = max(int(item["sequence"].shape[1]) for item in items)
    x = torch.zeros((len(items), feat_dim, max_frames, layer_count), dtype=torch.float32, device=device)
    mask = torch.zeros((len(items), max_frames, layer_count), dtype=torch.bool, device=device)
    labels = torch.empty(len(items), dtype=torch.long, device=device)
    for row, item in enumerate(items):
        seq = item["sequence"].float()
        if int(seq.shape[0]) != layer_count or int(seq.shape[2]) != feat_dim:
            raise ValueError(
                f"feature shape mismatch: expected layers={layer_count} dim={feat_dim}, got {tuple(seq.shape)}"
            )
        frames = int(seq.shape[1])
        x[row, :, :frames, :] = seq.permute(2, 1, 0).to(device=device)
        mask[row, :frames, :] = True
        labels[row] = int(label_map[str(item["speaker_id"])])
    return x, mask, labels


def margin_start_radians(args: argparse.Namespace) -> float | None:
    start = getattr(args, "aam_margin_start", None)
    start_degrees = getattr(args, "aam_margin_start_degrees", None)
    if start is not None and start_degrees is not None:
        raise ValueError("Use either --aam-margin-start or --aam-margin-start-degrees, not both")
    if start_degrees is not None:
        return math.radians(float(start_degrees))
    if start is not None:
        return float(start)
    return None


def scheduled_aam_margin(args: argparse.Namespace, step: int) -> float:
    target = float(args.aam_margin)
    warmup_steps = int(getattr(args, "aam_margin_warmup_steps", 0) or 0)
    start = margin_start_radians(args)
    if warmup_steps <= 0 or start is None:
        return target
    progress = min(1.0, max(0.0, float(step)) / float(warmup_steps))
    return start + (target - start) * progress


def set_aam_margin(classifier: torch.nn.Module, margin: float) -> None:
    if hasattr(classifier, "update"):
        classifier.update(margin=float(margin))
    elif hasattr(classifier, "margin"):
        setattr(classifier, "margin", float(margin))


def cuda_memory_block(device: torch.device) -> dict[str, float]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return {}
    return {
        "max_allocated_gb": float(torch.cuda.max_memory_allocated(device) / (1024**3)),
        "max_reserved_gb": float(torch.cuda.max_memory_reserved(device) / (1024**3)),
        "allocated_gb": float(torch.cuda.memory_allocated(device) / (1024**3)),
        "reserved_gb": float(torch.cuda.memory_reserved(device) / (1024**3)),
    }


def parse_int_list(value: str) -> list[int]:
    items = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if not items:
        raise ValueError("empty integer list")
    return items


def parse_adam_betas(value: str | tuple[float, float] | list[float]) -> tuple[float, float]:
    if isinstance(value, tuple) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    if isinstance(value, list) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    parts = [float(part.strip()) for part in str(value).split(",") if part.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--adam-betas must contain two comma-separated floats")
    return (parts[0], parts[1])


def speaker_factor_for_batch(batch_size: int, preferred_utterances: int) -> tuple[int, int]:
    batch_size = int(batch_size)
    preferred_utterances = max(1, int(preferred_utterances))
    if batch_size % preferred_utterances == 0:
        return max(1, batch_size // preferred_utterances), preferred_utterances
    for utterances in (4, 3, 2, 1):
        if batch_size % utterances == 0:
            return max(1, batch_size // utterances), utterances
    return batch_size, 1


def pool_mhfa(pooling: torch.nn.Module, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
    if frame_mask is None:
        return pooling(x)
    try:
        return pooling(x, frame_mask=frame_mask)
    except TypeError as exc:
        if "frame_mask" not in str(exc):
            raise
    if bool(frame_mask.all().detach().cpu().item()):
        return pooling(x)
    rows: list[torch.Tensor] = []
    for index in range(int(x.shape[0])):
        valid = frame_mask[index].any(dim=-1)
        if not bool(valid.any().detach().cpu().item()):
            raise RuntimeError("empty frame mask for MHFA pooling")
        rows.append(pooling(x[index : index + 1, :, valid, :]))
    return torch.cat(rows, dim=0)


class SVHead(torch.nn.Module):
    def __init__(self, pooling: torch.nn.Module, classifier: torch.nn.Module) -> None:
        super().__init__()
        self.pooling = pooling
        self.classifier = classifier
        self.criterion = torch.nn.CrossEntropyLoss()

    @property
    def projection(self) -> torch.nn.Module:
        return self.classifier

    def forward(self, x: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embeddings = F.normalize(pool_mhfa(self.pooling, x, mask), dim=-1)
        outputs = self.classifier(embeddings, labels)
        if isinstance(outputs, tuple):
            logits, loss = outputs
        else:
            logits = outputs
            loss = self.criterion(logits, labels.to(device=logits.device, dtype=torch.long))
        return logits, loss, embeddings


def build_online_optimizer(head: torch.nn.Module, args: argparse.Namespace) -> tuple[torch.optim.Optimizer, dict[str, Any]]:
    optimizer_name = str(args.optimizer).lower()
    adam_betas = parse_adam_betas(args.adam_betas)
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            head.parameters(),
            lr=float(args.learning_rate),
            momentum=float(args.momentum),
            nesterov=bool(args.nesterov),
            weight_decay=float(args.weight_decay),
        )
        optimizer_config: dict[str, Any] = {
            "name": optimizer_name,
            "lr": float(args.learning_rate),
            "momentum": float(args.momentum),
            "nesterov": bool(args.nesterov),
            "weight_decay": float(args.weight_decay),
            "adam_betas": adam_betas,
        }
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            head.parameters(),
            lr=float(args.learning_rate),
            betas=adam_betas,
            weight_decay=float(args.weight_decay),
        )
        optimizer_config = {
            "name": optimizer_name,
            "lr": float(args.learning_rate),
            "betas": adam_betas,
            "weight_decay": float(args.weight_decay),
        }
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    return optimizer, optimizer_config
