from __future__ import annotations

import argparse
import os
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .adapters import build_adapter
from .common import (
    DEFAULT_REFERENCE_CONFIG,
    MODEL_SPECS,
    add_voxprofile_to_path,
    configure_job_caches,
    environment_block,
    resolve_output_dir,
    resolve_voxprofile_root,
    seed_everything,
    write_json,
)
from .data import load_stage6, shard_records, trial_records, voxceleb2_records, vox1o_trials
from .features import find_shards, iter_feature_items, load_mean_embeddings_by_layer
from .scoring import asnorm_scores_for_trials, cohort_speaker_means, metric_block


def load_mhfa_classes(voxprofile_root: Path):
    add_voxprofile_to_path(voxprofile_root)
    from benchmark.dual_encoder import AAMSoftmaxHead, MHFAAudioPooling

    return MHFAAudioPooling, AAMSoftmaxHead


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


def scan_label_map(paths: list[Path]) -> dict[str, int]:
    speakers: set[str] = set()
    for path in paths:
        payload = torch.load(path, map_location="cpu")
        speakers.update(str(item) for item in payload["speaker_ids"])
    return {speaker: index for index, speaker in enumerate(sorted(speakers))}


def infer_feature_shape(paths: list[Path]) -> tuple[int, int, list[str]]:
    for item in iter_feature_items(paths, need_sequences=True):
        seq = item["sequence"]
        layer_names = item.get("layer_names") or [f"layer_{idx}" for idx in range(seq.shape[0])]
        return int(seq.shape[0]), int(seq.shape[2]), [str(x) for x in layer_names]
    raise FileNotFoundError("No feature sequences found")


def build_heads(
    voxprofile_root: Path,
    *,
    layer_count: int,
    feat_dim: int,
    num_speakers: int,
    head_nb: int,
    compression_dim: int,
    embedding_dim: int,
    feature_grad_mult: float,
    aam_margin: float,
    aam_scale: float,
    device: torch.device,
):
    MHFAAudioPooling, AAMSoftmaxHead = load_mhfa_classes(voxprofile_root)
    pooling = MHFAAudioPooling(
        head_nb=head_nb,
        feat_dim=feat_dim,
        compression_dim=compression_dim,
        embed_dim=embedding_dim,
        nb_layer=layer_count,
        feature_grad_mult=feature_grad_mult,
    ).to(device)
    classifier = AAMSoftmaxHead(
        embedding_dim=embedding_dim,
        num_classes=num_speakers,
        margin=aam_margin,
        scale=aam_scale,
    ).to(device)
    return pooling, classifier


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
    if hasattr(classifier, "margin"):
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


def speaker_factor_for_batch(batch_size: int, preferred_utterances: int) -> tuple[int, int]:
    batch_size = int(batch_size)
    preferred_utterances = max(1, int(preferred_utterances))
    if batch_size % preferred_utterances == 0:
        return max(1, batch_size // preferred_utterances), preferred_utterances
    for utterances in (4, 3, 2, 1):
        if batch_size % utterances == 0:
            return max(1, batch_size // utterances), utterances
    return batch_size, 1


class SVHead(torch.nn.Module):
    def __init__(self, pooling: torch.nn.Module, classifier: torch.nn.Module) -> None:
        super().__init__()
        self.pooling = pooling
        self.classifier = classifier

    def forward(self, x: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embeddings = F.normalize(self.pooling(x, frame_mask=mask), dim=-1)
        logits, loss = self.classifier(embeddings, labels)
        return logits, loss, embeddings


class Vox2SpeakerDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        records: list[dict[str, Any]],
        audio_sources: Any,
        sample_rate: int,
        augmentor: Any | None,
    ) -> None:
        self.records = records
        self.audio_sources = audio_sources
        self.sample_rate = int(sample_rate)
        self.augmentor = augmentor
        self._resolver: Any | None = None

    def __len__(self) -> int:
        return len(self.records)

    def close(self) -> None:
        if self._resolver is not None:
            self._resolver.close()
            self._resolver = None
        if self.augmentor is not None:
            self.augmentor.close()

    def resolver(self) -> Any:
        if self._resolver is None:
            from probes.audio_io import LmdbAudioResolver

            self._resolver = LmdbAudioResolver(self.audio_sources)
        return self._resolver

    def __getitem__(self, index: int) -> dict[str, Any]:
        from benchmark.dataset import prepare_waveform

        record = self.records[index]
        sample = self.resolver().load(record)
        waveform = prepare_waveform(sample.waveform, int(sample.sample_rate), self.sample_rate, None)
        if self.augmentor is not None:
            waveform = self.augmentor(waveform)
        return {
            "utt_id": str(record["utt_id"]),
            "speaker_id": str(record["speaker_id"]),
            "waveform": waveform,
            "sample_rate": self.sample_rate,
        }


def simple_audio_collate(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return items


def distributed_context(backend: str = "gloo") -> tuple[bool, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend=backend)
    return world_size > 1, world_size, rank


def cleanup_distributed() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def unwrap_head(module: torch.nn.Module) -> SVHead:
    target = module.module if isinstance(module, torch.nn.parallel.DistributedDataParallel) else module
    if not isinstance(target, SVHead):
        raise TypeError(f"Expected SVHead, got {type(target).__name__}")
    return target


def average_gradients(module: torch.nn.Module) -> None:
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    world_size = float(torch.distributed.get_world_size())
    for parameter in module.parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        buffer = grad.float().cpu()
        torch.distributed.all_reduce(buffer, op=torch.distributed.ReduceOp.SUM)
        buffer /= world_size
        grad.copy_(buffer.to(device=grad.device, dtype=grad.dtype))


def build_reference_augmentor(config: Any, *, rank: int, random_chunk_samples: int, aug_prob: float) -> Any:
    add_voxprofile_to_path(resolve_voxprofile_root(None))
    from benchmark.augmentation import WeSpeakerWaveformAugmentor

    augmentation = getattr(config, "augmentation", {}) or {}
    return WeSpeakerWaveformAugmentor(
        reverb_lmdb_path=Path(str(augmentation["reverb_lmdb_path"])),
        noise_lmdb_path=Path(str(augmentation["noise_lmdb_path"])),
        sample_rate=int(config.training.get("sample_rate", 16000)),
        random_chunk_samples=int(random_chunk_samples),
        aug_prob=float(aug_prob),
        seed=int(config.training.get("seed", 606060)) + int(rank) * 100_003,
    )


def speaker_to_indices(records: list[dict[str, Any]]) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        mapping[str(record["speaker_id"])].append(index)
    return mapping


def freeze_adapter(adapter: Any) -> dict[str, int]:
    modules: list[torch.nn.Module] = []
    for name in ("encoder", "model", "audio_encoder", "audio_model", "audio_tower", "tokenizer", "whisper_model"):
        module = getattr(adapter, name, None)
        if isinstance(module, torch.nn.Module):
            modules.append(module)
    seen: set[int] = set()
    frozen_parameters = 0
    trainable_after = 0
    for module in modules:
        if id(module) in seen:
            continue
        seen.add(id(module))
        module.eval()
        for parameter in module.parameters():
            frozen_parameters += 1
            parameter.requires_grad_(False)
        trainable_after += sum(1 for parameter in module.parameters() if parameter.requires_grad)
    return {
        "modules_seen": len(seen),
        "parameters_frozen": frozen_parameters,
        "trainable_parameters_after_freeze": trainable_after,
    }


def encode_batch_items(
    adapter: Any,
    items: list[dict[str, Any]],
    *,
    keep_on_device: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    encoded: list[dict[str, Any]] = []
    layer_names: list[str] = []
    with torch.inference_mode():
        outputs = adapter.encode_batch(
            [item["waveform"] for item in items],
            [int(item["sample_rate"]) for item in items],
            to_cpu=not keep_on_device,
        )
        if len(outputs) != len(items):
            raise RuntimeError(f"Adapter returned {len(outputs)} outputs for batch of {len(items)}")
        for item, output in zip(items, outputs):
            if output.sequence.ndim != 3:
                raise RuntimeError(f"Adapter returned {tuple(output.sequence.shape)}; expected [layers, frames, dim]")
            if output.sequence.requires_grad:
                raise RuntimeError("Frozen encoder violation: adapter returned a grad-tracking sequence")
            if not layer_names:
                layer_names = output.layer_names
            encoded.append(
                {
                    "utt_id": item["utt_id"],
                    "speaker_id": item["speaker_id"],
                    "sequence": output.sequence.detach(),
                }
            )
    return encoded, layer_names


def checkpoint_payload(
    *,
    args: argparse.Namespace,
    head: SVHead,
    label_map: dict[str, int],
    layer_count: int,
    feat_dim: int,
    layer_names: list[str],
    step: int,
    started: float,
) -> dict[str, Any]:
    return {
        "schema_version": "spkreasoner.encoder_probe.mhfa_head.v1",
        "encoder": args.encoder,
        "created_at_unix": time.time(),
        "environment": environment_block(),
        "online_training": True,
        "frozen_encoder": True,
        "recipe": {
            "train_corpus": "voxceleb2_dev",
            "augmentation": "WeSpeakerWaveformAugmentor",
            "random_chunk_samples": int(args.random_chunk_samples),
            "aug_prob": float(args.aug_prob),
            "speed_perturb": False,
            "spec_aug": False,
        },
        "layer_count": int(layer_count),
        "feat_dim": int(feat_dim),
        "num_speakers": len(label_map),
        "label_map": label_map,
        "layer_names": layer_names,
        "hyperparameters": {
            "head_nb": int(args.head_nb),
            "compression_dim": int(args.compression_dim),
            "embedding_dim": int(args.embedding_dim),
            "feature_grad_mult": float(args.feature_grad_mult),
            "aam_margin": float(args.aam_margin),
            "aam_margin_start": margin_start_radians(args),
            "aam_margin_start_degrees": getattr(args, "aam_margin_start_degrees", None),
            "aam_margin_warmup_steps": int(getattr(args, "aam_margin_warmup_steps", 0) or 0),
            "aam_scale": float(args.aam_scale),
            "learning_rate": float(args.learning_rate),
            "weight_decay": float(args.weight_decay),
            "batch_size": int(args.batch_size),
            "global_batch_size": int(args.batch_size) * int(os.environ.get("WORLD_SIZE", "1")),
            "max_steps": int(args.max_steps),
        },
        "step": int(step),
        "duration_seconds": time.time() - started,
        "pooling_state_dict": head.pooling.state_dict(),
        "classifier_state_dict": head.classifier.state_dict(),
        "layer_weights": layer_weight_payload(head.pooling, layer_names),
    }


def save_online_checkpoint(args: argparse.Namespace, head: SVHead, label_map: dict[str, int], layer_count: int, feat_dim: int, layer_names: list[str], step: int, started: float) -> Path:
    out_dir = resolve_output_dir(args.out_dir)
    ckpt_path = out_dir / "runs" / args.encoder / "mhfa_sv_head.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(
            args=args,
            head=head,
            label_map=label_map,
            layer_count=layer_count,
            feat_dim=feat_dim,
            layer_names=layer_names,
            step=step,
            started=started,
        ),
        ckpt_path,
    )
    return ckpt_path


def load_checkpoint(path: Path, voxprofile_root: Path, device: torch.device):
    payload = torch.load(path, map_location=device)
    pooling, classifier = build_heads(
        voxprofile_root,
        layer_count=int(payload["layer_count"]),
        feat_dim=int(payload["feat_dim"]),
        num_speakers=int(payload["num_speakers"]),
        head_nb=int(payload["hyperparameters"]["head_nb"]),
        compression_dim=int(payload["hyperparameters"]["compression_dim"]),
        embedding_dim=int(payload["hyperparameters"]["embedding_dim"]),
        feature_grad_mult=float(payload["hyperparameters"].get("feature_grad_mult", 1.0)),
        aam_margin=float(payload["hyperparameters"]["aam_margin"]),
        aam_scale=float(payload["hyperparameters"]["aam_scale"]),
        device=device,
    )
    pooling.load_state_dict(payload["pooling_state_dict"])
    classifier.load_state_dict(payload["classifier_state_dict"])
    pooling.eval()
    classifier.eval()
    return payload, pooling, classifier


def layer_weight_payload(pooling: torch.nn.Module, layer_names: list[str]) -> dict[str, Any]:
    with torch.no_grad():
        wk = torch.softmax(pooling.weights_k.detach().cpu().float(), dim=0).numpy()
        wv = torch.softmax(pooling.weights_v.detach().cpu().float(), dim=0).numpy()
    return {
        "layer_names": layer_names,
        "weights_k": [float(x) for x in wk],
        "weights_v": [float(x) for x in wv],
        "weights_mean": [float(x) for x in (0.5 * (wk + wv))],
    }


def train_phase2(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    configure_job_caches(f"train_{args.encoder}")
    seed_everything(int(args.seed))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    paths = find_shards(out_dir, args.encoder, "vox2_train")
    if not paths:
        raise FileNotFoundError(f"No train feature shards for {args.encoder} under {out_dir}")
    label_map = scan_label_map(paths)
    layer_count, feat_dim, layer_names = infer_feature_shape(paths)
    pooling, classifier = build_heads(
        voxprofile_root,
        layer_count=layer_count,
        feat_dim=feat_dim,
        num_speakers=len(label_map),
        head_nb=args.head_nb,
        compression_dim=args.compression_dim,
        embedding_dim=args.embedding_dim,
        feature_grad_mult=args.feature_grad_mult,
        aam_margin=args.aam_margin,
        aam_scale=args.aam_scale,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        list(pooling.parameters()) + list(classifier.parameters()),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    started = time.time()
    step = 0
    rng = random.Random(int(args.seed))
    metrics_path = out_dir / "runs" / args.encoder / "train_log.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(int(args.epochs)):
        shuffled_paths = list(paths)
        rng.shuffle(shuffled_paths)
        for shard in shuffled_paths:
            items = list(iter_feature_items([shard], need_sequences=True))
            rng.shuffle(items)
            for start in range(0, len(items), int(args.batch_size)):
                batch = items[start : start + int(args.batch_size)]
                if len(batch) < 2:
                    continue
                x, mask, labels = collate_sequences(batch, label_map, device)
                current_margin = scheduled_aam_margin(args, step + 1)
                set_aam_margin(classifier, current_margin)
                embeddings = F.normalize(pooling(x, frame_mask=mask), dim=-1)
                _logits, loss = classifier(embeddings, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(pooling.parameters()) + list(classifier.parameters()), float(args.max_grad_norm))
                optimizer.step()
                step += 1
                if step % int(args.log_every) == 0 or step == 1:
                    row = {
                        "event": "train",
                        "encoder": args.encoder,
                        "step": step,
                        "epoch": epoch,
                        "loss": float(loss.detach().cpu()),
                        "aam_margin": current_margin,
                        "elapsed_seconds": time.time() - started,
                    }
                    with metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(str(row) + "\n")
                    print(row, flush=True)
                if step >= int(args.max_steps):
                    break
            if step >= int(args.max_steps):
                break
        if step >= int(args.max_steps):
            break
    ckpt_path = out_dir / "runs" / args.encoder / "mhfa_sv_head.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "schema_version": "spkreasoner.encoder_probe.mhfa_head.v1",
        "encoder": args.encoder,
        "created_at_unix": time.time(),
        "environment": environment_block(),
        "layer_count": layer_count,
        "feat_dim": feat_dim,
        "num_speakers": len(label_map),
        "label_map": label_map,
        "layer_names": layer_names,
        "hyperparameters": {
            "head_nb": int(args.head_nb),
            "compression_dim": int(args.compression_dim),
            "embedding_dim": int(args.embedding_dim),
            "feature_grad_mult": float(args.feature_grad_mult),
            "aam_margin": float(args.aam_margin),
            "aam_margin_start": margin_start_radians(args),
            "aam_margin_start_degrees": getattr(args, "aam_margin_start_degrees", None),
            "aam_margin_warmup_steps": int(getattr(args, "aam_margin_warmup_steps", 0) or 0),
            "aam_scale": float(args.aam_scale),
            "learning_rate": float(args.learning_rate),
            "weight_decay": float(args.weight_decay),
            "batch_size": int(args.batch_size),
            "max_steps": int(args.max_steps),
        },
        "step": step,
        "pooling_state_dict": pooling.state_dict(),
        "classifier_state_dict": classifier.state_dict(),
        "layer_weights": layer_weight_payload(pooling, layer_names),
    }
    torch.save(checkpoint, ckpt_path)
    write_json(
        out_dir / "runs" / args.encoder / "phase2_train_metrics.json",
        {
            "status": "ok",
            "checkpoint": str(ckpt_path),
            "steps": step,
            "num_speakers": len(label_map),
            "layer_count": layer_count,
            "feat_dim": feat_dim,
            "duration_seconds": time.time() - started,
            "layer_weights": checkpoint["layer_weights"],
        },
    )
    return 0


def train_online(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    is_distributed = False
    dataset: Vox2SpeakerDataset | None = None
    try:
        is_distributed, _world_size, rank = distributed_context(str(args.distributed_backend))
        configure_job_caches(f"train_online_{args.encoder}_rank{rank}")
        seed_everything(int(args.seed) + rank * 100_003)
        add_voxprofile_to_path(voxprofile_root)
        cfg, indexes = load_stage6(args.config or DEFAULT_REFERENCE_CONFIG, voxprofile_root)
        records = voxceleb2_records(
            indexes.raw_by_utt,
            utterances_per_speaker=args.max_train_utterances_per_speaker,
            max_speakers=args.max_train_speakers,
        )
        if args.max_train_records is not None:
            records = records[: int(args.max_train_records)]
        if not records:
            raise RuntimeError("No VoxCeleb2-dev records selected for online Phase2 training")
        label_map = {speaker: index for index, speaker in enumerate(sorted({str(row["speaker_id"]) for row in records}))}
        if torch.cuda.is_available():
            device = torch.device(args.device)
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")

        augmentor = build_reference_augmentor(
            cfg,
            rank=rank,
            random_chunk_samples=int(args.random_chunk_samples),
            aug_prob=float(args.aug_prob),
        )
        dataset = Vox2SpeakerDataset(records, cfg.audio_sources, int(cfg.training.get("sample_rate", 16000)), augmentor)
        first_item = dataset[0]
        spec = MODEL_SPECS[args.encoder]
        adapter = build_adapter(spec, voxprofile_root, device=str(device))
        freeze_report = freeze_adapter(adapter)
        if rank == 0:
            print({"event": "encoder_frozen", "encoder": args.encoder, **freeze_report}, flush=True)
        first_encoded, first_layer_names = encode_batch_items(adapter, [first_item], keep_on_device=True)
        first_sequence = first_encoded[0]["sequence"]
        layer_count, _frames, feat_dim = (int(first_sequence.shape[0]), int(first_sequence.shape[1]), int(first_sequence.shape[2]))
        seed_everything(int(args.seed))
        pooling, classifier = build_heads(
            voxprofile_root,
            layer_count=layer_count,
            feat_dim=feat_dim,
            num_speakers=len(label_map),
            head_nb=int(args.head_nb),
            compression_dim=int(args.compression_dim),
            embedding_dim=int(args.embedding_dim),
            feature_grad_mult=float(args.feature_grad_mult),
            aam_margin=float(args.aam_margin),
            aam_scale=float(args.aam_scale),
            device=device,
        )
        head: torch.nn.Module = SVHead(pooling, classifier).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
        local_batch = int(args.batch_size)
        train_config = {
            "local_batch_size": local_batch,
            "global_batch_size": local_batch * int(os.environ.get("WORLD_SIZE", "1")),
            "speakers_per_batch": int(args.speakers_per_batch),
            "utterances_per_speaker": int(args.utterances_per_speaker),
            "aam_margin": float(args.aam_margin),
            "aam_margin_start": scheduled_aam_margin(args, 0),
            "aam_margin_warmup_steps": int(args.aam_margin_warmup_steps),
            "aam_scale": float(args.aam_scale),
        }
        sampler = None
        speaker_batch = speaker_to_indices(records)
        from benchmark.dataset import SpeakerBalancedBatchSampler

        sampler = SpeakerBalancedBatchSampler(
            speaker_batch,
            batch_size=local_batch,
            speakers_per_batch=int(args.speakers_per_batch),
            utterances_per_speaker=int(args.utterances_per_speaker),
            batches_per_epoch=max(1, int(args.max_steps)),
            seed=int(args.seed),
            rank=rank,
            drop_last=True,
        )
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, collate_fn=simple_audio_collate)
        metrics_path = out_dir / "runs" / args.encoder / "train_online_log.jsonl"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        step = 0
        last_loss = None
        for epoch in range(int(args.epochs)):
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            for raw_batch in loader:
                encoded, layer_names = encode_batch_items(adapter, raw_batch, keep_on_device=True)
                if not layer_names:
                    layer_names = first_layer_names
                x, mask, labels = collate_sequences(encoded, label_map, device)
                current_margin = scheduled_aam_margin(args, step + 1)
                set_aam_margin(head.classifier, current_margin)
                _logits, loss, _embeddings = head(x, mask, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                average_gradients(head)
                torch.nn.utils.clip_grad_norm_(head.parameters(), float(args.max_grad_norm))
                optimizer.step()
                step += 1
                last_loss = float(loss.detach().cpu())
                if rank == 0 and (step == 1 or step % int(args.log_every) == 0):
                    row = {
                        "event": "train_online",
                        "encoder": args.encoder,
                        "step": step,
                        "epoch": epoch,
                        "loss": last_loss,
                        "aam_margin": current_margin,
                        "elapsed_seconds": time.time() - started,
                        "rank": rank,
                    }
                    with metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(str(row) + "\n")
                    print(row, flush=True)
                if rank == 0 and int(args.save_every) > 0 and step % int(args.save_every) == 0:
                    core = unwrap_head(head)
                    ckpt_path = save_online_checkpoint(
                        args,
                        core,
                        label_map,
                        layer_count,
                        feat_dim,
                        first_layer_names,
                        step,
                        started,
                    )
                    write_json(
                        out_dir / "runs" / args.encoder / "phase2_train_metrics.json",
                        {
                            "status": "running",
                            "online_training": True,
                            "frozen_encoder": True,
                            "checkpoint": str(ckpt_path),
                            "steps": step,
                            "last_loss": last_loss,
                            "aam_margin": current_margin,
                            "num_speakers": len(label_map),
                            "num_train_records": len(records),
                            "layer_count": layer_count,
                            "feat_dim": feat_dim,
                            "duration_seconds": time.time() - started,
                            "train_config": train_config,
                            "layer_weights": layer_weight_payload(core.pooling, first_layer_names),
                            "recipe": {
                                "train_corpus": "voxceleb2_dev",
                                "random_chunk_samples": int(args.random_chunk_samples),
                                "aug_prob": float(args.aug_prob),
                                "speed_perturb": False,
                                "spec_aug": False,
                            },
                        },
                    )
                if step >= int(args.max_steps):
                    break
            if step >= int(args.max_steps):
                break
        if is_distributed:
            torch.distributed.barrier()
        if rank == 0:
            core = unwrap_head(head)
            ckpt_path = save_online_checkpoint(
                args,
                core,
                label_map,
                layer_count,
                feat_dim,
                first_layer_names,
                step,
                started,
            )
            write_json(
                out_dir / "runs" / args.encoder / "phase2_train_metrics.json",
                {
                    "status": "ok",
                    "online_training": True,
                    "frozen_encoder": True,
                    "checkpoint": str(ckpt_path),
                    "steps": step,
                    "last_loss": last_loss,
                    "aam_margin": scheduled_aam_margin(args, step),
                    "num_speakers": len(label_map),
                    "num_train_records": len(records),
                    "layer_count": layer_count,
                    "feat_dim": feat_dim,
                    "duration_seconds": time.time() - started,
                    "train_config": train_config,
                    "layer_weights": layer_weight_payload(core.pooling, first_layer_names),
                    "recipe": {
                        "train_corpus": "voxceleb2_dev",
                        "random_chunk_samples": int(args.random_chunk_samples),
                        "aug_prob": float(args.aug_prob),
                        "speed_perturb": False,
                        "spec_aug": False,
                    },
                },
            )
        return 0
    finally:
        if dataset is not None:
            dataset.close()
        if is_distributed:
            cleanup_distributed()


def batch_sweep(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    configure_job_caches(f"batch_sweep_{args.encoder}")
    seed_everything(int(args.seed))
    add_voxprofile_to_path(voxprofile_root)
    cfg, indexes = load_stage6(args.config or DEFAULT_REFERENCE_CONFIG, voxprofile_root)
    batch_sizes = parse_int_list(args.batch_sizes)
    max_needed_speakers = max(
        speaker_factor_for_batch(batch_size, int(args.preferred_utterances_per_speaker))[0]
        for batch_size in batch_sizes
    )
    records = voxceleb2_records(
        indexes.raw_by_utt,
        utterances_per_speaker=args.max_train_utterances_per_speaker,
        max_speakers=max(args.max_train_speakers or 0, max_needed_speakers * 4) if args.max_train_speakers else None,
    )
    if args.max_train_records is not None:
        records = records[: int(args.max_train_records)]
    if not records:
        raise RuntimeError("No VoxCeleb2-dev records selected for batch sweep")
    label_map = {speaker: index for index, speaker in enumerate(sorted({str(row["speaker_id"]) for row in records}))}
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    augmentor = build_reference_augmentor(
        cfg,
        rank=0,
        random_chunk_samples=int(args.random_chunk_samples),
        aug_prob=float(args.aug_prob),
    )
    dataset = Vox2SpeakerDataset(records, cfg.audio_sources, int(cfg.training.get("sample_rate", 16000)), augmentor)
    try:
        spec = MODEL_SPECS[args.encoder]
        adapter = build_adapter(spec, voxprofile_root, device=str(device))
        freeze_report = freeze_adapter(adapter)
        first_encoded, first_layer_names = encode_batch_items(adapter, [dataset[0]], keep_on_device=True)
        first_sequence = first_encoded[0]["sequence"]
        layer_count, _frames, feat_dim = (
            int(first_sequence.shape[0]),
            int(first_sequence.shape[1]),
            int(first_sequence.shape[2]),
        )
        pooling, classifier = build_heads(
            voxprofile_root,
            layer_count=layer_count,
            feat_dim=feat_dim,
            num_speakers=len(label_map),
            head_nb=int(args.head_nb),
            compression_dim=int(args.compression_dim),
            embedding_dim=int(args.embedding_dim),
            feature_grad_mult=float(args.feature_grad_mult),
            aam_margin=float(args.aam_margin),
            aam_scale=float(args.aam_scale),
            device=device,
        )
        head = SVHead(pooling, classifier).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
        from benchmark.dataset import SpeakerBalancedBatchSampler

        speaker_batch = speaker_to_indices(records)
        results: list[dict[str, Any]] = []
        print({"event": "batch_sweep_start", "encoder": args.encoder, **freeze_report}, flush=True)
        for batch_size in batch_sizes:
            speakers_per_batch, utterances_per_speaker = speaker_factor_for_batch(
                int(batch_size),
                int(args.preferred_utterances_per_speaker),
            )
            sampler = SpeakerBalancedBatchSampler(
                speaker_batch,
                batch_size=int(batch_size),
                speakers_per_batch=speakers_per_batch,
                utterances_per_speaker=utterances_per_speaker,
                batches_per_epoch=max(1, int(args.steps_per_batch)),
                seed=int(args.seed) + int(batch_size),
                rank=0,
                drop_last=True,
            )
            loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, collate_fn=simple_audio_collate)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.time()
            losses: list[float] = []
            status = "ok"
            error: str | None = None
            steps_done = 0
            try:
                for step_index, raw_batch in enumerate(loader):
                    if step_index >= int(args.steps_per_batch):
                        break
                    encoded, layer_names = encode_batch_items(adapter, raw_batch, keep_on_device=True)
                    if not layer_names:
                        layer_names = first_layer_names
                    x, mask, labels = collate_sequences(encoded, label_map, device)
                    current_margin = scheduled_aam_margin(args, step_index + 1)
                    set_aam_margin(head.classifier, current_margin)
                    _logits, loss, _embeddings = head(x, mask, labels)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), float(args.max_grad_norm))
                    optimizer.step()
                    losses.append(float(loss.detach().cpu()))
                    steps_done += 1
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            except RuntimeError as exc:
                status = "oom" if "out of memory" in str(exc).lower() else "error"
                error = str(exc).splitlines()[0][:500]
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            elapsed = time.time() - started
            row = {
                "event": "batch_sweep",
                "encoder": args.encoder,
                "batch_size": int(batch_size),
                "speakers_per_batch": speakers_per_batch,
                "utterances_per_speaker": utterances_per_speaker,
                "steps": steps_done,
                "status": status,
                "seconds": elapsed,
                "seconds_per_step": elapsed / max(1, steps_done) if steps_done else None,
                "last_loss": losses[-1] if losses else None,
                "aam_margin": scheduled_aam_margin(args, max(1, steps_done)),
                "memory": cuda_memory_block(device),
                "error": error,
            }
            results.append(row)
            print(row, flush=True)
            if status != "ok" and bool(args.stop_after_failure):
                break
        payload = {
            "schema_version": "spkreasoner.encoder_probe.batch_sweep.v1",
            "encoder": args.encoder,
            "created_at_unix": time.time(),
            "frozen_encoder": True,
            "feature_storage": "gpu_resident_online",
            "batched_forward": True,
            "layer_count": layer_count,
            "feat_dim": feat_dim,
            "freeze_report": freeze_report,
            "batch_sizes": batch_sizes,
            "results": results,
        }
        sweep_dir = out_dir / "batch_sweep" / args.encoder
        sweep_dir.mkdir(parents=True, exist_ok=True)
        write_json(sweep_dir / "metrics.json", payload)
    finally:
        dataset.close()
    return 0


def records_for_embedding_split(
    args: argparse.Namespace,
    cfg: Any,
    raw_by_utt: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    if args.split == "vox1o":
        trials = vox1o_trials(cfg, max_trials=args.max_trials)
        return trial_records(raw_by_utt, trials), trials
    if args.split == "vox2_cohort":
        return (
            voxceleb2_records(
                raw_by_utt,
                utterances_per_speaker=int(args.cohort_utterances_per_speaker),
                max_speakers=args.max_cohort_speakers,
            ),
            None,
        )
    raise ValueError(f"Unsupported embedding split={args.split!r}")


def embedding_shard_path(out_dir: Path, encoder: str, split: str, shard_id: int, num_shards: int) -> Path:
    return out_dir / "embeddings" / encoder / split / f"shard_{int(shard_id):02d}_of_{int(num_shards):02d}.pt"


def embed_online(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    configure_job_caches(f"embed_online_{args.encoder}_{args.split}_{args.shard_id}")
    seed_everything(int(args.seed) + int(args.shard_id) * 100_003)
    add_voxprofile_to_path(voxprofile_root)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cfg, indexes = load_stage6(args.config, voxprofile_root)
    records, trials = records_for_embedding_split(args, cfg, indexes.raw_by_utt)
    selected = shard_records(records, int(args.shard_id), int(args.num_shards), args.max_records)
    if not selected:
        raise RuntimeError(f"No records selected for {args.encoder} {args.split} shard {args.shard_id}/{args.num_shards}")
    checkpoint, pooling, _classifier = load_checkpoint(
        Path(args.checkpoint) if args.checkpoint else out_dir / "runs" / args.encoder / "mhfa_sv_head.pt",
        voxprofile_root,
        device,
    )
    spec = MODEL_SPECS[args.encoder]
    adapter = build_adapter(spec, voxprofile_root, device=str(device))
    freeze_adapter(adapter)
    from benchmark.dataset import prepare_waveform
    from probes.audio_io import LmdbAudioResolver

    resolver = LmdbAudioResolver(cfg.audio_sources)
    utt_ids: list[str] = []
    speaker_ids: list[str] = []
    embeddings: list[torch.Tensor] = []
    failures: list[dict[str, Any]] = []
    started = time.time()
    dummy_map: defaultdict[str, int] = defaultdict(int, checkpoint["label_map"])
    try:
        batch: list[dict[str, Any]] = []

        def flush() -> None:
            nonlocal batch
            if not batch:
                return
            encoded, _layer_names = encode_batch_items(adapter, batch, keep_on_device=True)
            x, mask, _labels = collate_sequences(encoded, dummy_map, device)
            with torch.inference_mode():
                emb = F.normalize(pooling(x, frame_mask=mask), dim=-1).detach().cpu().to(torch.float16)
            for row, vector in zip(batch, emb, strict=True):
                utt_ids.append(str(row["utt_id"]))
                speaker_ids.append(str(row["speaker_id"]))
                embeddings.append(vector)
            batch = []

        for index, record in enumerate(selected, start=1):
            try:
                sample = resolver.load(record)
                waveform = prepare_waveform(sample.waveform, int(sample.sample_rate), int(cfg.training.get("sample_rate", 16000)), None)
                batch.append(
                    {
                        "utt_id": str(record["utt_id"]),
                        "speaker_id": str(record["speaker_id"]),
                        "waveform": waveform,
                        "sample_rate": int(cfg.training.get("sample_rate", 16000)),
                    }
                )
                if len(batch) >= int(args.batch_size):
                    flush()
            except Exception as exc:
                failures.append({"utt_id": str(record.get("utt_id")), "error_type": exc.__class__.__name__, "error": str(exc)})
            if index % max(1, int(args.log_every)) == 0 or index == len(selected):
                print(
                    {
                        "event": "embed_online_progress",
                        "encoder": args.encoder,
                        "split": args.split,
                        "shard": int(args.shard_id),
                        "done": index,
                        "ok": len(utt_ids) + len(batch),
                        "failures": len(failures),
                    },
                    flush=True,
                )
        flush()
    finally:
        resolver.close()
    target = embedding_shard_path(out_dir, args.encoder, args.split, int(args.shard_id), int(args.num_shards))
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": "spkreasoner.encoder_probe.embeddings.v1",
            "encoder": args.encoder,
            "split": args.split,
            "shard_id": int(args.shard_id),
            "num_shards": int(args.num_shards),
            "utt_ids": utt_ids,
            "speaker_ids": speaker_ids,
            "embeddings": torch.stack(embeddings, dim=0) if embeddings else torch.empty(0),
            "checkpoint": str(args.checkpoint or out_dir / "runs" / args.encoder / "mhfa_sv_head.pt"),
            "num_failures": len(failures),
            "trials_count": len(trials) if trials is not None else None,
            "duration_seconds": time.time() - started,
        },
        target,
    )
    if failures:
        write_json(target.with_suffix(".failures.json"), {"num_failures": len(failures), "failures": failures[:1000]})
    return 0 if embeddings else 2


def load_embedding_shards(out_dir: Path, encoder: str, split: str) -> tuple[list[str], dict[str, str], dict[str, np.ndarray]]:
    root = out_dir / "embeddings" / encoder / split
    paths = sorted(root.glob("shard_*_of_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No embedding shards for {encoder} {split} under {root}")
    utt_ids: list[str] = []
    speakers: dict[str, str] = {}
    vectors: dict[str, np.ndarray] = {}
    for path in paths:
        payload = torch.load(path, map_location="cpu")
        emb = payload["embeddings"].float().cpu().numpy().astype(np.float32)
        for index, utt_id in enumerate([str(x) for x in payload["utt_ids"]]):
            speaker = str(payload["speaker_ids"][index])
            utt_ids.append(utt_id)
            speakers[utt_id] = speaker
            vectors[utt_id] = emb[index]
    return utt_ids, speakers, vectors


def score_embeddings(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    configure_job_caches(f"score_embeddings_{args.encoder}")
    cfg, _indexes = load_stage6(args.config, voxprofile_root)
    trials = vox1o_trials(cfg, max_trials=args.max_trials)
    trial_ids, _trial_speakers, embeddings = load_embedding_shards(out_dir, args.encoder, "vox1o")
    _cohort_ids, cohort_speakers, cohort_embeddings = load_embedding_shards(out_dir, args.encoder, "vox2_cohort")
    _speaker_ids, speaker_matrix, mean_vec = cohort_speaker_means(cohort_embeddings, cohort_speakers)
    norm_scores, raw_scores, labels = asnorm_scores_for_trials(trials, embeddings, speaker_matrix, mean_vec, top_n=args.top_n)
    payload = {
        "schema_version": "spkreasoner.encoder_probe.phase2.v1",
        "encoder": args.encoder,
        "status": "ok",
        "online_scoring": True,
        "checkpoint": str(args.checkpoint or out_dir / "runs" / args.encoder / "mhfa_sv_head.pt"),
        "num_trials": len(trials),
        "num_trial_utts": len(trial_ids),
        "num_cohort_speakers": int(speaker_matrix.shape[0]),
        "top_n": int(args.top_n),
        "asnorm": metric_block(norm_scores, labels),
        "cosine_mean_norm": metric_block(raw_scores, labels),
    }
    train_metrics = out_dir / "runs" / args.encoder / "phase2_train_metrics.json"
    if train_metrics.exists():
        import json

        train_payload = json.loads(train_metrics.read_text(encoding="utf-8"))
        payload["layer_weights"] = train_payload.get("layer_weights")
    write_json(out_dir / "runs" / args.encoder / "phase2_metrics.json", payload)
    print({"event": "phase2_done", "encoder": args.encoder, "eer": payload["asnorm"]["eer_percent"]}, flush=True)
    return 0


def phase1(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    configure_job_caches(f"phase1_{args.encoder}")
    cfg, _indexes = load_stage6(args.config, voxprofile_root)
    trials = vox1o_trials(cfg, max_trials=args.max_trials)
    trial_paths = find_shards(out_dir, args.encoder, "vox1o")
    cohort_paths = find_shards(out_dir, args.encoder, "vox2_cohort")
    if not trial_paths:
        raise FileNotFoundError(f"No vox1o features for {args.encoder}")
    if not cohort_paths:
        raise FileNotFoundError(f"No vox2_cohort features for {args.encoder}")
    trial_ids, _trial_speakers, trial_means, layer_names = load_mean_embeddings_by_layer(trial_paths)
    cohort_ids, cohort_speakers, cohort_means, _cohort_layer_names = load_mean_embeddings_by_layer(cohort_paths)
    trial_index = {utt_id: index for index, utt_id in enumerate(trial_ids)}
    results: dict[str, Any] = {}
    labels_used = None
    for layer_idx in range(trial_means.shape[1]):
        embeddings = {utt_id: trial_means[trial_index[utt_id], layer_idx].astype(np.float64) for utt_id in trial_ids}
        cohort_embeddings = {utt_id: cohort_means[index, layer_idx].astype(np.float64) for index, utt_id in enumerate(cohort_ids)}
        _speaker_ids, speaker_matrix, mean_vec = cohort_speaker_means(cohort_embeddings, cohort_speakers)
        norm_scores, raw_scores, labels = asnorm_scores_for_trials(trials, embeddings, speaker_matrix, mean_vec, top_n=args.top_n)
        labels_used = labels
        name = layer_names[layer_idx] if layer_idx < len(layer_names) else f"layer_{layer_idx}"
        results[name] = {
            "layer_index": layer_idx,
            "asnorm": metric_block(norm_scores, labels),
            "cosine_mean_norm": metric_block(raw_scores, labels),
        }
    mean_trial = trial_means.astype(np.float64).mean(axis=1)
    mean_cohort = cohort_means.astype(np.float64).mean(axis=1)
    mean_embeddings = {utt_id: mean_trial[index] for index, utt_id in enumerate(trial_ids)}
    mean_cohort_embeddings = {utt_id: mean_cohort[index] for index, utt_id in enumerate(cohort_ids)}
    _speaker_ids, speaker_matrix, mean_vec = cohort_speaker_means(mean_cohort_embeddings, cohort_speakers)
    norm_scores, raw_scores, labels = asnorm_scores_for_trials(trials, mean_embeddings, speaker_matrix, mean_vec, top_n=args.top_n)
    results["mean_pool_layers"] = {
        "layer_index": None,
        "asnorm": metric_block(norm_scores, labels),
        "cosine_mean_norm": metric_block(raw_scores, labels),
    }
    best_name, best_payload = min(
        ((name, payload) for name, payload in results.items() if name != "mean_pool_layers"),
        key=lambda item: float(item[1]["asnorm"]["eer_percent"]),
    )
    payload = {
        "schema_version": "spkreasoner.encoder_probe.phase1.v1",
        "encoder": args.encoder,
        "status": "ok",
        "num_trials": len(trials),
        "num_trial_utts": len(trial_ids),
        "num_cohort_utts": len(cohort_ids),
        "top_n": int(args.top_n),
        "best_layer": {
            "name": best_name,
            **best_payload,
        },
        "mean_pool_layers": results["mean_pool_layers"],
        "layers": results,
    }
    write_json(out_dir / "runs" / args.encoder / "phase1_metrics.json", payload)
    print({"event": "phase1_done", "encoder": args.encoder, "best_layer": best_name, "eer": best_payload["asnorm"]["eer_percent"]}, flush=True)
    return 0 if labels_used is not None else 2


def embed_sequence_items(
    paths: list[Path],
    pooling: torch.nn.Module,
    label_map: dict[str, int],
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    batch: list[dict[str, Any]] = []
    dummy_map = defaultdict(int, label_map)
    with torch.inference_mode():
        for item in iter_feature_items(paths, need_sequences=True):
            batch.append(item)
            if len(batch) >= batch_size:
                x, mask, _labels = collate_sequences(batch, dummy_map, device)
                emb = F.normalize(pooling(x, frame_mask=mask), dim=-1).detach().cpu().numpy().astype(np.float32)
                for row, vector in zip(batch, emb, strict=True):
                    out[str(row["utt_id"])] = vector
                batch = []
        if batch:
            x, mask, _labels = collate_sequences(batch, dummy_map, device)
            emb = F.normalize(pooling(x, frame_mask=mask), dim=-1).detach().cpu().numpy().astype(np.float32)
            for row, vector in zip(batch, emb, strict=True):
                out[str(row["utt_id"])] = vector
    return out


def embed_cohort_speaker_matrix(
    paths: list[Path],
    pooling: torch.nn.Module,
    label_map: dict[str, int],
    device: torch.device,
    batch_size: int,
) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = defaultdict(int)
    mean_sum: np.ndarray | None = None
    mean_count = 0
    dummy_map = defaultdict(int, label_map)
    batch: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal batch, mean_sum, mean_count
        if not batch:
            return
        x, mask, _labels = collate_sequences(batch, dummy_map, device)
        with torch.inference_mode():
            emb = F.normalize(pooling(x, frame_mask=mask), dim=-1).detach().cpu().numpy().astype(np.float32)
        if mean_sum is None:
            mean_sum = np.zeros(emb.shape[1], dtype=np.float64)
        mean_sum += emb.sum(axis=0, dtype=np.float64)
        mean_count += emb.shape[0]
        for row, vector in zip(batch, emb, strict=True):
            speaker = str(row["speaker_id"])
            if speaker not in sums:
                sums[speaker] = np.zeros_like(vector, dtype=np.float64)
            sums[speaker] += vector
            counts[speaker] += 1
        batch = []

    for item in iter_feature_items(paths, need_sequences=True):
        batch.append(item)
        if len(batch) >= batch_size:
            flush()
    flush()
    if mean_sum is None or mean_count == 0:
        raise RuntimeError("No cohort embeddings produced")
    speaker_ids = sorted(sums)
    speaker_matrix = np.stack([sums[speaker] / float(counts[speaker]) for speaker in speaker_ids], axis=0)
    return speaker_ids, speaker_matrix.astype(np.float32), (mean_sum / float(mean_count)).astype(np.float32), mean_count


def phase2_score(args: argparse.Namespace) -> int:
    out_dir = resolve_output_dir(args.out_dir)
    voxprofile_root = resolve_voxprofile_root(args.voxprofile_root)
    configure_job_caches(f"phase2_score_{args.encoder}")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg, _indexes = load_stage6(args.config, voxprofile_root)
    trials = vox1o_trials(cfg, max_trials=args.max_trials)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else out_dir / "runs" / args.encoder / "mhfa_sv_head.pt"
    checkpoint, pooling, _classifier = load_checkpoint(ckpt_path, voxprofile_root, device)
    trial_paths = find_shards(out_dir, args.encoder, "vox1o")
    cohort_paths = find_shards(out_dir, args.encoder, "vox2_cohort")
    if not trial_paths or not cohort_paths:
        raise FileNotFoundError(f"Missing eval/cohort feature shards for {args.encoder}")
    embeddings = embed_sequence_items(trial_paths, pooling, checkpoint["label_map"], device, int(args.batch_size))
    _speaker_ids, cohort_matrix, mean_vec, cohort_utt_count = embed_cohort_speaker_matrix(
        cohort_paths,
        pooling,
        checkpoint["label_map"],
        device,
        int(args.batch_size),
    )
    norm_scores, raw_scores, labels = asnorm_scores_for_trials(trials, embeddings, cohort_matrix, mean_vec, top_n=args.top_n)
    payload = {
        "schema_version": "spkreasoner.encoder_probe.phase2.v1",
        "encoder": args.encoder,
        "status": "ok",
        "checkpoint": str(ckpt_path),
        "num_trials": len(trials),
        "num_trial_utts": len(embeddings),
        "num_cohort_utts": int(cohort_utt_count),
        "num_cohort_speakers": int(cohort_matrix.shape[0]),
        "top_n": int(args.top_n),
        "asnorm": metric_block(norm_scores, labels),
        "cosine_mean_norm": metric_block(raw_scores, labels),
        "layer_weights": checkpoint.get("layer_weights"),
    }
    write_json(out_dir / "runs" / args.encoder / "phase2_metrics.json", payload)
    print({"event": "phase2_done", "encoder": args.encoder, "eer": payload["asnorm"]["eer_percent"]}, flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train/score MHFA SV heads on cached encoder features.")
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--encoder", required=True)
    common.add_argument("--out-dir", type=Path, default=None)
    common.add_argument("--voxprofile-root", type=Path, default=None)
    common.add_argument("--config", type=Path, default=None)
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--top-n", type=int, default=300)
    common.add_argument("--max-trials", type=int, default=None)

    phase1_parser = subparsers.add_parser("phase1", parents=[common])
    phase1_parser.set_defaults(func=phase1)

    train_parser = subparsers.add_parser("train", parents=[common])
    train_parser.add_argument("--batch-size", type=int, default=24)
    train_parser.add_argument("--learning-rate", type=float, default=5e-5)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--epochs", type=int, default=1)
    train_parser.add_argument("--max-steps", type=int, default=10000)
    train_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    train_parser.add_argument("--head-nb", type=int, default=32)
    train_parser.add_argument("--compression-dim", type=int, default=128)
    train_parser.add_argument("--embedding-dim", type=int, default=256)
    train_parser.add_argument("--feature-grad-mult", type=float, default=1.0)
    train_parser.add_argument("--aam-margin", type=float, default=0.2)
    train_parser.add_argument("--aam-margin-start", type=float, default=None)
    train_parser.add_argument("--aam-margin-start-degrees", type=float, default=None)
    train_parser.add_argument("--aam-margin-warmup-steps", type=int, default=0)
    train_parser.add_argument("--aam-scale", type=float, default=30.0)
    train_parser.add_argument("--seed", type=int, default=606060)
    train_parser.add_argument("--log-every", type=int, default=10)
    train_parser.set_defaults(func=train_phase2)

    online_parser = subparsers.add_parser("train-online", parents=[common])
    online_parser.add_argument("--batch-size", type=int, default=8, help="Local per-GPU batch size.")
    online_parser.add_argument("--learning-rate", type=float, default=5e-5)
    online_parser.add_argument("--weight-decay", type=float, default=0.01)
    online_parser.add_argument("--epochs", type=int, default=1)
    online_parser.add_argument("--max-steps", type=int, default=5000)
    online_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    online_parser.add_argument("--head-nb", type=int, default=32)
    online_parser.add_argument("--compression-dim", type=int, default=128)
    online_parser.add_argument("--embedding-dim", type=int, default=256)
    online_parser.add_argument("--feature-grad-mult", type=float, default=1.0)
    online_parser.add_argument("--aam-margin", type=float, default=0.2)
    online_parser.add_argument("--aam-margin-start", type=float, default=None)
    online_parser.add_argument("--aam-margin-start-degrees", type=float, default=None)
    online_parser.add_argument("--aam-margin-warmup-steps", type=int, default=0)
    online_parser.add_argument("--aam-scale", type=float, default=30.0)
    online_parser.add_argument("--speakers-per-batch", type=int, default=4)
    online_parser.add_argument("--utterances-per-speaker", type=int, default=2)
    online_parser.add_argument("--random-chunk-samples", type=int, default=64000)
    online_parser.add_argument("--aug-prob", type=float, default=0.6)
    online_parser.add_argument("--max-train-records", type=int, default=None)
    online_parser.add_argument("--max-train-speakers", type=int, default=None)
    online_parser.add_argument("--max-train-utterances-per-speaker", type=int, default=None)
    online_parser.add_argument("--distributed-backend", choices=("gloo", "nccl"), default="gloo")
    online_parser.add_argument("--seed", type=int, default=606060)
    online_parser.add_argument("--log-every", type=int, default=10)
    online_parser.add_argument("--save-every", type=int, default=500)
    online_parser.set_defaults(func=train_online)

    sweep_parser = subparsers.add_parser("batch-sweep", parents=[common])
    sweep_parser.add_argument("--batch-sizes", default="2,4,8,12,16,24,32")
    sweep_parser.add_argument("--steps-per-batch", type=int, default=2)
    sweep_parser.add_argument("--preferred-utterances-per-speaker", type=int, default=2)
    sweep_parser.add_argument("--learning-rate", type=float, default=5e-5)
    sweep_parser.add_argument("--weight-decay", type=float, default=0.01)
    sweep_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    sweep_parser.add_argument("--head-nb", type=int, default=32)
    sweep_parser.add_argument("--compression-dim", type=int, default=128)
    sweep_parser.add_argument("--embedding-dim", type=int, default=256)
    sweep_parser.add_argument("--feature-grad-mult", type=float, default=1.0)
    sweep_parser.add_argument("--aam-margin", type=float, default=0.2)
    sweep_parser.add_argument("--aam-margin-start", type=float, default=None)
    sweep_parser.add_argument("--aam-margin-start-degrees", type=float, default=None)
    sweep_parser.add_argument("--aam-margin-warmup-steps", type=int, default=0)
    sweep_parser.add_argument("--aam-scale", type=float, default=30.0)
    sweep_parser.add_argument("--random-chunk-samples", type=int, default=64000)
    sweep_parser.add_argument("--aug-prob", type=float, default=0.6)
    sweep_parser.add_argument("--max-train-records", type=int, default=None)
    sweep_parser.add_argument("--max-train-speakers", type=int, default=None)
    sweep_parser.add_argument("--max-train-utterances-per-speaker", type=int, default=None)
    sweep_parser.add_argument("--seed", type=int, default=606060)
    sweep_parser.add_argument("--stop-after-failure", action="store_true")
    sweep_parser.set_defaults(func=batch_sweep)

    score_parser = subparsers.add_parser("score", parents=[common])
    score_parser.add_argument("--checkpoint", type=Path, default=None)
    score_parser.add_argument("--batch-size", type=int, default=64)
    score_parser.set_defaults(func=phase2_score)

    embed_parser = subparsers.add_parser("embed-online", parents=[common])
    embed_parser.add_argument("--split", choices=("vox1o", "vox2_cohort"), required=True)
    embed_parser.add_argument("--checkpoint", type=Path, default=None)
    embed_parser.add_argument("--batch-size", type=int, default=8)
    embed_parser.add_argument("--shard-id", type=int, default=0)
    embed_parser.add_argument("--num-shards", type=int, default=1)
    embed_parser.add_argument("--max-records", type=int, default=None)
    embed_parser.add_argument("--max-cohort-speakers", type=int, default=None)
    embed_parser.add_argument("--cohort-utterances-per-speaker", type=int, default=10)
    embed_parser.add_argument("--seed", type=int, default=606060)
    embed_parser.add_argument("--log-every", type=int, default=100)
    embed_parser.set_defaults(func=embed_online)

    score_embeddings_parser = subparsers.add_parser("score-embeddings", parents=[common])
    score_embeddings_parser.add_argument("--checkpoint", type=Path, default=None)
    score_embeddings_parser.set_defaults(func=score_embeddings)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
