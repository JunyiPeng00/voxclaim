from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from spkreasoner.io import atomic_torch_save, safe_torch_load


def feature_root(out_dir: Path, encoder: str, split: str) -> Path:
    return out_dir / "features" / encoder / split


def shard_path(out_dir: Path, encoder: str, split: str, shard_id: int, num_shards: int) -> Path:
    return feature_root(out_dir, encoder, split) / f"shard_{int(shard_id):02d}_of_{int(num_shards):02d}.pt"


def save_feature_shard(
    path: Path,
    *,
    encoder: str,
    split: str,
    shard_id: int,
    num_shards: int,
    records: list[dict[str, Any]],
    means: list[torch.Tensor],
    sequences: list[torch.Tensor] | None,
    layer_names: list[str],
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": "spkreasoner.encoder_probe.features.v1",
        "encoder": encoder,
        "split": split,
        "shard_id": int(shard_id),
        "num_shards": int(num_shards),
        "utt_ids": [str(record["utt_id"]) for record in records],
        "speaker_ids": [str(record["speaker_id"]) for record in records],
        "means": torch.stack([mean.cpu() for mean in means], dim=0) if means else torch.empty(0),
        "layer_names": list(layer_names),
        "meta": meta,
    }
    if sequences is not None:
        payload["sequences"] = [sequence.cpu() for sequence in sequences]
    atomic_torch_save(path, payload)


def load_feature_shard(
    path: Path,
    map_location: str = "cpu",
    *,
    weights_only: bool = True,
) -> dict[str, Any]:
    return safe_torch_load(path, map_location=map_location, weights_only=weights_only)


def find_shards(out_dir: Path, encoder: str, split: str) -> list[Path]:
    root = feature_root(out_dir, encoder, split)
    return sorted(root.glob("shard_*_of_*.pt"))


def iter_feature_items(paths: list[Path], need_sequences: bool = False):
    for path in paths:
        payload = load_feature_shard(path)
        utt_ids = [str(x) for x in payload["utt_ids"]]
        speaker_ids = [str(x) for x in payload["speaker_ids"]]
        means = payload["means"]
        sequences = payload.get("sequences")
        if need_sequences and sequences is None:
            raise RuntimeError(f"Feature shard lacks sequences required for MHFA: {path}")
        for index, utt_id in enumerate(utt_ids):
            item = {
                "utt_id": utt_id,
                "speaker_id": speaker_ids[index],
                "mean": means[index],
                "layer_names": list(payload.get("layer_names", [])),
                "source_shard": str(path),
            }
            if sequences is not None:
                item["sequence"] = sequences[index]
            yield item


def load_mean_embeddings_by_layer(paths: list[Path]) -> tuple[list[str], dict[str, str], np.ndarray, list[str]]:
    utt_ids: list[str] = []
    seen_utts: set[str] = set()
    speakers: dict[str, str] = {}
    chunks: list[np.ndarray] = []
    layer_names: list[str] = []
    expected_tail_shape: tuple[int, ...] | None = None
    for path in paths:
        payload = load_feature_shard(path)
        shard_layers = [str(x) for x in payload.get("layer_names", [])]
        if not layer_names:
            layer_names = shard_layers
        elif shard_layers and shard_layers != layer_names:
            raise RuntimeError(f"Layer-name mismatch in {path}: {shard_layers} != {layer_names}")
        ids = [str(x) for x in payload["utt_ids"]]
        spks = [str(x) for x in payload["speaker_ids"]]
        means = payload["means"].float().cpu().numpy().astype(np.float32)
        if expected_tail_shape is None:
            expected_tail_shape = tuple(means.shape[1:])
        elif tuple(means.shape[1:]) != expected_tail_shape:
            raise RuntimeError(
                f"Feature shape mismatch in {path}: got {tuple(means.shape[1:])}, expected {expected_tail_shape}"
            )
        for utt_id, speaker in zip(ids, spks, strict=True):
            if utt_id in seen_utts:
                raise RuntimeError(f"Duplicate utterance id {utt_id!r} across feature shards (found in {path})")
            seen_utts.add(utt_id)
            utt_ids.append(utt_id)
            speakers[utt_id] = speaker
        chunks.append(means)
    if not chunks:
        raise FileNotFoundError("No feature shards found")
    return utt_ids, speakers, np.concatenate(chunks, axis=0), layer_names

