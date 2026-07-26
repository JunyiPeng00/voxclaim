from __future__ import annotations

import inspect
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torchaudio

from .common import ModelSpec, resolve_model_path, resolve_optional_path


@dataclass
class EncoderOutput:
    sequence: torch.Tensor
    layer_names: list[str]
    sample_rate: int
    adapter_note: str


def parse_dtype(value: str | None) -> torch.dtype:
    if value is None or value == "auto":
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32
    normalized = str(value).lower()
    if normalized in {"bf16", "bfloat16", "torch.bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "torch.float16"}:
        return torch.float16
    if normalized in {"fp32", "float32", "torch.float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype={value}")


def mono_resample(waveform: torch.Tensor, sample_rate: int, target_rate: int) -> torch.Tensor:
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)
    elif waveform.ndim > 2:
        waveform = waveform.reshape(-1)
    waveform = waveform.float().contiguous()
    if int(sample_rate) != int(target_rate):
        waveform = torchaudio.functional.resample(waveform, int(sample_rate), int(target_rate))
    return waveform.contiguous()


def first_device(module: torch.nn.Module, fallback: str = "cuda") -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device(fallback if torch.cuda.is_available() else "cpu")


def maybe_cpu(tensor: torch.Tensor, to_cpu: bool) -> torch.Tensor:
    tensor = tensor.detach()
    return tensor.cpu() if to_cpu else tensor


def tensor_to_sequence(hidden_states: Any, *, to_cpu: bool = True) -> torch.Tensor:
    if hidden_states is None:
        raise RuntimeError("encoder did not return hidden states")
    if isinstance(hidden_states, torch.Tensor):
        tensor = hidden_states
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(0)
        elif tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim != 4:
            raise RuntimeError(f"Unsupported hidden state tensor shape {tuple(tensor.shape)}")
        if tensor.shape[0] == 1:
            return maybe_cpu(tensor[0], to_cpu)
        return maybe_cpu(tensor, to_cpu)
    states = list(hidden_states)
    if not states:
        raise RuntimeError("empty hidden state list")
    cleaned = []
    min_frames = min(int(state.shape[1]) for state in states if torch.is_tensor(state) and state.ndim >= 3)
    for state in states:
        if not torch.is_tensor(state):
            continue
        if state.ndim != 3:
            continue
        cleaned.append(state[:1, :min_frames, :])
    if not cleaned:
        raise RuntimeError("hidden states did not contain [batch, frames, dim] tensors")
    return maybe_cpu(torch.cat(cleaned, dim=0), to_cpu)


def tensor_to_batch_sequence(hidden_states: Any, *, to_cpu: bool = True) -> torch.Tensor:
    if hidden_states is None:
        raise RuntimeError("encoder did not return hidden states")
    if isinstance(hidden_states, torch.Tensor):
        tensor = hidden_states
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(1)
        elif tensor.ndim == 4:
            pass
        elif tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(0)
        else:
            raise RuntimeError(f"Unsupported hidden state tensor shape {tuple(tensor.shape)}")
        return maybe_cpu(tensor, to_cpu)
    states = [state for state in hidden_states if torch.is_tensor(state) and state.ndim == 3]
    if not states:
        raise RuntimeError("hidden states did not contain [batch, frames, dim] tensors")
    min_frames = min(int(state.shape[1]) for state in states)
    stacked = torch.stack([state[:, :min_frames, :] for state in states], dim=1)
    return maybe_cpu(stacked, to_cpu)


class BaseAdapter:
    def __init__(self, spec: ModelSpec, voxprofile_root: Path, device: str = "cuda:0") -> None:
        self.spec = spec
        self.voxprofile_root = voxprofile_root
        self.device_name = device
        self.model_path = resolve_model_path(spec, None, voxprofile_root)

    @property
    def target_sample_rate(self) -> int:
        return 16000

    def encode(self, waveform: torch.Tensor, sample_rate: int, *, to_cpu: bool = True) -> EncoderOutput:
        raise NotImplementedError

    def encode_batch(
        self,
        waveforms: list[torch.Tensor],
        sample_rates: list[int],
        *,
        to_cpu: bool = True,
    ) -> list[EncoderOutput]:
        return [self.encode(waveform, sample_rate, to_cpu=to_cpu) for waveform, sample_rate in zip(waveforms, sample_rates)]


class HFWhisperStyleAdapter(BaseAdapter):
    model_class_name: str = ""
    processor_class_name: str = ""
    note: str = "hf_whisper_style"

    def __init__(self, spec: ModelSpec, voxprofile_root: Path, device: str = "cuda:0") -> None:
        super().__init__(spec, voxprofile_root, device=device)
        extra = spec.extra or {}
        dtype = parse_dtype(str(extra.get("torch_dtype", "auto")))
        import transformers

        processor_cls = getattr(transformers, self.processor_class_name)
        model_cls = getattr(transformers, self.model_class_name)
        self.processor = processor_cls.from_pretrained(
            str(self.model_path),
            trust_remote_code=bool(extra.get("trust_remote_code", False)),
        )
        kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": bool(extra.get("trust_remote_code", False)),
        }
        if extra.get("attn_implementation"):
            kwargs["attn_implementation"] = str(extra["attn_implementation"])
        self.model = model_cls.from_pretrained(str(self.model_path), **kwargs)
        self.model.to(torch.device(device if torch.cuda.is_available() else "cpu"))
        self.model.eval()
        self.encoder = self._find_audio_encoder()
        self._target_sample_rate = int(
            getattr(getattr(self.processor, "feature_extractor", None), "sampling_rate", 16000)
        )

    @property
    def target_sample_rate(self) -> int:
        return int(self._target_sample_rate)

    def _find_audio_encoder(self) -> torch.nn.Module:
        candidates = [
            "audio_tower",
            "audio_encoder",
            "audio_model",
            "encoder",
            "model.audio_tower",
            "model.audio_encoder",
            "model.audio_model",
        ]
        for name in candidates:
            obj: Any = self.model
            ok = True
            for part in name.split("."):
                if not hasattr(obj, part):
                    ok = False
                    break
                obj = getattr(obj, part)
            if ok and isinstance(obj, torch.nn.Module):
                cls_name = obj.__class__.__name__.lower()
                if "audio" in cls_name or "whisper" in cls_name or "encoder" in cls_name:
                    return obj
        named = list(self.model.named_modules())
        for module_name, module in named:
            cls_name = module.__class__.__name__.lower()
            if module_name and "audio" in cls_name and "encoder" in cls_name:
                return module
        for module_name, module in named:
            cls_name = module.__class__.__name__.lower()
            if module_name and module_name.lower().endswith("audio_tower"):
                return module
            if module_name and "audio" in module_name.lower() and "encoder" in cls_name:
                return module
        names = [name for name, _module in named[:200]]
        raise RuntimeError(f"Could not find audio encoder in {self.model.__class__.__name__}; first modules={names[:40]}")

    def _feature_inputs(self, waveform: torch.Tensor, sample_rate: int) -> dict[str, torch.Tensor]:
        return self._feature_inputs_batch([waveform], [sample_rate])

    def _feature_inputs_batch(self, waveforms: list[torch.Tensor], sample_rates: list[int]) -> dict[str, torch.Tensor]:
        wavs = [
            mono_resample(waveform, sample_rate, self.target_sample_rate).cpu().numpy()
            for waveform, sample_rate in zip(waveforms, sample_rates)
        ]
        feature_extractor = getattr(self.processor, "feature_extractor", None)
        if feature_extractor is not None:
            inputs = dict(
                feature_extractor(
                    wavs,
                    sampling_rate=self.target_sample_rate,
                    return_tensors="pt",
                    padding=True,
                    return_attention_mask=True,
                )
            )
        else:
            inputs = dict(
                self.processor(
                    text=[""] * len(wavs),
                    audio=wavs,
                    sampling_rate=self.target_sample_rate,
                    return_tensors="pt",
                    padding=True,
                )
            )
        keep = {}
        for key, value in inputs.items():
            if key in {"input_features", "attention_mask", "feature_attention_mask", "input_values"}:
                keep[key] = value
        if not keep:
            keep = {key: value for key, value in inputs.items() if torch.is_tensor(value) and torch.is_floating_point(value)}
        if not keep:
            raise RuntimeError(f"Processor produced no audio feature tensors; keys={list(inputs)}")
        self._pad_or_trim_audio_features(keep)
        device = first_device(self.encoder, self.device_name)
        dtype = next((parameter.dtype for parameter in self.encoder.parameters() if parameter.is_floating_point()), torch.float32)
        moved = {}
        for key, value in keep.items():
            if key in {"attention_mask", "feature_attention_mask"}:
                moved[key] = value.to(device=device, dtype=torch.bool)
            elif torch.is_floating_point(value):
                moved[key] = value.to(device=device, dtype=dtype)
            else:
                moved[key] = value.to(device=device)
        return moved

    def _pad_or_trim_audio_features(self, tensors: dict[str, torch.Tensor]) -> None:
        features = tensors.get("input_features")
        if features is None or features.ndim < 3:
            return
        max_source_positions = getattr(getattr(self.encoder, "config", None), "max_source_positions", None)
        if max_source_positions is None:
            max_source_positions = getattr(getattr(getattr(self.model, "config", None), "audio_config", None), "max_source_positions", None)
        if max_source_positions is None and isinstance(getattr(self.model, "config", None), object):
            audio_config = getattr(self.model.config, "audio_config", None)
            if isinstance(audio_config, dict):
                max_source_positions = audio_config.get("max_source_positions")
            else:
                max_source_positions = getattr(audio_config, "max_source_positions", None)
        if max_source_positions is None:
            return
        required = int(max_source_positions) * 2
        current = int(features.shape[-1])
        mask_target = int(max_source_positions)
        valid_mask_frames = max(1, min(mask_target, math.ceil(min(current, required) / 2.0)))
        for mask_key in ("attention_mask", "feature_attention_mask"):
            mask = tensors.get(mask_key)
            if mask is not None and mask.ndim >= 2:
                new_mask = torch.zeros((*mask.shape[:-1], mask_target), dtype=mask.dtype, device=mask.device)
                new_mask[..., :valid_mask_frames] = 1
                tensors[mask_key] = new_mask
        if current == required:
            return
        if current > required:
            tensors["input_features"] = features[..., :required].contiguous()
            return
        pad = required - current
        tensors["input_features"] = torch.nn.functional.pad(features, (0, pad))

    def _call_encoder(self, inputs: dict[str, torch.Tensor]) -> Any:
        signature = None
        try:
            signature = inspect.signature(self.encoder.forward)
        except Exception:
            pass
        accepts = set(signature.parameters) if signature is not None else set()
        base = dict(inputs)
        # HF audio encoder-only calls here use fixed pad/trimmed feature tensors.
        # Passing processor 2-D masks breaks several batched Whisper-style encoders.
        base.pop("attention_mask", None)
        base.pop("feature_attention_mask", None)
        for key in list(base):
            if accepts and key not in accepts and key not in {"input_features", "input_values"}:
                base.pop(key, None)
        for kwargs in (
            {**base, "output_hidden_states": True, "return_dict": True},
            {k: v for k, v in {**base, "output_hidden_states": True}.items() if not accepts or k in accepts},
            {"input_features": inputs.get("input_features"), "output_hidden_states": True, "return_dict": True},
            {"input_values": inputs.get("input_values"), "output_hidden_states": True, "return_dict": True},
        ):
            kwargs = {key: value for key, value in kwargs.items() if value is not None}
            try:
                return self.encoder(**kwargs)
            except TypeError:
                continue
        feature = inputs.get("input_features", inputs.get("input_values"))
        if feature is None:
            raise RuntimeError(f"No input_features/input_values in {list(inputs)}")
        return self.encoder(feature, output_hidden_states=True, return_dict=True)

    def encode(self, waveform: torch.Tensor, sample_rate: int, *, to_cpu: bool = True) -> EncoderOutput:
        inputs = self._feature_inputs(waveform, sample_rate)
        with torch.inference_mode():
            output = self._call_encoder(inputs)
        hidden = getattr(output, "hidden_states", None)
        if hidden is None and isinstance(output, (list, tuple)):
            hidden = output[-1] if output and isinstance(output[-1], (list, tuple)) else None
        if hidden is None:
            hidden = getattr(output, "last_hidden_state", None)
        sequence = tensor_to_sequence(hidden, to_cpu=to_cpu).to(torch.float16)
        return EncoderOutput(
            sequence=sequence,
            layer_names=[f"layer_{idx}" for idx in range(sequence.shape[0])],
            sample_rate=self.target_sample_rate,
            adapter_note=self.note,
        )

    def encode_batch(
        self,
        waveforms: list[torch.Tensor],
        sample_rates: list[int],
        *,
        to_cpu: bool = True,
    ) -> list[EncoderOutput]:
        inputs = self._feature_inputs_batch(waveforms, sample_rates)
        with torch.inference_mode():
            output = self._call_encoder(inputs)
        hidden = getattr(output, "hidden_states", None)
        if hidden is None and isinstance(output, (list, tuple)):
            hidden = output[-1] if output and isinstance(output[-1], (list, tuple)) else None
        if hidden is None:
            hidden = getattr(output, "last_hidden_state", None)
        batch_sequence = tensor_to_batch_sequence(hidden, to_cpu=to_cpu).to(torch.float16)
        layer_names = [f"layer_{idx}" for idx in range(batch_sequence.shape[1])]
        return [
            EncoderOutput(
                sequence=batch_sequence[index],
                layer_names=layer_names,
                sample_rate=self.target_sample_rate,
                adapter_note=f"{self.note}_batched",
            )
            for index in range(batch_sequence.shape[0])
        ]


class Qwen2AudioAdapter(HFWhisperStyleAdapter):
    model_class_name = "Qwen2AudioForConditionalGeneration"
    processor_class_name = "Qwen2AudioProcessor"
    note = "qwen2_audio_encoder_hidden_states"


class AudioFlamingo3Adapter(HFWhisperStyleAdapter):
    note = "audio_flamingo_3_audio_tower_hidden_states"

    def __init__(self, spec: ModelSpec, voxprofile_root: Path, device: str = "cuda:0") -> None:
        BaseAdapter.__init__(self, spec, voxprofile_root, device=device)
        from safetensors.torch import load_file
        from transformers import WhisperConfig, WhisperFeatureExtractor
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        raw_config = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
        audio_config = raw_config["audio_config"]
        whisper_config = WhisperConfig(
            num_mel_bins=int(audio_config.get("num_mel_bins", 128)),
            d_model=int(audio_config.get("hidden_size", 1280)),
            encoder_layers=int(audio_config.get("num_hidden_layers", 32)),
            encoder_attention_heads=int(audio_config.get("num_attention_heads", 20)),
            encoder_ffn_dim=int(audio_config.get("intermediate_size", 5120)),
            max_source_positions=int(audio_config.get("max_source_positions", 1500)),
            activation_function=str(audio_config.get("activation_function", "gelu")),
            dropout=float(audio_config.get("dropout", 0.0)),
            attention_dropout=float(audio_config.get("attention_dropout", 0.0)),
            activation_dropout=float(audio_config.get("activation_dropout", 0.0)),
            scale_embedding=bool(audio_config.get("scale_embedding", False)),
        )
        dtype = parse_dtype(str((spec.extra or {}).get("torch_dtype", raw_config.get("dtype", "auto"))))
        self.encoder = WhisperEncoder(whisper_config)
        index = json.loads((self.model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        audio_files = sorted({filename for key, filename in index["weight_map"].items() if key.startswith("audio_tower.")})
        state: dict[str, torch.Tensor] = {}
        for filename in audio_files:
            shard = load_file(str(self.model_path / filename), device="cpu")
            for key, value in shard.items():
                if key.startswith("audio_tower."):
                    state[key.removeprefix("audio_tower.")] = value
        load_result = self.encoder.load_state_dict(state, strict=False)
        missing = [key for key in load_result.missing_keys if not key.startswith("proj_out")]
        if missing or load_result.unexpected_keys:
            raise RuntimeError(
                "Audio-Flamingo-3 audio_tower checkpoint mismatch: "
                f"missing={missing[:10]} unexpected={load_result.unexpected_keys[:10]}"
            )
        self.encoder.to(device=torch.device(device if torch.cuda.is_available() else "cpu"), dtype=dtype)
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

        processor_config = json.loads((self.model_path / "processor_config.json").read_text(encoding="utf-8"))
        feature_config = dict(processor_config.get("feature_extractor", {}))
        feature_config.pop("processor_class", None)
        self.processor = SimpleNamespace(feature_extractor=WhisperFeatureExtractor(**feature_config))
        self.model = SimpleNamespace(config=SimpleNamespace(audio_config=audio_config))
        self._target_sample_rate = int(feature_config.get("sampling_rate", 16000))


class Qwen3OmniAdapter(BaseAdapter):
    def __init__(self, spec: ModelSpec, voxprofile_root: Path, device: str = "cuda:0") -> None:
        super().__init__(spec, voxprofile_root, device=device)
        from safetensors.torch import load_file
        from transformers import Qwen3OmniMoeProcessor
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

        raw_config = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
        audio_config = Qwen3OmniMoeAudioEncoderConfig(**raw_config["thinker_config"]["audio_config"])
        audio_config._attn_implementation = str((spec.extra or {}).get("attn_implementation", "sdpa"))
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(
            str(self.model_path),
            trust_remote_code=bool((spec.extra or {}).get("trust_remote_code", False)),
        )
        self.encoder = Qwen3OmniMoeAudioEncoder(audio_config)
        index = json.loads((self.model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        audio_files = sorted(
            {filename for key, filename in index["weight_map"].items() if key.startswith("thinker.audio_tower.")}
        )
        state: dict[str, torch.Tensor] = {}
        for filename in audio_files:
            shard = load_file(str(self.model_path / filename), device="cpu")
            for key, value in shard.items():
                if key.startswith("thinker.audio_tower."):
                    state[key.removeprefix("thinker.audio_tower.")] = value
        load_result = self.encoder.load_state_dict(state, strict=False)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise RuntimeError(
                "Qwen3 audio_tower checkpoint mismatch: "
                f"missing={load_result.missing_keys[:10]} unexpected={load_result.unexpected_keys[:10]}"
            )
        self.encoder.eval().to(self.device, dtype=parse_dtype(str((spec.extra or {}).get("torch_dtype", "auto"))))
        self._target_sample_rate = int(getattr(getattr(self.processor, "feature_extractor", None), "sampling_rate", 16000))

    @property
    def target_sample_rate(self) -> int:
        return int(self._target_sample_rate)

    def encode(self, waveform: torch.Tensor, sample_rate: int, *, to_cpu: bool = True) -> EncoderOutput:
        wav = mono_resample(waveform, sample_rate, self.target_sample_rate).cpu().numpy()
        inputs = dict(
            self.processor(
                text=[""],
                audio=[wav],
                sampling_rate=self.target_sample_rate,
                return_tensors="pt",
                padding=True,
            )
        )
        if "input_features" not in inputs:
            raise RuntimeError(f"Qwen3 processor did not return input_features; keys={list(inputs)}")
        features = inputs["input_features"]
        mask = inputs.get("feature_attention_mask", inputs.get("attention_mask"))
        if mask is None:
            feature_lens = torch.tensor([features.shape[-1]], dtype=torch.long)
            tower_input = features[0]
        else:
            bool_mask = mask.bool()
            feature_lens = bool_mask.sum(dim=1).to(dtype=torch.long)
            tower_input = features.permute(0, 2, 1)[bool_mask].permute(1, 0)
        dtype = next(self.encoder.parameters()).dtype
        tower_input = tower_input.to(device=self.device, dtype=dtype)
        feature_lens = feature_lens.to(device=self.device)
        captured: list[torch.Tensor] = []
        handles = []
        for layer in self.encoder.layers:
            handles.append(
                layer.register_forward_hook(
                    lambda _module, _args, output: captured.append(maybe_cpu(output[0], to_cpu))
                )
            )
        try:
            with torch.inference_mode():
                _output = self.encoder(tower_input, feature_lens=feature_lens)
        finally:
            for handle in handles:
                handle.remove()
        if not captured:
            raise RuntimeError("Qwen3 audio_tower hooks captured no layer states")
        min_frames = min(int(state.shape[0]) for state in captured)
        sequence = torch.stack([state[:min_frames, :] for state in captured], dim=0).to(torch.float16)
        return EncoderOutput(
            sequence=sequence,
            layer_names=[f"layer_{idx}" for idx in range(sequence.shape[0])],
            sample_rate=self.target_sample_rate,
            adapter_note="qwen3_omni_audio_tower_per_layer_hooks",
        )

    def encode_batch(
        self,
        waveforms: list[torch.Tensor],
        sample_rates: list[int],
        *,
        to_cpu: bool = True,
    ) -> list[EncoderOutput]:
        # OPT#1: the Qwen3-Omni audio tower natively consumes a PACKED varlen batch
        # (flattened valid mel frames + per-item feature_lens) and processes items as
        # independent blocks via cu_seqlens (block-diagonal attention; conv + positional
        # embeddings are chunk-local and respect item boundaries). So a batch is ONE
        # forward over all items' valid frames, split per item by the encoder's OUTPUT
        # lengths. Set ENCODER_PROBE_FORCE_SERIAL_ENCODE=1 to fall back to the serial path.
        if os.environ.get("ENCODER_PROBE_FORCE_SERIAL_ENCODE") == "1":
            return super().encode_batch(waveforms, sample_rates, to_cpu=to_cpu)
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            _get_feat_extract_output_lengths,
        )

        wavs = [
            mono_resample(waveform, sample_rate, self.target_sample_rate).cpu().numpy()
            for waveform, sample_rate in zip(waveforms, sample_rates)
        ]
        inputs = dict(
            self.processor(
                text=[""] * len(wavs),
                audio=wavs,
                sampling_rate=self.target_sample_rate,
                return_tensors="pt",
                padding=True,
            )
        )
        if "input_features" not in inputs:
            raise RuntimeError(f"Qwen3 processor did not return input_features; keys={list(inputs)}")
        features = inputs["input_features"]
        if features.ndim == 2:
            features = features.unsqueeze(0)
        mask = inputs.get("feature_attention_mask", inputs.get("attention_mask"))
        if mask is None:
            feature_lens = torch.full((features.shape[0],), int(features.shape[-1]), dtype=torch.long)
            # [B, n_mels, T] -> [n_mels, B, T] -> [n_mels, B*T] (item-major packing)
            tower_input = features.permute(1, 0, 2).reshape(int(features.shape[1]), -1)
        else:
            bool_mask = mask.bool()
            feature_lens = bool_mask.sum(dim=1).to(dtype=torch.long)
            # pack valid frames item-major: [B, n_mels, T] -> [B, T, n_mels] -> [Σlen, n_mels] -> [n_mels, Σlen]
            tower_input = features.permute(0, 2, 1)[bool_mask].permute(1, 0)
        dtype = next(self.encoder.parameters()).dtype
        tower_input = tower_input.to(device=self.device, dtype=dtype)
        feature_lens = feature_lens.to(device=self.device)
        out_lens = _get_feat_extract_output_lengths(feature_lens).to(device="cpu", dtype=torch.long).tolist()
        total = int(sum(out_lens))
        # The single-utterance forward attends over each utterance's frames split into the
        # encoder's internal `cu_seqlens` windows (window_aftercnn-sized chunks). cu_seqlens
        # is computed identically per item whether the item is encoded alone or packed in a
        # batch, and its windows never cross item boundaries. So a block-diagonal additive
        # mask built from the *actual* cu_seqlens reproduces, per item, exactly what the
        # serial path does — both the intra-item windowing and the cross-item blocking.
        # We read cu_seqlens from the encoder layer's own positional arg (so we never have
        # to re-derive window_aftercnn) and inject the mask into every layer via a pre-hook.
        mask_state: dict[str, torch.Tensor] = {}

        def _inject_mask(_module, args, kwargs):
            if "mask" not in mask_state:
                cu = args[1].detach().to(device="cpu", dtype=torch.long).tolist()
                built = torch.full((total, total), float("-inf"), device=self.device, dtype=dtype)
                for window_idx in range(len(cu) - 1):
                    start, end = int(cu[window_idx]), int(cu[window_idx + 1])
                    if end > start:
                        built[start:end, start:end] = 0.0
                mask_state["mask"] = built.unsqueeze(0).unsqueeze(0)  # [1, 1, S, S]
            kwargs["attention_mask"] = mask_state["mask"]
            return args, kwargs

        captured: list[torch.Tensor] = []
        handles = []
        for layer in self.encoder.layers:
            handles.append(layer.register_forward_pre_hook(_inject_mask, with_kwargs=True))
            handles.append(
                layer.register_forward_hook(
                    lambda _module, _args, output: captured.append(maybe_cpu(output[0], to_cpu))
                )
            )
        # Force the mem-efficient SDPA backend: it supports our additive block-diagonal
        # mask AND accumulates softmax in fp32 (like the no-mask flash path the serial
        # encode() uses). The MATH fallback would accumulate in bf16 and diverge badly on
        # longer (multi-frame) utterances. Fall back gracefully if it is unavailable.
        from torch.nn.attention import SDPBackend, sdpa_kernel

        try:
            with torch.inference_mode(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                _output = self.encoder(tower_input, feature_lens=feature_lens)
        except RuntimeError:
            with torch.inference_mode():
                _output = self.encoder(tower_input, feature_lens=feature_lens)
        finally:
            for handle in handles:
                handle.remove()
        if not captured:
            raise RuntimeError("Qwen3 audio_tower hooks captured no layer states")
        if total != int(captured[0].shape[0]):
            raise RuntimeError(
                "Qwen3 batched output-length mismatch: "
                f"sum(out_lens)={total} != encoder_output_frames={int(captured[0].shape[0])}"
            )
        per_layer_splits = [torch.split(layer_out, out_lens, dim=0) for layer_out in captured]
        num_layers = len(captured)
        results: list[EncoderOutput] = []
        for index in range(len(out_lens)):
            sequence = torch.stack(
                [per_layer_splits[layer_idx][index] for layer_idx in range(num_layers)], dim=0
            ).to(torch.float16)
            results.append(
                EncoderOutput(
                    sequence=sequence,
                    layer_names=[f"layer_{idx}" for idx in range(sequence.shape[0])],
                    sample_rate=self.target_sample_rate,
                    adapter_note="qwen3_omni_audio_tower_per_layer_hooks_batched",
                )
            )
        return results


class MiMoAudioAdapter(BaseAdapter):
    def __init__(self, spec: ModelSpec, voxprofile_root: Path, device: str = "cuda:0") -> None:
        super().__init__(spec, voxprofile_root, device=device)
        external_repo = resolve_optional_path(spec.external_repo, voxprofile_root)
        tokenizer_path = resolve_optional_path(spec.tokenizer_path, voxprofile_root)
        if external_repo is None or tokenizer_path is None:
            raise RuntimeError("MiMo adapter requires external_repo and tokenizer_path")
        import src as project_src

        external_src = str((external_repo / "src").resolve())
        if external_src not in project_src.__path__:
            project_src.__path__.append(external_src)
        from src.mimo_audio_tokenizer import MiMoAudioTokenizer
        from torchaudio.transforms import MelSpectrogram

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tokenizer = MiMoAudioTokenizer.from_pretrained(str(tokenizer_path))
        self.tokenizer.eval().bfloat16().to(self.device)
        cfg = self.tokenizer.config
        self.mel_transform = MelSpectrogram(
            sample_rate=cfg.sampling_rate,
            n_fft=cfg.nfft,
            hop_length=cfg.hop_length,
            win_length=cfg.window_size,
            f_min=cfg.fmin,
            f_max=cfg.fmax,
            n_mels=cfg.n_mels,
            power=1.0,
            center=True,
        ).to(self.device)
        self._target_sample_rate = int(cfg.sampling_rate)

    @property
    def target_sample_rate(self) -> int:
        return int(self._target_sample_rate)

    def encode(self, waveform: torch.Tensor, sample_rate: int, *, to_cpu: bool = True) -> EncoderOutput:
        wav = mono_resample(waveform, sample_rate, self.target_sample_rate).to(self.device)
        with torch.inference_mode():
            spec = self.mel_transform(wav[None, :])
            mel = torch.log(torch.clip(spec, min=1e-7)).squeeze().transpose(0, 1)
            input_len = torch.tensor([mel.shape[0]], device=self.device)
            hidden, _packed, output_len, _codes = self.tokenizer.encode(
                mel.to(self.device, dtype=torch.bfloat16),
                input_len,
                use_quantizer=False,
            )
            valid = int(output_len[0].item()) if torch.is_tensor(output_len) else int(output_len[0])
            hidden = maybe_cpu(hidden[0, :valid, :], to_cpu).to(torch.float16)
        return EncoderOutput(
            sequence=hidden.unsqueeze(0),
            layer_names=["continuous_pre_quantization"],
            sample_rate=self.target_sample_rate,
            adapter_note="mimo_audio_tokenizer_encoder_pre_quantization",
        )


class KimiAudioAdapter(BaseAdapter):
    def __init__(self, spec: ModelSpec, voxprofile_root: Path, device: str = "cuda:0") -> None:
        super().__init__(spec, voxprofile_root, device=device)
        external_repo = resolve_optional_path(spec.external_repo, voxprofile_root)
        if external_repo is None:
            raise RuntimeError("Kimi adapter requires external_repo")
        if str(external_repo) not in sys.path:
            sys.path.insert(0, str(external_repo))
        glm4_path = voxprofile_root / "models" / "hf" / "THUDM" / "glm-4-voice-tokenizer"
        if glm4_path.exists():
            os.environ.setdefault("KIMI_GLM4_TOKENIZER_PATH", str(glm4_path))
        from benchmark.eval.kimi_audio_standalone_ab_test import ensure_loguru_stub, patch_kimi_audio_io

        ensure_loguru_stub()
        patch_kimi_audio_io()
        from kimia_infer.api.prompt_manager import KimiAPromptManager

        config = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
        self.prompt_manager = KimiAPromptManager(
            model_path=str(self.model_path),
            kimia_token_offset=int(config["kimia_token_offset"]),
            kimia_text_audiodelaytokens=int(config["kimia_mimo_audiodelaytokens"]),
        )
        self._target_sample_rate = 16000

    @property
    def target_sample_rate(self) -> int:
        return int(self._target_sample_rate)

    def encode(self, waveform: torch.Tensor, sample_rate: int, *, to_cpu: bool = True) -> EncoderOutput:
        wav = mono_resample(waveform, sample_rate, self.target_sample_rate).unsqueeze(0)
        with torch.inference_mode():
            features = self.prompt_manager.extract_whisper_feat(wav)
        if features.ndim != 3:
            raise RuntimeError(f"Kimi continuous feature shape should be [B,T,D], got {tuple(features.shape)}")
        return EncoderOutput(
            sequence=maybe_cpu(features[0], to_cpu).to(torch.float16).unsqueeze(0),
            layer_names=["continuous_whisper_feature_pre_llm"],
            sample_rate=self.target_sample_rate,
            adapter_note="kimi_audio_whisper_continuous_feature_before_audio_tokens",
        )


class SalmonnAdapter(BaseAdapter):
    def __init__(self, spec: ModelSpec, voxprofile_root: Path, device: str = "cuda:0") -> None:
        super().__init__(spec, voxprofile_root, device=device)
        extra = spec.extra or {}
        for key in ("whisper_path", "beats_path", "vicuna_path"):
            if key not in extra:
                raise RuntimeError(f"SALMONN adapter missing {key}")
        whisper_path = resolve_optional_path(str(extra["whisper_path"]), voxprofile_root)
        if whisper_path is None:
            raise RuntimeError("SALMONN adapter missing whisper_path")
        from transformers import WhisperFeatureExtractor, WhisperModel

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(str(whisper_path))
        self.encoder = WhisperModel.from_pretrained(str(whisper_path)).encoder
        self.encoder.to(self.device)
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.model = SimpleNamespace(speech_encoder=self.encoder, feature_extractor=self.feature_extractor)
        self._target_sample_rate = int(getattr(self.feature_extractor, "sampling_rate", 16000))

    @property
    def target_sample_rate(self) -> int:
        return int(self._target_sample_rate)

    def encode(self, waveform: torch.Tensor, sample_rate: int, *, to_cpu: bool = True) -> EncoderOutput:
        wav = mono_resample(waveform, sample_rate, self.target_sample_rate).cpu().numpy()
        inputs = self.feature_extractor([wav], sampling_rate=self.target_sample_rate, return_tensors="pt", padding=True)
        features = inputs["input_features"]
        required = int(getattr(self.encoder.config, "max_source_positions", 1500)) * 2
        current = int(features.shape[-1])
        if current < required:
            features = torch.nn.functional.pad(features, (0, required - current))
        elif current > required:
            features = features[..., :required].contiguous()
        features = features.to(self.device)
        dtype = next(self.encoder.parameters()).dtype
        features = features.to(dtype=dtype)
        with torch.inference_mode():
            output = self.encoder(features, output_hidden_states=True, return_dict=True)
        hidden = getattr(output, "hidden_states", None) or getattr(output, "last_hidden_state", None)
        sequence = tensor_to_sequence(hidden, to_cpu=to_cpu).to(torch.float16)
        return EncoderOutput(
            sequence=sequence,
            layer_names=[f"layer_{idx}" for idx in range(sequence.shape[0])],
            sample_rate=self.target_sample_rate,
            adapter_note="salmonn_whisper_speech_encoder_hidden_states",
        )


def build_adapter(spec: ModelSpec, voxprofile_root: Path, device: str = "cuda:0") -> BaseAdapter:
    if spec.adapter == "qwen2_audio":
        return Qwen2AudioAdapter(spec, voxprofile_root, device=device)
    if spec.adapter == "audio_flamingo_3":
        return AudioFlamingo3Adapter(spec, voxprofile_root, device=device)
    if spec.adapter == "mimo_audio":
        return MiMoAudioAdapter(spec, voxprofile_root, device=device)
    if spec.adapter == "kimi_audio":
        return KimiAudioAdapter(spec, voxprofile_root, device=device)
    if spec.adapter == "qwen3_omni":
        return Qwen3OmniAdapter(spec, voxprofile_root, device=device)
    if spec.adapter == "salmonn":
        return SalmonnAdapter(spec, voxprofile_root, device=device)
    raise ValueError(f"Unsupported adapter={spec.adapter}")
