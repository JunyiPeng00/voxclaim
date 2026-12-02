"""Layer-2 WeSpeaker-style model, head, checkpoint, and causal-intervention layer (lazy torch imports).

Uses PEP-562 module-level `__getattr__` so importing `spkreasoner.models` succeeds even in
CPU-only environments where optional `torch` is not installed.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "DecoderHookController": ("spkreasoner.encoder_probe.causal_probe", "DecoderHookController"),
    "LEACEEraser": ("spkreasoner.encoder_probe.causal_probe", "LEACEEraser"),
    "MinimalPairPatchSpec": ("spkreasoner.encoder_probe.causal_probe", "MinimalPairPatchSpec"),
    "build_minimal_pair_patch_spec": ("spkreasoner.encoder_probe.causal_probe", "build_minimal_pair_patch_spec"),
    "control_task_selectivity": ("spkreasoner.encoder_probe.causal_probe", "control_task_selectivity"),
    "evaluate_leace_out_of_sample": ("spkreasoner.encoder_probe.causal_probe", "evaluate_leace_out_of_sample"),
    "fit_leace_eraser": ("spkreasoner.encoder_probe.causal_probe", "fit_leace_eraser"),
    "fit_random_subspace_eraser": ("spkreasoner.encoder_probe.causal_probe", "fit_random_subspace_eraser"),
    "nonlinear_residual_probe": ("spkreasoner.encoder_probe.causal_probe", "nonlinear_residual_probe"),
    "online_codelength_mdl": ("spkreasoner.encoder_probe.causal_probe", "online_codelength_mdl"),
    "average_state_dicts": ("spkreasoner.encoder_probe.checkpoints", "average_state_dicts"),
    "load_checkpoint_safe": ("spkreasoner.encoder_probe.checkpoints", "load_checkpoint_safe"),
    "save_checkpoint_atomic": ("spkreasoner.encoder_probe.checkpoints", "save_checkpoint_atomic"),
    "SVHead": ("spkreasoner.encoder_probe.heads", "SVHead"),
    "build_online_optimizer": ("spkreasoner.encoder_probe.heads", "build_online_optimizer"),
    "collate_sequences": ("spkreasoner.encoder_probe.heads", "collate_sequences"),
    "pool_mhfa": ("spkreasoner.encoder_probe.heads", "pool_mhfa"),
    "scheduled_aam_margin": ("spkreasoner.encoder_probe.heads", "scheduled_aam_margin"),
    "set_aam_margin": ("spkreasoner.encoder_probe.heads", "set_aam_margin"),
    "build_adapter": ("spkreasoner.encoder_probe.adapters", "build_adapter"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
