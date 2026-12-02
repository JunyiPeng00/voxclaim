"""WeSpeaker-style model, head, checkpoint, and causal-intervention hook layer for spkreasoner."""
from __future__ import annotations

from typing import Any

from spkreasoner.encoder_probe.causal_probe import (
    DecoderHookController,
    LEACEEraser,
    MinimalPairPatchSpec,
    build_minimal_pair_patch_spec,
    control_task_selectivity,
    evaluate_leace_out_of_sample,
    fit_leace_eraser,
    fit_random_subspace_eraser,
    nonlinear_residual_probe,
    online_codelength_mdl,
)
from spkreasoner.encoder_probe.checkpoints import (
    average_state_dicts,
    load_checkpoint_safe,
    save_checkpoint_atomic,
)
from spkreasoner.encoder_probe.heads import (
    SVHead,
    build_online_optimizer,
    collate_sequences,
    pool_mhfa,
    scheduled_aam_margin,
    set_aam_margin,
)


def build_adapter(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper around `spkreasoner.encoder_probe.adapters.build_adapter`."""
    from spkreasoner.encoder_probe.adapters import build_adapter as _build_adapter

    return _build_adapter(*args, **kwargs)


__all__ = [
    "DecoderHookController",
    "LEACEEraser",
    "MinimalPairPatchSpec",
    "SVHead",
    "average_state_dicts",
    "build_adapter",
    "build_minimal_pair_patch_spec",
    "build_online_optimizer",
    "collate_sequences",
    "control_task_selectivity",
    "evaluate_leace_out_of_sample",
    "fit_leace_eraser",
    "fit_random_subspace_eraser",
    "load_checkpoint_safe",
    "nonlinear_residual_probe",
    "online_codelength_mdl",
    "pool_mhfa",
    "save_checkpoint_atomic",
    "scheduled_aam_margin",
    "set_aam_margin",
]
