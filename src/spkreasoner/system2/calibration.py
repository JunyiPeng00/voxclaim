"""Backward-compatible re-export of canonical Layer-0 calibration primitives."""
from __future__ import annotations

from spkreasoner.core.calibration import (
    CalibrationBundle,
    LogisticHead,
    fit_bundle,
    fit_logistic_head,
)

__all__ = [
    "CalibrationBundle",
    "LogisticHead",
    "fit_bundle",
    "fit_logistic_head",
]
