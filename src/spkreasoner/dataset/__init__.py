"""WeSpeaker-style dataset and corpus loading layer for spkreasoner."""
from __future__ import annotations

from spkreasoner.core.corpus import (
    AudioManifestResolver,
    TrialSpec,
    UtteranceRecord,
    load_kaldi_trials,
    load_utterance_manifest,
)

__all__ = [
    "AudioManifestResolver",
    "TrialSpec",
    "UtteranceRecord",
    "load_kaldi_trials",
    "load_utterance_manifest",
]
