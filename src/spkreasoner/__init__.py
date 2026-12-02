"""spkreasoner — standalone interpretable speaker reasoner (WeSpeaker-aligned package layout).

Top-level namespaces follow WeSpeaker conventions:
- ``spkreasoner.bin``     — unified CLI entrypoints for recipes & SLURM pipelines
- ``spkreasoner.dataset`` — corpus manifests, Kaldi trials, anti-aliased audio loading
- ``spkreasoner.models``  — encoder adapters, MHFA/pooling heads, checkpoints, causal hooks
- ``spkreasoner.utils``   — atomic I/O, paths, calibration, score normalization, metrics
- ``spkreasoner.core``    — pure mathematical & forensic primitives
- ``spkreasoner.system2`` — System-2 verification, Pillar 1/2 engines, Over-Reliance RCT
- ``spkreasoner.encoder_probe`` — per-layer probing, training, and causal LEACE/MDL analysis
"""

__version__ = "0.2.0"
