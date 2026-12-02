# VoxCeleb1-O ICASSP v1 (VoxClaim) Decoupled Recipe (WeSpeaker-Style)

WeSpeaker-style multi-stage recipe reproducing and auditing the frozen **ICASSP v1 VoxClaim** experiments on top of the decoupled shared library (`spkreasoner.{core,utils,dataset,features,models,eval,system2,encoder_probe,bin}`).

> Note: `examples/voxceleb/v1/` is retained untouched as the legacy contract-pinned scaffold. This recipe (`v1_icassp/`) is the full decoupled WeSpeaker driver sharing the exact same library core as `examples/voxceleb/v2/` (CSL 2.0).

## Quick Start

```bash
# Dry-run inspection of all 5 stages
bash examples/voxceleb/v1_icassp/run.sh --stage 0 --stop-stage 4 --dry-run true

# Live read-only parity audit against frozen outputs/
bash examples/voxceleb/v1_icassp/run.sh --stage 1 --stop-stage 3 --frozen-outputs /scratch/project_465002316/junyi/spkreasoner/outputs
```
