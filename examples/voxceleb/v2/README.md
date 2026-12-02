# VoxCeleb1-O CSL 2.0 Recipe (WeSpeaker-Style)

Multi-stage experiment recipe modeled after WeSpeaker (`examples/<corpus>/<version>/`).

## Quick Start (Dry-Run Inspection)

```bash
bash examples/voxceleb/v2/run.sh --stage 0 --stop-stage 5 --dry-run true
```

## Stage Map

| Stage | Description | CLI Entrypoint |
|---|---|---|
| 0 | Container & dependency diagnostic | `tools/check_missing.py` |
| 1 | ICASSP→CSL errata (exact interpolated EER, PAV `C_llr`) | `spkreasoner.bin.run_errata` |
| 2 | Pillar 1 operational verbalizability gap (dual-endpoint speaker-disjoint CV) | `spkreasoner.bin.eval_pillar1` |
| 3 | Pillar 2 positivity-aware orthogonal interventions | `spkreasoner.bin.eval_interventions` |
| 4 | Pillar 3 out-of-sample LEACE + random control + Online MDL | `spkreasoner.bin.eval_causal_probe` |
| 5 | Stratified randomized Over-Reliance RCT export & scoring | `spkreasoner.bin.eval_over_reliance` |

## Directory Structure

- `conf/csl2_vox1o.yaml`: Declarative experiment hyperparameters.
- `local/parse_options.sh`: Standard WeSpeaker/Kaldi `--key value` CLI parser.
- `run.sh`: Stage-controlled recipe driver (`--stage`, `--stop-stage`, `--dry-run`).
