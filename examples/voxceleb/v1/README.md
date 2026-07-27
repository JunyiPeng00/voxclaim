# VoxCeleb v1 recipe scaffold

This directory is the canonical scaffold for the VoxCeleb v1 recipe. It does
not move or migrate any existing workflow file.

Inspect the registered commands without executing them:

```bash
examples/voxceleb/v1/run.sh --dry-run --stage 0 --stop-stage 0
```

The runner accepts `--stage <integer>`, `--stop-stage <integer>`, `--dry-run`,
`--config-root <absolute-path>`, `--output-root <absolute-path>`, and
`-h|--help`. Stage ranges are inclusive. Stage 0 is the current legacy
environment diagnostic and its exact command is:

```text
python <REPO_ROOT>/scripts/check_missing.py
```

By default, the configuration root is `<REPO_ROOT>/configs` and the output
root is `<REPO_ROOT>/outputs`. The runner derives repository and recipe roots
from its own location, so dry-run output is independent of the caller's
working directory. The current `configs/paths.yaml` remains the sole editable
path authority.

The `conf/`, `local/`, and `slurm/` directories are reserved empty namespaces.
Real experiments and scheduler submission are outside this scaffold gate.
