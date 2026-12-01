from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_paths(config_path: Path | str, *, require_exists: bool = False) -> dict[str, Any]:
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"paths config must be a YAML mapping: {path}")
    root_raw = str(raw.get("voxprofile_root", ""))
    root = os.path.expandvars(root_raw)
    resolved: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, str):
            expanded = os.path.expandvars(value.replace("${voxprofile_root}", root))
            if key not in {"voxprofile_root", "local_outputs"}:
                resolved[key] = Path(expanded)
            else:
                resolved[key] = expanded
        else:
            resolved[key] = value
    if require_exists:
        missing = [
            f"{key}={val}"
            for key, val in resolved.items()
            if isinstance(val, Path) and not val.exists()
        ]
        if missing:
            raise FileNotFoundError(f"missing configured paths in {path}: {missing}")
    return resolved
