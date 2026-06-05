from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_paths(config_path: Path | str) -> dict[str, Any]:
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"paths config must be a YAML mapping: {path}")
    root = str(raw.get("voxprofile_root", ""))
    resolved: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, str):
            value = value.replace("${voxprofile_root}", root)
            if key not in {"voxprofile_root", "local_outputs"}:
                resolved[key] = Path(value)
            else:
                resolved[key] = value
        else:
            resolved[key] = value
    return resolved

