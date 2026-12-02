from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Iterable


def _unique_tmp_path(out: Path) -> Path:
    return out.parent / f".{out.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"


def iter_jsonl(path: Path | str) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_json(path: Path | str, payload: Any, *, allow_nan: bool = False) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(out)
    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=allow_nan) + "\n",
            encoding="utf-8",
        )
        tmp.replace(out)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]], *, allow_nan: bool = False) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(out)
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=allow_nan) + "\n")
        tmp.replace(out)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_torch_save(path: Path | str, payload: Any) -> None:
    import torch

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(out)
    try:
        torch.save(payload, tmp)
        tmp.replace(out)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def safe_torch_load(
    path: Path | str,
    *,
    map_location: Any = "cpu",
    weights_only: bool = True,
) -> Any:
    import torch

    return torch.load(Path(path), map_location=map_location, weights_only=weights_only)
