"""Silent compatibility facade for ``examples/voxceleb/v1/local/e4/asr_shard.py``."""
from __future__ import annotations

from pathlib import Path
import runpy


if __name__ == "__main__":
    target = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "voxceleb"
        / "v1"
        / "local"
        / "e4"
        / "asr_shard.py"
    )
    runpy.run_path(str(target), run_name="__main__")
