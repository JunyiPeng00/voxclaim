#!/usr/bin/env python3
"""Silent compatibility facade for ``tools/check_missing.py``."""
from __future__ import annotations

from pathlib import Path
import runpy

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "tools" / "check_missing.py"
    runpy.run_path(str(target), run_name="__main__")
