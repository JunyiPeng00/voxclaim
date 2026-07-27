#!/usr/bin/env python3
"""Report which candidate packages are NOT already importable in the container.

Run this INSIDE the singularity container (after `source env.sh`). Whatever it
lists as MISSING is what belongs in requirements-extra.txt — keeping the local
`.deps/reasoner` overlay to *extras only*.

    python3 scripts/check_missing.py
"""
from __future__ import annotations

import importlib
import sys

# (import_name, pip_name) candidates the reasoner is likely to need.
# import_name may differ from the pip distribution name.
CANDIDATES: list[tuple[str, str]] = [
    ("torch", "torch"),                 # expected present (container)
    ("torchaudio", "torchaudio"),       # expected present (container)
    ("numpy", "numpy"),                 # expected present
    ("scipy", "scipy"),
    ("yaml", "pyyaml"),
    ("transformers", "transformers"),
    ("peft", "peft"),
    ("safetensors", "safetensors"),
    ("soundfile", "soundfile"),
    ("librosa", "librosa"),
    ("lmdb", "lmdb"),
    ("sklearn", "scikit-learn"),        # calibration (logistic / PAV)
    ("parselmouth", "praat-parselmouth"),  # F0-dynamics probe (T2)
    ("pyworld", "pyworld"),             # optional F0 alt
]


def main() -> int:
    present, missing = [], []
    for import_name, pip_name in CANDIDATES:
        try:
            importlib.import_module(import_name)
            present.append((import_name, pip_name))
        except Exception:
            missing.append((import_name, pip_name))

    print(f"# python: {sys.version.split()[0]}  exe: {sys.executable}")
    print(f"# PRESENT in container ({len(present)}):")
    for import_name, pip_name in present:
        print(f"#   {import_name:18s} ({pip_name})")
    print(f"\n# MISSING -> add these to requirements-extra.txt ({len(missing)}):")
    for _import_name, pip_name in missing:
        print(pip_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
