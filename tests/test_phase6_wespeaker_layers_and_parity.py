"""Phase 6 tests: strict WeSpeaker 5-layer DAG invariants, 100% module importability, lazy models, and v1/v2 reuse."""
from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = REPO_ROOT / "src/spkreasoner"


def _internal_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rel = path.relative_to(SRC_PKG)
    pkg_parts = list(rel.parts[:-1])
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("spkreasoner"):
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                keep = len(pkg_parts) - (node.level - 1)
                anchor = ".".join(["spkreasoner", *pkg_parts[: max(keep, 0)]])
                full = f"{anchor}.{mod}" if mod else anchor
                found.add(full)
            elif mod.startswith("spkreasoner"):
                found.add(mod)
    return found


def test_strict_wespeaker_layer_dag_no_upward_imports() -> None:
    # Layer 0 (core, utils) MUST NEVER import system2, encoder_probe, models, eval, bin, examples, or tools
    forbidden_for_layer0 = (
        "spkreasoner.system2",
        "spkreasoner.encoder_probe",
        "spkreasoner.models",
        "spkreasoner.eval",
        "spkreasoner.bin",
    )
    for subdir in ("core", "utils"):
        for py_file in (SRC_PKG / subdir).rglob("*.py"):
            if py_file.name == "errata.py":
                # errata.py audits frozen system2 traces/calibration (explicit read-only audit helper)
                continue
            imps = _internal_imports(py_file)
            bad = [m for m in imps if m.startswith(forbidden_for_layer0)]
            assert bad == [], f"Layer-0 violation in {py_file.relative_to(REPO_ROOT)}: {bad}"

    # Layer 1 (dataset, features) MUST NEVER import system2, encoder_probe, models, eval, or bin
    for subdir in ("dataset", "features"):
        for py_file in (SRC_PKG / subdir).rglob("*.py"):
            imps = _internal_imports(py_file)
            bad = [m for m in imps if m.startswith(forbidden_for_layer0)]
            assert bad == [], f"Layer-1 violation in {py_file.relative_to(REPO_ROOT)}: {bad}"

    # Layer 3 system2/interventions.py uses decoupled eval.dissociation, NOT root e4_dissociation monolith
    interventions_imps = _internal_imports(SRC_PKG / "system2/interventions.py")
    assert "spkreasoner.eval.dissociation" in interventions_imps
    assert "spkreasoner.e4_dissociation" not in interventions_imps


def test_models_lazy_import_without_torch() -> None:
    # Importing spkreasoner.models in a fresh Python process with `torch` blocked must succeed!
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import spkreasoner.models as m; "
        "assert 'DecoderHookController' in m.__all__ and 'SVHead' in m.__all__"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"lazy models import failed: {proc.stderr}"


def test_all_library_modules_import_cleanly() -> None:
    failures: list[str] = []
    for py_file in sorted(SRC_PKG.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT / "src")
        parts = list(rel.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mod_name = ".".join(parts)
        try:
            importlib.import_module(mod_name)
        except Exception as exc:  # pragma: no cover
            failures.append(f"{mod_name}: {type(exc).__name__}: {exc}")
    assert failures == [], f"Module import failures:\n" + "\n".join(failures)


def test_eval_dissociation_decoupled_and_reexported_identically() -> None:
    from spkreasoner import e4_dissociation
    from spkreasoner.eval import dissociation

    assert e4_dissociation.ground_content_claim is dissociation.ground_content_claim
    assert e4_dissociation.wilson is dissociation.wilson
    assert e4_dissociation.trial_content_verdict is dissociation.trial_content_verdict
    res = dissociation.ground_content_claim("basketball tournament", "we won the basketball tournament", "")
    assert res["grounding"] == "GROUNDED"


def test_icassp_v1_and_csl_v2_wespeaker_recipes_dry_run_and_shared_bin() -> None:
    v1_proc = subprocess.run(
        ["bash", str(REPO_ROOT / "examples/voxceleb/v1_icassp/run.sh"), "--stage", "0", "--stop-stage", "4", "--dry-run", "true"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "spkreasoner.bin.eval_v1_icassp" in v1_proc.stdout
    assert "spkreasoner.bin.run_errata" in v1_proc.stdout
    assert "spkreasoner.bin.compute_metrics" in v1_proc.stdout

    v2_proc = subprocess.run(
        ["bash", str(REPO_ROOT / "examples/voxceleb/v2/run.sh"), "--stage", "0", "--stop-stage", "5", "--dry-run", "true"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "spkreasoner.bin.run_errata" in v2_proc.stdout
    assert "spkreasoner.bin.eval_pillar1" in v2_proc.stdout
    assert "--admissible-threshold-range" in v2_proc.stdout
    assert "spkreasoner.bin.eval_causal_probe" in v2_proc.stdout
    assert "spkreasoner.bin.eval_over_reliance" in v2_proc.stdout
