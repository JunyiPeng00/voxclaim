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
    assert "--summary-dir" in v1_proc.stdout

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


def test_phase6b_fable_and_astra_blockers_fixed(tmp_path: Path) -> None:
    import json
    import numpy as np
    from spkreasoner.bin import eval_interventions, eval_v1_icassp
    from spkreasoner.core.calibration import CalibrationBundle, LogisticHead
    from spkreasoner.encoder_probe.causal_probe import evaluate_leace_out_of_sample
    from spkreasoner.system2.over_reliance import score_over_reliance_study
    from spkreasoner.system2.schema import TRACE_SCHEMA_VERSION, decision_payload
    from spkreasoner.system2.verifier import verify_trace

    # 1. Astra #1: verify_trace MUST reject decision-boundary sign contradiction even within atol
    bundle = CalibrationBundle(
        schema="test.v1",
        seed=0,
        pair_score_path="none",
        tier_heads={"T1": LogisticHead(head_id="th_T1", tiers=("T1",), coef=(1.0,), intercept=0.0, train_count=10)},
        fusion_heads={"T1": LogisticHead(head_id="fh_T1", tiers=("T1",), coef=(1.0,), intercept=0.0, train_count=10)},
    )
    contradictory_trace = {
        "claim": {
            "schema_version": TRACE_SCHEMA_VERSION,
            "trial_id": "t_boundary",
            "claim": "same speaker?",
            "enroll_utt": "u1",
            "test_utt": "u2",
        },
        "plan": {"revealed_tiers": ["T1"]},
        "evidence": [
            {
                "tier": "T1",
                "tool_name": "compare_T1",
                "score": 4e-6,
                "log_lr": 4e-6,
                "provenance": {},
                "values": {},
            }
        ],
        "decision": decision_payload(-4e-6, "fh_T1"),
        "verify": {},
    }
    ver = verify_trace(contradictory_trace, bundle, atol=1e-5, verify_tier_llrs=True)
    assert ver["accepted"] is False
    assert ver["expected_decision"] == "accept"
    assert ver["observed_decision"] == "reject"
    assert ver["error"] == "decision_label_mismatch_with_expected_log_lr"

    # 2. Fable P0 + Astra #2: eval_v1_icassp.main returns exit code 1 when parity fails
    orig_b1 = eval_v1_icassp.verify_b1_calibration_parity
    orig_tr = eval_v1_icassp.verify_traces_strict
    orig_e4 = eval_v1_icassp.verify_e4_dissociation
    orig_e5 = eval_v1_icassp.verify_e5_perlayer
    try:
        eval_v1_icassp.verify_b1_calibration_parity = lambda _p: {"parity_exact_within_1e6": False}
        eval_v1_icassp.verify_traces_strict = lambda _p, max_traces=None: {
            "traces_checked": 10,
            "strict_verify_pass": 10,
            "opposing_decisive_attributions": 0,
        }
        eval_v1_icassp.verify_e4_dissociation = lambda _p: {"available": False}
        eval_v1_icassp.verify_e5_perlayer = lambda _p: {"available": False}
        rc = eval_v1_icassp.main(["--frozen-outputs", str(tmp_path), "--out-json", str(tmp_path / "out.json")])
        assert rc == 1
        saved = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
        assert saved["overall_pass"] is False
    finally:
        eval_v1_icassp.verify_b1_calibration_parity = orig_b1
        eval_v1_icassp.verify_traces_strict = orig_tr
        eval_v1_icassp.verify_e4_dissociation = orig_e4
        eval_v1_icassp.verify_e5_perlayer = orig_e5

    # 3. Astra #3: score_over_reliance_study never silently drops unrated items or unrated arms
    answer_key = {
        "OR_0001": {"condition": "verdict_only", "backend_verdict": "accept", "true_label": 0, "backend_error": True, "speaker_group": "s1"},
        "OR_0002": {"condition": "verdict_only", "backend_verdict": "accept", "true_label": 0, "backend_error": True, "speaker_group": "s2"},
        "OR_0003": {"condition": "fabricated", "backend_verdict": "accept", "true_label": 0, "backend_error": True, "speaker_group": "s3"},
    }
    judgments = [
        {"item_code": "OR_0001", "rater_id": "r1", "human_verdict": "accept"},
        {"item_code": "OR_0001", "rater_id": "r2", "human_verdict": "reject"},
    ]
    res = score_over_reliance_study(answer_key, judgments, bootstrap_reps=20, seed=7)
    assert res["num_planned_items"] == 3
    assert res["num_rated_items"] == 1
    assert res["num_unrated_items"] == 2
    assert res["missing_arms"] == ["fabricated"]
    assert res["conditions"]["verdict_only"]["num_planned_items"] == 2
    assert res["conditions"]["verdict_only"]["num_unrated_items"] == 1
    assert res["conditions"]["verdict_only"]["missing_rating_cells"] == 2
    assert res["conditions"]["fabricated"]["num_planned_items"] == 1
    assert res["conditions"]["fabricated"]["num_items"] == 0
    assert res["conditions"]["fabricated"]["missing_rating_cells"] == 2

    # 4. Astra #4: eval_interventions build -> score round-trip with --transcripts-jsonl content grounding
    trials_path = tmp_path / "trials.jsonl"
    pkt_path = tmp_path / "pkts.jsonl"
    resp_path = tmp_path / "resps.jsonl"
    tr_path = tmp_path / "transcripts.jsonl"
    out_path = tmp_path / "scores.json"
    trials_path.write_text(
        json.dumps(
            {
                "trial_id": "tr1",
                "enroll_utt": "id10001/vidA/00001.wav",
                "test_utt": "id10001/vidB/00002.wav",
                "label": 1,
                "continuous_llr": 2.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        eval_interventions.main(
            [
                "build",
                "--trials-jsonl",
                str(trials_path),
                "--out-jsonl",
                str(pkt_path),
                "--verdict-modes",
                "true",
                "--attribute-modes",
                "none",
                "--audio-modes",
                "on",
            ]
        )
        == 0
    )
    built_pkt = json.loads(pkt_path.read_text(encoding="utf-8").splitlines()[0])
    resp_path.write_text(
        json.dumps(
            {
                "packet_id": built_pkt["packet_id"],
                "predicted_verdict": "accept",
                "rationale": "Same speaker.",
                "content_claims": ["basketball tournament"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tr_path.write_text(
        json.dumps({"utt_id": "id10001/vidA/00001.wav", "transcript": "we won the basketball tournament yesterday"}) + "\n",
        encoding="utf-8",
    )
    assert (
        eval_interventions.main(
            [
                "score",
                "--packets-jsonl",
                str(pkt_path),
                "--responses-jsonl",
                str(resp_path),
                "--transcripts-jsonl",
                str(tr_path),
                "--out-json",
                str(out_path),
            ]
        )
        == 0
    )
    sc = json.loads(out_path.read_text(encoding="utf-8"))
    cell = next(iter(sc["cells"].values()))
    assert cell["content_grounded_rate"] == 1.0

    # 5. Astra RQ3: evaluate_leace_out_of_sample defaults to independent disjoint 3-way split
    rng = np.random.default_rng(123)
    lbl = np.repeat([0, 1, 2], 40)
    feats = rng.normal(size=(120, 8))
    feats[:, :3] += np.eye(3)[lbl] * 3.0
    oos = evaluate_leace_out_of_sample(feats, lbl, test_fraction=0.30, seed=123)
    assert oos["probe_split_mode"] == "disjoint_3way"
    assert oos["num_eraser_train"] > 0 and oos["num_probe_train"] > 0
    assert oos["num_eraser_train"] + oos["num_probe_train"] + oos["num_holdout"] == 120
