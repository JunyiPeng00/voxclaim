from __future__ import annotations

import ast
import csv
import hashlib
import io
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests/contracts/reorganization_interfaces.tsv"
SCHEMA = (
    "current_path",
    "mode",
    "blob_oid",
    "class",
    "import_module",
    "callable_or_CLI",
    "tracked_callers",
    "CWD_root",
    "config_inputs",
    "read_paths",
    "write_paths",
    "external_dependencies",
    "fixed_target_owner",
    "proposed_destination",
    "dependency_cluster",
    "migration_mechanism",
    "compatibility_facade",
    "cheap_gate",
)
CONTRACT_PATHS = {
    "tests/contracts/reorganization_interfaces.tsv",
    "tests/test_reorganization_contracts.py",
}
RECIPE_SCAFFOLD_PATH_MODES = {
    "examples/voxceleb/v1/README.md": "100644",
    "examples/voxceleb/v1/run.sh": "100755",
    "examples/voxceleb/v1/conf/.gitkeep": "100644",
    "examples/voxceleb/v1/local/.gitkeep": "100644",
    "examples/voxceleb/v1/slurm/.gitkeep": "100644",
}
RECIPE_SCAFFOLD_TRIPLES = {
    "examples/voxceleb/v1/README.md": (
        "100644",
        "e01af02de255b8268da5c7ffddc2d7898a2a4738",
    ),
    "examples/voxceleb/v1/run.sh": (
        "100755",
        "f8acf1a2e39f8b2d8f4e81d8955a3e21104aa832",
    ),
    "examples/voxceleb/v1/conf/.gitkeep": (
        "100644",
        "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    ),
    "examples/voxceleb/v1/local/.gitkeep": (
        "100644",
        "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    ),
    "examples/voxceleb/v1/slurm/.gitkeep": (
        "100644",
        "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    ),
}
CHECK_MISSING_ORIGINAL_BLOB = "57dec8673aade1e7c5984d0d1fdc2eefab1c561d"
CHECK_MISSING_FACADE = b'''#!/usr/bin/env python3
"""Silent compatibility facade for ``tools/check_missing.py``."""
from __future__ import annotations

from pathlib import Path
import runpy

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "tools" / "check_missing.py"
    runpy.run_path(str(target), run_name="__main__")
'''
E4_ASR_ORIGINAL_BLOB = "a6c2099b21fd5b516e5e89dce9826006c6175f2e"
E4_ASR_DESTINATION = "examples/voxceleb/v1/local/e4/asr_shard.py"
E4_ASR_FACADE = b'''"""Silent compatibility facade for ``examples/voxceleb/v1/local/e4/asr_shard.py``."""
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
'''
E4_FINALIZE_ORIGINAL_BLOB = "1f964bb7a747de684c7930c4ee63a16fdda951c0"
E4_FINALIZE_SOURCE = "scripts/e4_dissociation_finalize.py"
E4_FINALIZE_DESTINATION = "examples/voxceleb/v1/local/e4/finalize.py"
E4_FINALIZE_FACADE = b'''"""Silent compatibility facade for ``examples/voxceleb/v1/local/e4/finalize.py``."""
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
        / "finalize.py"
    )
    runpy.run_path(str(target), run_name="__main__")
'''
E4_OMNI_ORIGINAL_BLOB = "5ac596602cbb9b0021fda8aa8b0f5e2fe6c4d1fe"
E4_OMNI_SOURCE = "scripts/e4_qwen3omni_shard.py"
E4_OMNI_DESTINATION = "examples/voxceleb/v1/local/e4/omni_shard.py"
E4_OMNI_FACADE = b'''"""Silent compatibility facade for ``examples/voxceleb/v1/local/e4/omni_shard.py``."""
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
        / "omni_shard.py"
    )
    runpy.run_path(str(target), run_name="__main__")
'''
SLURM_HASHES = {
    "slurm/e4_asr_64shard.sbatch": (
        "558b0616fd99b06acb6676d07c74f120577fe200eab266e08cc28068dbfcab6b",
        "1fe9c8e90c2b4845212f949acafd68822467f0bedcbc70b9af322b9fc83fafc7",
    ),
    "slurm/e4_finalize.sbatch": (
        "8039d975daed02be795a2411eba5208d0ba426a9618143c021e43ffe977cd4aa",
        "9335a862747261453d28ac45372666448df0e51bcebfc1bd7f871c1f50708971",
    ),
    "slurm/e4_qwen3omni_64shard.sbatch": (
        "ae4db449ef8bb0026a5712276ea2b337c826babff72c64cdef831e6fdfa003c2",
        "241590a6286334acac98182bce3988fce569e1f872c0145fb9feb92800991560",
    ),
    "slurm/e5_batch_probe.sbatch": (
        "7582a4e775bbdbfcab9cf4effb1128bd9631d860502ccbcb2488c38ac9ea0a9b",
        "1b7f337a0a25fe47a1591e366bd0d7bd0d85ed3a968da97df2d468a9fc5603c8",
    ),
    "slurm/e5_batchlr_check.sbatch": (
        "229a59697c9a99da83b5f9c415f3bc5bc7e28a8714f52a542a6908491c477752",
        "4c6cd32cf5a663e5d5d601c3c78b6bdd4fc210e75321f89b4836d851524369b2",
    ),
    "slurm/e5_final_retrain.sbatch": (
        "2863be99f5f59c7129113c53cc970aefd1da8595da01040b5609d5a2c2459e60",
        "4635454851c6a1c65497e03d6720b5d9673cb0460e83ebae554d6cd750658829",
    ),
    "slurm/e5_margin_retrain.sbatch": (
        "d2bee120222ff979c5673275d9b08762376830532f74acaed55b046d6e9acbdc",
        "73106b8c7768edb90cd589551de11d760a8bb2727f20c2a1e1e798a32ecfe65d",
    ),
    "slurm/e5_mimo_fullfast.sbatch": (
        "ab3801c82acd79c2f4ed16fa204f9539a3e1963b31eab672617cec95c21a59cb",
        "cc5e02f9a6c0c0bd87336b187119579aace59b5a17efb907fa6772b59e870dad",
    ),
    "slurm/e5_voxoeh_eval.sbatch": (
        "de7b798a0ffd880ea26d694aa3d2ac8022869fab44cbd51f75c96f345e1e209b",
        "89c5c0ba6e36aba10126f793cb56bb7135aa23621965a01f4d6d478d1fc39463",
    ),
    "slurm/encoder_probe_perlayer.sbatch": (
        "1dfbe4776c501959a72a2d127ec423f0de3c8be15c4a519033ad5078b6e447db",
        "fb809d432c51949f6c73d074601d67c1a22bdee24b3024c34ed0b5fa899e6dd0",
    ),
    "slurm/encoder_probe_retrain.sbatch": (
        "989e5373bd07bfbd18b308a005b9d7bf6263029dc5905194fe3d21e66a689a6b",
        "0a560ed50424fcf93a7bf3f87f92fc2cc2d7f2455b229ca792612ffa18e583e5",
    ),
    "slurm/extract_w2vbert.sbatch": (
        "34370758526b279737e7176f0d5f617ae281d457e103840dbf8c9f1ddd4de249",
        "817e7372d205529384c0b15afb40c48a7d9ea603ec94a8f48737fe2b55293e0c",
    ),
    "slurm/named_allutts_build_manifest.sbatch": (
        "95fa788203faea26cb4cceb683b1f729279d506b41f4d557e361ce7e3e3bb855",
        "25ba165380643a01981e0764815af1fc081e89ed70ee5a1b58c8965b016ff7fe",
    ),
    "slurm/named_allutts_extract_64shard.sbatch": (
        "360c98966ec5ea3e9e50f3f459470cd271aff61138b506b209e88439b5f0f109",
        "8a24cef81a4a60a36254216d1e67d4c6c2226b8ea67b1a0c97d4076ffd390fc9",
    ),
    "slurm/rhythm_extract_64shard.sbatch": (
        "5d69b7bc241a95218a7629db1c25a430e48b814cbabdafb244071138b55c32fe",
        "3fe01aa0b4474a96d2a627b5595e1b93230d79fb440994dde386a9edc5749af0",
    ),
}


def _git_blob_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def _manifest_rows() -> list[dict[str, str]]:
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _path_module(path: str) -> str:
    module = path[:-3].replace("/", ".")
    if module.startswith("src."):
        module = module[4:]
    if module.endswith(".__init__"):
        module = module[: -len(".__init__")]
    return module


def _module_aliases(rows: list[dict[str, str]]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for row in rows:
        path = row["current_path"]
        if not path.endswith(".py"):
            continue
        candidates = {_path_module(path)}
        declared = row["import_module"]
        if declared != "-" and declared != "spkreasoner-package":
            candidates.add(declared)
        if path.startswith("scripts/"):
            candidates.add(Path(path).stem)
        for candidate in candidates:
            assert not candidate or candidate not in aliases or aliases[candidate] == path
            if candidate:
                aliases[candidate] = path
    return aliases


def _import_names(node: ast.Import | ast.ImportFrom, source_module: str) -> set[str]:
    if isinstance(node, ast.Import):
        return {alias.name for alias in node.names}
    if node.level:
        package = source_module if source_module.endswith(".__init__") else source_module.rpartition(".")[0]
        parts = package.split(".") if package else []
        keep = len(parts) - (node.level - 1)
        anchor = ".".join(parts[: max(keep, 0)])
        base = ".".join(part for part in (anchor, node.module or "") if part)
    else:
        base = node.module or ""
    names = {base} if base else set()
    names.update(".".join(part for part in (base, alias.name) if part) for alias in node.names)
    return names


def _python_import_edges(
    rows: list[dict[str, str]],
) -> tuple[dict[str, ast.AST], set[tuple[str, str, str]]]:
    aliases = _module_aliases(rows)
    trees: dict[str, ast.AST] = {}
    edges: set[tuple[str, str, str]] = set()
    for row in rows:
        source = row["current_path"]
        if not source.endswith(".py"):
            continue
        tree = ast.parse((ROOT / source).read_bytes(), filename=source)
        trees[source] = tree
        source_module = _path_module(source)
        if source.endswith("/__init__.py"):
            source_module += ".__init__"
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for name in _import_names(node, source_module):
                target = aliases.get(name)
                if target is not None and target != source:
                    edges.add((source, target, "PY_IMPORT"))
    return trees, edges


def _owner(row: dict[str, str]) -> str:
    if row["current_path"].startswith("src/spkreasoner/"):
        return "core"
    destination = row["proposed_destination"]
    if destination.startswith("tools/") or row["fixed_target_owner"] == "TOOL":
        return "tools"
    if destination.startswith("examples/") or row["fixed_target_owner"] == "RECIPE":
        return "recipe"
    return "other"


def _assert_legacy_index_state(
    index: list[tuple[str, str, str, str]],
    legacy_triples: list[tuple[str, str, str]],
    manifest_blob: str,
    check_missing_facade_blob: str,
    future_recipe_blob: str,
    e4_asr_facade_blob: str,
    e4_finalize_facade_blob: str,
    e4_omni_facade_blob: str,
) -> None:
    assert len({path for path, _, _, _ in index}) == len(index)
    assert all(stage == "0" and mode in {"100644", "100755"} for _, mode, _, stage in index)

    legacy_paths = {path for path, _, _ in legacy_triples}
    pre_e4_asr_paths = (
        legacy_paths
        | CONTRACT_PATHS
        | set(RECIPE_SCAFFOLD_PATH_MODES)
        | {"tools/check_missing.py"}
    )
    current_paths = pre_e4_asr_paths | {E4_ASR_DESTINATION}
    future_paths = current_paths | {
        E4_FINALIZE_DESTINATION,
        E4_OMNI_DESTINATION,
    }
    index_paths = {path for path, _, _, _ in index}
    assert index_paths in (current_paths, future_paths)
    is_future = index_paths == future_paths

    contracts = {
        path: (mode, oid)
        for path, mode, oid, _ in index
        if path in CONTRACT_PATHS
    }
    assert set(contracts) == CONTRACT_PATHS
    assert all(mode == "100644" for mode, _ in contracts.values())
    assert contracts["tests/contracts/reorganization_interfaces.tsv"][1] == manifest_blob

    scaffold = {
        path: (mode, oid)
        for path, mode, oid, _ in index
        if path in RECIPE_SCAFFOLD_PATH_MODES
    }
    expected_scaffold = dict(RECIPE_SCAFFOLD_TRIPLES)
    expected_scaffold["examples/voxceleb/v1/run.sh"] = (
        "100755",
        future_recipe_blob,
    )
    assert scaffold == expected_scaffold
    assert {path: mode for path, (mode, _) in scaffold.items()} == (
        RECIPE_SCAFFOLD_PATH_MODES
    )

    expected_legacy = [
        (path, "100755", check_missing_facade_blob)
        if path == "scripts/check_missing.py"
        else (path, "100644", e4_asr_facade_blob)
        if path == "scripts/e4_asr_shard.py"
        else (path, "100644", e4_finalize_facade_blob)
        if is_future and path == E4_FINALIZE_SOURCE
        else (path, "100644", e4_omni_facade_blob)
        if is_future and path == E4_OMNI_SOURCE
        else (path, mode, oid)
        for path, mode, oid in legacy_triples
    ]
    legacy = [
        (path, mode, oid)
        for path, mode, oid, _ in index
        if path in legacy_paths
    ]
    assert legacy == expected_legacy
    tool = [
        (mode, oid)
        for path, mode, oid, _ in index
        if path == "tools/check_missing.py"
    ]
    assert tool == [("100755", CHECK_MISSING_ORIGINAL_BLOB)]
    destinations = {
        path: (mode, oid)
        for path, mode, oid, _ in index
        if path
        in {
            E4_ASR_DESTINATION,
            E4_FINALIZE_DESTINATION,
            E4_OMNI_DESTINATION,
        }
    }
    expected_destinations = {
        E4_ASR_DESTINATION: ("100644", E4_ASR_ORIGINAL_BLOB),
    }
    if is_future:
        expected_destinations.update(
            {
                E4_FINALIZE_DESTINATION: (
                    "100644",
                    E4_FINALIZE_ORIGINAL_BLOB,
                ),
                E4_OMNI_DESTINATION: ("100644", E4_OMNI_ORIGINAL_BLOB),
            }
        )
    assert destinations == expected_destinations


def test_manifest_exact_and_matches_legacy_index() -> None:
    data = MANIFEST.read_bytes()
    assert len(data) == 46_675
    assert data.endswith(b"\n") and b"\r" not in data and b"TBD" not in data
    assert hashlib.sha256(data).hexdigest() == (
        "874bee07f6e333904cdd180b1a4eb1e359351a1f5bfc0e01da23b6e8a3fa543d"
    )
    header, row_bytes = data.split(b"\n", 1)
    header += b"\n"
    assert len(header) == 258
    assert hashlib.sha256(header).hexdigest() == (
        "ae3aaaf7f204fed6a21d1b853bc13313a032c08550dd3556fb2a91049fabf227"
    )
    assert len(row_bytes) == 46_417
    assert hashlib.sha256(row_bytes).hexdigest() == (
        "50a1739951ca9fd14dc3948562cd684d4f85a75102e26fcf5031f761675395e3"
    )
    git_object = _git_blob_oid(data)
    assert git_object == "ae120b4c7256c73470fe90f944516f10b63442c9"

    parsed = list(csv.reader(io.StringIO(data.decode("utf-8"), newline=""), delimiter="\t"))
    assert tuple(parsed[0]) == SCHEMA
    body = parsed[1:]
    assert len(body) == 237
    assert all(len(row) == 18 and all(field != "" for field in row) for row in body)
    paths = [row[0] for row in body]
    assert paths == sorted(paths) and len(set(paths)) == 237

    raw_index = subprocess.run(
        ["git", "ls-files", "--stage", "-z"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    index: list[tuple[str, str, str, str]] = []
    for record in raw_index.split(b"\0"):
        if not record:
            continue
        metadata, path_bytes = record.split(b"\t", 1)
        fields = metadata.split(b" ")
        assert len(fields) == 3
        mode, oid, stage = (field.decode("ascii") for field in fields)
        index.append((path_bytes.decode("utf-8"), mode, oid, stage))
    legacy_triples = [(row[0], row[1], row[2]) for row in body]
    current_recipe = subprocess.run(
        [
            "git",
            "cat-file",
            "blob",
            "f8acf1a2e39f8b2d8f4e81d8955a3e21104aa832",
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    assert _git_blob_oid(current_recipe) == (
        "f8acf1a2e39f8b2d8f4e81d8955a3e21104aa832"
    )
    old_recipe_token = b"scripts/check_missing.py"
    new_recipe_token = b"tools/check_missing.py"
    assert current_recipe.count(old_recipe_token) == 2
    assert current_recipe.count(new_recipe_token) == 0
    future_recipe = current_recipe.replace(old_recipe_token, new_recipe_token)
    assert future_recipe.count(old_recipe_token) == 0
    assert future_recipe.count(new_recipe_token) == 2
    assert future_recipe.replace(new_recipe_token, old_recipe_token) == current_recipe
    future_recipe_blob = _git_blob_oid(future_recipe)
    check_missing_facade_blob = _git_blob_oid(CHECK_MISSING_FACADE)
    e4_asr_facade_blob = _git_blob_oid(E4_ASR_FACADE)
    assert e4_asr_facade_blob == "9b2219562a73a0383c73ecf4e1727d6668facfee"
    e4_finalize_facade_blob = _git_blob_oid(E4_FINALIZE_FACADE)
    e4_omni_facade_blob = _git_blob_oid(E4_OMNI_FACADE)

    _assert_legacy_index_state(
        index,
        legacy_triples,
        git_object,
        check_missing_facade_blob,
        future_recipe_blob,
        e4_asr_facade_blob,
        e4_finalize_facade_blob,
        e4_omni_facade_blob,
    )

    def with_e4_asr_components(selection: int) -> list[tuple[str, str, str, str]]:
        synthetic = [
            (
                path,
                *(
                    ("100644", E4_ASR_ORIGINAL_BLOB)
                    if path == "scripts/e4_asr_shard.py"
                    else (mode, oid)
                ),
                stage,
            )
            for path, mode, oid, stage in index
            if path != E4_ASR_DESTINATION
        ]
        replacements: dict[str, tuple[str, str]] = {}
        if selection & 1:
            synthetic.append(
                (
                    E4_ASR_DESTINATION,
                    "100644",
                    E4_ASR_ORIGINAL_BLOB,
                    "0",
                )
            )
        if selection & 2:
            replacements["scripts/e4_asr_shard.py"] = (
                "100644",
                e4_asr_facade_blob,
            )
        return [
            (path, *replacements.get(path, (mode, oid)), stage)
            for path, mode, oid, stage in synthetic
        ]

    synthetic_complete_forwarder = with_e4_asr_components(3)
    _assert_legacy_index_state(
        synthetic_complete_forwarder,
        legacy_triples,
        git_object,
        check_missing_facade_blob,
        future_recipe_blob,
        e4_asr_facade_blob,
        e4_finalize_facade_blob,
        e4_omni_facade_blob,
    )

    partials_rejected = 0
    for selection in (1, 2):
        try:
            _assert_legacy_index_state(
                with_e4_asr_components(selection),
                legacy_triples,
                git_object,
                check_missing_facade_blob,
                future_recipe_blob,
                e4_asr_facade_blob,
                e4_finalize_facade_blob,
                e4_omni_facade_blob,
            )
        except AssertionError:
            partials_rejected += 1
        else:
            raise AssertionError(f"partial E4-ASR forwarder accepted: {selection}")
    assert partials_rejected == 2

    try:
        _assert_legacy_index_state(
            [
                (
                    path,
                    *(
                        ("100755", CHECK_MISSING_ORIGINAL_BLOB)
                        if path == "scripts/check_missing.py"
                        else RECIPE_SCAFFOLD_TRIPLES[
                            "examples/voxceleb/v1/run.sh"
                        ]
                        if path == "examples/voxceleb/v1/run.sh"
                        else (mode, oid)
                    ),
                    stage,
                )
                for path, mode, oid, stage in index
                if path != "tools/check_missing.py"
            ],
            legacy_triples,
            git_object,
            check_missing_facade_blob,
            future_recipe_blob,
            e4_asr_facade_blob,
            e4_finalize_facade_blob,
            e4_omni_facade_blob,
        )
    except AssertionError:
        pass
    else:
        raise AssertionError("former 196-entry pre-tool state accepted")

    wrong_controls_rejected = 0
    wrong_controls = (
        [
            (path, "100755", oid, stage)
            if path == E4_ASR_DESTINATION
            else (path, mode, oid, stage)
            for path, mode, oid, stage in synthetic_complete_forwarder
        ],
        [
            (path, mode, "3" * 40, stage)
            if path == "scripts/e4_asr_shard.py"
            else (path, mode, oid, stage)
            for path, mode, oid, stage in synthetic_complete_forwarder
        ],
        [
            (path, mode, "4" * 40, stage)
            if path == E4_ASR_DESTINATION
            else (path, mode, oid, stage)
            for path, mode, oid, stage in synthetic_complete_forwarder
        ],
        synthetic_complete_forwarder
        + [("unlisted-extra-control.txt", "100644", "5" * 40, "0")],
    )
    for control in wrong_controls:
        try:
            _assert_legacy_index_state(
                control,
                legacy_triples,
                git_object,
                check_missing_facade_blob,
                future_recipe_blob,
                e4_asr_facade_blob,
                e4_finalize_facade_blob,
                e4_omni_facade_blob,
            )
        except AssertionError:
            wrong_controls_rejected += 1
        else:
            raise AssertionError("wrong E4-ASR control accepted")
    assert wrong_controls_rejected == 4

    try:
        _assert_legacy_index_state(
            with_e4_asr_components(0),
            legacy_triples,
            git_object,
            check_missing_facade_blob,
            future_recipe_blob,
            e4_asr_facade_blob,
            e4_finalize_facade_blob,
            e4_omni_facade_blob,
        )
    except AssertionError:
        pass
    else:
        raise AssertionError("former 197-entry pre-E4-ASR state accepted")

    def with_e4_future_components(
        selection: int,
    ) -> list[tuple[str, str, str, str]]:
        synthetic = [
            (
                path,
                *(
                    ("100644", E4_FINALIZE_ORIGINAL_BLOB)
                    if path == E4_FINALIZE_SOURCE
                    else ("100644", E4_OMNI_ORIGINAL_BLOB)
                    if path == E4_OMNI_SOURCE
                    else (mode, oid)
                ),
                stage,
            )
            for path, mode, oid, stage in index
            if path not in {E4_FINALIZE_DESTINATION, E4_OMNI_DESTINATION}
        ]
        replacements: dict[str, tuple[str, str]] = {}
        if selection & 1:
            synthetic.append(
                (
                    E4_FINALIZE_DESTINATION,
                    "100644",
                    E4_FINALIZE_ORIGINAL_BLOB,
                    "0",
                )
            )
        if selection & 2:
            replacements[E4_FINALIZE_SOURCE] = (
                "100644",
                e4_finalize_facade_blob,
            )
        if selection & 4:
            synthetic.append(
                (
                    E4_OMNI_DESTINATION,
                    "100644",
                    E4_OMNI_ORIGINAL_BLOB,
                    "0",
                )
            )
        if selection & 8:
            replacements[E4_OMNI_SOURCE] = (
                "100644",
                e4_omni_facade_blob,
            )
        return [
            (path, *replacements.get(path, (mode, oid)), stage)
            for path, mode, oid, stage in synthetic
        ]

    for selection in (0, 15):
        _assert_legacy_index_state(
            with_e4_future_components(selection),
            legacy_triples,
            git_object,
            check_missing_facade_blob,
            future_recipe_blob,
            e4_asr_facade_blob,
            e4_finalize_facade_blob,
            e4_omni_facade_blob,
        )

    future_partials_rejected = 0
    for selection in range(1, 15):
        try:
            _assert_legacy_index_state(
                with_e4_future_components(selection),
                legacy_triples,
                git_object,
                check_missing_facade_blob,
                future_recipe_blob,
                e4_asr_facade_blob,
                e4_finalize_facade_blob,
                e4_omni_facade_blob,
            )
        except AssertionError:
            future_partials_rejected += 1
        else:
            raise AssertionError(f"partial future E4 state accepted: {selection}")
    assert future_partials_rejected == 14

    synthetic_complete_future = with_e4_future_components(15)
    future_wrong_controls = tuple(
        [
            (
                path,
                *(
                    ("100755", oid)
                    if path == component
                    else (mode, oid)
                ),
                stage,
            )
            for path, mode, oid, stage in synthetic_complete_future
        ]
        for component in (
            E4_FINALIZE_DESTINATION,
            E4_FINALIZE_SOURCE,
            E4_OMNI_DESTINATION,
            E4_OMNI_SOURCE,
        )
    ) + tuple(
        [
            (
                path,
                *(
                    (mode, wrong_blob)
                    if path == component
                    else (mode, oid)
                ),
                stage,
            )
            for path, mode, oid, stage in synthetic_complete_future
        ]
        for component, wrong_blob in (
            (E4_FINALIZE_DESTINATION, "6" * 40),
            (E4_FINALIZE_SOURCE, "7" * 40),
            (E4_OMNI_DESTINATION, "8" * 40),
            (E4_OMNI_SOURCE, "9" * 40),
        )
    )
    future_wrong_controls_rejected = 0
    for control in future_wrong_controls:
        try:
            _assert_legacy_index_state(
                control,
                legacy_triples,
                git_object,
                check_missing_facade_blob,
                future_recipe_blob,
                e4_asr_facade_blob,
                e4_finalize_facade_blob,
                e4_omni_facade_blob,
            )
        except AssertionError:
            future_wrong_controls_rejected += 1
        else:
            raise AssertionError("wrong future E4 component accepted")
    assert future_wrong_controls_rejected == 8

    try:
        _assert_legacy_index_state(
            synthetic_complete_future
            + [("unlisted-future-control.txt", "100644", "a" * 40, "0")],
            legacy_triples,
            git_object,
            check_missing_facade_blob,
            future_recipe_blob,
            e4_asr_facade_blob,
            e4_finalize_facade_blob,
            e4_omni_facade_blob,
        )
    except AssertionError:
        pass
    else:
        raise AssertionError("unlisted future path accepted")

    rows = [dict(zip(SCHEMA, row, strict=True)) for row in body]
    special_callables = {
        "pyproject.toml": ("spkreasoner-package", "build,pytest"),
        "requirements-extra.txt": ("-", "requirements"),
        "secrets.env.example": ("-", "env-template"),
    }
    for row in rows:
        path = row["current_path"]
        module = row["import_module"]
        callable_value = row["callable_or_CLI"]
        if module == "spkreasoner-package":
            assert path == "pyproject.toml"
        elif module != "-":
            assert all(part.isidentifier() for part in module.split("."))
            module_path = "src/" + module.replace(".", "/")
            assert path in {module_path + ".py", module_path + "/__init__.py"}
        if callable_value in {"build,pytest", "requirements", "env-template"}:
            assert special_callables[path] == (module, callable_value)
            continue
        if callable_value == "-":
            continue
        for token in callable_value.split(";"):
            prefix, payload = token.split(":", 1)
            assert prefix in {"API", "MOD", "CLI", "SH", "YAML", "SBATCH", "pytest"}
            assert payload
            if prefix in {"API", "MOD"}:
                assert payload == module and all(part.isidentifier() for part in payload.split("."))
            elif prefix == "YAML":
                assert path.endswith((".yaml", ".yml")) and payload in {"path-authority", "recipe-config"}
            else:
                assert payload == path


def test_python_ast_and_dependency_direction() -> None:
    rows = _manifest_rows()
    trees, edges = _python_import_edges(rows)
    python_paths = {row["current_path"] for row in rows if row["current_path"].endswith(".py")}
    assert set(trees) == python_paths
    by_path = {row["current_path"]: row for row in rows}
    forbidden = []
    for source, target, _ in edges:
        source_owner = _owner(by_path[source])
        target_owner = _owner(by_path[target])
        if source_owner == "core" and target_owner in {"recipe", "tools"}:
            forbidden.append((source, target))
        if source_owner == "tools" and target_owner == "recipe":
            forbidden.append((source, target))
    assert forbidden == []


def test_live_cross_script_edges() -> None:
    rows = _manifest_rows()
    _, import_edges = _python_import_edges(rows)
    script_paths = {
        row["current_path"]
        for row in rows
        if row["current_path"].startswith("scripts/")
        and row["current_path"].endswith((".py", ".sh"))
    }
    edges = {
        edge for edge in import_edges if edge[0] in script_paths and edge[1] in script_paths
    }
    shell_paths = sorted(path for path in script_paths if path.endswith(".sh"))
    for source in shell_paths:
        lines = (ROOT / source).read_text(encoding="utf-8").splitlines()
        live_text = "\n".join(
            line for line in lines if line.strip() and not line.lstrip().startswith("#")
        )
        for target in script_paths:
            if target != source and target in live_text:
                edges.add((source, target, "COMMAND"))
    expected = {
        (
            "scripts/encoder_probe_retrain_run_one_host.sh",
            "scripts/encoder_probe_retrain_node.sh",
            "COMMAND",
        ),
        (
            "scripts/k10_fusion_refit_dispatch.py",
            "scripts/w2vbert_allutts_rerun.py",
            "PY_IMPORT",
        ),
        (
            "scripts/k10_fusion_refit_dispatch.py",
            "scripts/w2vbert_robustness.py",
            "PY_IMPORT",
        ),
        (
            "scripts/w2vbert_allutts_rerun.py",
            "scripts/w2vbert_robustness.py",
            "PY_IMPORT",
        ),
        (
            "scripts/run_w2vbert_phase_a_mini.sh",
            "scripts/w2vbert_robustness.py",
            "COMMAND",
        ),
    }
    assert edges == expected
    assert sum(edge[2] == "COMMAND" for edge in edges) == 2
    assert sum(edge[2] == "PY_IMPORT" for edge in edges) == 3


def test_yaml_authority_and_slurm_pins() -> None:
    rows = _manifest_rows()
    yaml_paths = sorted(
        row["current_path"]
        for row in rows
        if row["current_path"].endswith((".yaml", ".yml"))
    )
    authorities = [
        row["current_path"] for row in rows if row["callable_or_CLI"] == "YAML:path-authority"
    ]
    assert authorities == ["configs/paths.yaml"]
    assert all(p == "configs/paths.yaml" or (p.startswith("examples/") and "/conf/" in p) for p in yaml_paths)

    slurm_paths = {
        row["current_path"] for row in rows if row["current_path"].endswith(".sbatch")
    }
    assert slurm_paths == set(SLURM_HASHES)
    for path in sorted(slurm_paths):
        lines = (ROOT / path).read_bytes().splitlines(keepends=True)
        directive_bytes = b"".join(line for line in lines if line.startswith(b"#SBATCH"))
        launch_bytes = b"".join(
            line for line in lines if line.strip() and not line.lstrip().startswith(b"#")
        )
        assert directive_bytes
        assert launch_bytes
        expected_directive, expected_launch = SLURM_HASHES[path]
        assert hashlib.sha256(directive_bytes).hexdigest() == expected_directive
        assert hashlib.sha256(launch_bytes).hexdigest() == expected_launch
