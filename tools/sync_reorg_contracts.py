#!/usr/bin/env python3
"""Lockstep updater for tests/contracts/reorganization_interfaces.tsv and contract pins on refactor/csl2-core."""
from __future__ import annotations

import csv
import hashlib
import io
import re
import subprocess
import sys
from pathlib import Path


def git_blob_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def infer_new_row(path: str, mode: str, oid: str) -> list[str]:
    if path.startswith("src/spkreasoner/") and path.endswith(".py"):
        mod = path[4:-3].replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[: -len(".__init__")]
        if path.startswith("src/spkreasoner/core/"):
            cluster = "CORE"
        elif path.startswith("src/spkreasoner/system2/"):
            cluster = "S2-CORE"
        elif path.startswith("src/spkreasoner/encoder_probe/"):
            cluster = "ENC-CORE"
        elif path.startswith("src/spkreasoner/bin/"):
            cluster = "BIN-CLI"
        elif path.startswith(
            (
                "src/spkreasoner/dataset/",
                "src/spkreasoner/features/",
                "src/spkreasoner/models/",
                "src/spkreasoner/utils/",
                "src/spkreasoner/eval/",
            )
        ):
            cluster = "CORE"
        else:
            cluster = "CORE"
        callable_val = f"MOD:{mod}" if path.startswith("src/spkreasoner/bin/") and not path.endswith("__init__.py") else f"API:{mod}"
        deps = "numpy,sklearn" if "pillar1" in path or "causal_probe" in path else "numpy"
        return [
            path,
            mode,
            oid,
            "L",
            mod,
            callable_val,
            "-",
            "-",
            "-",
            "NONE",
            "NONE",
            deps,
            "CORE",
            "=",
            cluster,
            "KEEP",
            "-",
            "IMPORT",
        ]
    if path.startswith("examples/"):
        if path.endswith(".sh"):
            return [
                path,
                mode,
                oid,
                "E",
                "-",
                f"SH:{path}",
                "-",
                "RR",
                "-",
                "NONE",
                "NONE",
                "bash",
                "RECIPE",
                "=",
                "RECIPE",
                "KEEP",
                "-",
                "BASH",
            ]
        if path.endswith((".yaml", ".yml")):
            return [
                path,
                mode,
                oid,
                "C",
                "-",
                "YAML:recipe-config",
                "-",
                "RR",
                "-",
                "NONE",
                "NONE",
                "pyyaml",
                "RECIPE",
                "=",
                "RECIPE",
                "KEEP",
                "-",
                "OID",
            ]
        if path.endswith(".md"):
            return [
                path,
                mode,
                oid,
                "H",
                "-",
                "-",
                "-",
                "-",
                "-",
                "NONE",
                "NONE",
                "-",
                "RECIPE",
                "=",
                "RECIPE",
                "KEEP",
                "-",
                "OID",
            ]
    if path.startswith("docs/") and path.endswith(".md"):
        return [
            path,
            mode,
            oid,
            "H",
            "-",
            "-",
            "-",
            "-",
            "-",
            "NONE",
            "NONE",
            "-",
            "RETAIN",
            "=",
            "HIST",
            "KEEP",
            "-",
            "OID",
        ]
    if path.startswith("tests/") and path.endswith(".py"):
        return [
            path,
            mode,
            oid,
            "T",
            "-",
            f"pytest:{path}",
            "-",
            "RR",
            "-",
            "NONE",
            "NONE",
            "pytest",
            "RETAIN",
            "=",
            "TEST",
            "KEEP",
            "-",
            "PYTEST",
        ]
    if path.startswith("tools/") and path.endswith(".py"):
        return [
            path,
            mode,
            oid,
            "S",
            "-",
            f"CLI:{path}",
            "-",
            "RR",
            "-",
            "NONE",
            "NONE",
            "python3",
            "RETAIN",
            "=",
            "TOOL",
            "KEEP",
            "-",
            "OID",
        ]
    raise RuntimeError(f"Refusing to auto-register unexpected new path: {path}")


def main() -> int:
    root = Path(sys.argv[1]).resolve()
    manifest_path = root / "tests/contracts/reorganization_interfaces.tsv"
    test_path = root / "tests/test_reorganization_contracts.py"

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        parsed = list(csv.reader(f, delimiter="\t"))
    header = parsed[0]
    rows_by_path = {row[0]: list(row) for row in parsed[1:]}

    # Read current git index
    raw_index = subprocess.run(
        ["git", "ls-files", "--stage", "-z"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    skip_non_legacy = {
        "tests/contracts/reorganization_interfaces.tsv",
        "tests/test_reorganization_contracts.py",
        "examples/voxceleb/v1/README.md",
        "examples/voxceleb/v1/run.sh",
        "examples/voxceleb/v1/conf/.gitkeep",
        "examples/voxceleb/v1/local/.gitkeep",
        "examples/voxceleb/v1/slurm/.gitkeep",
        "tools/check_missing.py",
        "examples/voxceleb/v1/local/e4/asr_shard.py",
        "examples/voxceleb/v1/local/e4/finalize.py",
        "examples/voxceleb/v1/local/e4/omni_shard.py",
    }
    facade_legacy_preserve = {
        "scripts/check_missing.py",
        "scripts/e4_asr_shard.py",
        "scripts/e4_dissociation_finalize.py",
        "scripts/e4_qwen3omni_shard.py",
    }
    for rec in raw_index.split(b"\0"):
        if not rec:
            continue
        meta, path_b = rec.split(b"\t", 1)
        mode, oid, _stage = (x.decode("ascii") for x in meta.split(b" "))
        path = path_b.decode("utf-8")
        if path in skip_non_legacy:
            continue
        if path in rows_by_path:
            if path not in facade_legacy_preserve:
                rows_by_path[path][1] = mode
                rows_by_path[path][2] = oid
        else:
            rows_by_path[path] = infer_new_row(path, mode, oid)

    out_buf = io.StringIO(newline="")
    writer = csv.writer(out_buf, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    for path in sorted(rows_by_path):
        writer.writerow(rows_by_path[path])
    new_data = out_buf.getvalue().encode("utf-8")
    manifest_path.write_bytes(new_data)

    hdr_b, body_b = new_data.split(b"\n", 1)
    hdr_b += b"\n"
    n_rows = len(rows_by_path)
    total_len = len(new_data)
    total_sha = hashlib.sha256(new_data).hexdigest()
    hdr_len = len(hdr_b)
    hdr_sha = hashlib.sha256(hdr_b).hexdigest()
    body_len = len(body_b)
    body_sha = hashlib.sha256(body_b).hexdigest()
    blob_oid = git_blob_oid(new_data)

    test_text = test_path.read_text(encoding="utf-8")
    test_text = re.sub(r"assert len\(data\) == [\d_]+", f"assert len(data) == {total_len:_}", test_text, count=1)
    test_text = re.sub(
        r'assert hashlib\.sha256\(data\)\.hexdigest\(\) == \(\n\s+"[0-9a-f]{64}"\n\s+\)',
        f'assert hashlib.sha256(data).hexdigest() == (\n        "{total_sha}"\n    )',
        test_text,
        count=1,
    )
    test_text = re.sub(r"assert len\(header\) == [\d_]+", f"assert len(header) == {hdr_len}", test_text, count=1)
    test_text = re.sub(
        r'assert hashlib\.sha256\(header\)\.hexdigest\(\) == \(\n\s+"[0-9a-f]{64}"\n\s+\)',
        f'assert hashlib.sha256(header).hexdigest() == (\n        "{hdr_sha}"\n    )',
        test_text,
        count=1,
    )
    test_text = re.sub(r"assert len\(row_bytes\) == [\d_]+", f"assert len(row_bytes) == {body_len:_}", test_text, count=1)
    test_text = re.sub(
        r'assert hashlib\.sha256\(row_bytes\)\.hexdigest\(\) == \(\n\s+"[0-9a-f]{64}"\n\s+\)',
        f'assert hashlib.sha256(row_bytes).hexdigest() == (\n        "{body_sha}"\n    )',
        test_text,
        count=1,
    )
    test_text = re.sub(r'assert git_object == "[0-9a-f]{40}"', f'assert git_object == "{blob_oid}"', test_text, count=1)
    test_text = re.sub(r"assert len\(body\) == \d+", f"assert len(body) == {n_rows}", test_text, count=1)
    test_text = re.sub(
        r"assert paths == sorted\(paths\) and len\(set\(paths\)\) == \d+",
        f"assert paths == sorted(paths) and len(set(paths)) == {n_rows}",
        test_text,
        count=1,
    )
    test_path.write_text(test_text, encoding="utf-8")
    print(f"Synced manifest: rows={n_rows} len={total_len} blob={blob_oid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
