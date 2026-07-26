from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ENCODERS = [
    "qwen3_omni",
    "kimi_audio",
    "salmonn",
    "audio_flamingo_3",
    "mimo_audio",
    "qwen2_audio",
]

EXPECTED_O_EER = {
    "qwen3_omni": "1.11",
    "kimi_audio": "1.99",
    "salmonn": "2.26",
    "audio_flamingo_3": "9.70",
    "mimo_audio": "11.21",
    "qwen2_audio": "17.05",
}

TRIAL_SETS = ["vox1o", "vox1e", "vox1h"]
DISPLAY = {"vox1o": "O", "vox1e": "E", "vox1h": "H"}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric_path(out_dir: Path, encoder: str, trial_set: str) -> Path:
    return out_dir / "runs" / encoder / f"{trial_set}_sv_metrics.json"


def eer_string(payload: dict[str, Any]) -> str:
    return f"{float(payload['asnorm']['eer_percent']):.2f}"


def cllr_string(payload: dict[str, Any]) -> str:
    return f"{float(payload['asnorm']['cllr_actual']):.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the encoder-probe VoxCeleb1 O/E/H table.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/encoder_probe_oeh"))
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    summary: dict[str, Any] = {"schema_version": "spkreasoner.encoder_probe.oeh_table.v1", "encoders": {}}
    missing: list[str] = []
    sanity_failures: list[dict[str, str]] = []

    rows: list[list[str]] = []
    for encoder in ENCODERS:
        encoder_payload: dict[str, Any] = {}
        for trial_set in TRIAL_SETS:
            path = metric_path(out_dir, encoder, trial_set)
            if not path.exists():
                missing.append(str(path))
                continue
            payload = read_json(path)
            encoder_payload[trial_set] = payload
        if len(encoder_payload) != len(TRIAL_SETS):
            continue

        o_eer = eer_string(encoder_payload["vox1o"])
        expected = EXPECTED_O_EER[encoder]
        if o_eer != expected:
            sanity_failures.append({"encoder": encoder, "expected_o_eer": expected, "actual_o_eer": o_eer})

        row = [encoder]
        for trial_set in TRIAL_SETS:
            payload = encoder_payload[trial_set]
            row.extend([eer_string(payload), cllr_string(payload)])
        rows.append(row)
        summary["encoders"][encoder] = encoder_payload

    summary["o_sanity"] = {
        "expected_o_eer_percent_rounded": EXPECTED_O_EER,
        "status": "ok" if not sanity_failures else "failed",
        "failures": sanity_failures,
    }
    summary["missing"] = missing

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "oeh_metrics_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if missing:
        raise SystemExit(f"Missing metrics files: {missing[:6]}")
    if sanity_failures:
        raise SystemExit(f"O sanity failed: {sanity_failures}")

    header = ["Encoder"]
    for trial_set in TRIAL_SETS:
        label = DISPLAY[trial_set]
        header.extend([f"{label} EER%", f"{label} Cllr"])
    lines = [
        "# Encoder Probe VoxCeleb1 O/E/H",
        "",
        "AS-Norm uses the existing VoxCeleb2 K=10 cohort speaker means with top-300 normalization.",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    (out_dir / "oeh_table.md").write_text("\n".join(lines), encoding="utf-8")
    print(out_dir / "oeh_table.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
