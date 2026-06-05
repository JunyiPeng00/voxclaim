from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import DEFAULT_STAGE6_CONFIG, add_voxprofile_to_path, resolve_voxprofile_root


def load_stage6(config_path: Path | None = None, voxprofile_root: Path | None = None) -> tuple[Any, Any]:
    root = resolve_voxprofile_root(voxprofile_root)
    add_voxprofile_to_path(root)
    from benchmark.config import load_config
    from benchmark.dataset import load_stage6_indexes

    cfg = load_config(Path(config_path or DEFAULT_STAGE6_CONFIG))
    indexes = load_stage6_indexes(
        cfg.raw_manifest_path,
        cfg.clean_speaker_cards_path,
        cfg.triplets_train_path,
        cfg.triplets_val_path,
        cfg.triplets_test_path,
    )
    return cfg, indexes


def resolve_trial_path(config: Any, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config.repo_root / path).resolve()


def trial_path_to_utt_id(value: str, corpus: str = "voxceleb1") -> str:
    normalized = str(value).strip()
    if normalized.endswith(".wav"):
        normalized = normalized[:-4]
    normalized = normalized.lstrip("/")
    return f"{corpus}/{normalized}"


def read_trials(trial_path: Path, corpus: str = "voxceleb1", max_trials: int | None = None) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    with trial_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 3:
                raise ValueError(f"Invalid trial line {line_number} in {trial_path}: {line!r}")
            label = parts[2].lower()
            if label not in {"target", "nontarget"}:
                raise ValueError(f"Invalid label line {line_number} in {trial_path}: {label}")
            trials.append(
                {
                    "utt1": trial_path_to_utt_id(parts[0], corpus),
                    "utt2": trial_path_to_utt_id(parts[1], corpus),
                    "source_utt1": parts[0],
                    "source_utt2": parts[1],
                    "label": label,
                    "target": label == "target",
                }
            )
            if max_trials is not None and len(trials) >= max_trials:
                break
    return trials


def vox1o_trials(config: Any, max_trials: int | None = None) -> list[dict[str, Any]]:
    path = resolve_trial_path(config, config.sv_trials["voxceleb_o_trials_path"])
    return read_trials(path, "voxceleb1", max_trials=max_trials)


def trial_records(raw_by_utt: dict[str, dict[str, Any]], trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    utt_ids = sorted({trial["utt1"] for trial in trials} | {trial["utt2"] for trial in trials})
    missing = [utt_id for utt_id in utt_ids if utt_id not in raw_by_utt]
    if missing:
        raise KeyError(f"Missing {len(missing)} trial utterances from raw manifest; first={missing[:5]}")
    return [dict(raw_by_utt[utt_id]) for utt_id in utt_ids]


def voxceleb2_records(
    raw_by_utt: dict[str, dict[str, Any]],
    *,
    utterances_per_speaker: int | None = None,
    max_speakers: int | None = None,
) -> list[dict[str, Any]]:
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in raw_by_utt.values():
        if str(record.get("corpus")) == "voxceleb2":
            by_speaker[str(record["speaker_id"])].append(dict(record))
    speaker_ids = sorted(by_speaker)
    if max_speakers is not None:
        speaker_ids = speaker_ids[: int(max_speakers)]
    records: list[dict[str, Any]] = []
    for speaker_id in speaker_ids:
        speaker_records = sorted(by_speaker[speaker_id], key=lambda row: str(row["utt_id"]))
        if utterances_per_speaker is not None:
            speaker_records = speaker_records[: int(utterances_per_speaker)]
        records.extend(speaker_records)
    return records


def shard_records(records: list[dict[str, Any]], shard_id: int, num_shards: int, max_records: int | None = None) -> list[dict[str, Any]]:
    if max_records is not None:
        records = records[: int(max_records)]
    if num_shards <= 1:
        return records
    return [record for index, record in enumerate(records) if index % int(num_shards) == int(shard_id)]


def records_for_split(
    split: str,
    config: Any,
    raw_by_utt: dict[str, dict[str, Any]],
    *,
    max_trials: int | None = None,
    max_records: int | None = None,
    cohort_utterances_per_speaker: int | None = None,
    max_cohort_speakers: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    if split == "vox1o":
        trials = vox1o_trials(config, max_trials=max_trials)
        records = trial_records(raw_by_utt, trials)
        if max_records is not None:
            keep = {str(record["utt_id"]) for record in records[: int(max_records)]}
            records = [record for record in records if str(record["utt_id"]) in keep]
        return records, trials
    if split in {"vox2_train", "vox2_cohort"}:
        records = voxceleb2_records(
            raw_by_utt,
            utterances_per_speaker=cohort_utterances_per_speaker if split == "vox2_cohort" else None,
            max_speakers=max_cohort_speakers if split == "vox2_cohort" else None,
        )
        if max_records is not None:
            records = records[: int(max_records)]
        return records, None
    raise ValueError(f"Unsupported split={split!r}")

