from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import DEFAULT_STAGE6_CONFIG, add_voxprofile_to_path, resolve_voxprofile_root


DEFAULT_VOX1_TRIAL_DIR = Path("/scratch/project_465002316/junyi/sv/wespeaker_hubert/examples/voxceleb/v4/data/vox1/trials")
VOX1_TRIAL_KEYS = {
    "vox1o": ("voxceleb_o_trials_path", "vox1_O_cleaned.kaldi"),
    "vox1e": ("voxceleb_e_trials_path", "vox1_E_cleaned.kaldi"),
    "vox1h": ("voxceleb_h_trials_path", "vox1_H_cleaned.kaldi"),
}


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
    ensure_vox1_trial_paths(cfg)
    return cfg, indexes


def resolve_trial_path(config: Any, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config.repo_root / path).resolve()


def ensure_vox1_trial_paths(config: Any) -> None:
    sv_trials = getattr(config, "sv_trials", None)
    if sv_trials is None:
        return
    for key, filename in VOX1_TRIAL_KEYS.values():
        sv_trials.setdefault(key, str(DEFAULT_VOX1_TRIAL_DIR / filename))


def configured_vox1_trial_path(config: Any, trial_set: str) -> Path:
    if trial_set not in VOX1_TRIAL_KEYS:
        raise ValueError(f"Unsupported VoxCeleb1 trial set={trial_set!r}")
    key, filename = VOX1_TRIAL_KEYS[trial_set]
    value = getattr(config, "sv_trials", {}).get(key)
    if value:
        path = resolve_trial_path(config, value)
        if path.exists():
            return path
    fallback = DEFAULT_VOX1_TRIAL_DIR / filename
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Missing {trial_set} trial file: configured={value!r} fallback={fallback}")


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
    return vox1_trials(config, "vox1o", max_trials=max_trials)


def vox1e_trials(config: Any, max_trials: int | None = None) -> list[dict[str, Any]]:
    return vox1_trials(config, "vox1e", max_trials=max_trials)


def vox1h_trials(config: Any, max_trials: int | None = None) -> list[dict[str, Any]]:
    return vox1_trials(config, "vox1h", max_trials=max_trials)


def vox1_trials(config: Any, trial_set: str, max_trials: int | None = None) -> list[dict[str, Any]]:
    path = configured_vox1_trial_path(config, trial_set)
    return read_trials(path, "voxceleb1", max_trials=max_trials)


def trial_records(raw_by_utt: dict[str, dict[str, Any]], trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    utt_ids = sorted({trial["utt1"] for trial in trials} | {trial["utt2"] for trial in trials})
    missing = [utt_id for utt_id in utt_ids if utt_id not in raw_by_utt]
    if missing:
        raise KeyError(f"Missing {len(missing)} trial utterances from raw manifest; first={missing[:5]}")
    return [dict(raw_by_utt[utt_id]) for utt_id in utt_ids]


def trial_delta_records(
    raw_by_utt: dict[str, dict[str, Any]],
    include_trials: list[dict[str, Any]],
    exclude_trials: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    include = {trial["utt1"] for trial in include_trials} | {trial["utt2"] for trial in include_trials}
    exclude = {trial["utt1"] for trial in exclude_trials} | {trial["utt2"] for trial in exclude_trials}
    utt_ids = sorted(include - exclude)
    missing = [utt_id for utt_id in utt_ids if utt_id not in raw_by_utt]
    if missing:
        raise KeyError(f"Missing {len(missing)} trial-delta utterances from raw manifest; first={missing[:5]}")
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
    if split in {"vox1e", "vox1h"}:
        trials = vox1_trials(config, split, max_trials=max_trials)
        records = trial_records(raw_by_utt, trials)
        if max_records is not None:
            keep = {str(record["utt_id"]) for record in records[: int(max_records)]}
            records = [record for record in records if str(record["utt_id"]) in keep]
        return records, trials
    if split == "vox1_eh":
        o_trials = vox1o_trials(config, max_trials=max_trials)
        eh_trials = [
            *vox1e_trials(config, max_trials=max_trials),
            *vox1h_trials(config, max_trials=max_trials),
        ]
        records = trial_delta_records(raw_by_utt, eh_trials, o_trials)
        if max_records is not None:
            records = records[: int(max_records)]
        return records, eh_trials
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
