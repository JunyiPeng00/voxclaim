from __future__ import annotations

from typing import Any, Mapping

import numpy as np

TRAITS = ("gender", "age_range", "accent", "pitch_level")
AGE_ORDER = {"18-25": 0, "25-35": 1, "35-45": 2, "45-60": 3, "60+": 4}
AGE_ORDER_V2 = {
    "child": 0,
    "under_18": 0,
    "18-24": 1,
    "18-25": 1,
    "25-35": 2,
    "35-45": 3,
    "36-45": 3,
    "45-60": 4,
    "46-60": 4,
    "60+": 5,
}
PITCH_ORDER = {"very_low": 0, "low": 1, "mid": 2, "high": 3, "very_high": 4}
T1_WEIGHTS = np.asarray([1.2, 1.0, 1.2, 0.8], dtype=np.float32)
UNKNOWN_TOKENS = {"", "unknown", "unk", "none", "n/a", "<missing>"}


def trait_card(traits: Mapping[str, Any]) -> dict[str, Any]:
    return {"traits": {name: {"value": str(traits.get(name, ""))} for name in TRAITS}}


def extract_trait(card: Mapping[str, Any], key: str) -> str:
    value = (card.get("traits") or {}).get(key)
    if isinstance(value, Mapping):
        value = value.get("value")
    return str(value or "").strip()


def is_known_trait(value: str) -> bool:
    return value.strip().lower() not in UNKNOWN_TOKENS


def t1_score(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    """Legacy v1 bounded categorical similarity (preserved bit-exact for v1 compatibility)."""
    left_gender = extract_trait(left, "gender")
    right_gender = extract_trait(right, "gender")
    left_accent = extract_trait(left, "accent")
    right_accent = extract_trait(right, "accent")
    left_age = extract_trait(left, "age_range")
    right_age = extract_trait(right, "age_range")
    left_pitch = extract_trait(left, "pitch_level")
    right_pitch = extract_trait(right, "pitch_level")

    gender = 1.0 if left_gender == right_gender else 0.0
    accent = 1.0 if left_accent == right_accent else 0.0
    age_a = AGE_ORDER.get(left_age)
    age_b = AGE_ORDER.get(right_age)
    age = (
        1.0 - min(abs(age_a - age_b), 5) / 5.0
        if age_a is not None and age_b is not None
        else float(left_age == right_age)
    )
    pitch_a = PITCH_ORDER.get(left_pitch)
    pitch_b = PITCH_ORDER.get(right_pitch)
    pitch = (
        1.0 - min(abs(pitch_a - pitch_b), 4) / 4.0
        if pitch_a is not None and pitch_b is not None
        else float(left_pitch == right_pitch)
    )
    values = np.asarray([gender, age, accent, pitch], dtype=np.float32)
    return float(np.dot(T1_WEIGHTS, values) / T1_WEIGHTS.sum())


def t1_score_v2(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    """V2 bounded categorical similarity with explicit unknown handling and full age bins.

    Never awards a match for two missing/unknown values; computes weighted similarity strictly
    over known trait pairs and returns both the score and missingness diagnostics.
    """
    left_gender = extract_trait(left, "gender")
    right_gender = extract_trait(right, "gender")
    left_accent = extract_trait(left, "accent")
    right_accent = extract_trait(right, "accent")
    left_age = extract_trait(left, "age_range")
    right_age = extract_trait(right, "age_range")
    left_pitch = extract_trait(left, "pitch_level")
    right_pitch = extract_trait(right, "pitch_level")

    components: list[tuple[str, float | None, float]] = []

    if is_known_trait(left_gender) and is_known_trait(right_gender):
        components.append(("gender", 1.0 if left_gender.lower() == right_gender.lower() else 0.0, float(T1_WEIGHTS[0])))
    else:
        components.append(("gender", None, float(T1_WEIGHTS[0])))

    age_a = AGE_ORDER_V2.get(left_age.lower()) if is_known_trait(left_age) else None
    age_b = AGE_ORDER_V2.get(right_age.lower()) if is_known_trait(right_age) else None
    if age_a is not None and age_b is not None:
        components.append(("age_range", 1.0 - min(abs(age_a - age_b), 5) / 5.0, float(T1_WEIGHTS[1])))
    elif is_known_trait(left_age) and is_known_trait(right_age):
        components.append(("age_range", 1.0 if left_age.lower() == right_age.lower() else 0.0, float(T1_WEIGHTS[1])))
    else:
        components.append(("age_range", None, float(T1_WEIGHTS[1])))

    if is_known_trait(left_accent) and is_known_trait(right_accent):
        components.append(("accent", 1.0 if left_accent.lower() == right_accent.lower() else 0.0, float(T1_WEIGHTS[2])))
    else:
        components.append(("accent", None, float(T1_WEIGHTS[2])))

    pitch_a = PITCH_ORDER.get(left_pitch.lower()) if is_known_trait(left_pitch) else None
    pitch_b = PITCH_ORDER.get(right_pitch.lower()) if is_known_trait(right_pitch) else None
    if pitch_a is not None and pitch_b is not None:
        components.append(("pitch_level", 1.0 - min(abs(pitch_a - pitch_b), 4) / 4.0, float(T1_WEIGHTS[3])))
    elif is_known_trait(left_pitch) and is_known_trait(right_pitch):
        components.append(("pitch_level", 1.0 if left_pitch.lower() == right_pitch.lower() else 0.0, float(T1_WEIGHTS[3])))
    else:
        components.append(("pitch_level", None, float(T1_WEIGHTS[3])))

    known_weight = sum(w for _, val, w in components if val is not None)
    missing_traits = [name for name, val, _ in components if val is None]
    if known_weight <= 0.0:
        score = float("nan")
    else:
        score = sum(val * w for _, val, w in components if val is not None) / known_weight
    return {
        "score": float(score),
        "known_weight_fraction": float(known_weight / float(T1_WEIGHTS.sum())),
        "missing_traits": missing_traits,
        "components": {name: val for name, val, _ in components},
    }
