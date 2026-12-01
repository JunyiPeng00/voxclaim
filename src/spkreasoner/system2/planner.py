from __future__ import annotations

import json
import re
from typing import Any, Mapping

from .core import TIERS

FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_ALLOWED_REVEAL_VERBS = {"reveal", "query", "call", "invoke"}


def _iter_json_values(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    values: list[Any] = []
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch in "{[":
            try:
                value, end = decoder.raw_decode(text, idx)
                values.append(value)
                idx = end
                continue
            except json.JSONDecodeError:
                pass
        idx += 1
    return values


def parse_planner_actions(text: str) -> list[str]:
    """Parse planner output into canonical reveal/STOP actions.

    Accepted JSON forms include:
    - {"action": "reveal", "tier": "T3"}
    - {"action": "reveal", "arguments": {"tier": "T3"}}
    - {"tool": "compare_T2"}
    - {"name": "STOP"}
    - lists of those objects (raw or inside markdown fences).
    """

    actions: list[str] = []

    def add_payload(payload: Any) -> None:
        if isinstance(payload, list):
            for item in payload:
                add_payload(item)
            return
        if not isinstance(payload, Mapping):
            raise ValueError(f"planner payload is not an object: {payload!r}")
        raw = str(payload.get("action") or payload.get("tool") or payload.get("name") or "").strip()
        args = payload.get("arguments") if isinstance(payload.get("arguments"), Mapping) else {}
        tier = str(payload.get("tier") or args.get("tier") or "").strip()
        if raw.upper() == "STOP":
            actions.append("STOP")
            return
        if raw.startswith("compare_"):
            parsed_tier = raw.split("_", 1)[1]
            if parsed_tier in TIERS:
                actions.append(f"compare_{parsed_tier}")
                return
            raise ValueError(f"unknown compare tier in planner action: {payload!r}")
        if raw.lower() in _ALLOWED_REVEAL_VERBS:
            if tier in TIERS:
                actions.append(f"compare_{tier}")
                return
            raise ValueError(f"missing or invalid tier for reveal action: {payload!r}")
        raise ValueError(f"unknown planner action: {payload!r}")

    fragments = [text]
    fragments.extend(match.group(1) for match in FENCE_RE.finditer(text))
    errors: list[str] = []
    for fragment in fragments:
        for candidate in _iter_json_values(fragment):
            try:
                add_payload(candidate)
            except Exception as exc:
                errors.append(str(exc))
    deduped: list[str] = []
    for action in actions:
        if action not in deduped:
            deduped.append(action)
    if deduped:
        return deduped
    raise ValueError(f"no valid planner action parsed; errors={errors[:3]}")


def fixed_policy_for_budget(budget: int) -> list[str]:
    return [f"compare_{tier}" for tier in TIERS[: max(1, min(int(budget), len(TIERS)))]]
