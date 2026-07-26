from __future__ import annotations

import json
import re
from typing import Any, Mapping

from .core import TIERS

ACTION_RE = re.compile(r"\{[^{}]*\"(?:action|tool|name)\"[^{}]*\}", re.DOTALL)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_planner_actions(text: str) -> list[str]:
    """Parse schema-ish planner output into reveal/STOP actions.

    Accepted JSON forms include {"action": "reveal", "tier": "T3"},
    {"tool": "compare_T2"}, {"name": "STOP"}, or lists of those objects.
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
            tier = raw.split("_", 1)[1]
        if raw.lower() == "reveal" and tier:
            pass
        if tier in TIERS:
            actions.append(f"compare_{tier}")
            return
        raise ValueError(f"unknown planner action: {payload!r}")

    fragments = [text]
    fragments.extend(match.group(1) for match in FENCE_RE.finditer(text))
    errors: list[str] = []
    for fragment in fragments:
        try:
            add_payload(json.loads(fragment))
        except Exception as exc:
            errors.append(str(exc))
        for match in ACTION_RE.finditer(fragment):
            try:
                add_payload(json.loads(match.group(0)))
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
