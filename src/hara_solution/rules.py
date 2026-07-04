"""Deterministic rules and consistency post-processing."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .constants import (
    ASIL_FIELD,
    C_FIELD,
    E_FIELD,
    HAZARD_REAR_END,
    HAZARD_SIDE,
    NO_VALUE,
    OUTPUT_FIELDS,
    PERSONS_VEHICLE,
    PERSONS_WEAK,
    SAFETY_GOAL,
    S_FIELD,
)


def possible_hazard(inp: dict[str, Any]) -> str:
    if "横穿车道" in str(inp.get("relative position", "")):
        return HAZARD_SIDE
    return HAZARD_REAR_END


def persons_at_risk(inp: dict[str, Any]) -> str:
    if inp.get("Nearby elements") == "弱势交通参与者":
        return PERSONS_WEAK
    return PERSONS_VEHICLE


def build_asil_lookup(train_records: list[dict[str, Any]]) -> dict[tuple[str, str, str], str]:
    votes: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for row in train_records:
        out = row["output"]
        key = (str(out[E_FIELD]), str(out[S_FIELD]), str(out[C_FIELD]))
        votes[key][str(out[ASIL_FIELD])] += 1
    return {key: stable_majority(counter) for key, counter in votes.items()}


def stable_majority(counter: Counter[str], default: str = NO_VALUE) -> str:
    if not counter:
        return default
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


def canonical_asil(e_value: str, s_value: str, c_value: str) -> str:
    """Fallback ASIL table for unseen E/S/C combinations."""

    if s_value in {"0", NO_VALUE} or c_value in {"0", NO_VALUE}:
        return "QM"
    try:
        e = int(e_value)
        s = int(s_value)
        c = int(c_value)
    except ValueError:
        return "QM"

    score = e + s + c
    if score <= 6:
        return "QM"
    if score == 7:
        return "A"
    if score == 8:
        return "B"
    return "C"


def normalize_output(
    inp: dict[str, Any],
    output: dict[str, str],
    asil_lookup: dict[tuple[str, str, str], str] | None = None,
    ftti_fallback: str = ">900",
) -> dict[str, str]:
    """Apply field rules and keep risk outputs internally consistent."""

    out = {field: str(output.get(field, "")).strip() for field in OUTPUT_FIELDS}
    out["Possible Hazard"] = possible_hazard(inp)
    out["Persons at risk"] = persons_at_risk(inp)

    esc = (out[E_FIELD], out[S_FIELD], out[C_FIELD])
    if asil_lookup and esc in asil_lookup:
        out[ASIL_FIELD] = asil_lookup[esc]
    elif not out[ASIL_FIELD]:
        out[ASIL_FIELD] = canonical_asil(*esc)

    if out[ASIL_FIELD] == "QM":
        out["Safety Goal"] = NO_VALUE
        out["FTTI"] = NO_VALUE
    else:
        out["Safety Goal"] = SAFETY_GOAL
        if not out["FTTI"] or out["FTTI"] == NO_VALUE:
            out["FTTI"] = ftti_fallback

    for field in OUTPUT_FIELDS:
        if out[field] == "":
            out[field] = NO_VALUE if field in {"Safety Goal", "FTTI"} else "未知"
    return out

