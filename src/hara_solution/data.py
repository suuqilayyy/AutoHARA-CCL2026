"""Data loading, parsing, and JSONL helpers."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Iterable

from .constants import INPUT_FIELDS, OUTPUT_FIELDS


def load_json(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def validate_records(records: list[dict[str, Any]], *, require_output: bool = True) -> None:
    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"record {idx} is not an object")
        if "id" not in row or "input" not in row:
            raise ValueError(f"record {idx} must contain id and input")
        missing_inputs = [field for field in INPUT_FIELDS if field not in row["input"]]
        if missing_inputs:
            raise ValueError(f"record {row.get('id')} missing input fields: {missing_inputs}")
        if require_output:
            if "output" not in row:
                raise ValueError(f"record {row.get('id')} missing output")
            missing_outputs = [field for field in OUTPUT_FIELDS if field not in row["output"]]
            if missing_outputs:
                raise ValueError(f"record {row.get('id')} missing output fields: {missing_outputs}")


def input_key(record_or_input: dict[str, Any]) -> tuple[str, ...]:
    inp = record_or_input.get("input", record_or_input)
    return tuple(str(inp.get(field, "")) for field in INPUT_FIELDS)


def parse_first_int(value: Any, default: int = 0) -> int:
    match = re.search(r"-?\d+", str(value))
    return int(match.group(0)) if match else default


def parse_speed_kph(value: Any) -> int:
    return parse_first_int(value)


def parse_distance_m(relative_position: Any) -> int:
    return parse_first_int(relative_position)


def relative_kind(relative_position: str) -> str:
    if "横穿车道" in relative_position:
        return "cross_lane"
    if "小于安全距离" in relative_position:
        return "less_than_safe"
    if "大于安全距离" in relative_position:
        return "greater_than_safe"
    return "unknown"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

