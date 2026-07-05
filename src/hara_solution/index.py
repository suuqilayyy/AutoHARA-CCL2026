"""Train-set retrieval and weighted voting."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from .constants import OUTPUT_FIELDS, RISK_FIELDS
from .data import input_key, parse_distance_m, parse_speed_kph, relative_kind
from .rules import stable_majority


@dataclass(frozen=True)
class VoteResult:
    values: dict[str, str]
    candidates: dict[str, list[tuple[str, float]]]
    confidence: float
    source: str
    neighbors: list[dict[str, Any]]


class TrainingIndex:
    def __init__(self, train_records: list[dict[str, Any]], *, knn_k: int = 41):
        self.train_records = train_records
        self.knn_k = knn_k
        self.groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in train_records:
            self.groups[input_key(row)].append(row)
        self.global_votes = {
            field: Counter(str(row["output"].get(field, "")) for row in train_records)
            for field in OUTPUT_FIELDS
        }
        self.subtype_votes = self._build_subtype_votes(train_records)

    @staticmethod
    def _build_subtype_votes(records: list[dict[str, Any]]) -> dict[str, Counter[str]]:
        votes: dict[str, Counter[str]] = defaultdict(Counter)
        for row in records:
            inp = row["input"]
            subtype = extract_road_subtype(inp, row["output"].get("hazardous event", ""))
            key = subtype_key(inp)
            votes[key][subtype] += 1
            votes[inp.get("Road Layout", "")][subtype] += 1
            votes["__global__"][subtype] += 1
        return votes

    def vote(self, record: dict[str, Any]) -> VoteResult:
        exact_rows = self.groups.get(input_key(record), [])
        if exact_rows:
            return self._vote_from_rows(exact_rows, source="exact")
        neighbors = [row for _, row in self.nearest(record, self.knn_k)]
        return self._vote_from_rows(neighbors, source="knn")

    def _vote_from_rows(self, rows: list[dict[str, Any]], *, source: str) -> VoteResult:
        if not rows:
            rows = self.train_records
            source = "global"

        values: dict[str, str] = {}
        candidates: dict[str, list[tuple[str, float]]] = {}
        confidences: list[float] = []
        for field in RISK_FIELDS:
            counter = Counter(str(row["output"].get(field, "")) for row in rows)
            total = sum(counter.values()) or 1
            values[field] = stable_majority(counter)
            candidates[field] = [
                (label, count / total)
                for label, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:5]
            ]
            confidences.append(candidates[field][0][1] if candidates[field] else 0.0)
        return VoteResult(
            values=values,
            candidates=candidates,
            confidence=sum(confidences) / len(confidences),
            source=source,
            neighbors=rows[: min(len(rows), 50)],
        )

    def nearest(self, record: dict[str, Any], k: int) -> list[tuple[float, dict[str, Any]]]:
        scored = [(feature_distance(record["input"], row["input"]), row) for row in self.train_records]
        scored.sort(key=lambda item: (item[0], input_key(item[1])))
        return scored[:k]

    def road_subtype(self, inp: dict[str, Any], neighbors: list[dict[str, Any]] | None = None) -> str:
        if neighbors:
            local: Counter[str] = Counter()
            for rank, row in enumerate(neighbors):
                subtype = extract_road_subtype(row["input"], row["output"].get("hazardous event", ""))
                if not subtype:
                    continue
                distance = feature_distance(inp, row["input"])
                local[subtype] += 1.0 / (1.0 + distance + rank * 0.03)
            if local:
                return stable_majority(local, default="")
        keys = [subtype_key(inp), inp.get("Road Layout", ""), "__global__"]
        for key in keys:
            if key in self.subtype_votes and self.subtype_votes[key]:
                return stable_majority(self.subtype_votes[key], default="")
        return ""

    def ftti_fallback(self, record: dict[str, Any]) -> str:
        rows = [row for _, row in self.nearest(record, 25)]
        counter = Counter(
            str(row["output"].get("FTTI", ""))
            for row in rows
            if str(row["output"].get("FTTI", "")) and str(row["output"].get("FTTI", "")) != "/"
        )
        return stable_majority(counter, default=">900")


def subtype_key(inp: dict[str, Any]) -> str:
    return "|".join(
        [
            str(inp.get("Road Layout", "")),
            str(inp.get("Nearby elements", "")),
            relative_kind(str(inp.get("relative position", ""))),
            str(inp.get("Manoeuvre", "")),
        ]
    )


def extract_road_subtype(inp: dict[str, Any], hazardous_event: str) -> str:
    road = str(inp.get("Road Layout", ""))
    text = str(hazardous_event)
    if text.startswith(road) and "，车辆" in text:
        return text[len(road) : text.index("，车辆")]
    return ""


def feature_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    distance = 0.0
    weights = {
        "Road Layout": 3.0,
        "Nearby elements": 3.0,
        "Manoeuvre": 2.0,
        "relative_kind": 2.5,
        "ego vehicle speed": 1.6,
        "other vehicle speed": 1.2,
        "relative position": 2.0,
    }
    for field in ["Road Layout", "Nearby elements", "Manoeuvre"]:
        if a.get(field) != b.get(field):
            distance += weights[field]

    if relative_kind(str(a.get("relative position", ""))) != relative_kind(str(b.get("relative position", ""))):
        distance += weights["relative_kind"]

    rel_a = str(a.get("relative position", ""))
    rel_b = str(b.get("relative position", ""))
    if rel_a != rel_b:
        distance += min(abs(parse_distance_m(rel_a) - parse_distance_m(rel_b)) / 25.0, 2.0)
        distance += 0.5

    distance += min(abs(parse_speed_kph(a.get("ego vehicle speed")) - parse_speed_kph(b.get("ego vehicle speed"))) / 80.0, 1.6)
    distance += min(abs(parse_speed_kph(a.get("other vehicle speed")) - parse_speed_kph(b.get("other vehicle speed"))) / 90.0, 1.2)
    return distance
