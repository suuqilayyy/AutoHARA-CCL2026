"""Empirical risk model trained from multiple feature projections."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Any, Callable

from .constants import ASIL_FIELD, C_FIELD, E_FIELD, RISK_FIELDS, S_FIELD
from .data import input_key, parse_distance_m, parse_speed_kph, relative_kind
from .rules import build_asil_lookup, stable_majority


Projection = Callable[[dict[str, Any]], tuple[Any, ...]]


@dataclass(frozen=True)
class EmpiricalResult:
    values: dict[str, str]
    candidates: dict[str, list[tuple[str, float]]]
    confidence: float
    source: str = "empirical_ensemble"


class EmpiricalRiskModel:
    """Weighted projection-voting model.

    The official inputs omit latent road subtypes that affect labels in the
    train data. This model smooths exact-key memory with several high-signal
    feature projections, which performs better on held-out rows and unseen
    combinations than exact lookup alone.
    """

    PROJECTION_NAMES = [
        "full",
        "road_near_rel_ego_other",
        "road_rel_ego_other",
        "near_rel_ego_other",
        "ego_other_rel",
        "road_near_rel",
        "near_rel_ego",
        "road_near_man_relkind",
        "relpos",
        "binned",
    ]

    DEFAULT_WEIGHTS = [
        ("full", 20.0),
        ("road_near_rel_ego_other", 5.0),
        ("road_rel_ego_other", 4.0),
        ("near_rel_ego_other", 4.0),
        ("ego_other_rel", 3.0),
        ("road_near_rel", 2.0),
        ("near_rel_ego", 2.0),
        ("road_near_man_relkind", 1.0),
        ("relpos", 0.5),
        ("binned", 1.0),
    ]

    FIELD_WEIGHTS = {
        E_FIELD: DEFAULT_WEIGHTS,
        S_FIELD: [
            ("full", 5.0),
            ("road_near_rel_ego_other", 5.0),
            ("road_rel_ego_other", 4.0),
            ("near_rel_ego_other", 4.0),
            ("ego_other_rel", 3.0),
            ("road_near_rel", 3.0),
            ("near_rel_ego", 2.5),
            ("road_near_man_relkind", 1.0),
            ("relpos", 1.0),
            ("binned", 2.0),
        ],
        C_FIELD: [
            ("full", 10.0),
            ("road_near_rel_ego_other", 8.0),
            ("road_rel_ego_other", 7.0),
            ("near_rel_ego_other", 7.0),
            ("ego_other_rel", 6.0),
            ("road_near_rel", 1.0),
            ("near_rel_ego", 1.0),
            ("road_near_man_relkind", 0.5),
            ("relpos", 0.5),
            ("binned", 1.0),
        ],
        ASIL_FIELD: DEFAULT_WEIGHTS,
        "FTTI": [
            ("full", 10.0),
            ("road_near_rel_ego_other", 8.0),
            ("road_rel_ego_other", 7.0),
            ("near_rel_ego_other", 7.0),
            ("ego_other_rel", 6.0),
            ("road_near_rel", 1.0),
            ("near_rel_ego", 1.0),
            ("road_near_man_relkind", 0.5),
            ("relpos", 0.5),
            ("binned", 1.0),
        ],
    }

    def __init__(self, train_records: list[dict[str, Any]]):
        self.train_records = train_records
        self.projections = build_projections()
        self.labels = {
            field: sorted({str(row["output"][field]) for row in train_records})
            for field in RISK_FIELDS
        }
        self.global_votes = {field: Counter() for field in RISK_FIELDS}
        self.maps: dict[str, dict[str, dict[tuple[Any, ...], Counter[str]]]] = {
            field: {name: defaultdict(Counter) for name in self.PROJECTION_NAMES}
            for field in RISK_FIELDS
        }
        for row in train_records:
            inp = row["input"]
            for field in RISK_FIELDS:
                label = str(row["output"][field])
                self.global_votes[field][label] += 1
                for name in self.PROJECTION_NAMES:
                    self.maps[field][name][self.projections[name](inp)][label] += 1
        self.asil_lookup = build_asil_lookup(train_records)

    def predict(self, inp: dict[str, Any]) -> EmpiricalResult:
        values: dict[str, str] = {}
        candidates: dict[str, list[tuple[str, float]]] = {}
        confidences: list[float] = []

        for field in [E_FIELD, S_FIELD, C_FIELD]:
            ranked = self.rank_field(inp, field)
            values[field] = ranked[0][0]
            candidates[field] = ranked[:5]
            confidences.append(ranked[0][1])

        esc = (values[E_FIELD], values[S_FIELD], values[C_FIELD])
        if esc in self.asil_lookup:
            values[ASIL_FIELD] = self.asil_lookup[esc]
            candidates[ASIL_FIELD] = [(values[ASIL_FIELD], 1.0)]
            confidences.append(1.0)
        else:
            ranked = self.rank_field(inp, ASIL_FIELD)
            values[ASIL_FIELD] = ranked[0][0]
            candidates[ASIL_FIELD] = ranked[:5]
            confidences.append(ranked[0][1])

        if values[ASIL_FIELD] == "QM":
            values["FTTI"] = "/"
            candidates["FTTI"] = [("/", 1.0)]
            confidences.append(1.0)
        else:
            ranked = self.rank_field(inp, "FTTI")
            values["FTTI"] = ranked[0][0]
            candidates["FTTI"] = ranked[:5]
            confidences.append(ranked[0][1])

        return EmpiricalResult(
            values=values,
            candidates=candidates,
            confidence=sum(confidences) / len(confidences),
        )

    def rank_field(self, inp: dict[str, Any], field: str) -> list[tuple[str, float]]:
        score: Counter[str] = Counter()
        label_count = max(1, len(self.labels[field]))
        for name, weight in self.FIELD_WEIGHTS.get(field, self.DEFAULT_WEIGHTS):
            key = self.projections[name](inp)
            counter = self.maps[field][name].get(key)
            if not counter:
                continue
            total = sum(counter.values())
            confidence_boost = math.log1p(total)
            for label, count in counter.items():
                smoothed = (count + 0.15) / (total + 0.15 * label_count)
                score[label] += weight * smoothed * confidence_boost

        global_total = sum(self.global_votes[field].values()) or 1
        for label, count in self.global_votes[field].items():
            score[label] += 0.15 * count / global_total

        if not score:
            label = stable_majority(self.global_votes[field])
            return [(label, 1.0)]

        total_score = sum(score.values()) or 1.0
        ranked = sorted(score.items(), key=lambda item: (-item[1], item[0]))
        return [(label, value / total_score) for label, value in ranked]


def build_projections() -> dict[str, Projection]:
    return {
        "full": lambda inp: input_key(inp),
        "road_near_rel_ego_other": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            inp["relative position"],
            inp["ego vehicle speed"],
            inp["other vehicle speed"],
        ),
        "road_rel_ego_other": lambda inp: (
            inp["Road Layout"],
            inp["relative position"],
            inp["ego vehicle speed"],
            inp["other vehicle speed"],
        ),
        "near_rel_ego_other": lambda inp: (
            inp["Nearby elements"],
            inp["relative position"],
            inp["ego vehicle speed"],
            inp["other vehicle speed"],
        ),
        "ego_other_rel": lambda inp: (
            inp["ego vehicle speed"],
            inp["other vehicle speed"],
            inp["relative position"],
        ),
        "road_near_rel": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            inp["relative position"],
        ),
        "near_rel_ego": lambda inp: (
            inp["Nearby elements"],
            inp["relative position"],
            inp["ego vehicle speed"],
        ),
        "road_near_man_relkind": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            inp["Manoeuvre"],
            relative_kind(inp["relative position"]),
        ),
        "relpos": lambda inp: (inp["relative position"],),
        "binned": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
            speed_bin(inp["ego vehicle speed"]),
            speed_bin(inp["other vehicle speed"]),
        ),
    }


def speed_bin(speed: Any) -> str:
    value = parse_speed_kph(speed)
    if value == 0:
        return "0"
    if value <= 10:
        return "low"
    if value <= 30:
        return "mid"
    if value <= 60:
        return "urban"
    return "high"


def distance_bin(relative_position: Any) -> str:
    value = parse_distance_m(relative_position)
    if value <= 5:
        return "<=5"
    if value <= 11:
        return "<=11"
    if value <= 22:
        return "<=22"
    if value <= 50:
        return "<=50"
    return ">50"
