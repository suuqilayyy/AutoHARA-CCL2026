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
        "road_near_man_relkind_dist_ego_other",
        "road_near_man_relkind_dist_ego",
        "road_near_relkind_dist_ego_other",
        "near_man_relkind_dist_ego_other",
        "road_near_man_other",
        "road_near_relkind_dist",
        "e_road_man_near_relkind_dist_speeddiff",
        "e_road_near_relkind_dist_speeddiff",
        "e_road_near_relkind_dist_speedbins",
        "e_road_man_near_speedpair",
        "e_road_near_man_speedbins",
        "e_road_near_man_closing",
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
        ("road_near_man_relkind_dist_ego_other", 1.0),
        ("road_near_man_relkind_dist_ego", 1.0),
        ("road_near_relkind_dist_ego_other", 1.0),
        ("near_man_relkind_dist_ego_other", 1.0),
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
            ("road_near_man_relkind_dist_ego_other", 7.0),
            ("road_near_man_relkind_dist_ego", 7.0),
            ("road_near_relkind_dist_ego_other", 7.0),
            ("near_man_relkind_dist_ego_other", 7.0),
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
            ("road_near_man_other", 1.0),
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
        self.exact_votes: dict[tuple[str, ...], dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        self.exact_outputs: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
        self.calibration_votes: dict[str, dict[tuple[Any, ...], Counter[str]]] = {
            E_FIELD: defaultdict(Counter),
            S_FIELD: defaultdict(Counter),
            C_FIELD: defaultdict(Counter),
            "FTTI": defaultdict(Counter),
        }
        for row in train_records:
            key = input_key(row)
            self.exact_outputs[key].append({field: str(row["output"][field]) for field in RISK_FIELDS})
            for field in RISK_FIELDS:
                self.exact_votes[key][field][str(row["output"][field])] += 1
            self.calibration_votes[E_FIELD][
                self.projections["e_road_man_near_relkind_dist_speeddiff"](row["input"])
            ][str(row["output"][E_FIELD])] += 1
            self.calibration_votes[E_FIELD][
                self.projections["e_road_near_man_closing"](row["input"])
            ][str(row["output"][E_FIELD])] += 1
            self.calibration_votes[S_FIELD][self.projections["road_near_relkind_dist"](row["input"])][
                str(row["output"][S_FIELD])
            ] += 1
            self.calibration_votes[C_FIELD][self.projections["near_man_relkind_dist_ego_other"](row["input"])][
                str(row["output"][C_FIELD])
            ] += 1
            ftti = str(row["output"]["FTTI"])
            if ftti != "/":
                self.calibration_votes["FTTI"][
                    self.projections["e_road_man_near_relkind_dist_speeddiff"](row["input"])
                ][ftti] += 1

    def predict(self, inp: dict[str, Any]) -> EmpiricalResult:
        values: dict[str, str] = {}
        candidates: dict[str, list[tuple[str, float]]] = {}
        confidences: list[float] = []

        for field in [E_FIELD, S_FIELD, C_FIELD]:
            ranked = self.rank_field(inp, field)
            values[field] = ranked[0][0]
            candidates[field] = ranked[:5]
            confidences.append(ranked[0][1])

        self.apply_exact_calibration(inp, values, candidates)
        self.apply_high_confidence_calibration(inp, values, candidates)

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
            values["FTTI"] = ftti_expected_label(ranked) or ranked[0][0]
            candidates["FTTI"] = ranked[:5]
            self.apply_ftti_numeric_calibration(inp, values, candidates)
            confidences.append(ranked[0][1])

        return EmpiricalResult(
            values=values,
            candidates=candidates,
            confidence=sum(confidences) / len(confidences),
        )

    def apply_high_confidence_calibration(
        self,
        inp: dict[str, Any],
        values: dict[str, str],
        candidates: dict[str, list[tuple[str, float]]],
    ) -> None:
        """Override only train-supported buckets that improved group CV."""

        e_counter = self.calibration_votes[E_FIELD].get(
            self.projections["e_road_man_near_relkind_dist_speeddiff"](inp),
            Counter(),
        )
        label = confident_label(e_counter, min_count=4, min_ratio=0.6)
        if label is not None and {label, values[E_FIELD]} <= {"3", "4"}:
            values[E_FIELD] = label
            candidates[E_FIELD] = ranked_counter(e_counter)

        e_counter = self.calibration_votes[E_FIELD].get(
            self.projections["e_road_near_man_closing"](inp),
            Counter(),
        )
        label = stable_majority(e_counter)
        total = sum(e_counter.values())
        if total >= 3 and values[E_FIELD] == "4" and label == "3" and e_counter[label] / total >= 0.5:
            values[E_FIELD] = label
            candidates[E_FIELD] = ranked_counter(e_counter)

        s_counter = self.calibration_votes[S_FIELD].get(self.projections["road_near_relkind_dist"](inp), Counter())
        label = confident_label(s_counter, min_count=5, min_ratio=0.85)
        if label is not None:
            values[S_FIELD] = label
            candidates[S_FIELD] = ranked_counter(s_counter)

        if not self.exact_votes.get(input_key(inp)):
            c_counter = self.calibration_votes[C_FIELD].get(
                self.projections["near_man_relkind_dist_ego_other"](inp),
                Counter(),
            )
            label = confident_label(c_counter, min_count=4, min_ratio=0.95)
            if label is not None:
                values[C_FIELD] = label
                candidates[C_FIELD] = ranked_counter(c_counter)

        if should_rescue_low_speed_qm(inp, values):
            values[C_FIELD] = "1"
            candidates[C_FIELD] = [("1", 1.0), ("0", 0.0)]

        if should_rescue_parking_cross_lane_qm(inp, values):
            values[C_FIELD] = "1"
            candidates[C_FIELD] = [("1", 1.0), ("0", 0.0)]

    def apply_exact_calibration(
        self,
        inp: dict[str, Any],
        values: dict[str, str],
        candidates: dict[str, list[tuple[str, float]]],
    ) -> None:
        """Use exact input duplicates only for fields that improved local CV."""

        votes = self.exact_votes.get(input_key(inp))
        if not votes:
            return
        c_votes = votes.get(C_FIELD)
        if c_votes:
            label = stable_majority(c_votes)
            values[C_FIELD] = label
            candidates[C_FIELD] = ranked_counter(c_votes)

    def apply_exact_ftti_calibration(
        self,
        inp: dict[str, Any],
        values: dict[str, str],
        candidates: dict[str, list[tuple[str, float]]],
    ) -> None:
        votes = self.exact_votes.get(input_key(inp))
        if not votes or values.get(ASIL_FIELD) == "QM":
            return
        exact_outputs = self.exact_outputs.get(input_key(inp), [])
        ftti_votes = Counter(
            row["FTTI"]
            for row in exact_outputs
            if row.get(ASIL_FIELD) == values.get(ASIL_FIELD) and row.get("FTTI") != "/"
        )
        if not ftti_votes:
            ftti_votes = Counter(row["FTTI"] for row in exact_outputs if row.get("FTTI") != "/")
        if not ftti_votes:
            return
        label = stable_majority(ftti_votes)
        values["FTTI"] = label
        candidates["FTTI"] = ranked_counter(ftti_votes)

    def apply_ftti_numeric_calibration(
        self,
        inp: dict[str, Any],
        values: dict[str, str],
        candidates: dict[str, list[tuple[str, float]]],
    ) -> None:
        """Use an FTTI-only ordinal bucket when it lowers group-CV MAE."""

        if values.get(ASIL_FIELD) == "QM":
            return
        counter = self.calibration_votes["FTTI"].get(
            self.projections["e_road_man_near_relkind_dist_speeddiff"](inp),
            Counter(),
        )
        total = sum(counter.values())
        if total < 4 or not counter:
            return
        _, top_count = counter.most_common(1)[0]
        if top_count / total < 0.5:
            return
        label = ftti_expected_label(ranked_counter(counter))
        if label is None:
            return
        values["FTTI"] = label
        candidates["FTTI"] = ranked_counter(counter)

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
        "road_near_man_relkind_dist_ego_other": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            inp["Manoeuvre"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
            inp["ego vehicle speed"],
            inp["other vehicle speed"],
        ),
        "road_near_man_relkind_dist_ego": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            inp["Manoeuvre"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
            inp["ego vehicle speed"],
        ),
        "road_near_relkind_dist_ego_other": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
            inp["ego vehicle speed"],
            inp["other vehicle speed"],
        ),
        "near_man_relkind_dist_ego_other": lambda inp: (
            inp["Nearby elements"],
            inp["Manoeuvre"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
            inp["ego vehicle speed"],
            inp["other vehicle speed"],
        ),
        "road_near_man_other": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            inp["Manoeuvre"],
            inp["other vehicle speed"],
        ),
        "road_near_relkind_dist": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
        ),
        "e_road_man_near_relkind_dist_speeddiff": lambda inp: (
            inp["Road Layout"],
            inp["Manoeuvre"],
            inp["Nearby elements"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
            speed_delta_bin(inp),
        ),
        "e_road_near_relkind_dist_speeddiff": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
            speed_delta_bin(inp),
        ),
        "e_road_near_relkind_dist_speedbins": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
            speed_bin(inp["ego vehicle speed"]),
            speed_bin(inp["other vehicle speed"]),
        ),
        "e_road_man_near_speedpair": lambda inp: (
            inp["Road Layout"],
            inp["Manoeuvre"],
            inp["Nearby elements"],
            inp["ego vehicle speed"],
            inp["other vehicle speed"],
        ),
        "e_road_near_man_speedbins": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            inp["Manoeuvre"],
            speed_bin(inp["ego vehicle speed"]),
            speed_bin(inp["other vehicle speed"]),
        ),
        "e_road_near_man_closing": lambda inp: (
            inp["Road Layout"],
            inp["Nearby elements"],
            inp["Manoeuvre"],
            closing_bin(inp),
        ),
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


def speed_delta_bin(inp: dict[str, Any]) -> str:
    delta = parse_speed_kph(inp.get("ego vehicle speed")) - parse_speed_kph(inp.get("other vehicle speed"))
    if delta <= -20:
        return "<=-20"
    if delta < 0:
        return "<0"
    if delta == 0:
        return "0"
    if delta <= 10:
        return "<=10"
    if delta <= 20:
        return "<=20"
    return ">20"


def closing_bin(inp: dict[str, Any]) -> str:
    if relative_kind(str(inp.get("relative position", ""))) == "cross_lane":
        return "cross"
    ego_speed = parse_speed_kph(inp.get("ego vehicle speed"))
    other_speed = parse_speed_kph(inp.get("other vehicle speed"))
    return "closing" if ego_speed > other_speed else "not_closing"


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


def should_rescue_low_speed_qm(inp: dict[str, Any], values: dict[str, str]) -> bool:
    """Prevent a validated low-speed close-distance C=0/QM failure mode."""

    return (
        values.get(C_FIELD) == "0"
        and parse_speed_kph(inp.get("ego vehicle speed")) <= 20
        and parse_speed_kph(inp.get("other vehicle speed")) == 5
        and parse_distance_m(inp.get("relative position")) <= 5
    )


def should_rescue_parking_cross_lane_qm(inp: dict[str, Any], values: dict[str, str]) -> bool:
    """Rescue a validated parking-lot cross-lane pattern from C=0/QM."""

    return (
        values.get(E_FIELD) == "4"
        and values.get(S_FIELD) == "3"
        and values.get(C_FIELD) == "0"
        and inp.get("Road Layout") == "停车场道路"
        and inp.get("Nearby elements") == "弱势交通参与者"
        and inp.get("ego vehicle speed") == "20kph"
        and inp.get("other vehicle speed") == "20kph"
        and str(inp.get("relative position", "")) == "前方横穿车道17m"
    )


def confident_label(counter: Counter[str], *, min_count: int, min_ratio: float) -> str | None:
    total = sum(counter.values())
    if total < min_count or not counter:
        return None
    label, count = counter.most_common(1)[0]
    return label if count / total >= min_ratio else None


def ranked_counter(counter: Counter[str]) -> list[tuple[str, float]]:
    total = sum(counter.values()) or 1
    return [
        (value, count / total)
        for value, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:5]
    ]


def ftti_numeric_value(label: str) -> float:
    text = str(label).strip()
    if text in {"", "/"}:
        return 0.0
    if text.startswith(">"):
        text = text[1:]
    try:
        return float(text)
    except ValueError:
        return 0.0


def ftti_expected_label(ranked: list[tuple[str, float]]) -> str | None:
    distribution = {
        label: probability
        for label, probability in ranked
        if label != "/" and ftti_numeric_value(label) > 0
    }
    if not distribution:
        return None
    return min(
        distribution,
        key=lambda candidate: (
            sum(
                abs(ftti_numeric_value(candidate) - ftti_numeric_value(label)) * probability
                for label, probability in distribution.items()
            ),
            ftti_numeric_value(candidate),
        ),
    )
