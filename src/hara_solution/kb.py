"""Build and retrieve a train-only HARA knowledge base."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .constants import ASIL_FIELD, C_FIELD, E_FIELD, RISK_FIELDS, S_FIELD
from .data import input_key, parse_distance_m, parse_speed_kph, relative_kind
from .index import feature_distance
from .rules import possible_hazard, persons_at_risk


@dataclass(frozen=True)
class KnowledgeEntry:
    id: str
    kind: str
    title: str
    query_key: str
    content: str
    metadata: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "query_key": self.query_key,
            "content": self.content,
            "metadata": self.metadata,
        }


def load_kb(path: str | Path) -> list[dict[str, Any]]:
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


class KnowledgeRetriever:
    def __init__(self, entries: list[dict[str, Any]]):
        self.entries = entries
        self.case_entries = [entry for entry in entries if entry.get("kind") == "case"]
        self.rule_entries = [entry for entry in entries if entry.get("kind") != "case"]

    def retrieve(self, inp: dict[str, Any], *, k_cases: int = 3, k_rules: int = 4) -> list[dict[str, Any]]:
        scored_cases = []
        for entry in self.case_entries:
            meta_input = entry.get("metadata", {}).get("input")
            if isinstance(meta_input, dict):
                scored_cases.append((feature_distance(inp, meta_input), entry))
        scored_cases.sort(key=lambda item: (item[0], item[1].get("id", "")))

        rule_scores = []
        for entry in self.rule_entries:
            score = rule_relevance(inp, entry)
            rule_scores.append((score, entry))
        rule_scores.sort(key=lambda item: (-item[0], item[1].get("id", "")))

        selected = [entry for _, entry in scored_cases[:k_cases]]
        selected.extend(entry for score, entry in rule_scores[:k_rules] if score > 0)
        return selected


def rule_relevance(inp: dict[str, Any], entry: dict[str, Any]) -> float:
    meta = entry.get("metadata", {})
    score = 0.0
    if meta.get("road_layout") == inp.get("Road Layout"):
        score += 2.0
    if meta.get("nearby_elements") == inp.get("Nearby elements"):
        score += 2.0
    if meta.get("relative_kind") == relative_kind(str(inp.get("relative position", ""))):
        score += 2.0
    if entry.get("kind") in {"global_rule", "asil_rule"}:
        score += 1.0
    return score


def build_entries(train_records: list[dict[str, Any]], *, max_cases_per_bucket: int = 2) -> list[KnowledgeEntry]:
    entries: list[KnowledgeEntry] = []
    entries.extend(global_rule_entries())
    entries.extend(statistical_rule_entries(train_records))
    entries.extend(case_entries(train_records, max_cases_per_bucket=max_cases_per_bucket))
    return entries


def global_rule_entries() -> list[KnowledgeEntry]:
    return [
        KnowledgeEntry(
            id="rule_possible_hazard",
            kind="global_rule",
            title="Possible Hazard rule",
            query_key="possible_hazard relative_position",
            content="相对位置包含“横穿车道”时，危害类型判为非预期驱动导致本车侧撞；其他前方相对位置通常判为非预期驱动导致我车追尾前车。",
            metadata={},
        ),
        KnowledgeEntry(
            id="rule_persons_at_risk",
            kind="global_rule",
            title="Persons at risk rule",
            query_key="nearby_elements persons_at_risk",
            content="周边交通参与者为弱势交通参与者时，风险人员为本车人员和行人；周边交通参与者为机动车时，风险人员为本车人员和前车人员。",
            metadata={},
        ),
        KnowledgeEntry(
            id="rule_qm_outputs",
            kind="asil_rule",
            title="QM consistency rule",
            query_key="ASIL QM Safety Goal FTTI",
            content="当最终ASIL为QM时，安全目标与FTTI均输出“/”；当ASIL不是QM时，安全目标输出“应避免车辆非预期产生驱动力”。",
            metadata={},
        ),
    ]


def statistical_rule_entries(train_records: list[dict[str, Any]]) -> list[KnowledgeEntry]:
    entries: list[KnowledgeEntry] = []

    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    esc_votes: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    ftti_votes: dict[tuple[str, str, str, str], Counter[str]] = defaultdict(Counter)
    for row in train_records:
        inp = row["input"]
        out = row["output"]
        bucket = (inp["Road Layout"], inp["Nearby elements"], relative_kind(inp["relative position"]))
        buckets[bucket].append(row)
        esc_votes[(out[E_FIELD], out[S_FIELD], out[C_FIELD])][out[ASIL_FIELD]] += 1
        ftti_votes[(out[E_FIELD], out[S_FIELD], out[C_FIELD], out[ASIL_FIELD])][out["FTTI"]] += 1

    for idx, (bucket, rows) in enumerate(sorted(buckets.items()), start=1):
        road, nearby, rel_kind = bucket
        counters = {field: Counter(row["output"][field] for row in rows) for field in RISK_FIELDS}
        summary = "；".join(
            f"{field}主要为{counter.most_common(1)[0][0]}({counter.most_common(1)[0][1]}/{len(rows)})"
            for field, counter in counters.items()
        )
        entries.append(
            KnowledgeEntry(
                id=f"stat_bucket_{idx:03d}",
                kind="stat_rule",
                title=f"{road}-{nearby}-{rel_kind} risk statistics",
                query_key=f"{road} {nearby} {rel_kind}",
                content=f"训练集中，{road}、{nearby}、相对位置类型{rel_kind}的场景共有{len(rows)}条。{summary}。",
                metadata={
                    "road_layout": road,
                    "nearby_elements": nearby,
                    "relative_kind": rel_kind,
                    "count": len(rows),
                    "majority": {field: counters[field].most_common(1)[0][0] for field in RISK_FIELDS},
                },
            )
        )

    for idx, (esc, counter) in enumerate(sorted(esc_votes.items()), start=1):
        asil = counter.most_common(1)[0][0]
        entries.append(
            KnowledgeEntry(
                id=f"asil_map_{idx:03d}",
                kind="asil_rule",
                title=f"E/S/C to ASIL {esc}",
                query_key=f"E={esc[0]} S={esc[1]} C={esc[2]}",
                content=f"训练集中风险参数E={esc[0]}、S={esc[1]}、C={esc[2]}时，ASIL多数映射为{asil}，投票分布为{dict(counter)}。",
                metadata={"E": esc[0], "S": esc[1], "C": esc[2], "ASIL": asil, "votes": dict(counter)},
            )
        )

    for idx, (key, counter) in enumerate(sorted(ftti_votes.items()), start=1):
        ftti = counter.most_common(1)[0][0]
        entries.append(
            KnowledgeEntry(
                id=f"ftti_map_{idx:03d}",
                kind="ftti_rule",
                title=f"E/S/C/ASIL to FTTI {key}",
                query_key=f"E={key[0]} S={key[1]} C={key[2]} ASIL={key[3]}",
                content=f"训练集中E={key[0]}、S={key[1]}、C={key[2]}、ASIL={key[3]}时，FTTI多数为{ftti}，分布为{dict(counter)}。",
                metadata={"E": key[0], "S": key[1], "C": key[2], "ASIL": key[3], "FTTI": ftti, "votes": dict(counter)},
            )
        )
    return entries


def case_entries(train_records: list[dict[str, Any]], *, max_cases_per_bucket: int) -> list[KnowledgeEntry]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in train_records:
        inp = row["input"]
        key = (
            inp["Road Layout"],
            inp["Nearby elements"],
            relative_kind(inp["relative position"]),
            inp["ego vehicle speed"],
        )
        groups[key].append(row)

    entries: list[KnowledgeEntry] = []
    entry_idx = 1
    for key, rows in sorted(groups.items()):
        ranked = sorted(rows, key=case_confidence, reverse=True)[:max_cases_per_bucket]
        for row in ranked:
            inp = row["input"]
            out = row["output"]
            entries.append(
                KnowledgeEntry(
                    id=f"case_{entry_idx:04d}",
                    kind="case",
                    title=f"{inp['Road Layout']} {inp['Nearby elements']} {inp['relative position']}",
                    query_key=" ".join(
                        [
                            inp["Road Layout"],
                            inp["Nearby elements"],
                            relative_kind(inp["relative position"]),
                            inp["ego vehicle speed"],
                            inp["other vehicle speed"],
                        ]
                    ),
                    content=(
                        f"相似案例输入：道路={inp['Road Layout']}，工况={inp['Manoeuvre']}，参与者={inp['Nearby elements']}，"
                        f"自车速度={inp['ego vehicle speed']}，他方速度={inp['other vehicle speed']}，相对位置={inp['relative position']}。"
                        f"标注输出：危害事件={out['hazardous event']}；E={out[E_FIELD]}，S={out[S_FIELD]}，"
                        f"C={out[C_FIELD]}，ASIL={out[ASIL_FIELD]}，FTTI={out['FTTI']}。"
                    ),
                    metadata={"input": inp, "output": out, "confidence": case_confidence(row)},
                )
            )
            entry_idx += 1
    return entries


def case_confidence(row: dict[str, Any]) -> float:
    inp = row["input"]
    out = row["output"]
    score = 0.0
    if out["Possible Hazard"] == possible_hazard(inp):
        score += 1.0
    if out["Persons at risk"] == persons_at_risk(inp):
        score += 1.0
    if out[ASIL_FIELD] == "QM" and out["FTTI"] == "/":
        score += 0.5
    if out[ASIL_FIELD] != "QM" and out["FTTI"] != "/":
        score += 0.5
    score += parse_speed_kph(inp["ego vehicle speed"]) / 200.0
    score += parse_distance_m(inp["relative position"]) / 500.0
    return score


def write_kb(entries: list[KnowledgeEntry], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for entry in entries:
            f.write(json.dumps(entry.to_json(), ensure_ascii=False, separators=(",", ":")) + "\n")

