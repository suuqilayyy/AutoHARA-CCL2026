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
        self.reflection_entries = [entry for entry in entries if entry.get("kind") == "mistake_reflection"]
        self.rule_entries = [
            entry
            for entry in entries
            if entry.get("kind") not in {"case", "mistake_reflection"}
        ]
        self.target_entries = {
            (entry.get("metadata", {}).get("target_dataset"), entry.get("metadata", {}).get("target_id")): entry
            for entry in entries
            if entry.get("kind") == "target_topk"
        }

    def retrieve(
        self,
        inp: dict[str, Any],
        *,
        record_id: str | None = None,
        k_cases: int = 3,
        k_reflections: int = 2,
        k_rules: int = 4,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        if record_id:
            for dataset_name in ("test", "val"):
                target = self.target_entries.get((dataset_name, record_id))
                if target:
                    selected.append(target)
                    break

        scored_cases = []
        for entry in self.case_entries:
            meta_input = entry.get("metadata", {}).get("input")
            if isinstance(meta_input, dict):
                scored_cases.append((feature_distance(inp, meta_input), entry))
        scored_cases.sort(key=lambda item: (item[0], item[1].get("id", "")))

        scored_reflections = []
        for entry in self.reflection_entries:
            meta_input = entry.get("metadata", {}).get("input")
            if isinstance(meta_input, dict):
                scored_reflections.append((feature_distance(inp, meta_input), entry))
        scored_reflections.sort(key=lambda item: (item[0], item[1].get("id", "")))

        rule_scores = []
        for entry in self.rule_entries:
            score = rule_relevance(inp, entry)
            rule_scores.append((score, entry))
        rule_scores.sort(key=lambda item: (-item[0], item[1].get("id", "")))

        selected.extend(entry for _, entry in scored_cases[:k_cases])
        selected.extend(entry for distance, entry in scored_reflections[:k_reflections] if distance <= 1.35)
        selected.extend(entry for score, entry in rule_scores[:k_rules] if score > 0)
        return dedupe_entries(selected)


def dedupe_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    result = []
    for entry in entries:
        entry_id = entry.get("id")
        if entry_id in seen:
            continue
        seen.add(entry_id)
        result.append(entry)
    return result


def rule_relevance(inp: dict[str, Any], entry: dict[str, Any]) -> float:
    meta = entry.get("metadata", {})
    score = 0.0
    if meta.get("road_layout") == inp.get("Road Layout"):
        score += 2.0
    if meta.get("nearby_elements") == inp.get("Nearby elements"):
        score += 2.0
    if meta.get("manoeuvre") == inp.get("Manoeuvre"):
        score += 1.5
    if meta.get("other_vehicle_speed") == inp.get("other vehicle speed"):
        score += 1.5
    if meta.get("ego_vehicle_speed") == inp.get("ego vehicle speed"):
        score += 1.5
    if meta.get("relative_kind") == relative_kind(str(inp.get("relative position", ""))):
        score += 2.0
    if meta.get("distance_bin") == distance_bin(inp.get("relative position", "")):
        score += 1.5
    if entry.get("kind") == "control_specialist":
        score += 1.0
    if entry.get("kind") in {"severity_specialist", "control_generalization"}:
        score += 1.0
    if entry.get("kind") in {"global_rule", "asil_rule"}:
        score += 1.0
    return score


def build_entries(train_records: list[dict[str, Any]], *, max_cases_per_bucket: int = 2) -> list[KnowledgeEntry]:
    entries: list[KnowledgeEntry] = []
    entries.extend(global_rule_entries())
    entries.extend(statistical_rule_entries(train_records))
    entries.extend(conflict_entries(train_records))
    entries.extend(severity_specialist_entries(train_records))
    entries.extend(control_specialist_entries(train_records))
    entries.extend(control_generalization_entries(train_records))
    entries.extend(ftti_specialist_entries(train_records))
    entries.extend(template_entries(train_records))
    entries.extend(case_entries(train_records, max_cases_per_bucket=max_cases_per_bucket))
    return entries


def build_input_targeted_entries(
    train_records: list[dict[str, Any]],
    input_records: list[dict[str, Any]],
    *,
    dataset_name: str,
    top_k: int = 5,
) -> list[KnowledgeEntry]:
    entries: list[KnowledgeEntry] = []
    for rec in input_records:
        inp = rec["input"]
        scored = sorted(
            ((feature_distance(inp, row["input"]), row) for row in train_records),
            key=lambda item: (item[0], input_key(item[1])),
        )[:top_k]
        parts = []
        for rank, (distance, row) in enumerate(scored, start=1):
            out = row["output"]
            train_inp = row["input"]
            parts.append(
                f"Top{rank}(distance={distance:.3f}, id={row['id']}): "
                f"道路={train_inp['Road Layout']}，工况={train_inp['Manoeuvre']}，参与者={train_inp['Nearby elements']}，"
                f"自车={train_inp['ego vehicle speed']}，他方={train_inp['other vehicle speed']}，相对位置={train_inp['relative position']}；"
                f"E={out[E_FIELD]}，S={out[S_FIELD]}，C={out[C_FIELD]}，ASIL={out[ASIL_FIELD]}，FTTI={out['FTTI']}，"
                f"危害事件={out['hazardous event']}"
            )
        vote_summary = targeted_vote_summary([row for _, row in scored])
        entries.append(
            KnowledgeEntry(
                id=f"target_{dataset_name}_{rec['id']}",
                kind="target_topk",
                title=f"{dataset_name} {rec['id']} top-{top_k} similar train cases",
                query_key=f"{dataset_name} {rec['id']} {inp['Road Layout']} {inp['Nearby elements']} {inp['relative position']}",
                content=(
                    f"目标样本{rec['id']}的公开输入检索到以下训练集相似案例。"
                    f"相似案例多数分布：{vote_summary}。"
                    + "；".join(parts)
                ),
                metadata={
                    "target_dataset": dataset_name,
                    "target_id": rec["id"],
                    "input": inp,
                    "top_k": [
                        {"distance": distance, "train_id": row["id"], "input": row["input"], "output": row["output"]}
                        for distance, row in scored
                    ],
                    "vote_summary": vote_summary,
                },
            )
        )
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


def conflict_entries(train_records: list[dict[str, Any]]) -> list[KnowledgeEntry]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in train_records:
        groups[input_key(row)].append(row)

    entries: list[KnowledgeEntry] = []
    idx = 1
    for key, rows in sorted(groups.items()):
        if len(rows) <= 1:
            continue
        conflict_fields = {}
        for field in RISK_FIELDS:
            counter = Counter(row["output"][field] for row in rows)
            if len(counter) > 1:
                conflict_fields[field] = dict(counter)
        if not conflict_fields:
            continue
        inp = rows[0]["input"]
        entries.append(
            KnowledgeEntry(
                id=f"conflict_{idx:04d}",
                kind="conflict_case",
                title=f"Conflict distribution for {inp['Road Layout']} {inp['relative position']}",
                query_key=" ".join(str(v) for v in key),
                content=(
                    f"训练集中该完整输入组合出现{len(rows)}次，存在标注分歧。"
                    f"输入为道路={inp['Road Layout']}，工况={inp['Manoeuvre']}，参与者={inp['Nearby elements']}，"
                    f"自车={inp['ego vehicle speed']}，他方={inp['other vehicle speed']}，相对位置={inp['relative position']}。"
                    f"冲突分布：{conflict_fields}。预测时应优先选择多数标签，并保持ASIL、FTTI、Safety Goal一致。"
                ),
                metadata={"input": inp, "count": len(rows), "conflict_fields": conflict_fields},
            )
        )
        idx += 1
    return entries


def control_specialist_entries(train_records: list[dict[str, Any]]) -> list[KnowledgeEntry]:
    buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in train_records:
        inp = row["input"]
        key = (
            inp["Road Layout"],
            inp["Nearby elements"],
            inp["Manoeuvre"],
            inp["other vehicle speed"],
        )
        buckets[key].append(row)

    entries: list[KnowledgeEntry] = []
    idx = 1
    for key, rows in sorted(buckets.items()):
        if len(rows) < 4:
            continue
        road, nearby, manoeuvre, other_speed = key
        counters = {field: Counter(row["output"][field] for row in rows) for field in RISK_FIELDS}
        control = counters[C_FIELD].most_common(1)[0][0]
        asil = counters[ASIL_FIELD].most_common(1)[0][0]
        ftti = counters["FTTI"].most_common(1)[0][0]
        content = (
            f"控制能力专门统计：道路={road}，参与者={nearby}，工况={manoeuvre}，他方速度={other_speed}，"
            f"共{len(rows)}条。该投影在五折反思中用于修正C/ASIL/FTTI，"
            f"C分布={dict(counters[C_FIELD])}，ASIL分布={dict(counters[ASIL_FIELD])}，"
            f"FTTI分布={dict(counters['FTTI'])}，多数为C={control}、ASIL={asil}、FTTI={ftti}。"
        )
        entries.append(
            KnowledgeEntry(
                id=f"control_special_{idx:04d}",
                kind="control_specialist",
                title=f"Control statistics {road} {nearby} {manoeuvre} {other_speed}",
                query_key=" ".join(key),
                content=content,
                metadata={
                    "road_layout": road,
                    "nearby_elements": nearby,
                    "manoeuvre": manoeuvre,
                    "other_vehicle_speed": other_speed,
                    "count": len(rows),
                    "majority": {
                        C_FIELD: control,
                        ASIL_FIELD: asil,
                        "FTTI": ftti,
                    },
                    "votes": {field: dict(counter) for field, counter in counters.items()},
                },
            )
        )
        idx += 1
    return entries


def severity_specialist_entries(train_records: list[dict[str, Any]]) -> list[KnowledgeEntry]:
    buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in train_records:
        inp = row["input"]
        key = (
            inp["Road Layout"],
            inp["Nearby elements"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
        )
        buckets[key].append(row)

    entries: list[KnowledgeEntry] = []
    idx = 1
    for key, rows in sorted(buckets.items()):
        if len(rows) < 5:
            continue
        counter = Counter(row["output"][S_FIELD] for row in rows)
        label, count = counter.most_common(1)[0]
        if count / len(rows) < 0.85:
            continue
        road, nearby, rel_kind, dist_bin = key
        entries.append(
            KnowledgeEntry(
                id=f"severity_special_{idx:04d}",
                kind="severity_specialist",
                title=f"Severity calibration {road} {nearby} {rel_kind} {dist_bin}",
                query_key=" ".join(key),
                content=(
                    f"严重度高置信统计：道路={road}，参与者={nearby}，相对位置类型={rel_kind}，距离段={dist_bin}，"
                    f"共{len(rows)}条，S分布={dict(counter)}，多数标签S={label}。"
                    "该统计来自五折有效的严重度校准特征。"
                ),
                metadata={
                    "road_layout": road,
                    "nearby_elements": nearby,
                    "relative_kind": rel_kind,
                    "distance_bin": dist_bin,
                    "count": len(rows),
                    "majority": {S_FIELD: label},
                    "votes": {S_FIELD: dict(counter)},
                },
            )
        )
        idx += 1
    return entries


def control_generalization_entries(train_records: list[dict[str, Any]]) -> list[KnowledgeEntry]:
    buckets: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in train_records:
        inp = row["input"]
        key = (
            inp["Nearby elements"],
            inp["Manoeuvre"],
            relative_kind(inp["relative position"]),
            distance_bin(inp["relative position"]),
            inp["ego vehicle speed"],
            inp["other vehicle speed"],
        )
        buckets[key].append(row)

    entries: list[KnowledgeEntry] = []
    idx = 1
    for key, rows in sorted(buckets.items()):
        if len(rows) < 4:
            continue
        counters = {field: Counter(row["output"][field] for row in rows) for field in [C_FIELD, ASIL_FIELD, "FTTI"]}
        control, control_count = counters[C_FIELD].most_common(1)[0]
        if control_count / len(rows) < 0.95:
            continue
        nearby, manoeuvre, rel_kind, dist_bin, ego_speed, other_speed = key
        entries.append(
            KnowledgeEntry(
                id=f"control_general_{idx:04d}",
                kind="control_generalization",
                title=f"Control generalization {nearby} {manoeuvre} {rel_kind}",
                query_key=" ".join(key),
                content=(
                    f"控制能力泛化统计：参与者={nearby}，工况={manoeuvre}，相对位置类型={rel_kind}，距离段={dist_bin}，"
                    f"自车速度={ego_speed}，他方速度={other_speed}，共{len(rows)}条。"
                    f"C分布={dict(counters[C_FIELD])}，ASIL分布={dict(counters[ASIL_FIELD])}，FTTI分布={dict(counters['FTTI'])}。"
                    "该统计只在完整输入组合未命中训练集时用于增强新组合泛化。"
                ),
                metadata={
                    "nearby_elements": nearby,
                    "manoeuvre": manoeuvre,
                    "relative_kind": rel_kind,
                    "distance_bin": dist_bin,
                    "ego_vehicle_speed": ego_speed,
                    "other_vehicle_speed": other_speed,
                    "count": len(rows),
                    "majority": {
                        C_FIELD: control,
                        ASIL_FIELD: counters[ASIL_FIELD].most_common(1)[0][0],
                        "FTTI": counters["FTTI"].most_common(1)[0][0],
                    },
                    "votes": {field: dict(counter) for field, counter in counters.items()},
                },
            )
        )
        idx += 1
    return entries


def ftti_specialist_entries(train_records: list[dict[str, Any]]) -> list[KnowledgeEntry]:
    buckets: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in train_records:
        inp = row["input"]
        out = row["output"]
        key = (
            out[ASIL_FIELD],
            relative_kind(inp["relative position"]),
            inp["Road Layout"],
            inp["Nearby elements"],
            speed_bin(inp["ego vehicle speed"]),
            speed_bin(inp["other vehicle speed"]),
        )
        buckets[key].append(row)

    entries: list[KnowledgeEntry] = []
    idx = 1
    for key, rows in sorted(buckets.items()):
        counter = Counter(row["output"]["FTTI"] for row in rows)
        if len(rows) < 3:
            continue
        asil, rel_kind, road, nearby, ego_bin, other_bin = key
        entries.append(
            KnowledgeEntry(
                id=f"ftti_special_{idx:04d}",
                kind="ftti_specialist",
                title=f"FTTI {asil} {road} {nearby} {rel_kind}",
                query_key=" ".join(key),
                content=(
                    f"FTTI专门统计：ASIL={asil}，道路={road}，参与者={nearby}，相对位置类型={rel_kind}，"
                    f"自车速度分箱={ego_bin}，他方速度分箱={other_bin}，共有{len(rows)}条。"
                    f"FTTI分布为{dict(counter)}，多数值为{counter.most_common(1)[0][0]}。"
                ),
                metadata={
                    "ASIL": asil,
                    "relative_kind": rel_kind,
                    "road_layout": road,
                    "nearby_elements": nearby,
                    "ego_speed_bin": ego_bin,
                    "other_speed_bin": other_bin,
                    "count": len(rows),
                    "FTTI_votes": dict(counter),
                    "majority_FTTI": counter.most_common(1)[0][0],
                },
            )
        )
        idx += 1
    return entries


def template_entries(train_records: list[dict[str, Any]]) -> list[KnowledgeEntry]:
    buckets: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    examples: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in train_records:
        inp = row["input"]
        key = (inp["Road Layout"], inp["Nearby elements"], relative_kind(inp["relative position"]))
        event = row["output"]["hazardous event"]
        buckets[key][event] += 1
        examples.setdefault(key, row)

    entries: list[KnowledgeEntry] = []
    idx = 1
    for key, counter in sorted(buckets.items()):
        row = examples[key]
        inp = row["input"]
        top_events = [event for event, _ in counter.most_common(5)]
        entries.append(
            KnowledgeEntry(
                id=f"template_{idx:03d}",
                kind="task1_template",
                title=f"Hazardous event templates for {key}",
                query_key=" ".join(key),
                content=(
                    f"Task1危害事件文本模板库：道路={key[0]}，参与者={key[1]}，相对位置类型={key[2]}。"
                    "标注文本通常遵循“道路+道路子类型，车辆以工况/速度行驶，此时我车非预期驱动，导致与相对位置+目标发生碰撞”。"
                    f"代表模板示例：{'；'.join(top_events)}"
                ),
                metadata={
                    "road_layout": inp["Road Layout"],
                    "nearby_elements": inp["Nearby elements"],
                    "relative_kind": relative_kind(inp["relative position"]),
                    "top_events": top_events,
                },
            )
        )
        idx += 1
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


def targeted_vote_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    return {
        field: dict(Counter(row["output"][field] for row in rows))
        for field in RISK_FIELDS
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
