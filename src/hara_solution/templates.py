"""Template generation for hazardous event and public reasoning summaries."""

from __future__ import annotations

from typing import Any

from .constants import ASIL_FIELD, C_FIELD, E_FIELD, S_FIELD


def hazardous_event(inp: dict[str, Any], road_subtype: str) -> str:
    road = str(inp.get("Road Layout", ""))
    manoeuvre = str(inp.get("Manoeuvre", ""))
    ego_speed = str(inp.get("ego vehicle speed", ""))
    other_speed = str(inp.get("other vehicle speed", ""))
    relative_position = str(inp.get("relative position", ""))
    nearby = str(inp.get("Nearby elements", ""))

    if manoeuvre == "静止" or ego_speed == "0kph":
        motion = f"{ego_speed}行驶"
    else:
        motion = f"{manoeuvre}{ego_speed}行驶"

    if nearby == "机动车":
        target = f"{relative_position}以{other_speed}速度行驶车辆"
    else:
        target = f"{relative_position}以{other_speed}行驶弱势交通参与者"

    return f"{road}{road_subtype}，车辆以{motion}，此时我车非预期驱动，导致与{target}发生碰撞"


def public_reasoning(
    inp: dict[str, Any],
    output: dict[str, str],
    *,
    vote_source: str,
    confidence: float,
) -> str:
    source_text = "训练集中同输入组合" if vote_source == "exact" else "训练集中相似场景"
    return (
        f"场景为{inp.get('Road Layout')}、{inp.get('Manoeuvre')}、自车速度{inp.get('ego vehicle speed')}，"
        f"目标为{inp.get('Nearby elements')}且相对位置为{inp.get('relative position')}。"
        f"非预期驱动力会使本车继续向前运动，主要危害判定为{output.get('Possible Hazard')}，"
        f"受风险人员为{output.get('Persons at risk')}"
        f"{source_text}给出的风险参数置信度约为{confidence:.2f}，"
        f"因此采用E={output.get(E_FIELD)}、S={output.get(S_FIELD)}、C={output.get(C_FIELD)}，"
        f"并得到ASIL={output.get(ASIL_FIELD)}、FTTI={output.get('FTTI')}。"
    )

