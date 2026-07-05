"""Build public mistake-reflection knowledge from cross-validation errors."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from typing import Any

from .config import load_config
from .data import read_jsonl, relative_kind
from .llm import LLMClient


def reflection_entry(row: dict[str, Any], reflection: str) -> dict[str, Any]:
    inp = row["input"]
    record_id = str(row.get("id", ""))
    split = str(row.get("split", ""))
    fold = row.get("fold", "")
    diff_fields = "+".join(sorted(row.get("diff", {})))
    return {
        "id": f"reflect_{split}_fold{fold}_{record_id}",
        "kind": "mistake_reflection",
        "title": f"Cross-val reflection for {record_id}",
        "query_key": " ".join(
            [
                inp.get("Road Layout", ""),
                inp.get("Nearby elements", ""),
                inp.get("Manoeuvre", ""),
                inp.get("ego vehicle speed", ""),
                inp.get("other vehicle speed", ""),
                inp.get("relative position", ""),
                diff_fields,
            ]
        ),
        "content": f"【五折错误反思】历史易错案例 {record_id}：{reflection}",
        "metadata": {
            "target_id": record_id,
            "source_split": split,
            "fold": fold,
            "input": inp,
            "road_layout": inp.get("Road Layout", ""),
            "nearby_elements": inp.get("Nearby elements", ""),
            "relative_kind": relative_kind(str(inp.get("relative position", ""))),
            "pred": row.get("pred", {}),
            "gold": row.get("gold", {}),
            "diff": row.get("diff", {}),
            "reflection": reflection,
        },
    }


def heuristic_reflection(row: dict[str, Any]) -> str:
    inp = row["input"]
    diff = row.get("diff", {})
    parts = [
        f"该样本在{inp.get('Road Layout')}、{inp.get('Nearby elements')}、{inp.get('relative position')}组合下发生误判",
        "后续遇到相似输入时应优先参考同组合或近邻案例的真值分布",
    ]
    if "FTTI" in diff:
        parts.append("尤其要保持FTTI与ASIL及近距离/速度条件一致")
    if "Control ability 'C'" in diff:
        parts.append("控制能力C需要结合速度、距离和横穿/跟车关系重新校准")
    return "；".join(parts) + "。"


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_one_reflection(
    row: dict[str, Any],
    *,
    llm_client: LLMClient | None,
    require_llm: bool,
) -> dict[str, Any]:
    reflection = None
    if llm_client and llm_client.available:
        reflection = llm_client.reflect_mistake(row)
    if not reflection:
        if require_llm:
            raise RuntimeError(f"LLM reflection failed for {row.get('id')}")
        reflection = heuristic_reflection(row)
    return reflection_entry(row, reflection)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate reflection KB from cross-validation errors.")
    parser.add_argument("--errors", default="knowledge_base/crossval_errors.jsonl")
    parser.add_argument("--output", default="knowledge_base/mistake_reflections.jsonl")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=0, help="maximum errors to reflect on; <=0 means all")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--retry-rounds", type=int, default=2)
    parser.add_argument("--disable-llm", action="store_true")
    parser.add_argument("--require-llm", action="store_true")
    args = parser.parse_args(argv)

    errors = read_jsonl(args.errors)
    if args.limit > 0:
        errors = errors[: args.limit]

    config = load_config(args.config if Path(args.config).exists() else None)
    llm_client = None
    if not args.disable_llm:
        cache_path = Path(args.config).parent.parent / config.cache_path if Path(args.config).exists() else Path(config.cache_path)
        llm_client = LLMClient(model=config.model, timeout_sec=config.request_timeout_sec, cache_path=cache_path)
    if args.require_llm and (llm_client is None or not llm_client.available):
        raise SystemExit("LLM is required. Set OPENAI_BASE_URL/OPENAI_API_KEY first.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    max_workers = args.max_workers or max(1, int(os.getenv("HARA_MAX_WORKERS", "4")))
    entries: list[dict[str, Any]] = []
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        if max_workers <= 1:
            for row in errors:
                entry = build_one_reflection(row, llm_client=llm_client, require_llm=args.require_llm)
                entries.append(entry)
                f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
                f.flush()
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_index = {
                    executor.submit(
                        build_one_reflection,
                        row,
                        llm_client=llm_client,
                        require_llm=args.require_llm,
                    ): idx
                    for idx, row in enumerate(errors)
                }
                completed: list[tuple[int, dict[str, Any]]] = []
                failed: list[tuple[int, dict[str, Any], str]] = []
                for future in as_completed(future_to_index):
                    idx = future_to_index[future]
                    try:
                        entry = future.result()
                    except Exception as exc:
                        failed.append((idx, errors[idx], str(exc)))
                        print(f"Reflection failed for {errors[idx].get('id')}: {exc}")
                        continue
                    else:
                        completed.append((idx, entry))
                        f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
                        f.flush()

                for retry_round in range(max(0, args.retry_rounds)):
                    if not failed:
                        break
                    print(f"Retrying {len(failed)} failed reflections, round {retry_round + 1}")
                    still_failed: list[tuple[int, dict[str, Any], str]] = []
                    for idx, row, _ in failed:
                        try:
                            entry = build_one_reflection(row, llm_client=llm_client, require_llm=args.require_llm)
                        except Exception as exc:
                            still_failed.append((idx, row, str(exc)))
                            print(f"Reflection retry failed for {row.get('id')}: {exc}")
                            continue
                        completed.append((idx, entry))
                        f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
                        f.flush()
                    failed = still_failed

                if failed:
                    if args.require_llm:
                        raise RuntimeError(f"{len(failed)} reflection records failed: {[row.get('id') for _, row, _ in failed[:20]]}")
                    for idx, row, _ in failed:
                        entry = reflection_entry(row, heuristic_reflection(row))
                        completed.append((idx, entry))
                        f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
                        f.flush()
                entries = [entry for _, entry in sorted(completed, key=lambda item: item[0])]

    print(json.dumps({"errors_used": len(errors), "entries": len(entries), "output": args.output}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
