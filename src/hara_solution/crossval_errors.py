"""Export cross-validation mistakes for reflection knowledge building."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from .constants import ASIL_FIELD, C_FIELD, E_FIELD, OUTPUT_FIELDS, RISK_FIELDS, S_FIELD
from .data import load_json, relative_kind, validate_records
from .evaluate import split_by_input_key, split_random
from .predictor import HaraPredictor


def fold_sets(records: list[dict[str, Any]], *, split: str, folds: int, seed: int) -> list[tuple[str, list[list[int]]]]:
    result: list[tuple[str, list[list[int]]]] = []
    if split in {"random", "both"}:
        result.append(("random", split_random(len(records), folds=folds, seed=seed)))
    if split in {"group", "both"}:
        result.append(("group", split_by_input_key(records, folds=folds, seed=seed + 2)))
    return result


def collect_errors(
    records: list[dict[str, Any]],
    *,
    split: str,
    folds: int,
    seed: int,
    knn_k: int,
    include_text_fields: bool,
) -> list[dict[str, Any]]:
    fields = OUTPUT_FIELDS if include_text_fields else RISK_FIELDS
    all_indices = set(range(len(records)))
    errors: list[dict[str, Any]] = []

    for split_name, fold_indices_list in fold_sets(records, split=split, folds=folds, seed=seed):
        for fold_id, fold_indices in enumerate(fold_indices_list):
            test_indices = set(fold_indices)
            train_records = [records[idx] for idx in sorted(all_indices - test_indices)]
            predictor = HaraPredictor(train_records, knn_k=knn_k, llm_client=None)

            for idx in fold_indices:
                record = records[idx]
                risk = predictor.risk_model.predict(record["input"])
                prediction = predictor.predict_one(record)["output"]
                gold = record["output"]
                diff = {
                    field: {"pred": prediction.get(field, ""), "gold": gold.get(field, "")}
                    for field in fields
                    if prediction.get(field, "") != gold.get(field, "")
                }
                if not diff:
                    continue
                vote = predictor.index.vote(record)
                errors.append(
                    {
                        "id": record["id"],
                        "split": split_name,
                        "fold": fold_id,
                        "input": record["input"],
                        "pred": prediction,
                        "gold": gold,
                        "diff": diff,
                        "risk_confidence": risk.confidence,
                        "risk_candidates": risk.candidates,
                        "vote_source": vote.source,
                        "neighbors": [
                            {
                                "id": row.get("id"),
                                "input": row.get("input", {}),
                                "output": {field: row.get("output", {}).get(field, "") for field in RISK_FIELDS},
                            }
                            for row in vote.neighbors[:5]
                        ],
                    }
                )
    errors.sort(key=error_sort_key)
    return errors


def error_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    priority = {
        C_FIELD: 8,
        ASIL_FIELD: 7,
        "FTTI": 6,
        E_FIELD: 5,
        S_FIELD: 4,
    }
    diff = row.get("diff", {})
    score = sum(priority.get(field, 1) for field in diff)
    inp = row.get("input", {})
    return (
        -score,
        row.get("split", ""),
        row.get("fold", 0),
        inp.get("Road Layout", ""),
        inp.get("Nearby elements", ""),
        relative_kind(str(inp.get("relative position", ""))),
        row.get("id", ""),
    )


def summarize(errors: list[dict[str, Any]]) -> dict[str, Any]:
    by_field: Counter[str] = Counter()
    by_split: Counter[str] = Counter()
    by_bucket: Counter[str] = Counter()
    by_pattern: Counter[str] = Counter()

    for row in errors:
        by_split[row["split"]] += 1
        inp = row["input"]
        bucket = "|".join(
            [
                inp.get("Road Layout", ""),
                inp.get("Nearby elements", ""),
                relative_kind(str(inp.get("relative position", ""))),
            ]
        )
        by_bucket[bucket] += 1
        fields = sorted(row["diff"])
        by_pattern["+".join(fields)] += 1
        for field in fields:
            by_field[field] += 1

    return {
        "error_count": len(errors),
        "by_field": dict(by_field.most_common()),
        "by_split": dict(by_split.most_common()),
        "by_bucket_top20": dict(by_bucket.most_common(20)),
        "by_pattern_top20": dict(by_pattern.most_common(20)),
    }


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export train-only cross-validation mistakes.")
    parser.add_argument("--train", default="../train.json")
    parser.add_argument("--output", default="knowledge_base/crossval_errors.jsonl")
    parser.add_argument("--summary-output", default="knowledge_base/crossval_error_summary.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--knn-k", type=int, default=41)
    parser.add_argument("--split", choices=["random", "group", "both"], default="group")
    parser.add_argument("--include-text-fields", action="store_true")
    args = parser.parse_args(argv)

    records = load_json(args.train)
    validate_records(records, require_output=True)
    errors = collect_errors(
        records,
        split=args.split,
        folds=args.folds,
        seed=args.seed,
        knn_k=args.knn_k,
        include_text_fields=args.include_text_fields,
    )
    write_jsonl(args.output, errors)
    summary = summarize(errors)
    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**summary, "output": args.output, "summary_output": args.summary_output}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
