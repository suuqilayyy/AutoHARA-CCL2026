"""Proxy evaluation utilities for local tuning."""

from __future__ import annotations

import argparse
from collections import Counter
import random
from typing import Any

from .constants import RISK_FIELDS
from .data import input_key, load_json, validate_records
from .predictor import HaraPredictor


def split_random(n_rows: int, *, folds: int, seed: int) -> list[list[int]]:
    indices = list(range(n_rows))
    random.Random(seed).shuffle(indices)
    return [indices[i::folds] for i in range(folds)]


def split_by_input_key(records: list[dict[str, Any]], *, folds: int, seed: int) -> list[list[int]]:
    keys = list({input_key(row) for row in records})
    random.Random(seed).shuffle(keys)
    key_folds = [set(keys[i::folds]) for i in range(folds)]
    return [[idx for idx, row in enumerate(records) if input_key(row) in keyset] for keyset in key_folds]


def evaluate(records: list[dict[str, Any]], folds: list[list[int]], *, knn_k: int) -> dict[str, float]:
    correct: Counter[str] = Counter()
    total: Counter[str] = Counter()
    all_indices = set(range(len(records)))
    for fold_indices in folds:
        test_indices = set(fold_indices)
        train_records = [records[idx] for idx in sorted(all_indices - test_indices)]
        predictor = HaraPredictor(train_records, knn_k=knn_k, llm_client=None)
        for idx in fold_indices:
            prediction = predictor.predict_one(records[idx])["output"]
            gold = records[idx]["output"]
            for field in RISK_FIELDS:
                correct[field] += prediction[field] == gold[field]
                total[field] += 1
    return {field: correct[field] / total[field] for field in RISK_FIELDS}


def print_scores(title: str, scores: dict[str, float]) -> None:
    print(title)
    for field in RISK_FIELDS:
        print(f"  {field}: {scores[field] * 100:.2f}%")
    print(f"  average: {sum(scores.values()) / len(scores) * 100:.2f}%")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local proxy evaluation.")
    parser.add_argument("--train", default="../train.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--knn-k", type=int, default=41)
    args = parser.parse_args(argv)

    records = load_json(args.train)
    validate_records(records, require_output=True)

    random_scores = evaluate(records, split_random(len(records), folds=args.folds, seed=args.seed), knn_k=args.knn_k)
    group_scores = evaluate(records, split_by_input_key(records, folds=args.folds, seed=args.seed + 2), knn_k=args.knn_k)
    print_scores("Random held-out rows", random_scores)
    print_scores("Held-out input combinations", group_scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

