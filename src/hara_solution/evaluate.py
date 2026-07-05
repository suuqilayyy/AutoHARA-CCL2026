"""Proxy evaluation utilities for local tuning."""

from __future__ import annotations

import argparse
from collections import Counter
import random
from typing import Any

from .constants import ASIL_FIELD, C_FIELD, E_FIELD, RISK_FIELDS, S_FIELD
from .config import load_config
from .data import input_key, load_json, validate_records
from .kb import KnowledgeRetriever, load_kb
from .llm import LLMClient
from .predictor import HaraPredictor


def split_random(n_rows: int, *, folds: int, seed: int) -> list[list[int]]:
    indices = list(range(n_rows))
    random.Random(seed).shuffle(indices)
    return [indices[i::folds] for i in range(folds)]


def split_by_input_key(records: list[dict[str, Any]], *, folds: int, seed: int) -> list[list[int]]:
    keys = sorted({input_key(row) for row in records})
    random.Random(seed).shuffle(keys)
    key_folds = [set(keys[i::folds]) for i in range(folds)]
    return [[idx for idx, row in enumerate(records) if input_key(row) in keyset] for keyset in key_folds]


PredictionPair = tuple[dict[str, Any], dict[str, Any]]


def collect_predictions(
    records: list[dict[str, Any]],
    folds: list[list[int]],
    *,
    knn_k: int,
    llm_client: LLMClient | None = None,
    llm_update_labels: bool = False,
    require_llm_success: bool = False,
    knowledge_retriever: KnowledgeRetriever | None = None,
    limit: int | None = None,
) -> list[PredictionPair]:
    pairs: list[PredictionPair] = []
    all_indices = set(range(len(records)))
    for fold_indices in folds:
        if limit is not None and len(pairs) >= limit:
            break
        test_indices = set(fold_indices)
        train_records = [records[idx] for idx in sorted(all_indices - test_indices)]
        predictor = HaraPredictor(
            train_records,
            knn_k=knn_k,
            llm_client=llm_client,
            llm_every_record=True,
            llm_update_labels=llm_update_labels,
            require_llm_success=require_llm_success,
            knowledge_retriever=knowledge_retriever,
        )
        for idx in fold_indices:
            if limit is not None and len(pairs) >= limit:
                break
            prediction = predictor.predict_one(records[idx])["output"]
            gold = records[idx]["output"]
            pairs.append((prediction, gold))
    return pairs


def evaluate(records: list[dict[str, Any]], folds: list[list[int]], *, knn_k: int) -> dict[str, float]:
    return accuracy_scores(collect_predictions(records, folds, knn_k=knn_k))


def accuracy_scores(pairs: list[PredictionPair]) -> dict[str, float]:
    correct: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for prediction, gold in pairs:
        for field in RISK_FIELDS:
            correct[field] += prediction[field] == gold[field]
            total[field] += 1
    return {field: correct[field] / total[field] for field in RISK_FIELDS}


def macro_f1(pairs: list[PredictionPair], field: str) -> float:
    labels = sorted({str(gold[field]) for _, gold in pairs} | {str(pred[field]) for pred, _ in pairs})
    if not labels:
        return 0.0
    f1_values: list[float] = []
    for label in labels:
        tp = sum(str(pred[field]) == label and str(gold[field]) == label for pred, gold in pairs)
        fp = sum(str(pred[field]) == label and str(gold[field]) != label for pred, gold in pairs)
        fn = sum(str(pred[field]) != label and str(gold[field]) == label for pred, gold in pairs)
        denom = 2 * tp + fp + fn
        f1_values.append(0.0 if denom == 0 else (2 * tp) / denom)
    return sum(f1_values) / len(f1_values)


def weighted_f1(pairs: list[PredictionPair], field: str) -> float:
    labels = sorted({str(gold[field]) for _, gold in pairs} | {str(pred[field]) for pred, _ in pairs})
    if not labels or not pairs:
        return 0.0
    score = 0.0
    for label in labels:
        tp = sum(str(pred[field]) == label and str(gold[field]) == label for pred, gold in pairs)
        fp = sum(str(pred[field]) == label and str(gold[field]) != label for pred, gold in pairs)
        fn = sum(str(pred[field]) != label and str(gold[field]) == label for pred, gold in pairs)
        support = sum(str(gold[field]) == label for _, gold in pairs)
        denom = 2 * tp + fp + fn
        f1 = 0.0 if denom == 0 else (2 * tp) / denom
        score += f1 * support
    return score / len(pairs)


def ftti_value(value: Any) -> float:
    text = str(value).strip()
    if text in {"", "/"}:
        return 0.0
    if text.startswith(">"):
        text = text[1:]
    try:
        return float(text)
    except ValueError:
        return 0.0


def official_proxy_scores(pairs: list[PredictionPair]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for field in [E_FIELD, S_FIELD, C_FIELD, ASIL_FIELD]:
        scores[f"{field}_macro"] = macro_f1(pairs, field)
        scores[f"{field}_weighted"] = weighted_f1(pairs, field)
    if pairs:
        scores["FTTI_MAE"] = sum(
            abs(ftti_value(pred["FTTI"]) - ftti_value(gold["FTTI"]))
            for pred, gold in pairs
        ) / len(pairs)
    else:
        scores["FTTI_MAE"] = 0.0
    return scores


def print_scores(title: str, scores: dict[str, float]) -> None:
    print(title)
    for field in RISK_FIELDS:
        print(f"  {field}: {scores[field] * 100:.2f}%")
    print(f"  average: {sum(scores.values()) / len(scores) * 100:.2f}%")


def print_official_proxy(title: str, scores: dict[str, float]) -> None:
    print(title)
    for field in [E_FIELD, S_FIELD, C_FIELD, ASIL_FIELD]:
        print(
            f"  {field} weighted-F1: {scores[f'{field}_weighted'] * 100:.2f}%"
            f"  macro-F1: {scores[f'{field}_macro'] * 100:.2f}%"
        )
    avg_weighted = sum(scores[f"{field}_weighted"] for field in [E_FIELD, S_FIELD, C_FIELD, ASIL_FIELD]) / 4
    avg_macro = sum(scores[f"{field}_macro"] for field in [E_FIELD, S_FIELD, C_FIELD, ASIL_FIELD]) / 4
    print(f"  average weighted-F1: {avg_weighted * 100:.2f}%")
    print(f"  average macro-F1: {avg_macro * 100:.2f}%")
    print(f"  FTTI MAE: {scores['FTTI_MAE']:.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local proxy evaluation.")
    parser.add_argument("--train", default="../train.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--knn-k", type=int, default=41)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--use-llm", action="store_true", help="Call the configured LLM during evaluation")
    parser.add_argument("--allow-llm-label-updates", action="store_true", help="Allow LLM to overwrite calibrated risk labels")
    parser.add_argument("--require-llm", action="store_true", help="Fail if an LLM call fails")
    parser.add_argument("--knowledge-base", default="knowledge_base/knowledge_base.jsonl", help="Optional retrieval KB JSONL")
    parser.add_argument("--reflection-base", default="knowledge_base/mistake_reflections.jsonl", help="Optional reflection KB JSONL")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only this many held-out rows per split")
    args = parser.parse_args(argv)

    records = load_json(args.train)
    validate_records(records, require_output=True)

    llm_client = None
    if args.use_llm:
        config = load_config(args.config)
        llm_client = LLMClient(model=config.model, timeout_sec=config.request_timeout_sec, cache_path=config.cache_path)
        if args.require_llm and not llm_client.available:
            raise SystemExit("LLM is required. Set OPENAI_BASE_URL/OPENAI_API_KEY first.")

    knowledge_retriever = load_retriever(args.knowledge_base, args.reflection_base) if args.use_llm else None

    random_pairs = collect_predictions(
        records,
        split_random(len(records), folds=args.folds, seed=args.seed),
        knn_k=args.knn_k,
        llm_client=llm_client,
        llm_update_labels=args.allow_llm_label_updates,
        require_llm_success=args.require_llm,
        knowledge_retriever=knowledge_retriever,
        limit=args.limit,
    )
    group_pairs = collect_predictions(
        records,
        split_by_input_key(records, folds=args.folds, seed=args.seed + 2),
        knn_k=args.knn_k,
        llm_client=llm_client,
        llm_update_labels=args.allow_llm_label_updates,
        require_llm_success=args.require_llm,
        knowledge_retriever=knowledge_retriever,
        limit=args.limit,
    )

    print_scores("Random held-out rows accuracy", accuracy_scores(random_pairs))
    print_official_proxy("Random held-out rows official-like proxy", official_proxy_scores(random_pairs))
    print_scores("Held-out input combinations accuracy", accuracy_scores(group_pairs))
    print_official_proxy("Held-out input combinations official-like proxy", official_proxy_scores(group_pairs))
    return 0


def load_retriever(path: str, reflection_path: str = "") -> KnowledgeRetriever | None:
    entries: list[dict[str, Any]] = []
    for raw_path in [path, reflection_path]:
        if not raw_path:
            continue
        rows = load_kb(raw_path)
        if rows:
            entries.extend(rows)
    return KnowledgeRetriever(entries) if entries else None


if __name__ == "__main__":
    raise SystemExit(main())
