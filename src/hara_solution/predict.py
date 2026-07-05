"""Command-line entrypoint for HARA prediction."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
from typing import Any

from .config import load_config
from .data import append_jsonl, load_json, read_jsonl, validate_records
from .llm import LLMClient
from .kb import KnowledgeRetriever, load_kb
from .predictor import HaraPredictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict CCL HARA outputs.")
    parser.add_argument("--train", required=True, help="Path to train.json")
    parser.add_argument("--input", required=True, help="Path to val.json or test.json")
    parser.add_argument("--output", required=True, help="Path to output JSONL")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML path")
    parser.add_argument("--limit", type=int, default=None, help="Optional record limit for smoke runs")
    parser.add_argument("--force", action="store_true", help="Overwrite output instead of resuming")
    parser.add_argument("--disable-llm", action="store_true", help="Do not call remote LLM")
    parser.add_argument("--only-low-confidence-llm", action="store_true", help="Call LLM only for low-confidence records")
    parser.add_argument("--allow-llm-label-updates", action="store_true", help="Allow LLM to overwrite calibrated risk labels")
    parser.add_argument("--require-llm", action="store_true", help="Fail if the LLM API is unavailable or a call fails")
    parser.add_argument("--strict-output-only", action="store_true", help="Write only id and output")
    parser.add_argument("--knowledge-base", default="knowledge_base/knowledge_base.jsonl", help="Optional retrieval KB JSONL")
    parser.add_argument(
        "--reflection-base",
        default="knowledge_base/mistake_reflections.jsonl",
        help="Optional mistake reflection KB JSONL; set to empty string to disable",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config if Path(args.config).exists() else None)

    train_records = load_json(args.train)
    input_records = load_json(args.input)
    validate_records(train_records, require_output=True)
    validate_records(input_records, require_output=False)
    if args.limit is not None:
        input_records = input_records[: args.limit]

    output_path = Path(args.output)
    if args.force and output_path.exists():
        output_path.unlink()

    completed_ids = {row.get("id") for row in read_jsonl(output_path)}
    pending = [row for row in input_records if row.get("id") not in completed_ids]

    llm_client = None
    if not args.disable_llm:
        cache_path = Path(args.config).parent.parent / config.cache_path if Path(args.config).exists() else Path(config.cache_path)
        llm_client = LLMClient(
            model=config.model,
            timeout_sec=config.request_timeout_sec,
            cache_path=cache_path,
        )
    if args.require_llm and (args.disable_llm or llm_client is None or not llm_client.available):
        raise SystemExit(
            "LLM is required for final submission. Set OPENAI_BASE_URL/OPENAI_API_KEY "
            "and do not pass --disable-llm."
        )

    predictor = HaraPredictor(
        train_records,
        knn_k=config.knn_k,
        llm_client=llm_client,
        llm_low_confidence_threshold=config.llm_low_confidence_threshold,
        llm_every_record=not args.only_low_confidence_llm and config.llm_every_record,
        llm_update_labels=args.allow_llm_label_updates or config.llm_update_labels,
        require_llm_success=args.require_llm,
        knowledge_retriever=load_retriever(args.knowledge_base, args.reflection_base),
    )

    print(
        f"Loaded train={len(train_records)} input={len(input_records)} pending={len(pending)} "
        f"llm={'on' if llm_client and llm_client.available else 'off'}"
    )

    if not pending:
        return 0

    max_workers = max(1, int(os.getenv("HARA_MAX_WORKERS", str(config.max_workers))))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_id = {executor.submit(predictor.predict_one, row): row.get("id") for row in pending}
        failed_ids: list[Any] = []
        for completed, future in enumerate(as_completed(future_to_id), start=1):
            try:
                prediction = future.result()
            except Exception as exc:
                failed_id = future_to_id[future]
                failed_ids.append(failed_id)
                print(f"Failed record {failed_id}: {exc}")
                continue
            row: dict[str, Any] = predictor.strict_record(prediction) if args.strict_output_only else prediction
            append_jsonl(output_path, [row])
            if completed % 50 == 0 or completed == len(future_to_id):
                print(f"Progress: {completed}/{len(future_to_id)} completed")

    if failed_ids:
        raise RuntimeError(f"{len(failed_ids)} records failed: {failed_ids[:20]}")

    print(f"Wrote {len(pending)} records to {output_path}")
    return 0


def load_retriever(path: str, reflection_path: str = "") -> KnowledgeRetriever | None:
    entries: list[dict[str, Any]] = []
    for raw_path in [path, reflection_path]:
        if not raw_path:
            continue
        kb_path = Path(raw_path)
        if kb_path.exists():
            entries.extend(load_kb(kb_path))
    return KnowledgeRetriever(entries) if entries else None


if __name__ == "__main__":
    raise SystemExit(main())
