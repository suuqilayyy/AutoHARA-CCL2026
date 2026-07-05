"""Build the train-only retrieval knowledge base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_json, validate_records
from .kb import build_entries, build_input_targeted_entries, write_kb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build HARA retrieval knowledge base.")
    parser.add_argument("--train", default="../train.json")
    parser.add_argument("--output", default="knowledge_base/knowledge_base.jsonl")
    parser.add_argument("--max-cases-per-bucket", type=int, default=2)
    parser.add_argument("--manifest", default="knowledge_base/manifest.json")
    parser.add_argument("--target-input", action="append", default=[], help="Optional val/test JSON for target-specific top-k retrieval entries")
    parser.add_argument("--target-top-k", type=int, default=5)
    args = parser.parse_args(argv)

    records = load_json(args.train)
    validate_records(records, require_output=True)
    entries = build_entries(records, max_cases_per_bucket=args.max_cases_per_bucket)
    target_manifest = []
    for target_path in args.target_input:
        target_records = load_json(target_path)
        validate_records(target_records, require_output=False)
        dataset_name = Path(target_path).stem
        target_entries = build_input_targeted_entries(
            records,
            target_records,
            dataset_name=dataset_name,
            top_k=args.target_top_k,
        )
        entries.extend(target_entries)
        target_manifest.append({"path": target_path, "dataset_name": dataset_name, "records": len(target_records), "entries": len(target_entries)})
    write_kb(entries, args.output)

    manifest = {
        "source": "train.json only",
        "train_records": len(records),
        "entry_count": len(entries),
        "target_inputs": target_manifest,
        "output": str(args.output),
        "note": "No val/test labels are used. Optional target-specific entries use only public input fields to precompute similar train cases.",
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
