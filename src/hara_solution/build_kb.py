"""Build the train-only retrieval knowledge base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_json, validate_records
from .kb import build_entries, write_kb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build HARA retrieval knowledge base.")
    parser.add_argument("--train", default="../train.json")
    parser.add_argument("--output", default="knowledge_base/knowledge_base.jsonl")
    parser.add_argument("--max-cases-per-bucket", type=int, default=2)
    parser.add_argument("--manifest", default="knowledge_base/manifest.json")
    args = parser.parse_args(argv)

    records = load_json(args.train)
    validate_records(records, require_output=True)
    entries = build_entries(records, max_cases_per_bucket=args.max_cases_per_bucket)
    write_kb(entries, args.output)

    manifest = {
        "source": "train.json only",
        "train_records": len(records),
        "entry_count": len(entries),
        "output": str(args.output),
        "note": "No val/test labels are used. This KB contains rules, statistics, and representative train cases for retrieval-augmented HARA reasoning.",
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

