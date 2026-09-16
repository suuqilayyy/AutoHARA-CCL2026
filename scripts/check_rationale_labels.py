"""Check final-sentence label strings, not rationale semantics or gold accuracy."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hara_solution.constants import ASIL_FIELD, C_FIELD, E_FIELD, S_FIELD  # noqa: E402


FIELDS = {"E": E_FIELD, "S": S_FIELD, "C": C_FIELD, "ASIL": ASIL_FIELD, "FTTI": "FTTI"}
LABEL_PATTERN = re.compile(
    r"(?<![A-Za-z])(?P<field>ASIL|FTTI|E|S|C)\s*=\s*"
    r"(?P<value>QM|[A-D]|>?\d+|/)(?![A-Za-z0-9./])"
)


def check_records(records):
    issues, seen = [], set()
    count = 0
    for record in records:
        count += 1
        record_id = record.get("id")
        if not record_id or record_id in seen:
            issues.append({"id": record_id, "error": "missing_or_duplicate_id"})
        seen.add(record_id)
        text = record.get("reasoning_process", "")
        output = record.get("output", {})
        if not isinstance(text, str) or not isinstance(output, dict):
            issues.append({"id": record_id, "error": "invalid_record_schema"})
            continue
        sentences = [s.strip() for s in re.split(r"[\u3002\uff01\uff1f!?]", text) if s.strip()]
        tail = sentences[-1].rstrip(".").strip() if sentences else ""
        labels = defaultdict(list)
        for match in LABEL_PATTERN.finditer(tail):
            labels[match["field"]].append(match["value"])
        for short, field in FIELDS.items():
            expected = str(output[field]) if field in output else None
            if expected is None or labels[short] != [expected]:
                issues.append({
                    "id": record_id, "field": short, "expected": expected,
                    "found": labels[short], "error": "missing_ambiguous_or_mismatched_label",
                })
    if count == 0:
        issues.append({"error": "empty_prediction_file"})
    return {
        "scope": "string-level consistency of five labels in the final sentence",
        "semantic_validation": False, "gold_accuracy_evaluation": False,
        "records_checked": count, "issue_count": len(issues),
        "passed": not issues, "issues": issues,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    records = []
    for line_number, line in enumerate(args.predictions.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            record = json.loads(line)
            if not isinstance(record, dict):
                parser.error(f"Line {line_number} is not a JSON object")
            records.append(record)
    report = check_records(records)
    report["prediction_file_name"] = args.predictions.name
    report["prediction_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
