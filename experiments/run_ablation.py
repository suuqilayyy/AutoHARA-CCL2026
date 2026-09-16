"""Reproduce the paper's six structured-predictor variants without LLM calls."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hara_solution.constants import ASIL_FIELD, C_FIELD, E_FIELD, RISK_FIELDS, S_FIELD  # noqa: E402
from hara_solution.data import input_key, load_json, validate_records  # noqa: E402
from hara_solution.empirical import EmpiricalResult, EmpiricalRiskModel  # noqa: E402
from hara_solution.evaluate import (  # noqa: E402
    accuracy_scores,
    official_proxy_scores,
    split_by_input_key,
    split_random,
)
from hara_solution.index import TrainingIndex  # noqa: E402
from hara_solution.rules import build_asil_lookup  # noqa: E402


FIELDS = {"E": E_FIELD, "S": S_FIELD, "C": C_FIELD, "ASIL": ASIL_FIELD}


class KnnRiskModel:
    def __init__(self, train_records, *, knn_k=41):
        self.index = TrainingIndex(train_records, knn_k=knn_k)

    def predict(self, inp):
        vote = self.index.vote({"input": inp})
        return EmpiricalResult(
            values=vote.values, candidates=vote.candidates,
            confidence=vote.confidence, source="knn_baseline",
        )


class ProjectionOnlyRiskModel(EmpiricalRiskModel):
    """Remove calibration, retaining scoring and downstream structural handling."""

    def apply_exact_calibration(self, inp, values, candidates):
        return None

    def apply_high_confidence_calibration(self, inp, values, candidates):
        return None

    def apply_ftti_numeric_calibration(self, inp, values, candidates):
        return None


class SharedWeightRiskModel(EmpiricalRiskModel):
    FIELD_WEIGHTS = {field: EmpiricalRiskModel.DEFAULT_WEIGHTS for field in RISK_FIELDS}


class NoExactEvidenceRiskModel(EmpiricalRiskModel):
    FIELD_WEIGHTS = {
        field: [(name, weight) for name, weight in weights if name != "full"]
        for field, weights in EmpiricalRiskModel.FIELD_WEIGHTS.items()
    }

    def apply_exact_calibration(self, inp, values, candidates):
        return None


class CategoricalFttiRiskModel(EmpiricalRiskModel):
    """The original pipeline ablation, not a loss-only swap on fixed evidence."""

    def predict(self, inp):
        result = super().predict(inp)
        if result.values.get(ASIL_FIELD) == "QM":
            return result
        ranked = self.rank_field(inp, "FTTI")
        values, candidates = dict(result.values), dict(result.candidates)
        values["FTTI"] = ranked[0][0]
        candidates["FTTI"] = ranked[:5]
        return EmpiricalResult(
            values=values, candidates=candidates,
            confidence=result.confidence, source=result.source,
        )


VARIANTS = [
    ("knn", "kNN baseline", KnnRiskModel),
    ("projection_only", "Without constraints", ProjectionOnlyRiskModel),
    ("shared_weights", "Shared weights", SharedWeightRiskModel),
    ("no_exact", "No complete-input evidence", NoExactEvidenceRiskModel),
    ("categorical_ftti", "Categorical FTTI selection", CategoricalFttiRiskModel),
    ("full", "Complete system", EmpiricalRiskModel),
]


def collect_variant_predictions(records, folds, model_cls, knn_k):
    """Preserve the original paper collector, including ASIL/QM normalization."""
    pairs = []
    all_indices = set(range(len(records)))
    for indices in folds:
        train_records = [records[i] for i in sorted(all_indices - set(indices))]
        model = (
            model_cls(train_records, knn_k=knn_k)
            if model_cls is KnnRiskModel else model_cls(train_records)
        )
        asil_lookup = build_asil_lookup(train_records)
        for i in indices:
            result = model.predict(records[i]["input"])
            prediction = dict(result.values)
            esc = (prediction[E_FIELD], prediction[S_FIELD], prediction[C_FIELD])
            if esc in asil_lookup:
                prediction[ASIL_FIELD] = asil_lookup[esc]
            if prediction[ASIL_FIELD] == "QM":
                prediction["FTTI"] = "/"
            elif prediction.get("FTTI") in {None, "", "/"}:
                prediction["FTTI"] = next(
                    (label for label, _ in result.candidates.get("FTTI", []) if label != "/"),
                    ">900",
                )
            pairs.append((prediction, records[i]["output"]))
    return pairs


def confusion_details(pairs, field):
    """Check the existing metric implementation independently using raw counts."""
    matrix = Counter((str(g[field]), str(p[field])) for p, g in pairs)
    labels = sorted({label for cell in matrix for label in cell})
    classes = {}
    for label in labels:
        tp = matrix[label, label]
        support = sum(n for (gold, _), n in matrix.items() if gold == label)
        predicted = sum(n for (_, pred), n in matrix.items() if pred == label)
        classes[label] = {
            "support": support, "predicted": predicted,
            "tp": tp, "fp": predicted - tp, "fn": support - tp,
            "f1": 2 * tp / (support + predicted) if support + predicted else 0.0,
        }
    return {
        "labels": labels,
        "per_class": classes,
        "macro_f1": sum(c["f1"] for c in classes.values()) / len(labels) if labels else 0.0,
        "weighted_f1": (
            sum(c["f1"] * c["support"] for c in classes.values()) / len(pairs)
            if pairs else 0.0
        ),
        "confusion_matrix_gold_rows_prediction_columns": [
            [matrix[gold, pred] for pred in labels] for gold in labels
        ],
    }


def summarize(name, label, split, pairs):
    accuracy = accuracy_scores(pairs)
    proxy = official_proxy_scores(pairs)
    details, macros = {}, {}
    for short, field in FIELDS.items():
        details[short] = confusion_details(pairs, field)
        for metric, suffix in (("macro_f1", "macro"), ("weighted_f1", "weighted")):
            if not math.isclose(details[short][metric], proxy[f"{field}_{suffix}"], abs_tol=1e-12):
                raise ValueError(f"Independent metric check failed: {short}/{metric}")
        macros[short] = 100 * proxy[f"{field}_macro"]
    return {
        "variant": name, "label": label, "split": split,
        **{f"accuracy_{field}": round(100 * accuracy[field], 4) for field in RISK_FIELDS},
        "mean_accuracy": round(100 * sum(accuracy.values()) / len(accuracy), 4),
        "mean_weighted_f1": round(
            100 * sum(proxy[f"{field}_weighted"] for field in FIELDS.values()) / 4, 4,
        ),
        "ftti_mae": round(proxy["FTTI_MAE"], 4),
        "macro_f1_percent": macros,
        "mean_macro_f1_percent": sum(macros.values()) / 4,
        "field_details": details,
    }


def fold_membership(records, folds, *, grouped):
    if sorted(i for fold in folds for i in fold) != list(range(len(records))):
        raise ValueError("Folds must hold out every record exactly once")
    membership = []
    for fold_id, indices in enumerate(folds, start=1):
        if not indices or len(indices) == len(records):
            raise ValueError("Every fold must have nonempty training and held-out portions")
        held_out = set(indices)
        train_keys = {input_key(r) for i, r in enumerate(records) if i not in held_out}
        overlap = sum(input_key(records[i]) in train_keys for i in indices)
        if grouped and overlap:
            raise ValueError("Grouped split has complete-input overlap")
        membership.append({
            "fold": fold_id,
            "row_indices_zero_based": indices,
            "record_ids": [records[i]["id"] for i in indices],
            "test_rows_with_complete_input_present_in_train": overlap,
        })
    return membership


def compare_reference(rows, reference_rows):
    reference = {(r["variant"], r["split"]): r for r in reference_rows}
    checks = []
    for row in rows:
        key = row["variant"], row["split"]
        if key not in reference:
            raise ValueError(f"Missing reference variant/split: {key}")
        for metric, expected in reference[key].items():
            if isinstance(expected, (int, float)):
                difference = abs(row[metric] - expected)
                checks.append({
                    "variant": row["variant"], "split": row["split"], "metric": metric,
                    "reference": expected, "recomputed": row[metric],
                    "absolute_difference": difference, "passed": difference <= 0.0001,
                })
    if not checks:
        raise ValueError("Reference contains no numeric metrics")
    return checks


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def render_summary(result):
    lines = [
        "# Structured Predictor Evaluation", "",
        "This is a fixed-parameter rerun, not a new model or a semantic-rationale audit.",
        "No LLM calls, rationale retrieval, or parameter tuning are performed.", "",
        "## Protocol", "",
        f"- Records: {result['n_records']}; unique complete inputs: {result['n_unique_complete_inputs']}.",
        f"- Folds: {result['protocol']['folds']}; seeds: {result['protocol']['split_seeds']}.",
        "- Metrics pool all out-of-fold predictions, rather than averaging fold-level F1.",
        "- Macro-F1 uses observed gold/predicted labels; C='/' is retained.",
        "- Absent labels are not added; undefined F1 is zero.",
        "- Mean accuracy covers five fields; mean F1 covers E/S/C/ASIL only.",
        "- FTTI MAE maps '/' to zero and removes the leading '>' from numeric boundaries.",
        "- Grouped folds have zero exact-input overlap; development-selection bias can remain.",
        "- Local class handling is not a certified reproduction of the hidden official evaluator.", "",
        "## All Variants", "",
        "| Split | Variant | Mean accuracy (%) | Mean weighted F1 (%) | Mean Macro-F1 (%) | FTTI MAE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['split']} | {row['label']} | {row['mean_accuracy']:.4f} | "
            f"{row['mean_weighted_f1']:.4f} | {row['mean_macro_f1_percent']:.4f} | "
            f"{row['ftti_mae']:.4f} |"
        )
    lines += [
        "", "## Complete-System Macro-F1", "",
        "| Split | E | S | C | ASIL | Mean |", "|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["rows"]:
        if row["variant"] == "full":
            values = [row["macro_f1_percent"][field] for field in FIELDS]
            values.append(row["mean_macro_f1_percent"])
            lines.append(f"| {row['split']} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    checks = result["reproduction_checks"]
    lines += [
        "", "## Verification", "",
        f"- Run status: {result['status']}.",
        "- Every field's F1 was independently checked against confusion-matrix counts.",
        f"- Reference metric checks: {sum(c['passed'] for c in checks)}/{len(checks)}.",
        "- Per-class support/F1 and relative source hashes are recorded in results.json.",
        "- Fold membership is recorded separately; predictions are saved only when requested.",
        "", "The historical numerical reference does not contain Macro-F1. Its comparison",
        "checks unchanged prior metrics; the new Macro-F1 values are verified independently.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "ablation")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7, help="Base seed; grouped inputs use seed + 2")
    parser.add_argument("--knn-k", type=int, default=41)
    parser.add_argument("--variants", nargs="+", choices=[v[0] for v in VARIANTS])
    parser.add_argument("--splits", nargs="+", choices=["random", "grouped"], default=["random", "grouped"])
    parser.add_argument("--reference", type=Path, help="Optional historical metric JSON for regression checks")
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args(argv)
    records = load_json(args.train)
    validate_records(records, require_output=True)
    unique = len({input_key(r) for r in records})
    if len({r["id"] for r in records}) != len(records):
        parser.error("Record IDs must be unique")
    if not 2 <= args.folds <= len(records) or args.knn_k < 1:
        parser.error("Require 2 <= folds <= number of records and knn-k >= 1")
    if "grouped" in args.splits and unique < args.folds:
        parser.error("Grouped validation requires at least one unique input per fold")
    source_paths = [Path(__file__).resolve(), *sorted((ROOT / "src" / "hara_solution").glob("*.py"))]
    source_hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_paths}
    data_hash = sha256(args.train)
    seeds = {"random": args.seed, "grouped": args.seed + 2}
    splits = {}
    for split in dict.fromkeys(args.splits):
        splits[split] = (
            split_random(len(records), folds=args.folds, seed=seeds[split])
            if split == "random"
            else split_by_input_key(records, folds=args.folds, seed=seeds[split])
        )
    membership = {
        split: fold_membership(records, folds, grouped=split == "grouped")
        for split, folds in splits.items()
    }
    rows = []
    for name, label, model_cls in VARIANTS:
        if args.variants and name not in args.variants:
            continue
        for split, folds in splits.items():
            print(f"Running {name}/{split} ...", flush=True)
            pairs = collect_variant_predictions(records, folds, model_cls, args.knn_k)
            rows.append(summarize(name, label, split, pairs))
            if args.save_predictions:
                indices = [(fold, i) for fold, members in enumerate(folds, 1) for i in members]
                predictions = [
                    {"id": records[i]["id"], "fold": fold, "row_index": i,
                     "prediction": {f: str(pred[f]) for f in RISK_FIELDS},
                     "gold": {f: str(gold[f]) for f in RISK_FIELDS}}
                    for (fold, i), (pred, gold) in zip(indices, pairs)
                ]
                save_json(args.output_dir / "predictions" / f"{name}_{split}.json", predictions)
    checks = compare_reference(rows, load_json(args.reference)) if args.reference else []
    for path, digest in source_hashes.items():
        if sha256(ROOT / path) != digest:
            raise RuntimeError(f"Source changed during evaluation: {path}")
    if sha256(args.train) != data_hash:
        raise RuntimeError("Training data changed during evaluation")
    passed = all(c["passed"] for c in checks)
    result = {
        "status": "complete" if passed else "reference_mismatch",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "n_records": len(records), "n_unique_complete_inputs": unique,
        "data_file_name": args.train.name, "data_sha256": data_hash,
        "source_sha256": source_hashes,
        "protocol": {
            "folds": args.folds, "base_seed": args.seed,
            "split_seeds": {s: seeds[s] for s in splits}, "knn_k": args.knn_k,
            "aggregation": "pooled out-of-fold predictions",
            "label_policy": "union of observed gold and predicted labels; slash retained",
            "mean_f1_fields": list(FIELDS), "llm_calls": False,
        },
        "rows": rows, "reproduction_checks": checks,
    }
    save_json(args.output_dir / "folds.json", membership)
    save_json(args.output_dir / "results.json", result)
    (args.output_dir / "summary.md").write_text(render_summary(result), encoding="utf-8")
    print(f"{result['status']}: {len(rows)} runs; {sum(c['passed'] for c in checks)}/{len(checks)} reference checks.")
    print(f"Results: {args.output_dir.resolve()}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
