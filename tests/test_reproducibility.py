"""Data-free tests for paper metrics, fold boundaries, and release tooling."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments import run_ablation as ablation  # noqa: E402
from scripts.check_rationale_labels import check_records, main as check_labels_main  # noqa: E402
from hara_solution.constants import ASIL_FIELD, C_FIELD, E_FIELD, OUTPUT_FIELDS, S_FIELD  # noqa: E402
from hara_solution.data import input_key, validate_records  # noqa: E402
from hara_solution.evaluate import (  # noqa: E402
    ftti_value, macro_f1, split_by_input_key, split_random, weighted_f1,
)
from hara_solution.kb import KnowledgeRetriever  # noqa: E402
from hara_solution.llm import format_knowledge  # noqa: E402


def synthetic_records():
    records = []
    for i in range(12):
        group = i // 2
        inp = {
            "Malfunction": "synthetic propulsion failure",
            "vehicle hazard": "synthetic unintended acceleration",
            "Manoeuvre": "steady",
            "Road Layout": f"synthetic road {group}",
            "Weather": "clear",
            "Visibility": "all",
            "Nearby elements": "synthetic vehicle",
            "Driver in car or not": "yes",
            "ego vehicle speed": f"{group * 10}kph",
            "other vehicle speed": "5kph",
            "relative position": f"synthetic ahead {group * 5 + 5}m",
        }
        out = {field: "synthetic text" for field in OUTPUT_FIELDS}
        qm = group % 2 == 0
        out.update({
            E_FIELD: "4", S_FIELD: "3", C_FIELD: "0" if qm else "1",
            ASIL_FIELD: "QM" if qm else "B",
            "Safety Goal": "/" if qm else "avoid unintended propulsion",
            "FTTI": "/" if qm else ">900",
        })
        records.append({"id": f"synthetic-{i}", "input": inp, "output": out})
    return records


class MetricTests(unittest.TestCase):
    def test_macro_cases(self):
        cases = [
            ([], [], 0.0),
            (["a", "b"], ["a", "b"], 1.0),
            (["a", "b"], ["b", "a"], 0.0),
            (["a", "a", "b"], ["a", "a", "a"], 0.4),
            (["a", "a"], ["a", "b"], 1 / 3),
            (["a", "a"], ["a", "a"], 1.0),
            (["/", "0"], ["/", "/"], 1 / 3),
        ]
        for gold, pred, expected in cases:
            with self.subTest(gold=gold, pred=pred):
                pairs = [({"f": p}, {"f": g}) for p, g in zip(pred, gold)]
                independent = ablation.confusion_details(pairs, "f")
                self.assertAlmostEqual(macro_f1(pairs, "f"), expected)
                self.assertAlmostEqual(independent["macro_f1"], expected)
                self.assertAlmostEqual(independent["weighted_f1"], weighted_f1(pairs, "f"))

    def test_absent_classes_are_not_added(self):
        pairs = [({"f": "QM"}, {"f": "QM"})]
        self.assertEqual(ablation.confusion_details(pairs, "f")["labels"], ["QM"])
        self.assertEqual(macro_f1(pairs, "f"), 1.0)

    def test_ftti_mapping(self):
        self.assertEqual(ftti_value("/"), 0)
        self.assertEqual(ftti_value(">1300"), 1300)
        self.assertEqual(ftti_value("900"), 900)

    def test_macro_mean_excludes_ftti(self):
        gold = synthetic_records()[0]["output"]
        prediction = {**gold, "FTTI": ">900"}
        row = ablation.summarize("full", "Complete system", "grouped", [(prediction, gold)])
        self.assertEqual(row["mean_macro_f1_percent"], 100)
        self.assertEqual(row["mean_accuracy"], 80)
        self.assertEqual(row["ftti_mae"], 900)

    def test_reference_mismatch_is_reported(self):
        row = {"variant": "full", "split": "random", "mean_accuracy": 50.0}
        checks = ablation.compare_reference([row], [{**row, "mean_accuracy": 60.0}])
        self.assertFalse(checks[0]["passed"])

    def test_reference_requires_matching_variant(self):
        with self.assertRaises(ValueError):
            ablation.compare_reference([{"variant": "full", "split": "random"}], [])


class FoldTests(unittest.TestCase):
    def test_grouped_no_exact_overlap(self):
        records = synthetic_records()
        folds = split_by_input_key(records, folds=3, seed=9)
        membership = ablation.fold_membership(records, folds, grouped=True)
        self.assertEqual(len(membership), 3)
        for fold in membership:
            self.assertEqual(fold["test_rows_with_complete_input_present_in_train"], 0)
        for key in {input_key(r) for r in records}:
            present = [fold for fold in folds if any(input_key(records[i]) == key for i in fold)]
            self.assertEqual(len(present), 1)

    def test_random_covers_every_row_once_and_is_deterministic(self):
        folds = split_random(12, folds=3, seed=7)
        self.assertEqual(folds, split_random(12, folds=3, seed=7))
        self.assertEqual(sorted(i for fold in folds for i in fold), list(range(12)))

    def test_duplicate_membership_is_rejected(self):
        with self.assertRaises(ValueError):
            ablation.fold_membership(synthetic_records(), [[0, 1], [0, 2]], grouped=False)

    def test_overlap_is_rejected_when_claimed_grouped(self):
        records = synthetic_records()
        with self.assertRaises(ValueError):
            ablation.fold_membership(records, [list(range(0, 12, 2)), list(range(1, 12, 2))], grouped=True)


class AblationCLITests(unittest.TestCase):
    def test_all_variants_run_without_data_download_or_llm(self):
        records = synthetic_records()
        validate_records(records, require_output=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, out = root / "train.json", root / "results"
            train.write_text(json.dumps(records), encoding="utf-8")
            with patch("hara_solution.llm.LLMClient._post_chat_content", side_effect=AssertionError("No API calls")), redirect_stdout(io.StringIO()):
                code = ablation.main([
                    "--train", str(train), "--output-dir", str(out),
                    "--folds", "3", "--save-predictions",
                ])
            self.assertEqual(code, 0)
            result = json.loads((out / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(result["rows"]), 12)
            self.assertEqual(result["protocol"]["split_seeds"], {"random": 7, "grouped": 9})
            self.assertFalse(result["protocol"]["llm_calls"])
            self.assertTrue(all(not Path(p).is_absolute() for p in result["source_sha256"]))
            self.assertEqual(len(list((out / "predictions").glob("*.json"))), 12)
            for path in (out / "predictions").glob("*.json"):
                predictions = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(len(predictions), len(records))
                self.assertEqual({p["id"] for p in predictions}, {r["id"] for r in records})
            self.assertTrue((out / "summary.md").is_file())
            self.assertTrue((out / "folds.json").is_file())

    def test_invalid_fold_count_fails_before_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            train = Path(tmp) / "train.json"
            train.write_text(json.dumps(synthetic_records()), encoding="utf-8")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                ablation.main(["--train", str(train), "--folds", "7"])
            self.assertEqual(raised.exception.code, 2)

    def test_cli_reference_mismatch_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, reference, out = root / "train.json", root / "reference.json", root / "result"
            train.write_text(json.dumps(synthetic_records()), encoding="utf-8")
            reference.write_text(json.dumps([
                {"variant": "full", "split": "random", "mean_accuracy": -1},
            ]), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                code = ablation.main([
                    "--train", str(train), "--output-dir", str(out), "--folds", "3",
                    "--variants", "full", "--splits", "random", "--reference", str(reference),
                ])
            self.assertEqual(code, 1)
            self.assertEqual(
                json.loads((out / "results.json").read_text(encoding="utf-8"))["status"],
                "reference_mismatch",
            )


class RetrievalTests(unittest.TestCase):
    def test_type_limits_target_entry_and_deduplication(self):
        inp = synthetic_records()[0]["input"]
        entries = [
            {"id": f"{kind}-{i}", "kind": kind, "metadata": {"input": inp}}
            for kind, size in [("case", 5), ("mistake_reflection", 4)]
            for i in range(size)
        ]
        entries += [{"id": f"rule-{i}", "kind": "global_rule"} for i in range(6)]
        entries += [{
            "id": "target", "kind": "target_topk",
            "metadata": {"target_dataset": "test", "target_id": "held-out-input"},
        }]
        selected = KnowledgeRetriever(entries).retrieve(inp, record_id="held-out-input")
        self.assertEqual(selected[0]["id"], "target")
        self.assertEqual(len(selected), 10)
        self.assertEqual(sum(e["kind"] == "case" for e in selected), 3)
        self.assertEqual(sum(e["kind"] == "mistake_reflection" for e in selected), 2)
        self.assertEqual(sum(e["kind"] == "global_rule" for e in selected), 4)
        self.assertEqual(len({e["id"] for e in selected}), 10)

    def test_formatter_limits_context(self):
        entries = [{"id": str(i), "title": "test", "content": "x" * 500} for i in range(12)]
        formatted = format_knowledge(entries)
        self.assertEqual(len(formatted.splitlines()), 10)
        self.assertIn("x" * 420 + "...", formatted)
        self.assertNotIn("x" * 421, formatted)


class RationaleCheckTests(unittest.TestCase):
    def record(self, tail="E=4, S=3, C=0, ASIL=QM, FTTI=/"):
        return {
            "id": "synthetic-rationale", "reasoning_process": tail,
            "output": {E_FIELD: "4", S_FIELD: "3", C_FIELD: "0", ASIL_FIELD: "QM", "FTTI": "/"},
        }

    def test_matching_labels(self):
        report = check_records([self.record()])
        self.assertTrue(report["passed"])
        self.assertFalse(report["semantic_validation"])

    def test_numeric_ftti_and_sentence_punctuation(self):
        row = self.record("Explanation\u3002 E=4, S=3, C=0, ASIL=QM, FTTI=>1300\u3002")
        row["output"]["FTTI"] = ">1300"
        self.assertTrue(check_records([row])["passed"])

    def test_intermediate_claims_are_not_semantically_checked(self):
        row = self.record("Unsupported assertion C=3\u3002 E=4, S=3, C=0, ASIL=QM, FTTI=/")
        self.assertTrue(check_records([row])["passed"])

    def test_mismatch_missing_or_duplicate_final_label_fails(self):
        for tail in (
            "E=3, S=3, C=0, ASIL=QM, FTTI=/",
            "E=4, S=3, ASIL=QM, FTTI=/",
            "E=4, S=3, C=0, C=0, ASIL=QM, FTTI=/",
        ):
            with self.subTest(tail=tail):
                self.assertFalse(check_records([self.record(tail)])["passed"])

    def test_empty_predictions_or_duplicate_ids_fail(self):
        self.assertFalse(check_records([])["passed"])
        self.assertFalse(check_records([self.record(), self.record()])["passed"])

    def test_cli_writes_check_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, report = Path(tmp) / "predictions.jsonl", Path(tmp) / "report.json"
            path.write_text(json.dumps(self.record()) + "\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                code = check_labels_main(["--predictions", str(path), "--output", str(report)])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(report.read_text(encoding="utf-8"))["passed"])


if __name__ == "__main__":
    unittest.main()
