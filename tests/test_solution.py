from pathlib import Path
import json
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from hara_solution.constants import ASIL_FIELD, C_FIELD, E_FIELD, S_FIELD  # noqa: E402
from hara_solution.data import load_json, read_jsonl, validate_records  # noqa: E402
from hara_solution.predict import main as predict_main  # noqa: E402
from hara_solution.predictor import HaraPredictor  # noqa: E402
from hara_solution.rules import persons_at_risk, possible_hazard  # noqa: E402


class HaraSolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_json(WORKSPACE / "train.json")
        cls.val = load_json(WORKSPACE / "val.json")

    def test_schema_loads(self):
        validate_records(self.train, require_output=True)
        validate_records(self.val, require_output=True)
        self.assertEqual(len(self.train), 1600)
        self.assertEqual(len(self.val), 400)

    def test_fixed_rules_match_training_labels(self):
        for row in self.train:
            self.assertEqual(possible_hazard(row["input"]), row["output"]["Possible Hazard"])
            self.assertEqual(persons_at_risk(row["input"]), row["output"]["Persons at risk"])

    def test_predict_one_has_required_fields(self):
        predictor = HaraPredictor(self.train, knn_k=15, llm_client=None)
        pred = predictor.predict_one(self.val[0])
        self.assertIn("reasoning_process", pred)
        self.assertTrue(pred["reasoning_process"])
        for field in self.train[0]["output"].keys():
            self.assertIn(field, pred["output"])
            self.assertNotEqual(pred["output"][field], "")

    def test_qm_consistency(self):
        predictor = HaraPredictor(self.train, knn_k=15, llm_client=None)
        for row in self.val[:50]:
            out = predictor.predict_one(row)["output"]
            if out[ASIL_FIELD] == "QM":
                self.assertEqual(out["Safety Goal"], "/")
                self.assertEqual(out["FTTI"], "/")
            self.assertIn(out[E_FIELD], {"2", "3", "4"})
            self.assertIn(out[S_FIELD], {"0", "1", "2", "3"})
            self.assertIn(out[C_FIELD], {"0", "1", "2", "3", "/"})

    def test_cli_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "pred.jsonl"
            code = predict_main(
                [
                    "--train",
                    str(WORKSPACE / "train.json"),
                    "--input",
                    str(WORKSPACE / "val.json"),
                    "--output",
                    str(output),
                    "--config",
                    str(ROOT / "configs" / "default.yaml"),
                    "--limit",
                    "3",
                    "--disable-llm",
                    "--force",
                ]
            )
            self.assertEqual(code, 0)
            rows = read_jsonl(output)
            self.assertEqual(len(rows), 3)
            self.assertIn("reasoning_process", rows[0])
            json.dumps(rows[0], ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()

