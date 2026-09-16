# Reproducibility

## What Was Added

The camera-ready supplement reruns the original six variants under the
original random-row and grouped-input protocols. It adds Macro-F1 and
per-class diagnostics. It does not introduce a new predictor, tune
parameters, call an LLM, or evaluate a new independent test set.

The production files under `src/hara_solution/` are unchanged in this
repository-organization update.

## Data And Environment

Use Python 3.10+ and the official 1,600-record `train.json`. The offline
runner and tests require no third-party Python packages or API credentials.
Raw official data are not copied into the publication directory.

The training file used for the recorded results has SHA-256:

```text
1796d0b977d5771fe55c17e5f138112c570d53978a170099dd574f32415c0038
```

Place official data in `data/`, or pass the actual training path explicitly.
The Python experiment entrypoint is independent of the working directory
when invoked using its path and an explicit data path.

```bash
python experiments/run_ablation.py --train data/train.json --reference experiments/results/camera_ready/reference_metrics.json --save-predictions
```

Windows wrapper:

```powershell
.\scripts\run_ablation.ps1 -TrainPath ..\train.json -SavePredictions
```

The wrapper retains the old parent-directory layout as a fallback. An
explicit data path or `HARA_DATA_DIR` takes precedence and must exist.
Use `-Python` to select a particular Python executable.

## Protocol

- Five folds; base seed 7.
- Random rows use seed 7; grouped inputs use seed 9.
- Group keys include all 11 released input fields.
- Weighted-distance kNN uses `k=41`.
- Fold-dependent counts, indices, support tables, and ASIL lookup are rebuilt.
- Manually selected feature weights, rules, and thresholds are fixed.
- Metrics pool all 1,600 out-of-fold predictions.
- The grouped splitter verifies zero complete-input overlap with training.
- Rationale generation and its retrieval stage are excluded.

Every run records data and relative source-file hashes. `folds.json` records
the held-out indices/IDs. `--save-predictions` writes each variant's predictions
and gold risk fields locally, without copying raw scenario inputs.

## Metrics

Accuracy is exact agreement for E/S/C/ASIL/FTTI. Mean accuracy averages five
fields. Macro-F1 and weighted F1 are computed for E/S/C/ASIL; their means
average four fields, excluding FTTI.

Macro-F1 averages per-class F1 over the union of observed gold and predicted
labels. C=`/` is a class. Labels absent from both sides, such as ASIL D in
these runs, are not introduced as extra zero classes. Undefined F1 is zero.
Weighted F1 uses gold-class frequencies instead.

FTTI MAE maps `/` to zero and removes the leading `>` from numeric thresholds.
It measures differences between encoded boundaries, not independently
verified physical intervention times.

Each per-field Macro-F1 and weighted F1 is independently checked using
confusion-matrix counts. The historical `reference_metrics.json` checks 96
previously stored numeric values across all 12 variant/split combinations.
The old reference does not contain Macro-F1, so matching it alone would not
validate the newly reported Macro-F1.

Summary tables retain four decimals for the old stored metrics to avoid
ambiguity at two-decimal rounding boundaries. Manuscript tables display
two decimals.

## Variant Definitions

| Runner name | Paper name | Change from the full model |
|---|---|---|
| `knn` | kNN baseline | Weighted-distance voting baseline |
| `projection_only` | Without constraints | Disable empirical calibration hooks |
| `shared_weights` | Shared weights | Use one existing weight set for all fields |
| `no_exact` | No complete-input evidence | Remove complete-input scoring and exact C override |
| `categorical_ftti` | Categorical FTTI selection | Replace the calibrated ordinal output with the top statistical category |
| `full` | Complete system | Existing empirical structured predictor |

All variants pass through the original collector's ASIL/QM normalization.
Thus "Without constraints" does not remove every structural dependency.
The categorical FTTI variant is a pipeline comparison, not a controlled
loss-function-only substitution on identical final evidence.

Removing exact evidence leaves the grouped result unchanged because exact
input matches are already excluded. This is expected under the protocol.
The categorical variant slightly improves grouped exact accuracy but has
higher FTTI MAE; do not claim that ordinal selection improves both.

## Label Check, Not Semantic Audit

```bash
python scripts/check_rationale_labels.py --predictions outputs/test_predictions.jsonl --output outputs/label_check.json
```

This checks that the final sentence contains one unambiguous matching
E/S/C/ASIL/FTTI string per field. The existing 1,000-record submission
passes this check. The report explicitly sets `semantic_validation` and
`gold_accuracy_evaluation` to false.

Earlier sentences can contain unsupported facts or reasoning even when the
final labels match. No systematic expert semantic audit, parameter-sensitivity
study, nested model-selection experiment, or cross-domain evaluation is
reported here.

## Official Evaluation And Leakage Boundaries

The published official scores and local out-of-fold metrics use different
data splits. Local class handling is documented explicitly, but the hidden
official evaluator's handling of absent/not-applicable labels is unverified.
Local Macro-F1 is not a recreation of the full official Task 2 score.

The legacy `hara_solution.evaluate --use-llm` option can load a knowledge base
built from all training records. Do not use that configuration to claim
fold-isolated rationale evaluation. The paper runner does not use it.

Grouped validation excludes exact-input overlap, not possible optimism from
developing rules on the complete training set.

## Tests

```bash
python -m unittest discover -s tests -v
```

Data-free tests cover metric edge cases, minority/absent labels, grouping,
all six variants, independent metric checks, output artifacts, reference
failure behavior, retrieval quotas, and the limits of final-label checking.
The original real-data integration tests run when both train/validation
files are available; otherwise that test class is explicitly skipped.

The GitHub Actions configuration runs data-free tests on Windows and Linux
with Python 3.10 and 3.12. A local test pass does not imply that the remote
workflow has run before these changes are pushed.
