# Structured Predictor Evaluation

This is a fixed-parameter rerun, not a new model or a semantic-rationale audit.
No LLM calls, rationale retrieval, or parameter tuning are performed.

## Protocol

- Records: 1600; unique complete inputs: 551.
- Folds: 5; seeds: {'random': 7, 'grouped': 9}.
- Metrics pool all out-of-fold predictions, rather than averaging fold-level F1.
- Macro-F1 uses observed gold/predicted labels; C='/' is retained.
- Absent labels are not added; undefined F1 is zero.
- Mean accuracy covers five fields; mean F1 covers E/S/C/ASIL only.
- FTTI MAE maps '/' to zero and removes the leading '>' from numeric boundaries.
- Grouped folds have zero exact-input overlap; development-selection bias can remain.
- Local class handling is not a certified reproduction of the hidden official evaluator.

## All Variants

| Split | Variant | Mean accuracy (%) | Mean weighted F1 (%) | Mean Macro-F1 (%) | FTTI MAE |
|---|---|---:|---:|---:|---:|
| random | kNN baseline | 91.2375 | 90.9106 | 70.4841 | 54.1562 |
| grouped | kNN baseline | 76.9375 | 73.2120 | 43.7973 | 175.2188 |
| random | Without constraints | 94.6125 | 94.6046 | 75.2585 | 30.9062 |
| grouped | Without constraints | 92.1125 | 92.2057 | 71.3061 | 65.9688 |
| random | Shared weights | 94.5875 | 94.5594 | 74.9876 | 30.1250 |
| grouped | Shared weights | 90.7125 | 90.9000 | 69.3309 | 84.7812 |
| random | No complete-input evidence | 94.2000 | 94.2040 | 74.4913 | 35.9375 |
| grouped | No complete-input evidence | 93.5375 | 93.5845 | 73.8181 | 42.9688 |
| random | Categorical FTTI selection | 94.6125 | 94.6446 | 75.2485 | 28.9062 |
| grouped | Categorical FTTI selection | 93.5875 | 93.5845 | 73.8181 | 43.6875 |
| random | Complete system | 94.6625 | 94.6446 | 75.2485 | 28.2500 |
| grouped | Complete system | 93.5375 | 93.5845 | 73.8181 | 42.9688 |

## Complete-System Macro-F1

| Split | E | S | C | ASIL | Mean |
|---|---:|---:|---:|---:|---:|
| random | 88.38 | 72.29 | 54.54 | 85.78 | 75.25 |
| grouped | 88.54 | 70.46 | 52.47 | 83.80 | 73.82 |

## Verification

- Run status: complete.
- Every field's F1 was independently checked against confusion-matrix counts.
- Reference metric checks: 96/96.
- Per-class support/F1 and relative source hashes are recorded in results.json.
- Fold membership is recorded separately; predictions are saved only when requested.

The historical numerical reference does not contain Macro-F1. Its comparison
checks unchanged prior metrics; the new Macro-F1 values are verified independently.
