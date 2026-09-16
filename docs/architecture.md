# Architecture

SAGE-HARA separates structured prediction from explanation generation.
The camera-ready repository update preserves the existing inference code.

## Runtime Modules

| Responsibility | Module |
|---|---|
| Input schema, parsing, complete-input keys | `src/hara_solution/data.py`, `constants.py` |
| Weighted nearest-neighbour index | `src/hara_solution/index.py` |
| Field-specific count voting and empirical calibration | `src/hara_solution/empirical.py` |
| E/S/C-to-risk-class lookup and dependent-field normalization | `src/hara_solution/rules.py` |
| Hazardous-event and fallback explanation templates | `src/hara_solution/templates.py` |
| Training-derived knowledge construction and typed retrieval | `src/hara_solution/kb.py`, `build_kb.py` |
| Cross-validation errors and development reflections | `src/hara_solution/crossval_errors.py`, `build_reflections.py` |
| API calls, generation instructions, formatting | `src/hara_solution/llm.py` |
| End-to-end record assembly | `src/hara_solution/predictor.py` |
| Prediction and basic local-evaluation CLIs | `src/hara_solution/predict.py`, `evaluate.py` |

## Prediction Flow

1. Parse the released scenario attributes and construct feature projections.
2. Estimate E/S/C/FTTI using training-record counts and field-specific weights.
3. Apply the existing empirical calibration rules.
4. Resolve ASIL/QM from E/S/C and normalize dependent fields. QM records receive
   `/` for safety goal and FTTI; non-QM records receive a numeric FTTI boundary.
5. Retrieve evidence by type: up to three cases, two reflections within
   distance 1.35, and four positive-relevance rule entries. An optional
   input-targeted training-case summary is included before deduplication.
6. Format at most ten context entries. Long content is truncated after 420
   characters, followed by an ellipsis.
7. Generate a short Chinese rationale from the scenario, evidence, and fixed
   record. Default configuration does not permit the LLM to update labels.
8. Combine the structured record and rationale in a JSONL submission record.

The standalone `scripts/check_rationale_labels.py` is an offline validation
tool. It is not an automatic semantic-verification stage inside
`predictor.py`; it checks only explicit label strings in the final sentence.

## Research And Publication Files

- `experiments/run_ablation.py` contains the six original paper variants and
  the original structured-prediction collector. It imports production models
  instead of maintaining a second copy of their inference logic.
- `experiments/results/camera_ready/` stores aggregate, reviewable results
  and the historical numerical reference.
- `outputs/ablation/` is the default destination for a fresh local run,
  including fold assignments and optional per-record predictions.
- `paper/camera_ready/` contains the manuscript and its compile dependencies.
- `tests/` checks metrics, fold isolation, retrieval limits, offline CLIs,
  label-check boundaries, and optional integration with official data.

## Data Boundaries

Label-dependent statistics are rebuilt from each fold's training portion
in the paper ablation. This path does not instantiate an LLM or use the
published full-training knowledge/reflection snapshots.

The inference knowledge base may use public validation/test input scenarios
to precompute retrieval targets, but its labeled evidence comes from training
records. This is distinct from using held-out gold annotations.

Hand-selected rules and parameters were developed on the released training
data. Grouping prevents exact-input overlap; it is not nested model selection
and does not establish independence from development decisions.
