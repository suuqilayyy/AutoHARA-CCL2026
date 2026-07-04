# HARA Solution

This folder contains a reproducible predictor for the CCL 2026 HARA task.
It combines high-confidence deterministic rules, an empirical projection-voting
risk model, train-set retrieval for scenario text, and an OpenAI-compatible LLM
call for public reasoning summaries. By default, the LLM does not overwrite the
calibrated structured labels; pass `--allow-llm-label-updates` only for
experiments.

## Quick Start

From this folder:

```powershell
$env:PYTHONPATH = ".\src"
python -m hara_solution.predict --train ..\train.json --input ..\test.json --output outputs\test_predictions.jsonl
```

For validation smoke runs:

```powershell
$env:PYTHONPATH = ".\src"
python -m hara_solution.predict --train ..\train.json --input ..\val.json --output outputs\val_first20.jsonl --limit 20 --disable-llm --force
```

Normal output records have this shape:

```json
{"id":"hara-2001","input":{...},"reasoning_process":"...","output":{...}}
```

If a platform rejects extra fields, use:

```powershell
python -m hara_solution.predict --train ..\train.json --input ..\test.json --output outputs\test_strict.jsonl --strict-output-only
```

Strict mode writes `{"id": "...", "output": {...}}`.

## LLM Configuration

The default model name is `Qwen/Qwen3.6-35B-A3B`, which is within the
competition limit of 35B parameters. Any OpenAI-compatible chat completion
server can be used:

```powershell
$env:OPENAI_BASE_URL = "https://your-provider.example/v1"
$env:OPENAI_API_KEY = "..."
$env:HARA_MODEL = "Qwen/Qwen3.6-35B-A3B"
$env:HARA_MAX_WORKERS = "4"
```

For final submission, require the LLM API and use it on every record:

```powershell
.\scripts\build_kb.ps1
.\scripts\predict_test.ps1 -Output outputs\test_predictions_final.jsonl -RequireLLM -Force
```

If `OPENAI_BASE_URL` is not set, the system can still run a deterministic
baseline only for debugging by passing `--disable-llm` or `-DisableLLM`. That
baseline is not intended as the final competition submission because the rules
require an LLM-based system.

## Retrieval Knowledge Base

Build the train-only retrieval database before final prediction:

```powershell
.\scripts\build_kb.ps1
```

This creates:

- `knowledge_base/knowledge_base.jsonl`
- `knowledge_base/manifest.json`

The manifest states that the database is built from `train.json` only. It
contains global HARA rules, risk-parameter statistics, ASIL/FTTI mappings, and
representative train cases. During final prediction, the retriever injects the
most relevant entries into the LLM prompt so the model can produce reasoning
grounded in similar cases instead of free-form guessing.

## Why This Approach

The train, validation, and test splits are highly same-distribution. Most test
inputs exactly match a train input combination, but duplicate train rows may
contain conflicting labels. The predictor therefore trains a pure-Python
empirical ensemble over several feature projections, smoothing exact-key memory
with high-signal subkeys such as road/participant/relative-position/speeds.
The final version uses field-specific weights: `S` favors smoother projections,
while `C` and `FTTI` emphasize speed/relative-position projections. This improves
held-out proxy scores over exact lookup alone, especially for singletons and
unseen input combinations.

High-confidence fields are rule-fixed:

- `Possible Hazard`: cross-lane position means side collision; otherwise rear-end.
- `Persons at risk`: weak road users map to pedestrians; motor vehicles map to front-vehicle occupants.
- `Safety Goal` and `FTTI`: forced to `/` when ASIL is `QM`.

The optional LLM is restricted to candidate labels produced by retrieval, so it
can improve ambiguous cases without drifting away from the dataset label space.

## Tests

```powershell
$env:PYTHONPATH = ".\src"
python -m unittest discover -s tests
```

The tests verify schema loading, deterministic rules, prediction consistency,
and JSONL output behavior.
