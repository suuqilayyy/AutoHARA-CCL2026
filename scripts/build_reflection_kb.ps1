param(
  [int]$Limit = 0,
  [int]$MaxWorkers = 4,
  [switch]$DisableLLM,
  [switch]$RequireLLM
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"

$errorsPath = Join-Path $root "knowledge_base\crossval_errors.jsonl"
$summaryPath = Join-Path $root "knowledge_base\crossval_error_summary.json"
$reflectionPath = Join-Path $root "knowledge_base\mistake_reflections.jsonl"

python -m hara_solution.crossval_errors `
  --train (Join-Path $root "..\train.json") `
  --output $errorsPath `
  --summary-output $summaryPath `
  --split group `
  --folds 5 `
  --seed 7

$argsList = @(
  "-m", "hara_solution.build_reflections",
  "--errors", $errorsPath,
  "--output", $reflectionPath,
  "--config", (Join-Path $root "configs\default.yaml"),
  "--limit", "$Limit",
  "--max-workers", "$MaxWorkers"
)

if ($DisableLLM) { $argsList += "--disable-llm" }
if ($RequireLLM) { $argsList += "--require-llm" }

python @argsList
