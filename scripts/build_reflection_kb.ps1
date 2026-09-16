param(
  [int]$Limit = 0,
  [int]$MaxWorkers = 4,
  [switch]$DisableLLM,
  [switch]$RequireLLM,
  [string]$TrainPath = "",
  [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "common.ps1")
$env:PYTHONPATH = Join-Path $root "src"

$errorsPath = Join-Path $root "knowledge_base\crossval_errors.jsonl"
$summaryPath = Join-Path $root "knowledge_base\crossval_error_summary.json"
$reflectionPath = Join-Path $root "knowledge_base\mistake_reflections.jsonl"

& $Python -m hara_solution.crossval_errors `
  --train (Resolve-HaraDataPath $root "train.json" $TrainPath) `
  --output $errorsPath `
  --summary-output $summaryPath `
  --split group `
  --folds 5 `
  --seed 7
if ($LASTEXITCODE -ne 0) { throw "Cross-validation export failed (exit $LASTEXITCODE)." }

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

& $Python @argsList
if ($LASTEXITCODE -ne 0) { throw "Reflection build failed (exit $LASTEXITCODE)." }
