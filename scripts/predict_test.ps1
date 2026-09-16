param(
  [string]$Output = "outputs\test_predictions.jsonl",
  [switch]$StrictOutputOnly,
  [switch]$DisableLLM,
  [switch]$RequireLLM,
  [switch]$OnlyLowConfidenceLLM,
  [switch]$AllowLLMLabelUpdates,
  [string]$KnowledgeBase = "knowledge_base\knowledge_base.jsonl",
  [string]$ReflectionBase = "knowledge_base\mistake_reflections.jsonl",
  [switch]$Force,
  [string]$TrainPath = "",
  [string]$InputPath = "",
  [string]$Python = "python",
  [int]$Limit = 0
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "common.ps1")
$env:PYTHONPATH = Join-Path $root "src"

$argsList = @(
  "-m", "hara_solution.predict",
  "--train", (Resolve-HaraDataPath $root "train.json" $TrainPath),
  "--input", (Resolve-HaraDataPath $root "test.json" $InputPath),
  "--output", (Resolve-HaraRepoPath $root $Output),
  "--config", (Join-Path $root "configs\default.yaml"),
  "--knowledge-base", (Resolve-HaraRepoPath $root $KnowledgeBase),
  "--reflection-base", (Resolve-HaraRepoPath $root $ReflectionBase)
)

if ($StrictOutputOnly) { $argsList += "--strict-output-only" }
if ($DisableLLM) { $argsList += "--disable-llm" }
if ($RequireLLM) { $argsList += "--require-llm" }
if ($OnlyLowConfidenceLLM) { $argsList += "--only-low-confidence-llm" }
if ($AllowLLMLabelUpdates) { $argsList += "--allow-llm-label-updates" }
if ($Force) { $argsList += "--force" }
if ($Limit -gt 0) { $argsList += @("--limit", "$Limit") }

& $Python @argsList
if ($LASTEXITCODE -ne 0) { throw "Prediction failed (exit $LASTEXITCODE)." }
