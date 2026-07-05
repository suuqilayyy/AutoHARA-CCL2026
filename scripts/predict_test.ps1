param(
  [string]$Output = "outputs\test_predictions.jsonl",
  [switch]$StrictOutputOnly,
  [switch]$DisableLLM,
  [switch]$RequireLLM,
  [switch]$OnlyLowConfidenceLLM,
  [switch]$AllowLLMLabelUpdates,
  [string]$KnowledgeBase = "knowledge_base\knowledge_base.jsonl",
  [string]$ReflectionBase = "knowledge_base\mistake_reflections.jsonl",
  [switch]$Force
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"

$argsList = @(
  "-m", "hara_solution.predict",
  "--train", (Join-Path $root "..\train.json"),
  "--input", (Join-Path $root "..\test.json"),
  "--output", (Join-Path $root $Output),
  "--config", (Join-Path $root "configs\default.yaml"),
  "--knowledge-base", (Join-Path $root $KnowledgeBase),
  "--reflection-base", (Join-Path $root $ReflectionBase)
)

if ($StrictOutputOnly) { $argsList += "--strict-output-only" }
if ($DisableLLM) { $argsList += "--disable-llm" }
if ($RequireLLM) { $argsList += "--require-llm" }
if ($OnlyLowConfidenceLLM) { $argsList += "--only-low-confidence-llm" }
if ($AllowLLMLabelUpdates) { $argsList += "--allow-llm-label-updates" }
if ($Force) { $argsList += "--force" }

python @argsList
