param(
  [string]$Output = "outputs\val_predictions.jsonl",
  [int]$Limit = 0,
  [switch]$DisableLLM,
  [switch]$RequireLLM,
  [switch]$OnlyLowConfidenceLLM,
  [switch]$AllowLLMLabelUpdates,
  [string]$KnowledgeBase = "knowledge_base\knowledge_base.jsonl",
  [switch]$Force
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"

$argsList = @(
  "-m", "hara_solution.predict",
  "--train", (Join-Path $root "..\train.json"),
  "--input", (Join-Path $root "..\val.json"),
  "--output", (Join-Path $root $Output),
  "--config", (Join-Path $root "configs\default.yaml"),
  "--knowledge-base", (Join-Path $root $KnowledgeBase)
)

if ($Limit -gt 0) { $argsList += @("--limit", "$Limit") }
if ($DisableLLM) { $argsList += "--disable-llm" }
if ($RequireLLM) { $argsList += "--require-llm" }
if ($OnlyLowConfidenceLLM) { $argsList += "--only-low-confidence-llm" }
if ($AllowLLMLabelUpdates) { $argsList += "--allow-llm-label-updates" }
if ($Force) { $argsList += "--force" }

python @argsList
