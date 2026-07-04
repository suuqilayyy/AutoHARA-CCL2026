param(
  [string]$Output = "knowledge_base\knowledge_base.jsonl",
  [int]$MaxCasesPerBucket = 2
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"

python -m hara_solution.build_kb `
  --train (Join-Path $root "..\train.json") `
  --output (Join-Path $root $Output) `
  --max-cases-per-bucket $MaxCasesPerBucket `
  --manifest (Join-Path $root "knowledge_base\manifest.json")

