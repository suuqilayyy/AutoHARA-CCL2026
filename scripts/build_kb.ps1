param(
  [string]$Output = "knowledge_base\knowledge_base.jsonl",
  [int]$MaxCasesPerBucket = 2,
  [int]$TargetTopK = 5,
  [switch]$IncludeTargets
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"

$argsList = @(
  "-m", "hara_solution.build_kb",
  "--train", (Join-Path $root "..\train.json"),
  "--output", (Join-Path $root $Output),
  "--max-cases-per-bucket", "$MaxCasesPerBucket",
  "--manifest", (Join-Path $root "knowledge_base\manifest.json"),
  "--target-top-k", "$TargetTopK"
)

if ($IncludeTargets) {
  $argsList += @("--target-input", (Join-Path $root "..\val.json"))
  $argsList += @("--target-input", (Join-Path $root "..\test.json"))
}

python @argsList
