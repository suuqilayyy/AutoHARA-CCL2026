param(
  [string]$Output = "knowledge_base\knowledge_base.jsonl",
  [int]$MaxCasesPerBucket = 2,
  [int]$TargetTopK = 5,
  [switch]$IncludeTargets,
  [string]$TrainPath = "",
  [string]$ValidationPath = "",
  [string]$TestPath = "",
  [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "common.ps1")
$env:PYTHONPATH = Join-Path $root "src"

$argsList = @(
  "-m", "hara_solution.build_kb",
  "--train", (Resolve-HaraDataPath $root "train.json" $TrainPath),
  "--output", (Resolve-HaraRepoPath $root $Output),
  "--max-cases-per-bucket", "$MaxCasesPerBucket",
  "--manifest", (Join-Path $root "knowledge_base\manifest.json"),
  "--target-top-k", "$TargetTopK"
)

if ($IncludeTargets) {
  $argsList += @("--target-input", (Resolve-HaraDataPath $root "val.json" $ValidationPath))
  $argsList += @("--target-input", (Resolve-HaraDataPath $root "test.json" $TestPath))
}

& $Python @argsList
if ($LASTEXITCODE -ne 0) { throw "Knowledge-base build failed (exit $LASTEXITCODE)." }
