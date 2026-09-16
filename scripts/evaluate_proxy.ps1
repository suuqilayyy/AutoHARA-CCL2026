param(
  [int]$Folds = 5,
  [int]$Seed = 7,
  [string]$TrainPath = "",
  [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "common.ps1")
$env:PYTHONPATH = Join-Path $root "src"

& $Python -m hara_solution.evaluate `
  --train (Resolve-HaraDataPath $root "train.json" $TrainPath) `
  --folds $Folds `
  --seed $Seed
if ($LASTEXITCODE -ne 0) { throw "Proxy evaluation failed (exit $LASTEXITCODE)." }
