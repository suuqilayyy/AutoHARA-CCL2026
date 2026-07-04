param(
  [int]$Folds = 5,
  [int]$Seed = 7
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"

python -m hara_solution.evaluate `
  --train (Join-Path $root "..\train.json") `
  --folds $Folds `
  --seed $Seed

