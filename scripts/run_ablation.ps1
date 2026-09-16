param(
  [string]$TrainPath = "",
  [string]$OutputDirectory = "outputs\ablation",
  [string]$Reference = "experiments\results\camera_ready\reference_metrics.json",
  [string]$Python = "python",
  [switch]$SavePredictions
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "common.ps1")
$argsList = @(
  (Join-Path $root "experiments\run_ablation.py"),
  "--train", (Resolve-HaraDataPath $root "train.json" $TrainPath),
  "--output-dir", (Resolve-HaraRepoPath $root $OutputDirectory)
)
if ($Reference) { $argsList += @("--reference", (Resolve-HaraRepoPath $root $Reference)) }
if ($SavePredictions) { $argsList += "--save-predictions" }
& $Python @argsList
if ($LASTEXITCODE -ne 0) { throw "Ablation failed (exit $LASTEXITCODE)." }
