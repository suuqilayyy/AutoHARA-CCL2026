function Resolve-HaraDataPath {
  param([string]$Root, [string]$Name, [string]$ExplicitPath = "")
  if ($ExplicitPath) {
    $candidates = @([IO.Path]::GetFullPath($ExplicitPath))
  } elseif ($env:HARA_DATA_DIR) {
    $candidates = @(Join-Path $env:HARA_DATA_DIR $Name)
  } else {
    $candidates = @(
      (Join-Path $Root "data\$Name"),
      (Join-Path $Root "..\$Name")
    )
  }
  foreach ($candidate in $candidates) {
    if (Test-Path -LiteralPath $candidate -PathType Leaf) {
      return (Resolve-Path -LiteralPath $candidate).Path
    }
  }
  throw "Missing $Name. Place official data in data/, set HARA_DATA_DIR, or pass an explicit path."
}

function Resolve-HaraRepoPath {
  param([string]$Root, [string]$Path)
  if ([IO.Path]::IsPathRooted($Path)) { return $Path }
  return Join-Path $Root $Path
}
