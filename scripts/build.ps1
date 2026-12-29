param(
  [switch]$Clean,
  [switch]$Run,
  [string]$Target = "ising-sim"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $RepoRoot "build"
$VcVars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

if (-not (Test-Path $VcVars)) {
  throw "vcvars64.bat not found at: $VcVars"
}

if ($Clean -and (Test-Path $BuildDir)) {
  Remove-Item -Recurse -Force $BuildDir
}

$Command = "`"$VcVars`" && cmake -S `"$RepoRoot`" -B `"$BuildDir`" -G Ninja && cmake --build `"$BuildDir`""
cmd /c $Command
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}

if ($Run) {
  $Exe = Join-Path $BuildDir "tools\$Target\$Target.exe"
  & $Exe
}
