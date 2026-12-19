# Creates .venv-rocm (Python 3.12) with AMD's Windows ROCm PyTorch and installs Kimodo into it.
# Usage (from anywhere):  powershell -ExecutionPolicy Bypass -File rocm\setup_venv.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root ".venv-rocm"
$Py = Join-Path $Venv "Scripts\python.exe"

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

function Find-Python312 {
    # Native stderr must not abort the lookup (PowerShell 5.1 + Stop turns it into an error).
    $ErrorActionPreference = "Continue"
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        $path = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $path) { return $path.Trim() }
    }
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        $path = & uv python find 3.12 2>$null
        if ($LASTEXITCODE -eq 0 -and $path) { return $path.Trim() }
    }
    throw "Python 3.12 x64 not found. Install it from python.org (or 'uv python install 3.12') and re-run."
}

if (-not (Test-Path $Py)) {
    $base = Find-Python312
    Write-Host "Creating $Venv with $base"
    Invoke-Checked $base @("-m", "venv", $Venv)
}

Invoke-Checked $Py @("-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools")
Invoke-Checked $Py @("-m", "pip", "install", "-r", (Join-Path $PSScriptRoot "requirements-rocm.txt"))

# Kimodo itself; MotionCorrection is built separately below with MSVC.
$env:SKIP_MOTION_CORRECTION_IN_SETUP = "1"
Invoke-Checked $Py @("-m", "pip", "install", "-e", "$Root[all,test]")
Remove-Item Env:SKIP_MOTION_CORRECTION_IN_SETUP

$env:CMAKE_GENERATOR = "Visual Studio 17 2022"
Invoke-Checked $Py @("-m", "pip", "install", (Join-Path $Root "MotionCorrection"))
Remove-Item Env:CMAKE_GENERATOR

# Guard: a dependency must not have swapped the ROCm torch for a PyPI build.
Invoke-Checked $Py @("-c", "import torch, sys; sys.exit(0 if torch.version.hip else 'torch is not a ROCm build: ' + torch.__version__)")
Invoke-Checked $Py @("-c", "import motion_correction")
Invoke-Checked $Py @("-c", "import kimodo.backend as b; print(b.describe())")
