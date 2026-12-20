# Environment for running Kimodo on an AMD GPU with ROCm. Dot-source it:  . rocm\kimodo_env.ps1
# Changes only the current PowerShell process, never the user's saved environment.
#
#  - HIP_VISIBLE_DEVICES: inherited HIP_/CUDA_/ROCR_VISIBLE_DEVICES values are cleared (a stale one can hide the
#    only ROCm GPU; HIP on Windows honours CUDA_VISIBLE_DEVICES too), then the first GPU that is not integrated
#    is selected. Override with $env:KIMODO_HIP_DEVICE = "<index>".
#  - KIMODO_BACKEND_DESCRIPTION: one line naming torch, HIP and the selected GPU, for the launchers to print.
#  - TEXT_ENCODER_DEVICE: defaults to "cpu". The bf16 Llama-3-8B text encoder needs ~17 GB of VRAM
#    together with the motion model, more than a 16 GB card has. Set it to "cuda" yourself on 24 GB+,
#    or on 12-16 GB together with TEXT_ENCODER_QUANT=8bit (about 7.5 GiB) or 4bit (about 4.4 GiB).
#  - PYTORCH_ALLOC_CONF: expandable segments reduce fragmentation-related out-of-memory errors.
#  - KIMODO_VENV: path of the virtual environment (default: .venv-rocm in the repository).

$KimodoRoot = Split-Path -Parent $PSScriptRoot
$KimodoVenv = if ($env:KIMODO_VENV) { $env:KIMODO_VENV } else { Join-Path $KimodoRoot ".venv-rocm" }
$KimodoPython = Join-Path $KimodoVenv "Scripts\python.exe"

foreach ($name in "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES") {
    Remove-Item "Env:$name" -ErrorAction SilentlyContinue
}
Remove-Item Env:KIMODO_BACKEND_DESCRIPTION -ErrorAction SilentlyContinue

if (Test-Path $KimodoPython) {
    # One Python start both picks the device and describes it (importing torch takes seconds).
    $select = "import os; from kimodo.backend import describe, discrete_device_index as d; " +
              "o = os.environ.get('KIMODO_HIP_DEVICE'); i = int(o) if o else d(); " +
              "print('' if i is None else i); print(describe(i or 0))"
    $ErrorActionPreference_saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $lines = @(& $KimodoPython -W ignore -c $select 2>$null)
    $ErrorActionPreference = $ErrorActionPreference_saved
    if ($lines.Count -ge 2) {
        $index = $lines[-2]
        $env:KIMODO_BACKEND_DESCRIPTION = $lines[-1]
    } else {
        $index = ""
    }
    if ($index -match '^\d+$') {
        $env:HIP_VISIBLE_DEVICES = $index
    } else {
        Write-Warning "No ROCm GPU found. Check the AMD Adrenalin driver supports ROCm 7.2.1; Kimodo will run on CPU."
    }
} else {
    Write-Warning "ROCm venv not found at $KimodoPython. Run rocm\setup_venv.ps1 first."
}

if (-not $env:TEXT_ENCODER_DEVICE) { $env:TEXT_ENCODER_DEVICE = "cpu" }
if (-not $env:PYTORCH_ALLOC_CONF) { $env:PYTORCH_ALLOC_CONF = "expandable_segments:True" }
if (-not $env:HF_HUB_DISABLE_SYMLINKS_WARNING) { $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1" }

function Invoke-KimodoTool {
    # Runs a Kimodo console script from the venv; fails clearly if setup did not install it.
    param([string]$Name, [string[]]$Arguments)
    $exe = Join-Path $KimodoVenv "Scripts\$Name"
    if (-not (Test-Path $exe)) {
        Write-Error "$exe not found. Run rocm\setup_venv.ps1 first." -ErrorAction Continue
        return 1
    }
    if ($env:KIMODO_BACKEND_DESCRIPTION) { Write-Host $env:KIMODO_BACKEND_DESCRIPTION }
    & $exe @Arguments | Out-Host
    return $LASTEXITCODE
}
