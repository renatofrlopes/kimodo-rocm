# Environment for running Kimodo on an AMD GPU with ROCm. Dot-source it:  . rocm\kimodo_env.ps1
# Changes only the current PowerShell process, never the user's saved environment.
#
#  - HIP_VISIBLE_DEVICES: inherited HIP_/CUDA_/ROCR_VISIBLE_DEVICES values are cleared (a stale one can hide the
#    only ROCm GPU; HIP on Windows honours CUDA_VISIBLE_DEVICES too), then the first GPU that is not integrated
#    is selected. Override with $env:KIMODO_HIP_DEVICE = "<index>".
#  - KIMODO_BACKEND_DESCRIPTION: one line naming torch, HIP and the selected GPU, for the launchers to print.
#  - TEXT_ENCODER_DEVICE / TEXT_ENCODER_QUANT: when neither is set, the 8-bit text encoder runs on the GPU
#    (about 7.5 GiB of VRAM) if the selected card has 12 GiB or more and bitsandbytes is installed;
#    otherwise the full-precision encoder runs on the CPU (needs about 16 GB of RAM). The bf16 encoder does
#    not fit next to the motion model on a 16 GB card. Explicit values are kept; TEXT_ENCODER_QUANT=none
#    alone means the full-precision encoder on the CPU, 8bit or 4bit alone means the GPU.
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
              "print('' if i is None else i); print(describe(i or 0)); " +
              "import importlib.util as u, torch; ok = i is not None and i < torch.cuda.device_count(); " +
              "g = torch.cuda.get_device_properties(i).total_memory / 2**30 if ok else 0; " +
              "print('%.1f %d' % (g, u.find_spec('bitsandbytes') is not None))"
    $ErrorActionPreference_saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $lines = @(& $KimodoPython -W ignore -c $select 2>$null)
    $ErrorActionPreference = $ErrorActionPreference_saved
    $vramGiB = 0.0
    $hasBitsandbytes = $false
    if ($lines.Count -ge 3) {
        $index = $lines[-3]
        $env:KIMODO_BACKEND_DESCRIPTION = $lines[-2]
        $vram, $bnb = $lines[-1] -split " "
        $vramGiB = [double]::Parse($vram, [Globalization.CultureInfo]::InvariantCulture)
        $hasBitsandbytes = $bnb -eq "1"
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

if (-not $env:TEXT_ENCODER_DEVICE) {
    $quant = "$env:TEXT_ENCODER_QUANT".Trim().ToLower()
    if ($quant -in "8bit", "int8", "4bit", "nf4") {
        $env:TEXT_ENCODER_DEVICE = "cuda"
    } elseif (-not $quant -and $vramGiB -ge 12 -and $hasBitsandbytes) {
        $env:TEXT_ENCODER_DEVICE = "cuda"
        $env:TEXT_ENCODER_QUANT = "8bit"
    } else {
        $env:TEXT_ENCODER_DEVICE = "cpu"
    }
}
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
