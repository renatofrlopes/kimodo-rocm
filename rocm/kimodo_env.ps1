# Environment for running Kimodo on an AMD GPU with ROCm. Dot-source it:  . rocm\kimodo_env.ps1
# Changes only the current PowerShell process, never the user's saved environment.
#
#  - HIP_VISIBLE_DEVICES: ignores any inherited value (a stale one can hide the only ROCm GPU) and
#    selects the first discrete Radeon. Override with $env:KIMODO_HIP_DEVICE = "<index>".
#  - TEXT_ENCODER_DEVICE: defaults to "cpu". The bf16 Llama-3-8B text encoder needs ~17 GB of VRAM
#    together with the motion model, more than a 16 GB card has. Set it to "cuda" yourself on 24 GB+.
#  - PYTORCH_ALLOC_CONF: expandable segments reduce fragmentation-related out-of-memory errors.

$KimodoRoot = Split-Path -Parent $PSScriptRoot
$KimodoPython = Join-Path $KimodoRoot ".venv-rocm\Scripts\python.exe"

Remove-Item Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue
if ($env:KIMODO_HIP_DEVICE) {
    $env:HIP_VISIBLE_DEVICES = $env:KIMODO_HIP_DEVICE
} elseif (Test-Path $KimodoPython) {
    $pick = "import torch; from kimodo.backend import pick_discrete_device_index as p; " +
            "n = torch.cuda.device_count(); " +
            "print(p([torch.cuda.get_device_name(i) for i in range(n)]) if n else '')"
    $ErrorActionPreference_saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $index = (& $KimodoPython -W ignore -c $pick 2>$null | Select-Object -Last 1)
    $ErrorActionPreference = $ErrorActionPreference_saved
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
