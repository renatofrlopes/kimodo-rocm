# Starts the Kimodo web demo on an AMD GPU (ROCm). Open http://localhost:7860 when it is ready.
# Usage:  powershell -ExecutionPolicy Bypass -File rocm\start_demo.ps1 [kimodo_demo options]
. (Join-Path $PSScriptRoot "kimodo_env.ps1")
& $KimodoPython -W ignore -c "import kimodo.backend as b; print(b.describe())"
& (Join-Path $KimodoRoot ".venv-rocm\Scripts\kimodo_demo.exe") @args
exit $LASTEXITCODE
