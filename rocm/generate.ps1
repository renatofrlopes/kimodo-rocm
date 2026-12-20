# Generates motion from the command line on an AMD GPU (ROCm). Arguments go straight to kimodo_gen.
# Example:  powershell -ExecutionPolicy Bypass -File rocm\generate.ps1 "a person jumps" --output out\jump --bvh
. (Join-Path $PSScriptRoot "kimodo_env.ps1")
& $KimodoPython -W ignore -c "import kimodo.backend as b; print(b.describe())"
& (Join-Path $KimodoRoot ".venv-rocm\Scripts\kimodo_gen.exe") @args
exit $LASTEXITCODE
