# NOTICE for the kimodo-rocm port

This project is a modified version of **Kimodo** by NVIDIA Corporation & Affiliates
(https://github.com/nv-tlabs/kimodo), licensed under the Apache License, Version 2.0 (see `LICENSE`).
It is an unofficial community port and is not affiliated with or endorsed by NVIDIA or AMD.

## Files modified from upstream

Each carries the line `# Modified for ROCm support by the kimodo-rocm project.`

- `kimodo/viz/soma_skin.py`: skinning math replaced by `kimodo.viz.lbs.linear_blend_skin`.
- `kimodo/viz/smplx_skin.py`: same.
- `kimodo/demo/app.py`, `kimodo/demo/queue_manager.py`: GPU error checks also recognise HIP (ROCm) runtime errors.
- `kimodo/model/llm2vec/llm2vec_wrapper.py`: optional 8-bit / 4-bit text encoder on the GPU (`TEXT_ENCODER_QUANT`).
- `README.md`: a note at the top pointing to `README_ROCM.md` (Markdown, so it has no comment header).
- `pyproject.toml`: `test` extra and pytest configuration.
- `.gitignore`: ignores the ROCm virtual environment and local outputs.

## Files added

`kimodo/backend.py`, `kimodo/viz/lbs.py`, `kimodo/model/llm2vec/quantize.py`, `.github/workflows/cpu-tests.yml`, `rocm/*`, `tests/*`, `README_ROCM.md`, this file, and
`docs/superpowers/plans/2026-12-19-rocm-windows-port.md`.

## Credits

- The ROCm-safe skinning formula in `kimodo/viz/lbs.py` follows the workaround published by
  **JadenChun** in the `rocm-wsl-port` branch of https://github.com/JadenChun/kimodo (Apache-2.0).
- Using AMD's Windows ROCm PyTorch wheels with Python 3.12 follows the approach of
  https://github.com/asafdubaa/nvidia-kimodo-amd-rocm (MIT). No code from it is included.
