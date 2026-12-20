# Kimodo ROCm (Windows, RX 9070) Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run Kimodo (CLI `kimodo_gen` and the `kimodo_demo` web UI) natively on Windows 11 with an AMD Radeon RX 9070 through AMD's ROCm build of PyTorch, with GPU results that match CPU results.

**Architecture:** PyTorch-ROCm exposes HIP under the `torch.cuda` API, so Kimodo's `"cuda"` code paths run unchanged; the port is (a) a reproducible Windows ROCm environment, (b) a CPU-vs-GPU parity test suite that finds kernels that give wrong answers on gfx1201, (c) targeted rewrites of those ops, and (d) launch scripts that fit the 16 GB card. No custom CUDA kernels exist upstream (MotionCorrection is CPU-only C++), so there is nothing to HIPify.

**Tech Stack:** Python 3.12 x64, AMD Windows ROCm 7.2 PyTorch wheels (torch 2.9.x `+rocm`), pytest, PowerShell 5.1 scripts, CMake + MSVC for MotionCorrection.

**Spec:** None written; this plan is derived from the research recorded under "Context" below.

## Context (research, 2026-12-19)

- Upstream: `upstream` remote = `nv-tlabs/kimodo` (Apache-2.0 code; weights under NVIDIA Open Model License, except Kimodo-SMPLX-RP-v1 = NVIDIA R&D, non-commercial; text encoder is Llama-3-8B based → Meta Llama 3 license).
- Prior art:
  - `JadenChun/kimodo` branch `rocm-wsl-port` (fetched locally as `jadenchun/rocm-wsl-port`): WSL2 Docker setup + a fix replacing a broadcasted batched matmul in `kimodo/viz/{smplx,soma}_skin.py::lbs`, which returns **wrong results on ROCm 7.2 / PyTorch 2.9 / gfx1201**. Apache-2.0 → reusable with attribution.
  - `asafdubaa/nvidia-kimodo-amd-rocm` (MIT): Windows `.bat` installer using AMD's Windows ROCm PyTorch wheels on Python 3.12, tested on RX 9070 XT. Script-only; no code fixes.
- This machine: AMD Radeon RX 9070 (gfx1201, 16 GB) + Ryzen iGPU, Windows 11, system Python 3.14 (unsupported by the ROCm wheels), no WSL.
- CUDA touchpoints upstream: `"cuda:0" if torch.cuda.is_available()` in `kimodo/demo/app.py:57`, `kimodo/scripts/generate.py:277`, `benchmark/*.py`; TF32 toggles in `kimodo/skeleton/kinematics.py:243-262` (harmless no-op on ROCm); `check_cuda_health` string match on `"CUDA error"` in `kimodo/demo/app.py:502-524`; SDPA mask branch `device.type == "cuda"` in `kimodo/model/llm2vec/models/*` (still correct on ROCm). The repo has no `tests/` directory.
- VRAM: upstream needs ~17 GB with the bf16 text encoder on GPU, so on a 16 GB card the encoder must run on CPU (`TEXT_ENCODER_DEVICE=cpu`, upstream-supported, <3 GB VRAM).

## Global Constraints

- Python **3.12 x64** only for the ROCm venv; venv lives at `E:\kimodo-rocm\.venv-rocm` and is git-ignored.
- Torch comes only from AMD's Windows ROCm wheel index (the URL is pinned in `rocm/requirements-rocm.txt`); never `pip install torch` from PyPI into this venv.
- GPU device selection stays `"cuda"` / `"cuda:0"`; do not introduce a `"hip"` device string.
- Every upstream file we change gets a one-line header comment `# Modified for ROCm support by the kimodo-rocm project.` (Apache-2.0 §4b). Code taken from `JadenChun/kimodo` is credited in `NOTICE-ROCm.md`.
- Never use "NVIDIA" in the project/package name; README states the project is unofficial and not affiliated with NVIDIA.
- Upstream behavior on NVIDIA/CPU must not change: every rewrite must pass the same parity tests on CPU.

## Review Focus

1. **iGPU picked instead of the RX 9070** — the Ryzen iGPU may enumerate as device 0. Expected: launch scripts set `HIP_VISIBLE_DEVICES` to the discrete card and `kimodo.backend.describe()` prints the RX 9070. Test: `test_backend_selects_discrete_gpu` (Task 1).
2. **Silent numeric corruption from other broadcasted matmuls on gfx1201** (FK, rigid transforms, denoiser attention) — not only LBS. Expected: GPU output within tolerance of CPU. Tests: FK and denoiser parity (Tasks 2, 5).
3. **HIP runtime errors not recognized by the demo's health check** — ROCm raises `"HIP error"` / `"hipErrorX"`, not `"CUDA error"`, so a corrupted context would not auto-restart. Test: `test_health_check_detects_hip_error` (Task 4).
4. **Out-of-memory with text encoder on GPU** — expected: launch scripts default `TEXT_ENCODER_DEVICE=cpu` and the README says why. Test: `test_launch_env_defaults` (Task 6).
5. **MotionCorrection build failure on Windows** (MinGW absent; MSVC path) — expected: setup script builds with MSVC and `import motion_correction` works. Covered by Task 1 verification.

---

## File Structure

- Create `rocm/requirements-rocm.txt` — pinned ROCm torch wheels + bitsandbytes-free deps.
- Create `rocm/setup_venv.ps1` — creates `.venv-rocm`, installs torch-ROCm, then `pip install -e .[all]` and `./MotionCorrection`.
- Create `rocm/kimodo_env.ps1` — sourced by launchers; sets `HIP_VISIBLE_DEVICES`, `TEXT_ENCODER_DEVICE=cpu`, `PYTORCH_HIP_ALLOC_CONF`.
- Create `rocm/start_demo.ps1`, `rocm/generate.ps1` — thin launchers.
- Create `kimodo/backend.py` — backend introspection (`is_rocm`, `gpu_arch`, `describe`, `pick_discrete_device_index`).
- Create `kimodo/viz/lbs.py` — single shared linear-blend-skinning function (ROCm-safe).
- Modify `kimodo/viz/soma_skin.py`, `kimodo/viz/smplx_skin.py` — call `kimodo.viz.lbs.linear_blend_skin`.
- Modify `kimodo/demo/app.py` — health check recognizes HIP errors.
- Create `tests/conftest.py`, `tests/test_backend.py`, `tests/test_lbs_parity.py`, `tests/test_fk_parity.py`, `tests/test_health_check.py`, `tests/test_denoiser_parity.py`, `tests/test_launch_env.py`.
- Create `README_ROCM.md`, `NOTICE-ROCm.md`; modify `.gitignore`, `pyproject.toml` (pytest config + `test` extra).

---

### Task 1: Windows ROCm environment + backend introspection

**Files:**
- Create: `rocm/requirements-rocm.txt`, `rocm/setup_venv.ps1`, `kimodo/backend.py`, `tests/conftest.py`, `tests/test_backend.py`
- Modify: `.gitignore` (add `.venv-rocm/`), `pyproject.toml` (add `test = ["pytest>=8"]` extra and `[tool.pytest.ini_options] markers = ["gpu: needs a ROCm/CUDA GPU"]`)

**Interfaces:**
- Produces:
  - `kimodo.backend.is_rocm() -> bool` — `torch.version.hip is not None`.
  - `kimodo.backend.gpu_arch(index: int = 0) -> str | None` — `torch.cuda.get_device_properties(i).gcnArchName` split on `":"` (e.g. `"gfx1201"`), `None` without GPU.
  - `kimodo.backend.pick_discrete_device_index(names: list[str]) -> int` — index of the first name not matching `r"Radeon\(TM\) Graphics|Radeon Graphics$"` (iGPU), else 0.
  - `kimodo.backend.describe() -> str` — one line: torch version, HIP/CUDA version, device name, arch.
  - pytest fixture `gpu_device` in `tests/conftest.py`: returns `"cuda:0"` or calls `pytest.skip("no GPU")`.

- [ ] **Step 1: Write `tests/test_backend.py`**

```python
import pytest
import torch

from kimodo import backend

def test_pick_discrete_skips_igpu():
    assert backend.pick_discrete_device_index(["AMD Radeon(TM) Graphics", "AMD Radeon RX 9070"]) == 1

def test_pick_discrete_defaults_to_zero():
    assert backend.pick_discrete_device_index(["AMD Radeon RX 9070"]) == 0

@pytest.mark.gpu
def test_backend_selects_discrete_gpu(gpu_device):
    assert backend.is_rocm()
    assert "RX 9070" in torch.cuda.get_device_name(0)
    assert backend.gpu_arch(0) == "gfx1201"
```

- [ ] **Step 2: Run `python -m pytest tests/test_backend.py -v`** — Expected: FAIL, `ModuleNotFoundError: kimodo.backend`.
- [ ] **Step 3: Implement `kimodo/backend.py`** with the four functions above.
- [ ] **Step 4: Write `rocm/requirements-rocm.txt` + `rocm/setup_venv.ps1`.** The script: finds `py -3.12` (fails with a clear message if missing), creates `.venv-rocm`, installs the ROCm SDK runtime + torch wheels from AMD's Windows index exactly as listed in `requirements-rocm.txt` (take the current index URL and wheel names from AMD's "PyTorch on Windows" ROCm 7.2 install page; pin exact versions), then `pip install -e ".[all,test]"` and `pip install ./MotionCorrection` with `CMAKE_GENERATOR="Visual Studio 17 2022"`, and finally prints `python -c "import kimodo.backend as b; print(b.describe())"`.
- [ ] **Step 5: Run `powershell -File rocm\setup_venv.ps1`** — Expected last line contains `AMD Radeon RX 9070` and `gfx1201`; `.venv-rocm\Scripts\python -c "import motion_correction"` exits 0.
- [ ] **Step 6: Run `.venv-rocm\Scripts\python -m pytest tests/test_backend.py -v`** — Expected: 3 passed.
- [ ] **Step 7: Commit** — `git add rocm kimodo/backend.py tests pyproject.toml .gitignore && git commit -m "rocm: Windows ROCm venv setup and backend introspection"`

### Task 2: GPU/CPU parity for forward kinematics

**Files:**
- Create: `tests/test_fk_parity.py`

**Interfaces:**
- Consumes: `gpu_device` fixture (Task 1); `kimodo.skeleton.kinematics.batch_rigid_transform(rot_mats, joints, parents, root_idx)`.

- [ ] **Step 1: Write `test_batch_rigid_transform_parity`** — random rotations (`torch.manual_seed(0)`, build via `torch.linalg.qr` of random 3×3, fix sign), shape `(B=4, J=24, 3, 3)`, joints `(4, 24, 3)`, a chain/tree `parents` tensor with `parents[0] = -1`; run on CPU (float32) and on `gpu_device`; `torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-4, rtol=1e-4)` for every returned tensor.
- [ ] **Step 2: Write `test_joints_from_global_rots_parity`** — same pattern for `kimodo.skeleton.kinematics.joints_from_global_rots` with a frames axis `(2, 60, 24, 3, 3)`.
- [ ] **Step 3: Run `python -m pytest tests/test_fk_parity.py -v`.** Expected: PASS. If either FAILS on gfx1201, apply the same rewrite pattern as Task 3 (replace the broadcasted `@`/`torch.matmul` with `(A * x[..., None, :]).sum(-1)`) in `kimodo/skeleton/kinematics.py`, add the header comment, and re-run until PASS on both CPU and GPU.
- [ ] **Step 4: Commit** — `git commit -am "tests: FK CPU/GPU parity"` (include kinematics.py if changed).

### Task 3: ROCm-safe linear blend skinning

**Files:**
- Create: `kimodo/viz/lbs.py`, `tests/test_lbs_parity.py`
- Modify: `kimodo/viz/soma_skin.py` (`lbs`, line ~59), `kimodo/viz/smplx_skin.py` (`lbs`, line ~214)

**Interfaces:**
- Produces: `kimodo.viz.lbs.linear_blend_skin(affine_mat: Tensor[..., J, 3, 4], bind_vertices: Tensor[..., V, 3], lbs_indices: LongTensor[V, W], lbs_weights: Tensor[..., V, W]) -> Tensor[..., V, 3]`.

- [ ] **Step 1: Write `tests/test_lbs_parity.py`**
  - `reference_lbs(...)` = the upstream expression copied verbatim from `soma_skin.py` (the `@` form) — used only as the CPU oracle.
  - `test_matches_reference_on_cpu`: random inputs, J=30, V=500, W=4, batch `(2, 8)`; `assert_close(linear_blend_skin(...), reference_lbs(...), atol=1e-5, rtol=1e-5)`.
  - `test_gpu_matches_cpu` (`@pytest.mark.gpu`): `assert_close(linear_blend_skin(*gpu_inputs).cpu(), reference_lbs(*cpu_inputs), atol=1e-4, rtol=1e-4)`.
  - `test_upstream_matmul_on_gpu_is_broken` (`@pytest.mark.gpu`, `xfail(strict=False)`): asserts the reference expression on GPU matches CPU — documents the bug; when it starts passing on a newer ROCm we know the workaround can go.
- [ ] **Step 2: Run** — Expected: FAIL, `ModuleNotFoundError: kimodo.viz.lbs`.
- [ ] **Step 3: Implement `linear_blend_skin`** as multiply-and-reduce (per `jadenchun/rocm-wsl-port`): `vs = (affine_mat[..., lbs_indices, :, :] * homog[..., None, None, :]).sum(-1)`, then `(vs * lbs_weights[..., None]).sum(-2)`. Credit JadenChun in a comment and in `NOTICE-ROCm.md`.
- [ ] **Step 4: Replace the body math in both `lbs` methods** with a call to `linear_blend_skin`, keeping their existing signatures and unsqueeze/broadcast prelude; add the header comment to both files.
- [ ] **Step 5: Run `python -m pytest tests/test_lbs_parity.py -v`** — Expected: 2 passed, 1 xfailed (or xpassed).
- [ ] **Step 6: Commit** — `git commit -m "viz: ROCm-safe linear blend skinning shared by SOMA/SMPL-X"`

### Task 4: Recognize HIP errors in the demo health check

**Files:**
- Modify: `kimodo/demo/app.py` (`check_cuda_health`, ~line 502)
- Create: `tests/test_health_check.py`

**Interfaces:**
- Produces: module-level `kimodo.demo.app.is_fatal_gpu_error(message: str) -> bool` — True if the message contains any of `"device-side assert"`, `"CUDA error"`, `"HIP error"`, `"hipError"`.

- [ ] **Step 1: Write tests** — parametrized `test_health_check_detects_hip_error` over `["HIP error: an illegal memory access", "hipErrorLaunchFailure", "CUDA error: device-side assert triggered"]` → `True`; `"shape mismatch"` → `False`.
- [ ] **Step 2: Run** — Expected: FAIL, `ImportError: is_fatal_gpu_error`. (If importing `kimodo.demo.app` needs `viser`, the `[all]` extra from Task 1 provides it.)
- [ ] **Step 3: Implement** `is_fatal_gpu_error` and use it in `check_cuda_health` in place of the inline string test; add header comment.
- [ ] **Step 4: Run** — Expected: 4 passed.
- [ ] **Step 5: Commit** — `git commit -m "demo: treat HIP runtime errors as fatal GPU errors"`

### Task 5: End-to-end denoiser parity and generation smoke test

**Files:**
- Create: `tests/test_denoiser_parity.py`

**Interfaces:**
- Consumes: `kimodo.model.load_model(modelname, device, text_encoder=...)`, `KimodoModel.denoiser(...)` (signature as called in `kimodo_model.py::denoising_step`), `gpu_device` fixture.

- [ ] **Step 1: Write `test_denoiser_single_step_parity`** (`@pytest.mark.gpu`, `@pytest.mark.slow`, skips if `HF_TOKEN`/HF cache lacks `Kimodo-SOMA-RP-v1.2`): load the model twice (CPU and `gpu_device`) with `text_encoder=None` and synthetic `text_feat = torch.randn(1, 16, 4096)` + all-valid `text_pad_mask`; same seeded `motion`, `pad_mask`, `t`, masks; call `model.denoiser(...)` once; `assert_close(gpu.cpu(), cpu, atol=2e-3, rtol=2e-3)`.
- [ ] **Step 2: Run `python -m pytest tests/test_denoiser_parity.py -v -m gpu`.** Expected: PASS. If FAIL, bisect by registering forward hooks on each submodule of the denoiser, report the first module whose output diverges beyond tolerance, and apply the Task 3 rewrite pattern there (with its own unit parity test) before re-running.
- [ ] **Step 3: Smoke-run the CLI** — `$env:TEXT_ENCODER_DEVICE="cpu"; .venv-rocm\Scripts\kimodo_gen "a person walks forward and waves" --output out\smoke` (check flags with `kimodo_gen --help`). Expected: exits 0, writes an output motion file, log shows `cuda:0`; open the output in the demo viewer and confirm the skinned mesh is not distorted.
- [ ] **Step 4: Commit** — `git commit -m "tests: denoiser CPU/GPU parity on ROCm"`

### Task 6: Launchers, docs and attribution

**Files:**
- Create: `rocm/kimodo_env.ps1`, `rocm/start_demo.ps1`, `rocm/generate.ps1`, `tests/test_launch_env.py`, `README_ROCM.md`, `NOTICE-ROCm.md`

**Interfaces:**
- Consumes: `kimodo.backend.pick_discrete_device_index` (Task 1).
- Produces: `rocm/kimodo_env.ps1` sets `$env:HIP_VISIBLE_DEVICES` (from `python -c` calling `pick_discrete_device_index` on `torch.cuda.get_device_name(i)` list, computed **before** the variable is set), `$env:TEXT_ENCODER_DEVICE = "cpu"` unless already set, `$env:PYTORCH_HIP_ALLOC_CONF = "expandable_segments:True"`.

- [ ] **Step 1: Write `test_launch_env_defaults`** — runs `powershell -NoProfile -Command ". rocm\kimodo_env.ps1; $env:TEXT_ENCODER_DEVICE; $env:HIP_VISIBLE_DEVICES"` via `subprocess`, asserts first line `cpu` and second line is a digit; second case presets `TEXT_ENCODER_DEVICE=cuda` and asserts it is kept. Skip on non-Windows.
- [ ] **Step 2: Run** — Expected: FAIL (script missing).
- [ ] **Step 3: Implement the three scripts.** `start_demo.ps1` dot-sources `kimodo_env.ps1`, activates `.venv-rocm`, prints `kimodo.backend.describe()`, runs `kimodo_demo`. `generate.ps1` does the same and forwards `$args` to `kimodo_gen`.
- [ ] **Step 4: Run** — Expected: 2 passed. Then `rocm\start_demo.ps1` and open `http://localhost:7860`: generate one SOMA motion, mesh renders correctly.
- [ ] **Step 5: Write `README_ROCM.md`** (unofficial/not affiliated notice; requirements: Windows 11, RX 9000-series / ROCm-7.2-supported Radeon, Adrenalin driver for ROCm 7.2, Python 3.12; setup → test → launch commands; why the text encoder is on CPU; model-license table incl. SMPL-X R&D restriction and Llama 3 license) and `NOTICE-ROCm.md` (upstream Apache-2.0 notice, list of modified files, JadenChun credit, asafdubaa inspiration).
- [ ] **Step 6: Run the full suite** `python -m pytest -v` — Expected: all pass (slow/gpu included on this machine); also `python -m pytest -m "not gpu"` passes, proving CPU behavior unchanged.
- [ ] **Step 7: Commit and push** — `git commit -m "rocm: launchers, docs, attribution" && git push -u origin rocm-port`

---

## Out of scope (revisit after Task 6)

- 4-bit/8-bit GPU text encoder via the bitsandbytes ROCm preview wheel (would let everything fit in 16 GB VRAM).
- `torch.compile` / HIP graphs speedups; WSL2/Linux Docker path (already exists in `jadenchun/rocm-wsl-port`).
- Upstreaming `linear_blend_skin` and `is_fatal_gpu_error` as a PR to `nv-tlabs/kimodo`.
