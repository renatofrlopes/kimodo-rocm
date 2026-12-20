# kimodo-rocm: Kimodo on AMD Radeon GPUs (Windows, ROCm)

> **Unofficial.** This is a community port of [nv-tlabs/kimodo](https://github.com/nv-tlabs/kimodo).
> It is not affiliated with, endorsed by or supported by NVIDIA or AMD.

This fork runs Kimodo's motion generation (the `kimodo_gen` CLI and the `kimodo_demo` web UI) natively on
Windows with an AMD Radeon GPU, using AMD's ROCm build of PyTorch. No WSL, Docker or ZLUDA is needed.

PyTorch's ROCm build exposes the GPU through the usual `torch.cuda` API, so Kimodo still reports
`Using device: cuda:0`. That is expected on AMD.

## Tested on

| | |
|---|---|
| GPU | AMD Radeon RX 9070 (gfx1201, 16 GB) |
| OS | Windows 11 |
| Runtime | ROCm 7.2.1 for Windows, PyTorch 2.9.1+rocm7.2.1 |
| Python | 3.12 x64 (required by AMD's Windows wheels) |
| Speed | 100 diffusion steps for a 5 s clip in about 16 s |

Other Radeon cards that AMD's Windows ROCm 7.2.1 supports should work, but are untested.

## Requirements

- Windows 11 and an AMD Adrenalin driver recent enough for ROCm 7.2.1.
- Python 3.12 x64 (from python.org, or `uv python install 3.12`).
- Visual Studio 2019, 2022 or 2026 (or its Build Tools) with the C++ workload, and CMake, to build the
  MotionCorrection extension. Without Visual Studio, setup uses MinGW-w64 if `g++` is on PATH.
- Node.js LTS (with npm) on PATH, to build the demo's 3D viewer once during setup.
- About 8 GB of disk for the ROCm SDK, PyTorch and dependencies, plus about 16 GB for the text-encoder model.
- At least 32 GB of RAM: the text encoder is read at full precision (about 16 GB) while loading, also when it
  then runs on the GPU.
- A Hugging Face account with access to `meta-llama/Meta-Llama-3-8B-Instruct`, logged in with `hf auth login`.

## Setup

```powershell
git clone https://github.com/renatofrlopes/kimodo-rocm.git
cd kimodo-rocm
powershell -ExecutionPolicy Bypass -File rocm\setup_venv.ps1
```

This creates `.venv-rocm`, installs the ROCm SDK and PyTorch from `repo.radeon.com`, installs Kimodo and
builds MotionCorrection (with the Visual Studio it finds, or MinGW) and pre-builds the viser web viewer (its own first-run build fails on
Windows). The last line it prints should name your Radeon card and its `gfx` architecture.

## Run

```powershell
powershell -ExecutionPolicy Bypass -File rocm\start_demo.ps1
```

Then open http://localhost:7860. For the command line:

```powershell
powershell -ExecutionPolicy Bypass -File rocm\generate.ps1 "a person walks forward and waves" --output out\walk --bvh
```

Both launchers dot-source `rocm\kimodo_env.ps1`, which changes only that PowerShell process:

- **`HIP_VISIBLE_DEVICES`** is reset and set to the first GPU that is not integrated. A stale value inherited from your
  environment (for example `1` on a machine where ROCm lists only one GPU) would otherwise hide the card.
  Set `KIMODO_HIP_DEVICE` to force a device index.
- **Text encoder:** by default the launchers run an **8-bit** Llama-3-8B text encoder **on the GPU**
  (`TEXT_ENCODER_DEVICE=cuda`, `TEXT_ENCODER_QUANT=8bit`) when the selected card has 12 GiB of VRAM or more
  and bitsandbytes is installed (setup installs it). Otherwise they use the full-precision encoder on the CPU.
  The full-precision (bf16) encoder plus the motion model need about 17 GB of VRAM, more than a 16 GB card has.
  Measured on an RX 9070, with the encoder loaded:

  | Encoder | Settings | Time per prompt | RAM | VRAM | Embedding vs bf16 (cosine) |
  |---|---|---|---|---|---|
  | GPU, 8-bit (default) | `TEXT_ENCODER_QUANT=8bit` | 0.05 s | 1.8 GiB | 7.6 GiB | 0.998 |
  | GPU, 4-bit | `TEXT_ENCODER_QUANT=4bit` | 0.03 s | 1.7 GiB | 4.4 GiB | 0.985 |
  | CPU, bf16 | `TEXT_ENCODER_DEVICE=cpu` | 0.9 s | 13 GiB | 0 | 1 |

  The 8-bit encoder is not upstream behaviour: with the same seed it moved the joints of a 5-second walk by
  4 cm on average. For results identical to upstream, choose the CPU encoder before launching:

  ```powershell
  $env:TEXT_ENCODER_DEVICE = "cpu"
  powershell -ExecutionPolicy Bypass -File rocm\start_demo.ps1
  ```

  `TEXT_ENCODER_QUANT=none` on its own also means the CPU encoder; `8bit` or `4bit` on its own means the GPU.
  On a card with 24 GB or more you can run the full-precision encoder on the GPU with
  `$env:TEXT_ENCODER_DEVICE = "cuda"; $env:TEXT_ENCODER_QUANT = "none"`.
- **`PYTORCH_ALLOC_CONF=expandable_segments:True`** reduces out-of-memory errors from fragmentation.

## What changed from upstream

- `kimodo/viz/lbs.py`: linear blend skinning without the broadcasted batched matmul that returns wrong vertices
  on ROCm 7.2.1 / gfx1201 at real mesh sizes (77 joints, 10,000+ vertices). It is used by the SMPL-X skin and the
  `skin_standard.npz` SOMA skin, which is the demo's default body mesh. The optional "SOMA layer" mesh (a
  checkbox in the demo) is skinned on the CPU and was never affected.
- `kimodo/demo/app.py`, `kimodo/demo/queue_manager.py`: GPU error checks also recognise HIP runtime errors, so on
  ROCm a fatal GPU error now makes the demo exit with code 1, as upstream does for CUDA errors, instead of
  carrying on with a broken GPU context. Run the launcher again to restart it.
- `kimodo/backend.py`: reports whether PyTorch is a ROCm or CUDA build, and picks the first GPU that is not
  integrated.
- `kimodo/model/llm2vec/`: 8-bit / 4-bit text encoder on the GPU (`TEXT_ENCODER_QUANT`). The launchers
  choose 8-bit on cards with 12 GiB or more; Kimodo used without them keeps upstream's default.
- `rocm/`: Windows setup script, launchers and pinned ROCm, PyTorch and bitsandbytes versions.
- `tests/`: CPU-vs-GPU parity tests and tests for the launchers, the backend and the quantized encoder.
  `.github/workflows/cpu-tests.yml` runs the CPU-only ones on Windows for every pull request.

Results on NVIDIA GPUs and on CPU are unchanged (the 8-bit encoder applies only through the ROCm launchers),
and the same tests pass on CPU. The new skinning also uses
less GPU memory and time than upstream's: for a 64-frame SMPL-X chunk on the RX 9070, 0.12 GiB and 19 ms
instead of 2.6 GiB and 71 ms.

## Updating from upstream

To bring in later changes from NVIDIA's repository:

```powershell
git remote add upstream https://github.com/nv-tlabs/kimodo.git   # once
git fetch upstream
git merge upstream/main
```

Conflicts are most likely in `kimodo/viz/soma_skin.py` and `kimodo/viz/smplx_skin.py`, whose skinning code this
port replaces; keep the `linear_blend_skin` call. Run the tests afterwards.

## Hugging Face cache on Windows

Without symlink permission, the Hugging Face cache stores plain copies of files instead of links, so files
shared by several downloaded revisions take space twice. For a single download this makes no difference.
Turning on Windows **Developer Mode** (Settings > System > For developers) allows symlinks.
The launchers hide the warning about it (`HF_HUB_DISABLE_SYMLINKS_WARNING=1`).

## Tests

```powershell
.venv-rocm\Scripts\python -m pytest            # everything, including GPU and model-loading tests
.venv-rocm\Scripts\python -m pytest -m "not gpu"   # CPU-only tests
```

The tests don't go through the launchers. If your environment has a stale `HIP_VISIBLE_DEVICES` or
`CUDA_VISIBLE_DEVICES`, clear it for the test shell first:
`Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue`.

## Licenses

- **Code**: Apache-2.0, as upstream. See `LICENSE` and `NOTICE-ROCm.md`.
- **Model weights** are licensed separately by NVIDIA, as shown on each Hugging Face page:
  the Kimodo SOMA and G1 models use the NVIDIA Open Model License. **Kimodo-SMPLX-RP-v1** uses the
  NVIDIA R&D Model License, which allows **non-commercial research only**.
- **Text encoder**: LLM2Vec on Meta-Llama-3-8B-Instruct, under the Meta Llama 3 Community License.
- **ROCm and PyTorch wheels** come from AMD under their own licenses; **bitsandbytes** is MIT.

Read the model licenses before any commercial use.
