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
  MotionCorrection extension.
- Node.js LTS (with npm) on PATH, to build the demo's 3D viewer once during setup.
- About 8 GB of disk for the ROCm SDK, PyTorch and dependencies, plus about 16 GB for the text-encoder model.
- At least 32 GB of RAM if the text encoder runs on the CPU (the default, see below).
- A Hugging Face account with access to `meta-llama/Meta-Llama-3-8B-Instruct`, logged in with `hf auth login`.

## Setup

```powershell
git clone https://github.com/renatofrlopes/kimodo-rocm.git
cd kimodo-rocm
powershell -ExecutionPolicy Bypass -File rocm\setup_venv.ps1
```

This creates `.venv-rocm`, installs the ROCm SDK and PyTorch from `repo.radeon.com`, installs Kimodo and
builds MotionCorrection with MSVC and pre-builds the viser web viewer (its own first-run build fails on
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
- **`TEXT_ENCODER_DEVICE=cpu`** by default. The bf16 Llama-3-8B text encoder plus the motion model need about
  17 GB of VRAM, more than a 16 GB card has. On the CPU, encoding a prompt is slower but only once per prompt.
  If you have 24 GB or more of VRAM, set `$env:TEXT_ENCODER_DEVICE = "cuda"` before launching.
- **`TEXT_ENCODER_QUANT`** (optional, `8bit` or `4bit`) puts a quantized text encoder on the GPU, so it fits on
  a 12-16 GB card next to the motion model. Use it with `TEXT_ENCODER_DEVICE=cuda`:

  ```powershell
  $env:TEXT_ENCODER_DEVICE = "cuda"; $env:TEXT_ENCODER_QUANT = "8bit"
  powershell -ExecutionPolicy Bypass -File rocm\start_demo.ps1
  ```

  Measured on an RX 9070, with the encoder loaded:

  | Encoder | Time per prompt | RAM | VRAM | Embedding vs bf16 (cosine) |
  |---|---|---|---|---|
  | CPU, bf16 (default) | 0.9 s | 13 GiB | 0 | 1 |
  | GPU, `8bit` | 0.05 s | 1.8 GiB | 7.6 GiB | 0.998 |
  | GPU, `4bit` | 0.03 s | 1.7 GiB | 4.4 GiB | 0.985 |

  With the same seed, the 8-bit encoder moved the joints of a 5-second walk by 4 cm on average. Loading still
  reads the full-precision weights first, so a single `generate.ps1` run is not faster; the demo, which keeps
  the encoder loaded, is where it pays off. Not upstream behaviour: leave it unset for identical results.
- **`PYTORCH_ALLOC_CONF=expandable_segments:True`** reduces out-of-memory errors from fragmentation.

## What changed from upstream

- `kimodo/viz/lbs.py`: linear blend skinning without the broadcasted batched matmul that returns wrong vertices
  on ROCm 7.2.1 / gfx1201 at real mesh sizes (77 joints, 10,000+ vertices). It is used by the SMPL-X skin and the
  `skin_standard.npz` SOMA skin. The demo's default SOMA mesh (the "SOMA layer") is skinned on the CPU and was
  never affected.
- `kimodo/demo/app.py`, `kimodo/demo/queue_manager.py`: GPU error checks also recognise HIP runtime errors. After a
  fatal GPU error the demo exits with code 1 instead of hanging with a corrupted GPU context; run the launcher
  again to restart it.
- `kimodo/backend.py`: reports whether PyTorch is a ROCm or CUDA build, and picks the first GPU that is not
  integrated.
- `kimodo/model/llm2vec/`: optional 8-bit / 4-bit text encoder (`TEXT_ENCODER_QUANT`, off by default).
- `rocm/`: Windows setup script and launchers. `tests/`: CPU-vs-GPU parity tests.

Results on NVIDIA GPUs and on CPU are unchanged and the same tests pass on CPU. The new skinning also uses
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

If your environment has a stale `HIP_VISIBLE_DEVICES`, clear it for the test shell first:
`Remove-Item Env:HIP_VISIBLE_DEVICES`.

## Licenses

- **Code**: Apache-2.0, as upstream. See `LICENSE` and `NOTICE-ROCm.md`.
- **Model weights** are licensed separately by NVIDIA, as shown on each Hugging Face page:
  the Kimodo SOMA and G1 models use the NVIDIA Open Model License. **Kimodo-SMPLX-RP-v1** uses the
  NVIDIA R&D Model License, which allows **non-commercial research only**.
- **Text encoder**: LLM2Vec on Meta-Llama-3-8B-Instruct, under the Meta Llama 3 Community License.
- **ROCm and PyTorch wheels** come from AMD under their own licenses; **bitsandbytes** is MIT.

Read the model licenses before any commercial use.
