# Wan2.2 & Qwen-Image 2.1 on AMD RDNA 3 (Windows ROCm 10.1.0)

> **Attribution & Scope (Read First)**
> **100% of the inference engine and GPU kernels are upstream work** — this repository contains **0 lines of custom `stable-diffusion.cpp` kernel code**.
> - Engine: **[leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)** (`master-1285-bb0f1a6`, official Windows ROCm 10.1.0 build — including HIP MMA Flash Attention, SageAttention, INT8 linear mode, `conv2d`/`conv3d` implicit GEMM, and Spectrum caching).
> - Models: **Wan Team / Alibaba** (`Wan2.2-TI2V-5B`), **Qwen Team** (`Qwen-Image-2.1`), **Unsloth** (GGUF & safetensors packaging).
> - **Our actual contribution:** identifying why legacy Windows Vulkan builds stalled at `~135 s/step` (`~22–25 min`), switching to the official Windows ROCm 10.1.0 build, running apples-to-apples A/B sweeps across `--attn-type`, `--linear-type`, `--conv-direct`, `--batched-cfg`, `--vae-tiling`, and `--cache-mode`, documenting the `.safetensors.index.json` loading trick for sharded `Qwen-Image-2.1`, and sharing verified launch/benchmark scripts.

---

## Verified Benchmarks (Windows 11, AMD RX 7900 XT 20 GB `gfx1100`)

### 1. Video: `Wan2.2-TI2V-5B-Q8_0.gguf` (`832×480`, `49` frames, `12` steps)

| Engine / Flags | Step Time | Sampling (12 steps) | VAE Decode | Total Wall | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Legacy Vulkan (`bfbef5b`), no FA, `te=cpu` | `~135 s/it` *(timeout >420 s @ 4s)* | `~22–25 min` | — | **`~22–25 min`** | Unusable without FA |
| Legacy Vulkan (`bfbef5b`), `--diffusion-fa`, `te=cpu` | `4.12 s/it` | `23.16 s` *(4s)* | `127.86 s` | `187.1 s` *(4s)* | **`32.8×`** faster DiT from FA alone |
| ROCm 10.1.0 (`bb0f1a6`), `--fa`, `te=rocm0`, tiling | `2.62 s/it` | `37.58 s` | `37.14 s` | `84.8 s` | No 4 GB Vulkan buffer cap |
| ROCm 10.1.0, `--fa`, `te=rocm0`, **no `--vae-tiling`** | `2.62 s/it` | `37.56 s` | **`31.62 s`** | `79.2 s` | Saves `5.5 s` on 20 GB VRAM |
| ROCm 10.1.0, `--attn-type flash --cache-mode spectrum` | `2.61 s/it` *(4/12 reused)* | `27.01 s` | `31.56 s` | `68.20 s` | `PSNR 28.68 dB` vs full 12-step |
| ROCm 10.1.0, **`--linear-type i8`** + flash + spectrum | **`2.25 s/it`** *(`-13.8%`)* | `24.87 s` | `31.63 s` | `66.19 s` | Clean `dit=i8` / `i8` win |
| ROCm 10.1.0, **`--attn-type sage`** + flash + spectrum | `2.56 s/it` | `26.60 s` | `31.60 s` | `67.89 s` | Slight win over pure flash |
| ROCm 10.1.0, `--cache-option warmup=3,stop=0.95` | `2.62 s/it` *(5/12 reused)* | `24.46 s` | `31.60 s` | `65.77 s` | Extra skipped step |
| **Stacked (`sage + i8 + spectrum warmup=3,stop=0.95`)** | **`2.21 s/it`** *(5/12 reused)* | **`22.34 s`** | **`31.66 s`** | **`63.74 s`** | **`~21×–23×` faster! `PSNR 32.47 dB`** |

- **Negative / control checks:**
  - `--conv-direct auto,vae=off`: VAE jumped **`31.57 s → 98.98 s`** (proves ROCm 10.1.0's auto **`conv3d` implicit GEMM** gives a **`3.13×`** VAE speedup!).
  - `--attn-type int8`: slightly slower (`2.64 s/it`, `68.53 s`).
  - `--batched-cfg off`: neutral (`68.32 s`).
  - `--cache-mode easycache`: skipped only `1/12` (`82.3 s`); `cache-dit`: skipped `0/12` (`84.7 s`).
  - `832×480×25` frames, `12` steps: **`42.98 s`** (`1.32 s/it`).
  - `832×480×49` frames, `16` steps: **`70.60 s`** (`2.23 s/it`, `6/16` reused).

### 2. Image: `Qwen-Image-2.1` (full BF16 `13.6 GB` DiT + `15.5 GB` TE, `1024×1024`, `12` steps)

> **Sharded safetensors tip:** pass the `.safetensors.index.json` files directly to `--diffusion-model` and `--llm` (passing shard 1 or a directory fails in `sd-cli.exe`).

| Flags (`--auto-fit on`) | Step Time | Sampling | VAE Decode | Total Wall |
| :--- | ---: | ---: | ---: | ---: |
| `--attn-type flash` | `4.99 s/it` | `76.21 s` | `2.30 s` | `97.02 s` |
| **`--attn-type sage --linear-type i8 --cache-mode spectrum --cache-option warmup=3,stop=0.95`** | `4.99 s/it` *(5/12 reused)* | **`51.25 s`** *(`-32.8%`)* | **`2.28 s`** | **`72.17 s`** *(`-25.6%`)* |

*(On BF16 `Qwen-Image-2.1`, `--linear-type i8` is neutral at `4.99 s/it`; Spectrum's `5/12` reused steps drove the entire speedup with sharper visual output.)*

---

## Quick Start (Windows PowerShell)

Download the official `sd-master-bb0f1a6-bin-win-rocm-10.1.0-x64.zip` release from [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/releases) and ensure your ROCm SDK `bin` directory (`hipblas.dll` / `rocblas.dll`) is on `PATH`.

- **Video (`Wan2.2-TI2V-5B`):** see [`scripts/run_wan22.ps1`](scripts/run_wan22.ps1)
- **Image (`Qwen-Image-2.1`):** see [`scripts/run_qwen_image.ps1`](scripts/run_qwen_image.ps1)
- **Benchmarks:** [`scripts/bench_wan22.py`](scripts/bench_wan22.py), [`scripts/bench_wan22_rocm_tune.py`](scripts/bench_wan22_rocm_tune.py), [`scripts/bench_wan22_push.py`](scripts/bench_wan22_push.py)

### Quality Tips Observed
- For `Wan2.2-TI2V-5B`, use **`--flow-shift 5.0 --sampling-method euler --cfg-scale 4.0`** (at `4` steps or `--flow-shift 3.0` on very dark scenes, frames can stay under-denoised).
- On 20 GB VRAM at `832×480×49`, omit `--vae-tiling` to save `~5.5 s` per clip (re-enable for larger resolutions/longer videos).
- Always run **`--attn-type flash`** or **`--attn-type sage`** — never omit Flash Attention on Wan2.2.

## Credits
- **leejet & contributors** — [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (Windows ROCm 10.1.0 build, Flash/SageAttention, implicit GEMM `conv2d`/`conv3d`, `i8` linear, Spectrum caching).
- **Wan Team / Alibaba** (`Wan2.2-TI2V-5B`), **Qwen Team** (`Qwen-Image-2.1`), **Unsloth** (packaging).
