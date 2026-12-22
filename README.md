# Wan2.2 & Qwen-Image 2.1 on AMD RDNA 3 (Windows ROCm 10.1.0)

> **Attribution & Scope (Read First)**
> - **End-to-end `sd-cli.exe` runs (`63.74 s` video, `72.17 s` image):** **100% upstream [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)** (`master-1285-bb0f1a6`, Windows ROCm 10.1.0 build — HIP MMA Flash Attention, SageAttention, INT8 linear mode, `conv2d`/`conv3d` implicit GEMM, and Spectrum caching).
> - **Custom standalone kernel (`wan-vae-rs/`):** **100% our own** RDNA 3 (`gfx1100`) zero-`im2col` Wave32 WMMA `causal_conv3d` 3×3×3 HIP kernels (**FP16 `56.1 TFLOPS` / INT8 `93.2 TOPS`**, beating `rocBLAS` by `1.16×`–`1.94×`!) with a Rust (`cargo`) host driver — standalone kernel benchmark, not yet wired into `sd-cli.exe`.
> - Models: **Wan Team / Alibaba** (`Wan2.2-TI2V-5B`), **Qwen Team** (`Qwen-Image-2.1`), **Unsloth** (GGUF & safetensors packaging).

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

## 3. Custom Kernel: `wan-vae-rs/` (100% Our Own Rust + RDNA 3 HIP WMMA `causal_conv3d`)

`wan2.2_vae` decode (`31.66 s` = **50% of the entire `63.74 s` clip**) is dominated by 28 `3×3×3` causal `conv3d` layers (`~322 TFLOPs` at `832×480×49`). At `~10.2 TFLOPS`, `sd-rocm-bb0f1a6` runs at only ~16% of RX 7900 XT's measured FP16 WMMA speed.

[`wan-vae-rs/`](wan-vae-rs/) implements **zero-`im2col` implicit-GEMM Wave32 WMMA** `causal_conv3d` (`t:[2,0], h:[1,1], w:[1,1]`) directly in HIP (`gfx1100`) driven from Rust (`cargo`), verified against an FP32 oracle (`max_err = 0.000061` across all FP16 kernels):

| Implementation (exact `wan2.2_vae` `832×480×49` shapes) | Projected `conv3d` Total | Peak / Sustained Rate | vs. `sd.cpp` (`31.66 s`) | vs. `rocBLAS` |
| :--- | ---: | ---: | ---: | ---: |
| `sd-rocm-bb0f1a6` actual *(whole VAE, incl. norm/SiLU/resample)* | `31.66 s` | `~10.2 TFLOPS` | `1.00×` | — |
| Chunked-`T` `im2col` + `rocBLAS` FP16 | `6.53 s` | `38.0–54.3 TFLOPS` | `4.85×` | `1.00×` |
| **`v1_64x64` custom FP16 WMMA** *(single-buf, `10.2 KB` LDS)* | **`5.62 s`** | **`49.9–56.1 TFLOPS`** | **`5.63×`** | **`+16.2%`** *(up to `+39.7%`)* |
| `v2_64x128_db` / `v3_128x64_db` / `v4_64x64_db` *(double-buf)* | `6.41 / 6.98 / 7.59 s` | `38.8–52.4 TFLOPS` | `4.17–4.94×` | slower *(occupancy drop!)* |
| **`v6_64_i8` custom INT8 `iu8` WMMA** *(bench only)* | **`3.36 s`** | **`78.4–93.2 TOPS`** | **`9.43×`** | **`1.94×`** *(up to `2.38×`)* |

*(Honest note: `wan-vae-rs` numbers are standalone `conv3d` kernel benchmarks on the exact `wan2.2_vae` decoder shapes — **not yet wired into `sd-rocm-bb0f1a6`'s prebuilt binary**. `v6_64_i8` still needs real activation quantization + PSNR gating on actual VAE tensors. Key RDNA 3 finding: single-buffered `64×64×32` (`10.2 KB` LDS, high occupancy) crushed double-buffered `v2/v3/v4` by up to **+35%**.)*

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
