# LTX-2.5, Wan2.2 & Qwen-Image 2.1 on AMD RDNA 3 / 3.5 (Windows ROCm 10.1.0)

> **Attribution & Scope (Read First)**
> - **Base engine:** Upstream [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (`addada6` / `master-1285-bb0f1a6`) + [leejet/ggml](https://github.com/leejet/ggml) (`a40bdf1`) — HIP MMA Flash Attention, SageAttention, INT8 linear mode (`hipBLASLt`), `conv2d`/`conv3d` implicit GEMM, and Spectrum caching.
> - **Our contributions (custom RDNA 3 `gfx1100`/`gfx1151` patches + standalone Rust/HIP library):**
>   1. **[`patches/ggml-hip-rdna3-conv-cpy.patch`](patches/ggml-hip-rdna3-conv-cpy.patch)** (`conv3d.cu`, `conv2d.cu`, `cpy.cu`):
>      - Integrated zero-`im2col` Wave32 WMMA (`v_wmma_f32_16x16x16_f16_w32`) `3×3×3` `conv3d` (`BK=32/64`, slabbed `<=768 MiB`, nested loops, zero div/mod, coalesced `NCDHW` F32 epilogue directly into `dst`, `GGML_HIP_CONV3D_V9=0` rollback).
>      - Same Wave32 WMMA fast path for `3×3` `conv2d` (`GGML_HIP_CONV2D_V9=0` rollback) — eliminates `ggml`'s 16-scalar `ds_read_u16` `load_ldmatrix_trans` + div/mod scalar loads on RDNA 3.
>      - Coalesced `float4` contiguous-inner-block + batched `32×32` shared-memory tiled transpose for 4D `F32` `CONT`/`CPY` permutes (`GGML_HIP_CPY_FAST=0` rollback) — fixes `cpy_scalar`'s `~50 GB/s` fallback (**`8.01×` faster** `CONT` in `Wan2.2-VAE`!).
>   2. **[`patches/sdcpp-hip-rdna3-sage-i8.patch`](patches/sdcpp-hip-rdna3-sage-i8.patch)** (`hip_sage_kernels.cuh`, `hip_i8_gemm.cpp`):
>      - **One-line RDNA 3 SageAttention `tiles = 1` VGPR-spill fix** at `FP16 D=128` (`replicate=true`): **`3.55×` faster** standalone (`23.76 → 84.44 TFLOPS` at `L=19,320`), **`-2.05 s/it` (`-14.4 s` sample)** end-to-end at `1280×720×81`.
>      - Enabled `if (rescale != 1.f)` fast-skip on RDNA 3 `FP16`/`INT8` (previously RDNA 4 FP8 only).
>      - Unlocked `32 MiB` reusable `hipBLASLt` workspace + expanded heuristic candidates `8 → 64` (`SD_HIP_I8_LT_WS=0` rollback).
>   3. **[`wan-vae-rs/`](wan-vae-rs/)**: our standalone Rust + HIP RDNA 3 `causal_conv3d` microbenchmark library (`v1..v10`: **`v9_f16_k64` `68.65 TFLOPS`**, **`v8_i8_k128` `108.82 TOPS`**).
> - **Optional fast-drafting checkpoints/VAEs (third-party):** `hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF` (4-step `CFG=1.0` LoRA), `lightx2v/Autoencoders` (`taew2_2.safetensors`, 22.8 MB).
> - **Models:** **Lightricks** (`LTX-2.5 22B Distilled` + Video/Audio VAEs), **Google** (`Gemma 4 12B` text encoder), **Wan Team / Alibaba** (`Wan2.2-TI2V-5B`), **Qwen Team** (`Qwen-Image-2.1`), **Unsloth** (GGUF packaging).

---

## Verified Benchmarks (Windows 11, AMD RX 7900 XT 20 GB `gfx1100`)

### 1. Video `1280×720×81` (`5.06 s` Native 720p @ 16 fps, `Wan2.2-TI2V-5B-Q8_0.gguf`)

| Configuration | Step Time | Sampling | VAE Decode | Total `5 s` 720p | Est. `10 s` (`2×5 s`) | Speedup vs stock |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock `sd-rocm-bb0f1a6`, 12 steps + Spectrum, default tiling (`36` tiles) | `12.82 s/it` | `~99 s` | `~214 s` | `~322 s` (`5.37 min`) | `~10.7 min` | `1.00×` |
| + Custom RDNA 3 VAE stack (`conv3d v9` + tiled `cpy.cu` + `conv2d v9`) | `12.74 s/it` | `97.65 s` | **`102.92 s`** (`2.82 s/it`) | `210.25 s` (`3.50 min`) | `~7.0 min` | **`1.53×`** (`2.08×` VAE) |
| + **`SageAttention T=1` fix** (`36` tiles) | **`10.69 s/it`** | **`83.24 s`** | `102.98 s` | `195.96 s` (`3.27 min`) | `~6.5 min` | **`1.64×`** |
| + **`--vae-tile-size 512x512`** (`8` tiles) | `10.71 s/it` | `~83.2 s` | **`87.41 s`** | **`~179 s` (`2.99 min`)** | **`~6.0 min`** | **`1.80×`** (`2.45×` VAE) |
| + **4-step Turbo LoRA** (`CFG=1.0`, `at_runtime`) + full VAE (`512×512`) | `6.48 s/it` *(4 steps)* | **`34.82 s`** | `87.55 s` | **`131.96 s` (`2.20 min`)** | **`~4.1 min`** | **`2.44×`** |
| + **4-step Turbo LoRA + `taew2_2.safetensors`** (`22.8 MB`) | `6.48 s/it` *(4 steps)* | **`34.87 s`** | **`4.30 s`** | **`48.71 s` (`0.81 min`)** | **`~1.5 min`** | **`6.61×`** (`49.8×` VAE) |

> **Important LoRA note:** always keep default **`--lora-apply-mode at_runtime`** (`forward`) with `Q8_0` GGUF! `--lora-apply-mode immediately` (merging FP16 LoRA into quantized `Q8_0` weights) corrupted video output into noise during testing.

### 2. Video `832×480×49` (`12` steps + Spectrum `warmup=3,stop=0.95`, no tiling)

| Build | `sample` | `vae_decode` | Total `DGL` Wall | Parity vs Stock |
| :--- | ---: | ---: | ---: | :--- |
| Legacy Vulkan (`bfbef5b`), no FA, `te=cpu` | `~22–25 min` | — | `~22–25 min` | — |
| Stock ROCm 10.1.0 (`bb0f1a6`), `sage + i8 + spectrum` | `22.44 s` | `31.51 s` | `63.89 s` | baseline |
| + `conv3d v9` only | `22.44 s` | `22.92 s` (`1.37×`) | `54.94 s` (`1.16×`) | `PSNR 57.77–58.93 dB` |
| + `conv3d v9` + tiled `cpy.cu` (`11,515.7 → 1,437.8 ms` = **`8.01×`**) | `22.30 s` | `13.48 s` *(w/ timer)* | — | bit-exact FP32 |
| **+ `conv2d v9` (`2,225.2 → 873.1 ms` = `2.55×`) + `Sage T=1` + `hip_i8_lt`** | **`21.90 s`** | **`11.56 s`** (**`2.73×`**) | **`43.04 s`** (**`1.48×`**) | **`PSNR 58.33–59.83 dB`** |

### 3. LTX-2.5 22B Distilled (Dual-GPU: RX 7900 XT `gfx1100` + Strix Halo 8060S `gfx1151`, Video + Audio)

Split: `rocm1` (Radeon 8060S, 43.7 GB UMA) runs `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` (`24.46 GB`); `rocm0` (RX 7900 XT, 20 GB) runs the 22B `UD-Q4_K_XL` DiT (`13.04 GB`) + Video VAE (`1.35 GB`) + Audio VAE (`0.34 GB`). Uses `--attn-type sage --linear-type i8 --vae-tiling --vae-tile-size 512x512`, `8` steps, `CFG=1.0`, `euler`.

| Preset | Resolution / Frames | `encode_prompt` | Sample (`8` steps) | Video VAE | Audio VAE | Total `DGL` Wall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Single-GPU `te=cpu` | `768×512×49` (`2.04 s` @ 24 fps) | `61.37 s` | `31.60 s` (`1.71 s/it`) | `2.81 s` | `1.38 s` | `101.86 s` |
| **Dual-GPU `te=rocm1`** | `768×512×49` (`2.04 s` @ 24 fps) | **`19.58 s`** *(`3.13×`)* | **`30.27 s`** (`1.68 s/it`) | **`2.82 s`** | **`1.40 s`** | **`58.63 s`** *(`-42.4%`)* |
| **Dual-GPU `te=rocm1`** | `1280×720` → `1280×736`\* `×121` (`5.04 s` @ 24 fps) | **`22.96 s`** | **`94.23 s`** (`9.24 s/it`) | **`17.30 s`** *(8 tiles)* | **`2.43 s`** | **`145.60 s` (`2.43 min`)** |

*\*Requesting `-W 1280 -H 720` outputs `1280×736` (rounded up to a multiple of 32 by the LTX-2.5 encoder/VAE). Step 1 takes ~18–29 s in all modes (one-time graph/upload init, verified identical in `sage+raw`).*

Dual-GPU attention/linear sweep (`768×512×49`): **`sage + i8` `1.68 s/it` (`58.63 s`)** | `flash + i8` `1.78 s/it` (`65.93 s`) | `sol + i8` `1.83 s/it` (`67.84 s`) | `sage + raw` `2.12 s/it` (`66.76 s`). Run via [`scripts/run_ltx25.ps1`](scripts/run_ltx25.ps1) (pass `-OutMp4` to preserve audio with `-c:a aac`).

### 4. Image `Qwen-Image-2.1` (full BF16 `13.6 GB` DiT + `15.5 GB` TE, `1024×1024`, `12` steps)

| Build / Flags (`--auto-fit on`) | Step Time | Sampling | VAE Decode | Total Wall |
| :--- | ---: | ---: | ---: | ---: |
| Stock ROCm 10.1.0, `--attn-type flash` | `4.99 s/it` | `76.21 s` | `2.30 s` | `97.02 s` |
| Stock ROCm 10.1.0, `sage + i8 + spectrum warmup=3,stop=0.95` | `4.99 s/it` | `51.25 s` | `2.28 s` | `72.17 s` |
| **Our RDNA 3 patched build** (`sage T=1 + i8 + spectrum`) | **`4.90 s/it`** | **`50.63 s`** *(`-33.6%`)* | **`1.73 s`** *(`1.33×`)* | **`70.65 s`** *(`-27.2%`)* |

---

## Key RDNA 3 (`gfx1100`) Hardware Findings
- **RX 7900 XT silicon ceiling (`84` CUs):** On RDNA 3, **both** `v_wmma_f32_16x16x16_f16_w32` and `v_wmma_i32_16x16x16_iu8_w32` execute at **`32` cycles/inst** (`~103–109` TFLOPS/TOPS boost peak — *not* 206 TOPS, which is RDNA 4 `gfx1200`).
  - Our standalone `v8_i8_k128` `conv3d` hit **`108.82 TOPS`** and `hipBLASLt` `480p_FFN_up` hit **`109.32 TOPS`** (~100% of silicon peak).
  - `hipBLASLt`'s `gfx1100` `I8II` table only exposes **6 algorithms** via `getAllAlgos`, all peaking at `102–109 TOPS`.
- **Standalone `wan-vae-rs/` (`832×480×49` `wan2.2_vae` shapes, FP32 oracle `max_err = 0.000061`):**
  - `rocBLAS` `im2col` FP16: `6.53 s` | `v1_f16_64`: `5.62 s` | **`v9_f16_k64` (BK=64, zero div/mod): `4.79 s` (`68.65 TFLOPS`, `6.61×` vs stock)** | **`v8_i8_k128`: `2.90 s` (`108.82 TOPS`, `10.90×` vs stock)**.
- **Per-op profiling inside `sd-cli.exe` (`Wan2.2-VAE` `832×480×49`):**
  - Before `cpy.cu` fix, **48.8%** (`11,515.7 ms`) of VAE decode was uncoalesced 4D `CONT` (`cpy_scalar`), while our `v9 conv3d` was already down to `5.38 s` (`4.70 s` WMMA compute).

## Applying the Patches & Building (Dual-Arch `gfx1100;gfx1151`)
```bash
git clone --depth 1 https://github.com/leejet/stable-diffusion.cpp sd-cpp-src
git -C sd-cpp-src submodule update --init --depth 1 ggml
git -C sd-cpp-src/ggml apply /path/to/patches/ggml-hip-rdna3-conv-cpy.patch
git -C sd-cpp-src      apply /path/to/patches/sdcpp-hip-rdna3-sage-i8.patch
```
Build with `-DSD_HIPBLAS=ON -DGGML_HIP=ON -DAMDGPU_TARGETS="gfx1100;gfx1151" -DGPU_TARGETS="gfx1100;gfx1151" -DCMAKE_CXX_FLAGS="-D__HIP_PLATFORM_AMD__=1 --offload-arch=gfx1100 --offload-arch=gfx1151"` for both RX 7900 XT and Strix Halo 8060S in one binary.

Rollback env toggles (all default ON): `GGML_HIP_CONV3D_V9=0`, `GGML_HIP_CONV2D_V9=0`, `GGML_HIP_CPY_FAST=0`, `SD_HIP_I8_LT_WS=0`.

## Credits
- **leejet & contributors** — [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) & [ggml](https://github.com/leejet/ggml)
- **Lightricks** (`LTX-2.5 22B Distilled` & VAEs), **Google** (`Gemma 4 12B`), **Wan Team / Alibaba** (`Wan2.2-TI2V-5B`), **Qwen Team** (`Qwen-Image-2.1`), **Unsloth** (GGUF packaging), **hum-ma** (`Wan2.2-TI2V-5B-Turbo` LoRA), **LightX2V** (`taew2_2`).
