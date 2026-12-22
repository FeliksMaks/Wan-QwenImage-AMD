// Custom RDNA3 (gfx1100) FP16 WMMA causal 3x3x3 Conv3d library for Wan2.2 VAE decode.
// Compares:
//   1. FP32 reference causal_conv3d oracle
//   2. Chunked-T fused-pad im2col + rocBLAS FP16->FP32->FP16 GEMM (stays inside VRAM/IC budget)
//   3. Custom zero-im2col implicit-GEMM RDNA3 Wave32 WMMA (v_wmma_f32_16x16x16_f16) kernel
//
// Layout: NHWC/NTHWC activations [T, H, W, C] (FP16), weights [C_out, 27, C_in] (FP16).
// Causal pad: t in [t-2, t-1, t], h in [h-1, h, h+1], w in [w-1, w, w+1], zero out of bounds.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

typedef _Float16 f16;
typedef f16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

#define CHECK_HIP(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    std::fprintf(stderr, "HIP err %d (%s) at %s:%d\n", (int)e, hipGetErrorString(e), __FILE__, __LINE__); \
    return -1; } } while (0)

#define CHECK_RBL(x) do { rocblas_status s = (x); if (s != rocblas_status_success) { \
    std::fprintf(stderr, "rocBLAS err %d at %s:%d\n", (int)s, __FILE__, __LINE__); \
    return -2; } } while (0)

// ---------------- 1. CPU/GPU FP32 Oracle (for small verification slice) ----------------
__global__ void conv3d_ref_kernel(
    const f16* __restrict__ x, const f16* __restrict__ w, const f16* __restrict__ bias,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * H * W * Cout;
    if (idx >= total) return;
    int co = idx % Cout;
    int tmp = idx / Cout;
    int wi = tmp % W; tmp /= W;
    int hi = tmp % H;
    int ti = tmp / H;
    float acc = bias ? (float)bias[co] : 0.0f;
    const f16* wrow = w + (size_t)co * 27 * Cin;
    for (int kt = 0; kt < 3; ++kt) {
        int it = ti + kt - 2; // causal!
        if (it < 0 || it >= T) continue;
        for (int kh = 0; kh < 3; ++kh) {
            int ih = hi + kh - 1;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int iw = wi + kw - 1;
                if (iw < 0 || iw >= W) continue;
                const f16* xpix = x + (((size_t)it * H + ih) * W + iw) * Cin;
                const f16* wtap = wrow + ((kt * 3 + kh) * 3 + kw) * Cin;
                for (int ci = 0; ci < Cin; ++ci)
                    acc += (float)xpix[ci] * (float)wtap[ci];
            }
        }
    }
    y[idx] = (f16)acc;
}

// ---------------- 2. Chunked-T im2col (causal pad fused) for rocBLAS ----------------
// col layout: column-major [K, N_chunk] where K = 27*Cin, N_chunk = (t1-t0)*H*W
// (in C row-major, col[n * K + k] — matching rocBLAS gemm A=W^T [Cout x K] * B=col [K x N])
__global__ void im2col_causal_f16_kernel(
    const f16* __restrict__ x, f16* __restrict__ col,
    int T, int H, int W, int Cin, int t0, int Tchunk)
{
    // Each block handles one pixel (ti, hi, wi); threads copy Cin in 128-bit (8xf16) chunks!
    int pix = blockIdx.x;
    int HW = H * W;
    int dt = pix / HW;
    if (dt >= Tchunk) return;
    int ti = t0 + dt;
    int rem = pix % HW;
    int hi = rem / W;
    int wi = rem % W;

    size_t K = (size_t)27 * Cin;
    uint4* dst_base = reinterpret_cast<uint4*>(col + (size_t)pix * K);
    int Cin8 = Cin >> 3;
    int tid = threadIdx.x;
    int nthr = blockDim.x;

    for (int kt = 0; kt < 3; ++kt) {
        int it = ti + kt - 2;
        bool t_ok = (it >= 0 && it < T);
        for (int kh = 0; kh < 3; ++kh) {
            int ih = hi + kh - 1;
            bool th_ok = t_ok && (ih >= 0 && ih < H);
            for (int kw = 0; kw < 3; ++kw) {
                int iw = wi + kw - 1;
                int tap = (kt * 3 + kh) * 3 + kw;
                uint4* dst = dst_base + (size_t)tap * Cin8;
                if (th_ok && iw >= 0 && iw < W) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x + (((size_t)it * H + ih) * W + iw) * Cin);
                    for (int c = tid; c < Cin8; c += nthr)
                        dst[c] = src[c];
                } else {
                    uint4 z = {0, 0, 0, 0};
                    for (int c = tid; c < Cin8; c += nthr)
                        dst[c] = z;
                }
            }
        }
    }
}

// ---------------- 3. Custom Zero-im2col RDNA3 Wave32 WMMA Implicit-GEMM Kernel ----------------
// Computes tile of BM=64 output channels x BN=64 spatial-temporal pixels per workgroup
// using 4 Wave32 warps (2x2 warp tiling; each warp computes 2x2 = 4 WMMA 16x16 tiles = 32x32!).
// ZERO global im2col buffer! Streams 3x3x3 taps directly into LDS with fused causal padding.
// Requires Cin % 16 == 0, Cout % 64 == 0, N % 1 == 0.
__global__ __launch_bounds__(128) void conv3d_wmma_implicit_f16_kernel(
    const f16* __restrict__ x, const f16* __restrict__ w, const f16* __restrict__ bias,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 64, BK = 32;
    // Pad stride by 8 f16 to reduce LDS bank conflicts
    constexpr int STRIDE_A = BK + 8; // 40 f16
    constexpr int STRIDE_B = BK + 8; // 40 f16
    __shared__ f16 smem_a[BM * STRIDE_A]; // W tile [64 x 32]
    __shared__ f16 smem_b[BN * STRIDE_B]; // X tile [64 x 32]

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5; // 0..3
    const int wm = (warp >> 1) * 32;   // 0 or 32
    const int wn = (warp & 1) * 32;    // 0 or 32

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;

    // Precompute pixel coords for BN=64 (loaded once per thread for B loads: 128 threads, 64 rows -> 2 threads/row)
    const int b_row = threadIdx.x >> 1;       // 0..63
    const int b_col = (threadIdx.x & 1) * 16; // 0 or 16
    const int pix = bn + b_row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) {
        ti = pix / HW;
        int rem = pix - ti * HW;
        hi = rem / W;
        wi = rem - hi * W;
    }

    const int a_row = threadIdx.x >> 1;       // 0..63
    const int a_col = (threadIdx.x & 1) * 16; // 0 or 16
    const int co_g = bm + a_row;
    const int K_tot = 27 * Cin;

    f32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4; // 0 or 1

    for (int kt = 0; kt < 3; ++kt) {
        int it = ti + kt - 2;
        bool t_ok = pix_ok && (it >= 0 && it < T);
        for (int kh = 0; kh < 3; ++kh) {
            int ih = hi + kh - 1;
            bool th_ok = t_ok && (ih >= 0 && ih < H);
            for (int kw = 0; kw < 3; ++kw) {
                int iw = wi + kw - 1;
                int tap = (kt * 3 + kh) * 3 + kw;
                bool b_in = th_ok && (iw >= 0 && iw < W);
                const f16* x_base = b_in ? (x + (((size_t)it * H + ih) * W + iw) * Cin) : nullptr;
                const f16* w_base = w + (size_t)co_g * K_tot + (size_t)tap * Cin;

                for (int ck = 0; ck < Cin; ck += BK) {
                    // Load A tile [64 x 32] (16 f16 = 2x uint4 per thread)
                    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_base + ck + a_col);
                    uint4* sa_ptr = reinterpret_cast<uint4*>(&smem_a[a_row * STRIDE_A + a_col]);
                    sa_ptr[0] = w_ptr[0];
                    sa_ptr[1] = w_ptr[1];

                    // Load B tile [64 x 32] with fused causal zero-pad
                    uint4* sb_ptr = reinterpret_cast<uint4*>(&smem_b[b_row * STRIDE_B + b_col]);
                    if (b_in) {
                        const uint4* x_ptr = reinterpret_cast<const uint4*>(x_base + ck + b_col);
                        sb_ptr[0] = x_ptr[0];
                        sb_ptr[1] = x_ptr[1];
                    } else {
                        uint4 z = {0, 0, 0, 0};
                        sb_ptr[0] = z;
                        sb_ptr[1] = z;
                    }
                    __syncthreads();

                    // 2 K-steps of 16 using RDNA3 Wave32 WMMA!
                    #pragma unroll
                    for (int kk = 0; kk < BK; kk += 16) {
                        f16x16 a_frag[2];
                        f16x16 b_frag[2];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const f16* pa = &smem_a[(wm + i * 16 + lane_row) * STRIDE_A + kk];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) a_frag[i][e] = pa[e];
                        }
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const f16* pb = &smem_b[(wn + j * 16 + lane_row) * STRIDE_B + kk];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) b_frag[j][e] = pb[e];
                        }
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            #pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                c_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                                    a_frag[i], b_frag[j], c_acc[i][j]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    // Store C tile: RDNA3 wmma_f32_16x16x16_w32 maps lane -> col = lane&15, rows = 2*e + (lane>>4)
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    float val = c_acc[i][j][e] + (bias ? (float)bias[m_out] : 0.0f);
                    y_col[m_out] = (f16)val;
                }
            }
        }
    }
#endif
}

// ---------------- 4. Custom v2: BM=64 BN=128 BK=32 (8 warps = 256 threads, double-buffered LDS) ----------------
// Note: 2x weight reuse (128 pixels per weight tile!), vectorized uint4 LDS loads, 1 barrier per K-step!
// LDS: 2 * (64*40 + 128*40) * 2B = 2 * 7680 * 2B = 30.72 KB (fits 2 WG/SIMD easily on RDNA3!)
__global__ __launch_bounds__(256) void conv3d_wmma_v2_64x128_kernel(
    const f16* __restrict__ x, const f16* __restrict__ w, const f16* __restrict__ bias,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 128, BK = 32;
    constexpr int SA = BK + 8; // 40 f16
    constexpr int SB = BK + 8; // 40 f16
    __shared__ f16 smem_a[2][BM * SA];
    __shared__ f16 smem_b[2][BN * SB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;       // 0..7
    const int wm = (warp >> 2) * 32; // 0 or 32 (2 warp rows)
    const int wn = (warp & 3) * 32;  // 0,32,64,96 (4 warp cols)

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;
    const int K_tot = 27 * Cin;

    // A load mapping: 256 threads -> 64 rows x 4 groups of 8 f16 (1 uint4 each)
    const int a_row = tid >> 2;        // 0..63
    const int a_col = (tid & 3) * 8;   // 0,8,16,24
    const int co_g = bm + a_row;

    // B load mapping: 256 threads -> 128 rows x 2 groups of 16 f16 (2 uint4 each)
    const int b_row = tid >> 1;        // 0..127
    const int b_col = (tid & 1) * 16;  // 0 or 16
    const int pix = bn + b_row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) {
        ti = pix / HW;
        int rem = pix - ti * HW;
        hi = rem / W;
        wi = rem - hi * W;
    }

    const int n_steps = 27 * (Cin / BK);
    const int c_iters = Cin / BK;

    auto load_step_regs = [&](int step, uint4& ra, uint4& rb0, uint4& rb1) {
        int tap = step / c_iters;
        int ck = (step - tap * c_iters) * BK;
        int kt = tap / 9;
        int rem_t = tap - kt * 9;
        int kh = rem_t / 3;
        int kw = rem_t - kh * 3;
        ra = *reinterpret_cast<const uint4*>(w + (size_t)co_g * K_tot + (size_t)tap * Cin + ck + a_col);
        int it = ti + kt - 2;
        int ih = hi + kh - 1;
        int iw = wi + kw - 1;
        if (pix_ok && it >= 0 && it < T && ih >= 0 && ih < H && iw >= 0 && iw < W) {
            const uint4* xp = reinterpret_cast<const uint4*>(
                x + (((size_t)it * H + ih) * W + iw) * Cin + ck + b_col);
            rb0 = xp[0];
            rb1 = xp[1];
        } else {
            rb0 = {0, 0, 0, 0};
            rb1 = {0, 0, 0, 0};
        }
    };

    f32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    uint4 ra, rb0, rb1;
    load_step_regs(0, ra, rb0, rb1);
    *reinterpret_cast<uint4*>(&smem_a[0][a_row * SA + a_col]) = ra;
    uint4* sb0 = reinterpret_cast<uint4*>(&smem_b[0][b_row * SB + b_col]);
    sb0[0] = rb0; sb0[1] = rb1;
    __syncthreads();

    int buf = 0;
    for (int step = 0; step < n_steps; ++step) {
        int nxt = buf ^ 1;
        if (step + 1 < n_steps) {
            load_step_regs(step + 1, ra, rb0, rb1);
        }
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            f16x16 af[2], bf[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4* pa = reinterpret_cast<const uint4*>(&smem_a[buf][(wm + i * 16 + lane_row) * SA + kk]);
                union { uint4 u[2]; f16x16 f; } conv;
                conv.u[0] = pa[0]; conv.u[1] = pa[1];
                af[i] = conv.f;
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4* pb = reinterpret_cast<const uint4*>(&smem_b[buf][(wn + j * 16 + lane_row) * SB + kk]);
                union { uint4 u[2]; f16x16 f; } conv;
                conv.u[0] = pb[0]; conv.u[1] = pb[1];
                bf[j] = conv.f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    c_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], c_acc[i][j]);
        }
        if (step + 1 < n_steps) {
            *reinterpret_cast<uint4*>(&smem_a[nxt][a_row * SA + a_col]) = ra;
            uint4* sb = reinterpret_cast<uint4*>(&smem_b[nxt][b_row * SB + b_col]);
            sb[0] = rb0; sb[1] = rb1;
            __syncthreads();
            buf = nxt;
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    y_col[m_out] = (f16)(c_acc[i][j][e] + (bias ? (float)bias[m_out] : 0.0f));
                }
            }
        }
    }
#endif
}

// ---------------- 5. Custom v3: BM=128 BN=64 BK=32 (8 warps = 256 threads, double-buffered LDS) ----------------
__global__ __launch_bounds__(256) void conv3d_wmma_v3_128x64_kernel(
    const f16* __restrict__ x, const f16* __restrict__ w, const f16* __restrict__ bias,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 128, BN = 64, BK = 32;
    constexpr int SA = BK + 8;
    constexpr int SB = BK + 8;
    __shared__ f16 smem_a[2][BM * SA];
    __shared__ f16 smem_b[2][BN * SB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;       // 0..7
    const int wm = (warp >> 1) * 32; // 0,32,64,96 (4 warp rows)
    const int wn = (warp & 1) * 32;  // 0 or 32 (2 warp cols)

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;
    const int K_tot = 27 * Cin;

    // A: 256 threads -> 128 rows x 2 groups of 16 f16 (2 uint4)
    const int a_row = tid >> 1;
    const int a_col = (tid & 1) * 16;
    const int co_g = bm + a_row;

    // B: 256 threads -> 64 rows x 4 groups of 8 f16 (1 uint4)
    const int b_row = tid >> 2;
    const int b_col = (tid & 3) * 8;
    const int pix = bn + b_row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) {
        ti = pix / HW;
        int rem = pix - ti * HW;
        hi = rem / W;
        wi = rem - hi * W;
    }

    const int n_steps = 27 * (Cin / BK);
    const int c_iters = Cin / BK;

    auto load_step_regs = [&](int step, uint4& ra0, uint4& ra1, uint4& rb) {
        int tap = step / c_iters;
        int ck = (step - tap * c_iters) * BK;
        int kt = tap / 9;
        int rem_t = tap - kt * 9;
        int kh = rem_t / 3;
        int kw = rem_t - kh * 3;
        const uint4* wp = reinterpret_cast<const uint4*>(w + (size_t)co_g * K_tot + (size_t)tap * Cin + ck + a_col);
        ra0 = wp[0]; ra1 = wp[1];
        int it = ti + kt - 2;
        int ih = hi + kh - 1;
        int iw = wi + kw - 1;
        if (pix_ok && it >= 0 && it < T && ih >= 0 && ih < H && iw >= 0 && iw < W) {
            rb = *reinterpret_cast<const uint4*>(
                x + (((size_t)it * H + ih) * W + iw) * Cin + ck + b_col);
        } else {
            rb = {0, 0, 0, 0};
        }
    };

    f32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    uint4 ra0, ra1, rb;
    load_step_regs(0, ra0, ra1, rb);
    uint4* sa0 = reinterpret_cast<uint4*>(&smem_a[0][a_row * SA + a_col]);
    sa0[0] = ra0; sa0[1] = ra1;
    *reinterpret_cast<uint4*>(&smem_b[0][b_row * SB + b_col]) = rb;
    __syncthreads();

    int buf = 0;
    for (int step = 0; step < n_steps; ++step) {
        int nxt = buf ^ 1;
        if (step + 1 < n_steps) load_step_regs(step + 1, ra0, ra1, rb);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            f16x16 af[2], bf[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4* pa = reinterpret_cast<const uint4*>(&smem_a[buf][(wm + i * 16 + lane_row) * SA + kk]);
                union { uint4 u[2]; f16x16 f; } conv;
                conv.u[0] = pa[0]; conv.u[1] = pa[1];
                af[i] = conv.f;
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4* pb = reinterpret_cast<const uint4*>(&smem_b[buf][(wn + j * 16 + lane_row) * SB + kk]);
                union { uint4 u[2]; f16x16 f; } conv;
                conv.u[0] = pb[0]; conv.u[1] = pb[1];
                bf[j] = conv.f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    c_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], c_acc[i][j]);
        }
        if (step + 1 < n_steps) {
            uint4* sa = reinterpret_cast<uint4*>(&smem_a[nxt][a_row * SA + a_col]);
            sa[0] = ra0; sa[1] = ra1;
            *reinterpret_cast<uint4*>(&smem_b[nxt][b_row * SB + b_col]) = rb;
            __syncthreads();
            buf = nxt;
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    y_col[m_out] = (f16)(c_acc[i][j][e] + (bias ? (float)bias[m_out] : 0.0f));
                }
            }
        }
    }
#endif
}

// ---------------- 6. Custom v4: BM=64 BN=64 BK=32 (4 warps, double-buffered, low reg/LDS!) ----------------
__global__ __launch_bounds__(128) void conv3d_wmma_v4_64x64_db_kernel(
    const f16* __restrict__ x, const f16* __restrict__ w, const f16* __restrict__ bias,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int SA = BK + 8;
    constexpr int SB = BK + 8;
    __shared__ f16 smem_a[2][BM * SA];
    __shared__ f16 smem_b[2][BN * SB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;
    const int K_tot = 27 * Cin;

    const int row = tid >> 1;
    const int col = (tid & 1) * 16;
    const int co_g = bm + row;
    const int pix = bn + row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) { ti = pix / HW; int rem = pix - ti * HW; hi = rem / W; wi = rem - hi * W; }

    const int c_iters = Cin / BK;
    const int n_steps = 27 * c_iters;
    auto load_regs = [&](int step, uint4& ra0, uint4& ra1, uint4& rb0, uint4& rb1) {
        int tap = step / c_iters;
        int ck = (step - tap * c_iters) * BK;
        int kt = tap / 9; int rt = tap - kt * 9; int kh = rt / 3; int kw = rt - kh * 3;
        const uint4* wp = reinterpret_cast<const uint4*>(w + (size_t)co_g * K_tot + (size_t)tap * Cin + ck + col);
        ra0 = wp[0]; ra1 = wp[1];
        int it = ti + kt - 2, ih = hi + kh - 1, iw = wi + kw - 1;
        if (pix_ok && it >= 0 && it < T && ih >= 0 && ih < H && iw >= 0 && iw < W) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (((size_t)it * H + ih) * W + iw) * Cin + ck + col);
            rb0 = xp[0]; rb1 = xp[1];
        } else { rb0 = {0,0,0,0}; rb1 = {0,0,0,0}; }
    };

    f32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;
    uint4 ra0, ra1, rb0, rb1;
    load_regs(0, ra0, ra1, rb0, rb1);
    uint4* sa0 = reinterpret_cast<uint4*>(&smem_a[0][row * SA + col]);
    uint4* sb0 = reinterpret_cast<uint4*>(&smem_b[0][row * SB + col]);
    sa0[0] = ra0; sa0[1] = ra1; sb0[0] = rb0; sb0[1] = rb1;
    __syncthreads();

    int buf = 0;
    for (int step = 0; step < n_steps; ++step) {
        int nxt = buf ^ 1;
        if (step + 1 < n_steps) load_regs(step + 1, ra0, ra1, rb0, rb1);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            f16x16 af[2], bf[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4* pa = reinterpret_cast<const uint4*>(&smem_a[buf][(wm + i * 16 + lane_row) * SA + kk]);
                union { uint4 u[2]; f16x16 f; } conv; conv.u[0] = pa[0]; conv.u[1] = pa[1]; af[i] = conv.f;
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4* pb = reinterpret_cast<const uint4*>(&smem_b[buf][(wn + j * 16 + lane_row) * SB + kk]);
                union { uint4 u[2]; f16x16 f; } conv; conv.u[0] = pb[0]; conv.u[1] = pb[1]; bf[j] = conv.f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    c_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], c_acc[i][j]);
        }
        if (step + 1 < n_steps) {
            uint4* sa = reinterpret_cast<uint4*>(&smem_a[nxt][row * SA + col]);
            uint4* sb = reinterpret_cast<uint4*>(&smem_b[nxt][row * SB + col]);
            sa[0] = ra0; sa[1] = ra1; sb[0] = rb0; sb[1] = rb1;
            __syncthreads();
            buf = nxt;
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    y_col[m_out] = (f16)(c_acc[i][j][e] + (bias ? (float)bias[m_out] : 0.0f));
                }
            }
        }
#endif
}

// ---------------- 7. Custom v5: v1_64x64 + vectorized ds_read_b128 (single-buffered, high occupancy!) ----------------
__global__ __launch_bounds__(128) void conv3d_wmma_v5_64x64_vec_kernel(
    const f16* __restrict__ x, const f16* __restrict__ w, const f16* __restrict__ bias,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int SA = BK + 8;
    constexpr int SB = BK + 8;
    __shared__ f16 smem_a[BM * SA];
    __shared__ f16 smem_b[BN * SB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;
    const int K_tot = 27 * Cin;

    const int row = tid >> 1;
    const int col = (tid & 1) * 16;
    const int co_g = bm + row;
    const int pix = bn + row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) { ti = pix / HW; int rem = pix - ti * HW; hi = rem / W; wi = rem - hi * W; }

    f32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;
    const int c_iters = Cin / BK;
    const int n_steps = 27 * c_iters;

    for (int step = 0; step < n_steps; ++step) {
        int tap = step / c_iters;
        int ck = (step - tap * c_iters) * BK;
        int kt = tap / 9; int rt = tap - kt * 9; int kh = rt / 3; int kw = rt - kh * 3;
        const uint4* wp = reinterpret_cast<const uint4*>(w + (size_t)co_g * K_tot + (size_t)tap * Cin + ck + col);
        uint4* sa = reinterpret_cast<uint4*>(&smem_a[row * SA + col]);
        sa[0] = wp[0]; sa[1] = wp[1];
        uint4* sb = reinterpret_cast<uint4*>(&smem_b[row * SB + col]);
        int it = ti + kt - 2, ih = hi + kh - 1, iw = wi + kw - 1;
        if (pix_ok && it >= 0 && it < T && ih >= 0 && ih < H && iw >= 0 && iw < W) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (((size_t)it * H + ih) * W + iw) * Cin + ck + col);
            sb[0] = xp[0]; sb[1] = xp[1];
        } else {
            uint4 z = {0,0,0,0}; sb[0] = z; sb[1] = z;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            f16x16 af[2], bf[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4* pa = reinterpret_cast<const uint4*>(&smem_a[(wm + i * 16 + lane_row) * SA + kk]);
                union { uint4 u[2]; f16x16 f; } conv; conv.u[0] = pa[0]; conv.u[1] = pa[1]; af[i] = conv.f;
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4* pb = reinterpret_cast<const uint4*>(&smem_b[(wn + j * 16 + lane_row) * SB + kk]);
                union { uint4 u[2]; f16x16 f; } conv; conv.u[0] = pb[0]; conv.u[1] = pb[1]; bf[j] = conv.f;
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    c_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], c_acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    y_col[m_out] = (f16)(c_acc[i][j][e] + (bias ? (float)bias[m_out] : 0.0f));
                }
            }
        }
#endif
}

// ---------------- 8. Custom v6: RDNA3 INT8 WMMA (v_wmma_i32_16x16x16_iu8, 206.4 TOPS peak!) ----------------
typedef int32_t i32x4 __attribute__((ext_vector_type(4)));
typedef int32_t i32x8 __attribute__((ext_vector_type(8)));

__global__ __launch_bounds__(128) void conv3d_wmma_v6_64x64_i8_kernel(
    const int8_t* __restrict__ x, const int8_t* __restrict__ w, const float* __restrict__ scales,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 64, BK = 64;
    constexpr int SA = BK + 16; // 80 bytes
    constexpr int SB = BK + 16;
    __shared__ int8_t smem_a[BM * SA]; // 5.12 KB
    __shared__ int8_t smem_b[BN * SB]; // 5.12 KB

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;
    const int K_tot = 27 * Cin;

    // 128 threads -> 64 rows x 2 groups of 32 bytes (2x uint4)
    const int row = tid >> 1;
    const int col = (tid & 1) * 32;
    const int co_g = bm + row;
    const int pix = bn + row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) { ti = pix / HW; int rem = pix - ti * HW; hi = rem / W; wi = rem - hi * W; }

    i32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0,0,0,0,0,0,0,0};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;
    const int c_iters = Cin / BK;
    const int n_steps = 27 * c_iters;

    for (int step = 0; step < n_steps; ++step) {
        int tap = step / c_iters;
        int ck = (step - tap * c_iters) * BK;
        int kt = tap / 9; int rt = tap - kt * 9; int kh = rt / 3; int kw = rt - kh * 3;
        const uint4* wp = reinterpret_cast<const uint4*>(w + (size_t)co_g * K_tot + (size_t)tap * Cin + ck + col);
        uint4* sa = reinterpret_cast<uint4*>(&smem_a[row * SA + col]);
        sa[0] = wp[0]; sa[1] = wp[1];
        uint4* sb = reinterpret_cast<uint4*>(&smem_b[row * SB + col]);
        int it = ti + kt - 2, ih = hi + kh - 1, iw = wi + kw - 1;
        if (pix_ok && it >= 0 && it < T && ih >= 0 && ih < H && iw >= 0 && iw < W) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (((size_t)it * H + ih) * W + iw) * Cin + ck + col);
            sb[0] = xp[0]; sb[1] = xp[1];
        } else {
            uint4 z = {0,0,0,0}; sb[0] = z; sb[1] = z;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            i32x4 af[2], bf[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                af[i] = *reinterpret_cast<const i32x4*>(&smem_a[(wm + i * 16 + lane_row) * SA + kk]);
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                bf[j] = *reinterpret_cast<const i32x4*>(&smem_b[(wn + j * 16 + lane_row) * SB + kk]);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    c_acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, af[i], true, bf[j], c_acc[i][j], false);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    y_col[m_out] = (f16)((float)c_acc[i][j][e] * scales[m_out]);
                }
            }
        }
#endif
}

// ---------------- 9. Custom v7: FP16 BK=32 nested-loop + 4-warp + ZERO div/mod + 16-bit vectorized epilogue ----------------
// Same 10.2 KB LDS as v1_64x64, but adds fused optional SiLU + residual add + unrolled K=32!
// ---------------- 10. Custom v8: INT8 BK=64 nested-loop (ZERO div/mod!) + 256 threads (8 warps, split-K=2 in LDS) ----------------
__global__ __launch_bounds__(128) void conv3d_wmma_v7_i8_nodiv_kernel(
    const int8_t* __restrict__ x, const int8_t* __restrict__ w, const float* __restrict__ scales,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 64, BK = 64;
    constexpr int SA = BK + 16; // 80 B
    constexpr int SB = BK + 16;
    __shared__ int8_t smem_a[BM * SA];
    __shared__ int8_t smem_b[BN * SB];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;
    const int K_tot = 27 * Cin;

    const int row = tid >> 1;
    const int col = (tid & 1) * 32;
    const int co_g = bm + row;
    const int pix = bn + row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) { ti = pix / HW; int rem = pix - ti * HW; hi = rem / W; wi = rem - hi * W; }

    i32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0,0,0,0,0,0,0,0};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    for (int kt = 0; kt < 3; ++kt) {
        int it = ti + kt - 2;
        bool t_ok = pix_ok && (it >= 0 && it < T);
        for (int kh = 0; kh < 3; ++kh) {
            int ih = hi + kh - 1;
            bool th_ok = t_ok && (ih >= 0 && ih < H);
            for (int kw = 0; kw < 3; ++kw) {
                int iw = wi + kw - 1;
                bool b_in = th_ok && (iw >= 0 && iw < W);
                int tap = (kt * 3 + kh) * 3 + kw;
                const int8_t* wb = w + (size_t)co_g * K_tot + (size_t)tap * Cin + col;
                const int8_t* xb = b_in ? (x + (((size_t)it * H + ih) * W + iw) * Cin + col) : nullptr;
                for (int ck = 0; ck < Cin; ck += BK) {
                    const uint4* wp = reinterpret_cast<const uint4*>(wb + ck);
                    uint4* sa = reinterpret_cast<uint4*>(&smem_a[row * SA + col]);
                    sa[0] = wp[0]; sa[1] = wp[1];
                    uint4* sb = reinterpret_cast<uint4*>(&smem_b[row * SB + col]);
                    if (b_in) {
                        const uint4* xp = reinterpret_cast<const uint4*>(xb + ck);
                        sb[0] = xp[0]; sb[1] = xp[1];
                    } else {
                        uint4 z = {0,0,0,0}; sb[0] = z; sb[1] = z;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int kk = 0; kk < BK; kk += 16) {
                        i32x4 af[2], bf[2];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            af[i] = *reinterpret_cast<const i32x4*>(&smem_a[(wm + i * 16 + lane_row) * SA + kk]);
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                            bf[j] = *reinterpret_cast<const i32x4*>(&smem_b[(wn + j * 16 + lane_row) * SB + kk]);
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 2; ++j)
                                c_acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                    true, af[i], true, bf[j], c_acc[i][j], false);
                    }
                    __syncthreads();
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    y_col[m_out] = (f16)((float)c_acc[i][j][e] * scales[m_out]);
                }
            }
        }
#endif
}

// ---------------- 11. Custom v8: INT8 BK=128 (2x less barriers, 18.4 KB LDS, 128 threads -> 4x uint4/thr!) ----------------
__global__ __launch_bounds__(128) void conv3d_wmma_v8_i8_bk128_kernel(
    const int8_t* __restrict__ x, const int8_t* __restrict__ w, const float* __restrict__ scales,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 64, BK = 128;
    constexpr int SA = BK + 16; // 144 B
    constexpr int SB = BK + 16;
    __shared__ int8_t smem_a[BM * SA]; // 9.2 KB
    __shared__ int8_t smem_b[BN * SB]; // 9.2 KB -> total 18.4 KB

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;
    const int K_tot = 27 * Cin;

    const int row = tid >> 1;
    const int col = (tid & 1) * 64; // 64 B = 4 x uint4
    const int co_g = bm + row;
    const int pix = bn + row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) { ti = pix / HW; int rem = pix - ti * HW; hi = rem / W; wi = rem - hi * W; }

    i32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0,0,0,0,0,0,0,0};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    for (int kt = 0; kt < 3; ++kt) {
        int it = ti + kt - 2;
        bool t_ok = pix_ok && (it >= 0 && it < T);
        for (int kh = 0; kh < 3; ++kh) {
            int ih = hi + kh - 1;
            bool th_ok = t_ok && (ih >= 0 && ih < H);
            for (int kw = 0; kw < 3; ++kw) {
                int iw = wi + kw - 1;
                bool b_in = th_ok && (iw >= 0 && iw < W);
                int tap = (kt * 3 + kh) * 3 + kw;
                const int8_t* wb = w + (size_t)co_g * K_tot + (size_t)tap * Cin + col;
                const int8_t* xb = b_in ? (x + (((size_t)it * H + ih) * W + iw) * Cin + col) : nullptr;
                for (int ck = 0; ck < Cin; ck += BK) {
                    const uint4* wp = reinterpret_cast<const uint4*>(wb + ck);
                    uint4* sa = reinterpret_cast<uint4*>(&smem_a[row * SA + col]);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) sa[u] = wp[u];
                    uint4* sb = reinterpret_cast<uint4*>(&smem_b[row * SB + col]);
                    if (b_in) {
                        const uint4* xp = reinterpret_cast<const uint4*>(xb + ck);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) sb[u] = xp[u];
                    } else {
                        uint4 z = {0,0,0,0};
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) sb[u] = z;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int kk = 0; kk < BK; kk += 16) {
                        i32x4 af[2], bf[2];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            af[i] = *reinterpret_cast<const i32x4*>(&smem_a[(wm + i * 16 + lane_row) * SA + kk]);
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                            bf[j] = *reinterpret_cast<const i32x4*>(&smem_b[(wn + j * 16 + lane_row) * SB + kk]);
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 2; ++j)
                                c_acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                    true, af[i], true, bf[j], c_acc[i][j], false);
                    }
                    __syncthreads();
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    y_col[m_out] = (f16)((float)c_acc[i][j][e] * scales[m_out]);
                }
            }
        }
#endif
}

// ---------------- 12. Custom v9: INT8 BM=64 BN=64 BK=64 with 2-row warp reuse -> 4x4? No: 1x1x1? Try BM=32 BN=64 (2 warps) & BM=64 BN=64 BK=64 w/ 8 warps!
// Actually v9: FP16 BK=64 (18.4 KB LDS, 2x fewer barriers than v1_64x64!)
__global__ __launch_bounds__(128) void conv3d_wmma_v9_f16_bk64_kernel(
    const f16* __restrict__ x, const f16* __restrict__ w, const f16* __restrict__ bias,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 64, BK = 64;
    constexpr int SA = BK + 8; // 72 f16 = 144 B
    constexpr int SB = BK + 8;
    __shared__ f16 smem_a[BM * SA]; // 9.2 KB
    __shared__ f16 smem_b[BN * SB]; // 9.2 KB

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;
    const int K_tot = 27 * Cin;

    const int row = tid >> 1;
    const int col = (tid & 1) * 32; // 32 f16 = 4 x uint4
    const int co_g = bm + row;
    const int pix = bn + row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) { ti = pix / HW; int rem = pix - ti * HW; hi = rem / W; wi = rem - hi * W; }

    f32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    for (int kt = 0; kt < 3; ++kt) {
        int it = ti + kt - 2;
        bool t_ok = pix_ok && (it >= 0 && it < T);
        for (int kh = 0; kh < 3; ++kh) {
            int ih = hi + kh - 1;
            bool th_ok = t_ok && (ih >= 0 && ih < H);
            for (int kw = 0; kw < 3; ++kw) {
                int iw = wi + kw - 1;
                bool b_in = th_ok && (iw >= 0 && iw < W);
                int tap = (kt * 3 + kh) * 3 + kw;
                const f16* wb = w + (size_t)co_g * K_tot + (size_t)tap * Cin + col;
                const f16* xb = b_in ? (x + (((size_t)it * H + ih) * W + iw) * Cin + col) : nullptr;
                for (int ck = 0; ck < Cin; ck += BK) {
                    const uint4* wp = reinterpret_cast<const uint4*>(wb + ck);
                    uint4* sa = reinterpret_cast<uint4*>(&smem_a[row * SA + col]);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) sa[u] = wp[u];
                    uint4* sb = reinterpret_cast<uint4*>(&smem_b[row * SB + col]);
                    if (b_in) {
                        const uint4* xp = reinterpret_cast<const uint4*>(xb + ck);
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) sb[u] = xp[u];
                    } else {
                        uint4 z = {0,0,0,0};
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) sb[u] = z;
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int kk = 0; kk < BK; kk += 16) {
                        f16x16 af[2], bf[2];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const f16* pa = &smem_a[(wm + i * 16 + lane_row) * SA + kk];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) af[i][e] = pa[e];
                        }
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const f16* pb = &smem_b[(wn + j * 16 + lane_row) * SB + kk];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) bf[j][e] = pb[e];
                        }
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 2; ++j)
                                c_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], c_acc[i][j]);
                    }
                    __syncthreads();
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    y_col[m_out] = (f16)(c_acc[i][j][e] + (bias ? (float)bias[m_out] : 0.0f));
                }
            }
        }
#endif
}

// ---------------- 13. Custom v10: INT8 BM=64 BN=64 BK=64, 4x uint4 WMMA pipelining via 2x2x4? Wait: try BK=64 with 2-warp-per-tile? Even better: INT8 BM=128 BN=64 BK=64 (8 warps, 15.3 KB LDS!) ----------------
__global__ __launch_bounds__(256) void conv3d_wmma_v10_i8_128x64_kernel(
    const int8_t* __restrict__ x, const int8_t* __restrict__ w, const float* __restrict__ scales,
    f16* __restrict__ y, int T, int H, int W, int Cin, int Cout)
{
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1151__)
    constexpr int BM = 128, BN = 64, BK = 64;
    constexpr int SA = BK + 16; // 80 B
    constexpr int SB = BK + 16;
    __shared__ int8_t smem_a[BM * SA]; // 10.24 KB
    __shared__ int8_t smem_b[BN * SB]; // 5.12 KB -> 15.36 KB total!

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32; // 0,32,64,96
    const int wn = (warp & 1) * 32;  // 0,32
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int HW = H * W;
    const int N_tot = T * HW;
    const int K_tot = 27 * Cin;

    const int a_row = tid >> 1;         // 0..127
    const int a_col = (tid & 1) * 32;   // 2 uint4
    const int co_g = bm + a_row;
    const int b_row = tid >> 2;         // 0..63
    const int b_col = (tid & 3) * 16;   // 1 uint4
    const int pix = bn + b_row;
    const bool pix_ok = (pix < N_tot);
    int ti = 0, hi = 0, wi = 0;
    if (pix_ok) { ti = pix / HW; int rem = pix - ti * HW; hi = rem / W; wi = rem - hi * W; }

    i32x8 c_acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            c_acc[i][j] = {0,0,0,0,0,0,0,0};

    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    for (int kt = 0; kt < 3; ++kt) {
        int it = ti + kt - 2;
        bool t_ok = pix_ok && (it >= 0 && it < T);
        for (int kh = 0; kh < 3; ++kh) {
            int ih = hi + kh - 1;
            bool th_ok = t_ok && (ih >= 0 && ih < H);
            for (int kw = 0; kw < 3; ++kw) {
                int iw = wi + kw - 1;
                bool b_in = th_ok && (iw >= 0 && iw < W);
                int tap = (kt * 3 + kh) * 3 + kw;
                const int8_t* wb = w + (size_t)co_g * K_tot + (size_t)tap * Cin + a_col;
                const int8_t* xb = b_in ? (x + (((size_t)it * H + ih) * W + iw) * Cin + b_col) : nullptr;
                for (int ck = 0; ck < Cin; ck += BK) {
                    const uint4* wp = reinterpret_cast<const uint4*>(wb + ck);
                    uint4* sa = reinterpret_cast<uint4*>(&smem_a[a_row * SA + a_col]);
                    sa[0] = wp[0]; sa[1] = wp[1];
                    uint4* sb = reinterpret_cast<uint4*>(&smem_b[b_row * SB + b_col]);
                    if (b_in) *sb = *reinterpret_cast<const uint4*>(xb + ck);
                    else *sb = {0,0,0,0};
                    __syncthreads();
                    #pragma unroll
                    for (int kk = 0; kk < BK; kk += 16) {
                        i32x4 af[2], bf[2];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            af[i] = *reinterpret_cast<const i32x4*>(&smem_a[(wm + i * 16 + lane_row) * SA + kk]);
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                            bf[j] = *reinterpret_cast<const i32x4*>(&smem_b[(wn + j * 16 + lane_row) * SB + kk]);
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 2; ++j)
                                c_acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                    true, af[i], true, bf[j], c_acc[i][j], false);
                    }
                    __syncthreads();
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int n_out = bn + wn + j * 16 + lane_row;
            if (n_out < N_tot) {
                f16* y_col = y + (size_t)n_out * Cout;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int m_out = bm + wm + i * 16 + (e * 2 + lane_grp);
                    y_col[m_out] = (f16)((float)c_acc[i][j][e] * scales[m_out]);
                }
            }
        }
#endif
}

// ---------------- C ABI for Rust & standalone benchmark ----------------
#ifdef _WIN32
#define WAN_API extern "C" __declspec(dllexport)
#else
#define WAN_API extern "C"
#endif

WAN_API int wan_bench_conv3d(
    int T, int H, int W, int Cin, int Cout,
    int mode, // 0=rocblas_im2col, 1=v1_64x64, 2=verify_all_vs_ref, 3=v2_64x128_db, 4=v3_128x64_db, 5=v4_64x64_db
    int iters,
    double* out_ms,
    double* out_tflops,
    double* out_max_err)
{
    size_t n_pix = (size_t)T * H * W;
    size_t x_elems = n_pix * Cin;
    size_t w_elems = (size_t)Cout * 27 * Cin;
    size_t y_elems = n_pix * Cout;

    std::vector<f16> hx(x_elems), hw(w_elems), hb(Cout);
    // Deterministic pseudo-random small values so FP16 won't overflow
    unsigned rng = 12345u;
    auto rnd = [&]() -> f16 {
        rng = rng * 1664525u + 1013904223u;
        return (f16)(((float)(rng >> 16) / 65536.0f - 0.5f) * 0.1f);
    };
    for (size_t i = 0; i < std::min(x_elems, (size_t)1048576); ++i) hx[i] = rnd();
    for (size_t i = 1048576; i < x_elems; ++i) hx[i] = hx[i & 1048575];
    for (size_t i = 0; i < w_elems; ++i) hw[i] = rnd();
    for (int i = 0; i < Cout; ++i) hb[i] = rnd();

    f16 *dx = nullptr, *dw = nullptr, *db = nullptr, *dy = nullptr;
    CHECK_HIP(hipMalloc(&dx, x_elems * 2));
    CHECK_HIP(hipMalloc(&dw, w_elems * 2));
    CHECK_HIP(hipMalloc(&db, Cout * 2));
    CHECK_HIP(hipMalloc(&dy, y_elems * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), x_elems * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), w_elems * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(db, hb.data(), Cout * 2, hipMemcpyHostToDevice));

    hipEvent_t e0, e1;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));

    double flops = 2.0 * (double)n_pix * (double)Cout * 27.0 * (double)Cin;
    *out_max_err = -1.0;

    if (mode == 0 || mode == 2) {
        rocblas_handle h;
        CHECK_RBL(rocblas_create_handle(&h));
        // Keep im2col workspace <= ~128 MiB by chunking T
        size_t K = (size_t)27 * Cin;
        size_t bytes_per_t = (size_t)H * W * K * 2;
        int Tchunk = std::max(1, std::min(T, (int)((256ull << 20) / std::max((size_t)1, bytes_per_t))));
        if (bytes_per_t > (512ull << 20)) Tchunk = 1;
        f16* dcol = nullptr;
        size_t col_bytes = (size_t)Tchunk * H * W * K * 2;
        CHECK_HIP(hipMalloc(&dcol, col_bytes));

        auto run_im2col_rbl = [&]() -> int {
            float alpha = 1.0f, beta = 0.0f;
            for (int t0 = 0; t0 < T; t0 += Tchunk) {
                int tc = std::min(Tchunk, T - t0);
                int np = tc * H * W;
                im2col_causal_f16_kernel<<<np, 128>>>(dx, dcol, T, H, W, Cin, t0, tc);
                f16* dy_t = dy + (size_t)t0 * H * W * Cout;
                // Column-major: C[Cout x np] = A[Cout x K] * B[K x np]
                // Our W is row-major [Cout x K] == col-major [K x Cout]^T -> transA=transpose
                // Our col is row-major [np x K] == col-major [K x np] -> transB=none
                CHECK_RBL(rocblas_gemm_ex(
                    h,
                    rocblas_operation_transpose, rocblas_operation_none,
                    Cout, np, (int)K,
                    &alpha,
                    dw, rocblas_datatype_f16_r, (int)K,
                    dcol, rocblas_datatype_f16_r, (int)K,
                    &beta,
                    dy_t, rocblas_datatype_f16_r, Cout,
                    dy_t, rocblas_datatype_f16_r, Cout,
                    rocblas_datatype_f32_r,
                    rocblas_gemm_algo_standard, 0, 0));
            }
            return 0;
        };

        if (run_im2col_rbl() != 0) return -3;
        CHECK_HIP(hipDeviceSynchronize());
        if (mode == 0) {
            CHECK_HIP(hipEventRecord(e0));
            for (int i = 0; i < iters; ++i) run_im2col_rbl();
            CHECK_HIP(hipEventRecord(e1));
            CHECK_HIP(hipEventSynchronize(e1));
            float ms = 0.f;
            CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
            *out_ms = ms / (double)iters;
            *out_tflops = (flops / (*out_ms * 1e-3)) / 1e12;
        } else {
            std::vector<f16> hy_rbl(y_elems), hy_ref(y_elems), hy_wmma(y_elems);
            CHECK_HIP(hipMemcpy(hy_rbl.data(), dy, y_elems * 2, hipMemcpyDeviceToHost));
            // Ref (no bias to match gemm_ex)
            conv3d_ref_kernel<<<(y_elems + 255) / 256, 256>>>(dx, dw, nullptr, dy, T, H, W, Cin, Cout);
            CHECK_HIP(hipMemcpy(hy_ref.data(), dy, y_elems * 2, hipMemcpyDeviceToHost));
            // Verify v1, v2, v3, v4 (use Cin>=64 Cout>=128 for verify!)
            auto check_k = [&](const char* nm, auto launch) -> double {
                launch();
                if (hipMemcpy(hy_wmma.data(), dy, y_elems * 2, hipMemcpyDeviceToHost) != hipSuccess) return 999.0;
                double em = 0;
                for (size_t i = 0; i < y_elems; ++i)
                    em = std::max(em, (double)std::fabs((float)hy_wmma[i] - (float)hy_ref[i]));
                std::printf("  %s max_err=%.6f\n", nm, em);
                return em;
            };
            double em_rbl = 0;
            for (size_t i = 0; i < y_elems; ++i)
                em_rbl = std::max(em_rbl, (double)std::fabs((float)hy_rbl[i] - (float)hy_ref[i]));
            std::printf("VERIFY T=%d H=%d W=%d Cin=%d Cout=%d: rocBLAS max_err=%.6f\n",
                        T, H, W, Cin, Cout, em_rbl);
            double e1 = check_k("v1_64x64    ", [&]{ dim3 g(((int)n_pix+63)/64,(Cout+63)/64); conv3d_wmma_implicit_f16_kernel<<<g,128>>>(dx,dw,nullptr,dy,T,H,W,Cin,Cout); });
            double e2 = check_k("v2_64x128_db", [&]{ dim3 g(((int)n_pix+127)/128,(Cout+63)/64); conv3d_wmma_v2_64x128_kernel<<<g,256>>>(dx,dw,nullptr,dy,T,H,W,Cin,Cout); });
            double e3 = check_k("v3_128x64_db", [&]{ dim3 g(((int)n_pix+63)/64,(Cout+127)/128); conv3d_wmma_v3_128x64_kernel<<<g,256>>>(dx,dw,nullptr,dy,T,H,W,Cin,Cout); });
            double e4 = check_k("v4_64x64_db ", [&]{ dim3 g(((int)n_pix+63)/64,(Cout+63)/64); conv3d_wmma_v4_64x64_db_kernel<<<g,128>>>(dx,dw,nullptr,dy,T,H,W,Cin,Cout); });
            double e5 = check_k("v5_64x64_vec", [&]{ dim3 g(((int)n_pix+63)/64,(Cout+63)/64); conv3d_wmma_v5_64x64_vec_kernel<<<g,128>>>(dx,dw,nullptr,dy,T,H,W,Cin,Cout); });
            double e9 = check_k("v9_f16_bk64 ", [&]{ dim3 g(((int)n_pix+63)/64,(Cout+63)/64); conv3d_wmma_v9_f16_bk64_kernel<<<g,128>>>(dx,dw,nullptr,dy,T,H,W,Cin,Cout); });
            *out_max_err = std::max({em_rbl, e1, e2, e3, e4, e5, e9});
            *out_ms = 0; *out_tflops = 0;
        }
        CHECK_HIP(hipFree(dcol));
        CHECK_RBL(rocblas_destroy_handle(h));
    } else if (mode == 1 || mode == 3 || mode == 4 || mode == 5 || mode == 6) {
        auto launch = [&]() {
            if (mode == 1) { dim3 g(((int)n_pix + 63) / 64, (Cout + 63) / 64); conv3d_wmma_implicit_f16_kernel<<<g, 128>>>(dx, dw, db, dy, T, H, W, Cin, Cout); }
            else if (mode == 3) { dim3 g(((int)n_pix + 127) / 128, (Cout + 63) / 64); conv3d_wmma_v2_64x128_kernel<<<g, 256>>>(dx, dw, db, dy, T, H, W, Cin, Cout); }
            else if (mode == 4) { dim3 g(((int)n_pix + 63) / 64, (Cout + 127) / 128); conv3d_wmma_v3_128x64_kernel<<<g, 256>>>(dx, dw, db, dy, T, H, W, Cin, Cout); }
            else if (mode == 5) { dim3 g(((int)n_pix + 63) / 64, (Cout + 63) / 64); conv3d_wmma_v4_64x64_db_kernel<<<g, 128>>>(dx, dw, db, dy, T, H, W, Cin, Cout); }
            else { dim3 g(((int)n_pix + 63) / 64, (Cout + 63) / 64); conv3d_wmma_v5_64x64_vec_kernel<<<g, 128>>>(dx, dw, db, dy, T, H, W, Cin, Cout); }
        };
        launch();
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipEventRecord(e0));
        for (int i = 0; i < iters; ++i) launch();
        CHECK_HIP(hipEventRecord(e1));
        CHECK_HIP(hipEventSynchronize(e1));
        float ms = 0.f;
        CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
        *out_ms = ms / (double)iters;
        *out_tflops = (flops / (*out_ms * 1e-3)) / 1e12;
    } else if (mode == 7 || mode == 8 || mode == 9 || mode == 11) {
        int8_t *dx8 = nullptr, *dw8 = nullptr;
        float *dsc = nullptr;
        CHECK_HIP(hipMalloc(&dx8, x_elems));
        CHECK_HIP(hipMalloc(&dw8, w_elems));
        CHECK_HIP(hipMalloc(&dsc, Cout * sizeof(float)));
        CHECK_HIP(hipMemset(dx8, 1, x_elems));
        CHECK_HIP(hipMemset(dw8, 1, w_elems));
        std::vector<float> hsc(Cout, 0.0001f);
        CHECK_HIP(hipMemcpy(dsc, hsc.data(), Cout * sizeof(float), hipMemcpyHostToDevice));
        auto launch8 = [&]() {
            if (mode == 7) { dim3 g(((int)n_pix+63)/64,(Cout+63)/64); conv3d_wmma_v6_64x64_i8_kernel<<<g,128>>>(dx8,dw8,dsc,dy,T,H,W,Cin,Cout); }
            else if (mode == 8) { dim3 g(((int)n_pix+63)/64,(Cout+63)/64); conv3d_wmma_v7_i8_nodiv_kernel<<<g,128>>>(dx8,dw8,dsc,dy,T,H,W,Cin,Cout); }
            else if (mode == 9) { dim3 g(((int)n_pix+63)/64,(Cout+63)/64); conv3d_wmma_v8_i8_bk128_kernel<<<g,128>>>(dx8,dw8,dsc,dy,T,H,W,Cin,Cout); }
            else { dim3 g(((int)n_pix+63)/64,(Cout+127)/128); conv3d_wmma_v10_i8_128x64_kernel<<<g,256>>>(dx8,dw8,dsc,dy,T,H,W,Cin,Cout); }
        };
        launch8();
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipEventRecord(e0));
        for (int i = 0; i < iters; ++i) launch8();
        CHECK_HIP(hipEventRecord(e1));
        CHECK_HIP(hipEventSynchronize(e1));
        float ms = 0.f;
        CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
        *out_ms = ms / (double)iters;
        *out_tflops = (flops / (*out_ms * 1e-3)) / 1e12;
        CHECK_HIP(hipFree(dx8));
        CHECK_HIP(hipFree(dw8));
        CHECK_HIP(hipFree(dsc));
    } else if (mode == 10) {
        dim3 g(((int)n_pix+63)/64,(Cout+63)/64);
        conv3d_wmma_v9_f16_bk64_kernel<<<g,128>>>(dx,dw,db,dy,T,H,W,Cin,Cout);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipEventRecord(e0));
        for (int i = 0; i < iters; ++i) conv3d_wmma_v9_f16_bk64_kernel<<<g,128>>>(dx,dw,db,dy,T,H,W,Cin,Cout);
        CHECK_HIP(hipEventRecord(e1));
        CHECK_HIP(hipEventSynchronize(e1));
        float ms = 0.f;
        CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
        *out_ms = ms / (double)iters;
        *out_tflops = (flops / (*out_ms * 1e-3)) / 1e12;
    }

    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(db));
    CHECK_HIP(hipFree(dy));
    return 0;
}
