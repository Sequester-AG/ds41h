#include "ptx_fused_ops.h"
#include "sampler_rng.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace fpr::pure {

namespace {

// ============================================================================
// Bare-metal Hopper (sm_90a) inline PTX primitives
// ============================================================================

__device__ __forceinline__ uint4 ptx_ld_stream_v4(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint16_t ptx_cvt_e4m3x2_f32(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
                 : "=h"(out)
                 : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t ptx_cvt_bf16x2_f32(float a, float b) {
    uint32_t out;
    asm volatile("cvt.rn.bf16x2.f32 %0, %2, %1;"
                 : "=r"(out)
                 : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ void ptx_mma_m16n8k32_e4m3(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ptx_mma_m16n8k16_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ptx_st_sys_f32(float* p, float v) {
    asm volatile("st.relaxed.sys.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ uint32_t ptx_ld_sys_u32(const float* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void ptx_grid_barrier(uint64_t* bar, uint64_t target) {
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        atomicAdd(reinterpret_cast<unsigned long long*>(bar), 1ULL);
        uint64_t v;
        do {
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(bar) : "memory");
        } while (v < target);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    __syncthreads();
}

__device__ __forceinline__ void ptx_unpack_bf16x8(const uint4 raw, float out[8]) {
    out[0] = __uint_as_float(raw.x << 16);
    out[1] = __uint_as_float(raw.x & 0xffff0000u);
    out[2] = __uint_as_float(raw.y << 16);
    out[3] = __uint_as_float(raw.y & 0xffff0000u);
    out[4] = __uint_as_float(raw.z << 16);
    out[5] = __uint_as_float(raw.z & 0xffff0000u);
    out[6] = __uint_as_float(raw.w << 16);
    out[7] = __uint_as_float(raw.w & 0xffff0000u);
}

// ============================================================================
// 1. Single-Kernel Fused Hopper PTX Shared Expert (sw13 + SwiGLU + sw2)
//    M rows, H=5120, I=576 (sw13 [1152, 5120], sw2 [5120, 640]).
//    16 rows/CTA, 8 warps (256 threads/CTA). Intermediate sh_gu/sh_h stay 100% in SMEM!
// ============================================================================
//
// SMEM layout (~56 KB/CTA -> 2 CTAs/SM co-resident on H200!):
//   s_x[2][16][144]     : double-buffered 128-K FP8 A-tile (4,608 B, bank-conflict-free)
//   s_xs[2][16]         : per-row UE8M0 FP32 scales for current 128-K A-tile (128 B)
//   s_gu[16][1152]      : f32 gate[0..575] || up[576..1151] accumulator (73,728 B -> fits 228 KB H200 SMEM!)
//   s_h[16][656]        : e4m3 SwiGLU hidden [16, 640] (padded to 656 for bank-free 16B reads, 10,496 B)
//   s_hs[16][5]         : per-(row, 128-K block) FP32 scales for s_h (320 B)
// Total dynamic SMEM: ~89.5 KB (H200 supports up to 227 KB/CTA, 2 CTAs/SM = 179 KB!).

__global__ void __launch_bounds__(256, 2) k_ptx_shared_expert_fused(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ sw13_fp8,
    const float* __restrict__ sw13_sfb,
    const uint8_t* __restrict__ sw2_fp8,
    const float* __restrict__ sw2_sfb,
    __nv_bfloat16* __restrict__ sh_out_bf16,
    int32_t M) {
    constexpr int BM = 16;
    constexpr int H = 5120;
    constexpr int I = 576;
    constexpr int N13 = 1152;
    constexpr int KP2 = 640;
    constexpr int KB1 = H / 128;       // 40
    constexpr int KB2 = KP2 / 128;     // 5
    constexpr int XPAD = 144;          // 128 + 16
    constexpr int HPAD = 656;          // 640 + 16

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* s_x0 = smem;                                       // [16][144] = 2304 B
    uint8_t* s_x1 = s_x0 + BM * XPAD;                           // [16][144] = 2304 B
    float* s_xs0 = reinterpret_cast<float*>(s_x1 + BM * XPAD);  // [16] = 64 B
    float* s_xs1 = s_xs0 + BM;                                  // [16] = 64 B
    float* s_gu = s_xs1 + BM;                                   // [16][1152] = 73728 B
    uint8_t* s_h = reinterpret_cast<uint8_t*>(s_gu + BM * N13); // [16][656] = 10496 B
    float* s_hs = reinterpret_cast<float*>(s_h + BM * HPAD);    // [16][5] = 320 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int row0 = blockIdx.x * BM;
    if (row0 >= M) return;
    const int m_lim = min(BM, M - row0);

    // Zero s_gu accumulator [16, 1152]
    for (int idx = tid; idx < BM * N13; idx += 256) {
        s_gu[idx] = 0.0f;
    }

    // Helper: quantize one 128-K block of x_bf16[row0..row0+15, kb*128..+127] into (dst_q, dst_s)
    // 256 threads = 16 rows x 16 threads/row, 8 bf16/thread -> 128 elements/row!
    auto quant_x_block = [&](int kb, uint8_t* dst_q, float* dst_s) {
        const int r = tid >> 4;       // 0..15
        const int sub = tid & 15;     // 0..15 (16 lanes x 8 elems = 128)
        float vf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r < m_lim) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                x_bf16 + static_cast<size_t>(row0 + r) * H + kb * 128 + sub * 8));
            ptx_unpack_bf16x8(raw, vf);
        }
        float amax = fmaxf(fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3]))),
                           fmaxf(fmaxf(fabsf(vf[4]), fabsf(vf[5])), fmaxf(fabsf(vf[6]), fabsf(vf[7]))));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        // Exact 2-op IEEE-754 power-of-two ceil(amax / 448) matching DeepGEMM UE8M0 activation quant
        const uint32_t xu = __float_as_uint(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const uint32_t eu = (xu + 0x007fffffu) & 0x7f800000u;
        const float scale = __uint_as_float(eu);
        const float inv_s = __uint_as_float(0x7f000000u - eu);
        const uint16_t q01 = ptx_cvt_e4m3x2_f32(vf[0] * inv_s, vf[1] * inv_s);
        const uint16_t q23 = ptx_cvt_e4m3x2_f32(vf[2] * inv_s, vf[3] * inv_s);
        const uint16_t q45 = ptx_cvt_e4m3x2_f32(vf[4] * inv_s, vf[5] * inv_s);
        const uint16_t q67 = ptx_cvt_e4m3x2_f32(vf[6] * inv_s, vf[7] * inv_s);
        uint2 packed;
        packed.x = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
        packed.y = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);
        *reinterpret_cast<uint2*>(dst_q + r * XPAD + sub * 8) = packed;
        if (sub == 0) dst_s[r] = scale;
    };

    // ---- Phase 1: sw13 [1152, 5120] across 40 K-blocks of 128 ----
    // 1152 / 8 = 144 N-tiles of 8 -> 8 warps = 18 tiles/warp!
    const int g = lane >> 2;   // 0..7
    const int t = lane & 3;    // 0..3
    for (int kb = 0; kb < KB1; ++kb) {
        uint8_t* sx = (kb & 1) ? s_x1 : s_x0;
        float* sxs = (kb & 1) ? s_xs1 : s_xs0;
        quant_x_block(kb, sx, sxs);
        __syncthreads();

        const float xs0 = sxs[g];
        const float xs1 = sxs[g + 8];
        // Load A fragments for both 64-K halves of this 128-K block once per warp-step (reused across 18 N-tiles!)
        const uint4 a0_lo = *reinterpret_cast<const uint4*>(sx + g * XPAD + t * 16);
        const uint4 a1_lo = *reinterpret_cast<const uint4*>(sx + (g + 8) * XPAD + t * 16);
        const uint4 a0_hi = *reinterpret_cast<const uint4*>(sx + g * XPAD + 64 + t * 16);
        const uint4 a1_hi = *reinterpret_cast<const uint4*>(sx + (g + 8) * XPAD + 64 + t * 16);

        // Process 18 N-tiles of 8 per warp (2x unrolled software prefetch on sw13_fp8!)
        for (int nt = warp; nt < N13 / 8; nt += 8) {
            const int n0 = nt * 8;
            const uint8_t* bp = sw13_fp8 + static_cast<size_t>(n0 + g) * H + kb * 128 + t * 16;
            const uint4 b_lo = ptx_ld_stream_v4(bp);
            const uint4 b_hi = ptx_ld_stream_v4(bp + 64);

            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ptx_mma_m16n8k32_e4m3(d, a0_lo.x, a1_lo.x, a0_lo.y, a1_lo.y, b_lo.x, b_lo.y);
            ptx_mma_m16n8k32_e4m3(d, a0_lo.z, a1_lo.z, a0_lo.w, a1_lo.w, b_lo.z, b_lo.w);
            ptx_mma_m16n8k32_e4m3(d, a0_hi.x, a1_hi.x, a0_hi.y, a1_hi.y, b_hi.x, b_hi.y);
            ptx_mma_m16n8k32_e4m3(d, a0_hi.z, a1_hi.z, a0_hi.w, a1_hi.w, b_hi.z, b_hi.w);

            const float sb = __ldg(sw13_sfb + (n0 >> 7) * KB1 + kb);
            const float sc0 = xs0 * sb;
            const float sc1 = xs1 * sb;
            s_gu[g * N13 + n0 + 2 * t]          += d[0] * sc0;
            s_gu[g * N13 + n0 + 2 * t + 1]      += d[1] * sc0;
            s_gu[(g + 8) * N13 + n0 + 2 * t]     += d[2] * sc1;
            s_gu[(g + 8) * N13 + n0 + 2 * t + 1] += d[3] * sc1;
        }
        __syncthreads();
    }

    // ---- Phase 1.5: In-SMEM clamped SwiGLU + 1x128 FP8 quant -> s_h[16][640], s_hs[16][5] ----
    // 16 rows x 5 K-blocks = 80 groups; 80 groups x 3 threads? Even simpler:
    // Loop over the 5 K-blocks (kb2 = 0..4), 256 threads = 16 rows x 16 lanes (8 elems/lane = 128)!
    for (int kb2 = 0; kb2 < KB2; ++kb2) {
        const int r = tid >> 4;     // 0..15
        const int sub = tid & 15;   // 0..15
        const int col0 = kb2 * 128 + sub * 8;
        float hv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r < m_lim && col0 < I) {
            const float* rp = s_gu + r * N13;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int c = col0 + u;
                if (c < I) {
                    // Round gate/up via bf16 and apply exact comm_c1 clamped SwiGLU (limit=10)
                    const float g_bf = __bfloat162float(__float2bfloat16_rn(rp[c]));
                    const float u_bf = __bfloat162float(__float2bfloat16_rn(rp[I + c]));
                    const float ga = fminf(g_bf, 10.0f);
                    const float ua = fminf(fmaxf(u_bf, -10.0f), 10.0f);
                    hv[u] = __bfloat162float(__float2bfloat16_rn(ga / (1.0f + expf(-ga)) * ua));
                }
            }
        }
        float amax = fmaxf(fmaxf(fmaxf(fabsf(hv[0]), fabsf(hv[1])), fmaxf(fabsf(hv[2]), fabsf(hv[3]))),
                           fmaxf(fmaxf(fabsf(hv[4]), fabsf(hv[5])), fmaxf(fabsf(hv[6]), fabsf(hv[7]))));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const uint32_t xu = __float_as_uint(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const uint32_t eu = (xu + 0x007fffffu) & 0x7f800000u;
        const float scale = __uint_as_float(eu);
        const float inv_s = __uint_as_float(0x7f000000u - eu);
        const uint16_t q01 = ptx_cvt_e4m3x2_f32(hv[0] * inv_s, hv[1] * inv_s);
        const uint16_t q23 = ptx_cvt_e4m3x2_f32(hv[2] * inv_s, hv[3] * inv_s);
        const uint16_t q45 = ptx_cvt_e4m3x2_f32(hv[4] * inv_s, hv[5] * inv_s);
        const uint16_t q67 = ptx_cvt_e4m3x2_f32(hv[6] * inv_s, hv[7] * inv_s);
        uint2 packed;
        packed.x = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
        packed.y = static_cast<uint32_t>(q45) | (static_cast<uint32_t>(q67) << 16);
        *reinterpret_cast<uint2*>(s_h + r * HPAD + col0) = packed;
        if (sub == 0) s_hs[r * KB2 + kb2] = scale;
    }
    __syncthreads();

    // ---- Phase 2: sw2 [5120, 640] directly from SMEM s_h -> sh_out_bf16 [M, 5120] ----
    // 5120 / 8 = 640 N-tiles -> 80 N-tiles per warp! Each tile reads only 5 K-blocks (640 B/row)!
    // Preload ALL 5 K-blocks of s_h into registers once per warp (10 x uint4 per row = tiny register footprint,
    // wait: 2 rows x 10 uint4 = 80 regs; instead read s_h from SMEM at 1 cycle/inst!).
    const float hs0[5] = {s_hs[g * KB2 + 0], s_hs[g * KB2 + 1], s_hs[g * KB2 + 2], s_hs[g * KB2 + 3], s_hs[g * KB2 + 4]};
    const float hs1[5] = {s_hs[(g + 8) * KB2 + 0], s_hs[(g + 8) * KB2 + 1], s_hs[(g + 8) * KB2 + 2],
                          s_hs[(g + 8) * KB2 + 3], s_hs[(g + 8) * KB2 + 4]};
    const uint8_t* ah0 = s_h + g * HPAD + t * 16;
    const uint8_t* ah1 = s_h + (g + 8) * HPAD + t * 16;

    for (int nt = warp; nt < H / 8; nt += 8) {
        const int n0 = nt * 8;
        const int nb = n0 >> 7;  // 0..39
        const uint8_t* bp = sw2_fp8 + static_cast<size_t>(n0 + g) * KP2 + t * 16;
        const float* sbp = sw2_sfb + nb * KB2;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kb2 = 0; kb2 < KB2; ++kb2) {
            const int ko = kb2 * 128;
            const uint4 b_lo = ptx_ld_stream_v4(bp + ko);
            const uint4 b_hi = ptx_ld_stream_v4(bp + ko + 64);
            const uint4 a0_lo = *reinterpret_cast<const uint4*>(ah0 + ko);
            const uint4 a1_lo = *reinterpret_cast<const uint4*>(ah1 + ko);
            const uint4 a0_hi = *reinterpret_cast<const uint4*>(ah0 + ko + 64);
            const uint4 a1_hi = *reinterpret_cast<const uint4*>(ah1 + ko + 64);

            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ptx_mma_m16n8k32_e4m3(d, a0_lo.x, a1_lo.x, a0_lo.y, a1_lo.y, b_lo.x, b_lo.y);
            ptx_mma_m16n8k32_e4m3(d, a0_lo.z, a1_lo.z, a0_lo.w, a1_lo.w, b_lo.z, b_lo.w);
            ptx_mma_m16n8k32_e4m3(d, a0_hi.x, a1_hi.x, a0_hi.y, a1_hi.y, b_hi.x, b_hi.y);
            ptx_mma_m16n8k32_e4m3(d, a0_hi.z, a1_hi.z, a0_hi.w, a1_hi.w, b_hi.z, b_hi.w);

            const float sb = __ldg(sbp + kb2);
            const float sc0 = hs0[kb2] * sb;
            const float sc1 = hs1[kb2] * sb;
            acc[0] += d[0] * sc0;
            acc[1] += d[1] * sc0;
            acc[2] += d[2] * sc1;
            acc[3] += d[3] * sc1;
        }
        if (g < m_lim) {
            const uint32_t out01 = ptx_cvt_bf16x2_f32(acc[0], acc[1]);
            *reinterpret_cast<uint32_t*>(sh_out_bf16 + static_cast<size_t>(row0 + g) * H + n0 + 2 * t) = out01;
        }
        if (g + 8 < m_lim) {
            const uint32_t out23 = ptx_cvt_bf16x2_f32(acc[2], acc[3]);
            *reinterpret_cast<uint32_t*>(sh_out_bf16 + static_cast<size_t>(row0 + g + 8) * H + n0 + 2 * t) = out23;
        }
    }
}

// ============================================================================
// 2. Single-Kernel Fused Hopper PTX MoE Gate GEMM + Top-6 Router
//    x[R, 5120] @ gate_w[384, 5120]^T (BF16 m16n8k16) -> SMEM [16, 384] -> Top-6 route_row[R, 64B]
//    ZERO HBM round-trip for gate_logits!
// ============================================================================

__global__ void __launch_bounds__(256, 2) k_ptx_gate_router_top6(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_b_f32,
    uint8_t* __restrict__ route_row_u8,
    float* __restrict__ logits_out_f32,
    const int32_t* __restrict__ ptok_in,
    const uint8_t* __restrict__ valid_mask,
    int32_t R,
    float route_scale) {
    constexpr int BM = 16;
    constexpr int H = 5120;
    constexpr int E = 384;
    constexpr int BK = 64;          // 64 bf16 = 128 B per row
    constexpr int XPAD = BK + 8;    // 72 bf16 = 144 B (conflict-free)

    __shared__ __align__(16) __nv_bfloat16 s_x[BM][XPAD];
    __shared__ __align__(16) float s_logits[BM][E];  // 24 KB

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int row0 = blockIdx.x * BM;
    if (row0 >= R) return;
    const int m_lim = min(BM, R - row0);

    // Zero s_logits [16, 384]
    for (int idx = tid; idx < BM * E; idx += 256) {
        reinterpret_cast<float*>(s_logits)[idx] = 0.0f;
    }
    __syncthreads();

    // 384 / 8 = 48 N-tiles of 8 -> 6 N-tiles per warp!
    // mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32:
    //   g = lane >> 2 (0..7), t = lane & 3 (0..3)
    //   A: a0 = (g, 2t..2t+1), a1 = (g+8, 2t..2t+1), a2 = (g, 2t+8..2t+9), a3 = (g+8, 2t+8..2t+9)
    //   B: b0 = (n0+g, 2t..2t+1), b1 = (n0+g, 2t+8..2t+9)
    //   Using K-stride 16 inside each 64-K tile (4 MMAs per 64-K tile).
    const int g = lane >> 2;
    const int t = lane & 3;

    for (int k0 = 0; k0 < H; k0 += BK) {
        // Load x_bf16[row0..row0+15, k0..k0+63] into s_x (256 threads: 16 rows x 16 threads x 4 bf16 = 64 bf16/row)
        const int r = tid >> 4;
        const int sub = tid & 15;
        uint2 v = make_uint2(0, 0);
        if (r < m_lim) {
            v = __ldg(reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(row0 + r) * H + k0 + sub * 4));
        }
        *reinterpret_cast<uint2*>(&s_x[r][sub * 4]) = v;
        __syncthreads();

        // Accumulate 6 N-tiles per warp across the 4 k16 slices of this 64-K block
        for (int nt = warp; nt < E / 8; nt += 8) {
            const int n0 = nt * 8;
            const __nv_bfloat16* wp = gate_w_bf16 + static_cast<size_t>(n0 + g) * H + k0;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + 2 * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8][ko + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[g][ko + 8 + 2 * t]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8][ko + 8 + 2 * t]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(wp + ko + 2 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(wp + ko + 8 + 2 * t);
                ptx_mma_m16n8k16_bf16(d, a0, a1, a2, a3, b0, b1);
            }
            s_logits[g][n0 + 2 * t]          += d[0];
            s_logits[g][n0 + 2 * t + 1]      += d[1];
            s_logits[g + 8][n0 + 2 * t]      += d[2];
            s_logits[g + 8][n0 + 2 * t + 1]  += d[3];
        }
        __syncthreads();
    }

    // Optional debug/rtop_agw logits HBM store
    if (logits_out_f32) {
        for (int idx = tid; idx < m_lim * E; idx += 256) {
            const int r = idx / E;
            const int e = idx - r * E;
            logits_out_f32[static_cast<size_t>(row0 + r) * E + e] = s_logits[r][e];
        }
    }

    // Fused Top-6 router (2 passes of 8 rows using our 8 warps -> 1 warp per row, ZERO HBM reads of logits!)
    for (int r = warp; r < m_lim; r += 8) {
        const int grow = row0 + r;
        uint8_t* dst_row = route_row_u8 + static_cast<size_t>(grow) * 64;
        if (valid_mask && !valid_mask[grow]) {
            if (lane < 16) {
                reinterpret_cast<uint32_t*>(dst_row)[lane] = (lane < 6) ? 0xFFFFFFFFu : 0u;
            }
            continue;
        }
        float sc[12], sel[12];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int e = lane + j * 32;
            const float lg = s_logits[r][e];
            const float s = 1.0f / (1.0f + expf(-lg));
            sc[j] = s;
            sel[j] = s + __ldg(gate_b_f32 + e);
        }
        int32_t top_id[6];
        float top_w[6];
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            float bv = -1e30f;
            float bw = 0.0f;
            int bi = -1;
            #pragma unroll
            for (int j = 0; j < 12; ++j) {
                if (sel[j] > bv) {
                    bv = sel[j];
                    bw = sc[j];
                    bi = lane + j * 32;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const float ow = __shfl_xor_sync(0xffffffffu, bw, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bw = ow;
                    bi = oi;
                }
            }
            const int win_lane = bi & 31;
            const int win_j = bi >> 5;
            if (lane == win_lane) {
                #pragma unroll
                for (int j = 0; j < 12; ++j) {
                    if (j == win_j) sel[j] = -1e30f;
                }
            }
            top_id[k] = bi;
            top_w[k] = bw;
            wsum += bw;
        }
        if (lane == 0) {
            const float inv = (wsum > 1e-20f) ? (route_scale / wsum) : 0.0f;
            int32_t* ids_p = reinterpret_cast<int32_t*>(dst_row);
            float* wts_p = reinterpret_cast<float*>(dst_row + 24);
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                ids_p[k] = top_id[k];
                wts_p[k] = top_w[k] * inv;
            }
            *reinterpret_cast<int32_t*>(dst_row + 48) = ptok_in ? ptok_in[grow] : 0;
            *reinterpret_cast<int32_t*>(dst_row + 52) = 0;
            *reinterpret_cast<int32_t*>(dst_row + 56) = 0;
            *reinterpret_cast<int32_t*>(dst_row + 60) = 0;
        }
    }
}

// ============================================================================
// 3. Single-Launch Persistent Hopper PTX C1 Speculative Verification (TP4)
//    Replaces 7 kernels + 3 P2P barriers with 1 persistent 132-CTA kernel!
//    Uses double-buffered Lamport NVLink exchange (SENT = 0xFFFFFFFFu).
// ============================================================================

constexpr int kC1VGrid = 132;
constexpr int kC1VThr = 256;
constexpr int kC1VNw = kC1VThr / 32;
constexpr int kC1VMaxT = 8;
constexpr int kC1VMaxQ = 4;
constexpr int kC1VWords = 8;
constexpr uint32_t kC1VSent = 0xFFFFFFFFu;

__device__ __forceinline__ float c1v_nan_to_neginf(float v) { return isnan(v) ? -INFINITY : v; }

__global__ void __launch_bounds__(kC1VThr, 1) k_ptx_c1_verify_all(PtxC1VerifyArgs A) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = blockIdx.x;
    const int T = A.T;
    const int n_req = A.n_req;
    const int W = A.world_size;

    // 3 grid barriers per launch -> monotonic epoch & double-buffer parity
    uint64_t b0;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(b0) : "l"(A.bar_u64) : "memory");
    const uint64_t epoch = b0 / static_cast<uint64_t>(3 * kC1VGrid);
    const int par = static_cast<int>(epoch & 1ULL);
    const uint64_t bbase = epoch * static_cast<uint64_t>(3 * kC1VGrid);

    // Exchange layout per rank: [2 parity][3 phases][8 rows][4 ranks][8 words]
    constexpr size_t kPhaseStride = kC1VMaxT * 4 * kC1VWords;
    constexpr size_t kParStride = 3 * kPhaseStride;
    float* xlocal = A.xpeers[A.rank] + static_cast<size_t>(par) * kParStride;

    // Reset opposite parity buffer on CTA 0 (guaranteed unused from previous step)
    if (c == 0) {
        uint32_t* xopp = reinterpret_cast<uint32_t*>(A.xpeers[A.rank] + static_cast<size_t>(par ^ 1) * kParStride);
        for (size_t i = tid; i < kParStride; i += kC1VThr) {
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(xopp + i), "r"(kC1VSent) : "memory");
        }
    }

    // Vocab slice owned by CTA c (16B-aligned uint4 chunks of 8 bf16)
    const int nvec_tot = A.local_vocab >> 3;
    const int v0 = (nvec_tot * c) / kC1VGrid;
    const int v1 = (nvec_tot * (c + 1)) / kC1VGrid;

    __shared__ float s_m[kC1VNw], s_s[kC1VNw], s_bv[kC1VNw];
    __shared__ int32_t s_bi[kC1VNw];
    __shared__ float s_g1[4][kC1VMaxT][4];      // [rank][row][0=max, 1=sum/argmax, 2=owned_dlog]
    __shared__ float s_g2[4][kC1VMaxT];         // [rank][row] residual mass
    __shared__ float s_lse[kC1VMaxT];
    __shared__ float s_logp[kC1VMaxT];
    __shared__ int32_t s_tau[kC1VMaxQ];
    __shared__ int32_t s_acc[kC1VMaxQ];
    __shared__ float s_g3v[4][kC1VMaxQ];
    __shared__ int32_t s_g3i[4][kC1VMaxQ];

    // ---- PHASE 1: Verify stats (max, exp-sum / argmax, draft logit) for all T <= 8 rows ----
    for (int row = 0; row < T; ++row) {
        const int req = A.row_req[row];
        const float temp = A.temp[req];
        const bool greedy = (temp == 0.0f);
        const float inv_t = (!greedy && temp != 1.0f) ? (1.0f / temp) : 1.0f;
        const uint4* vl = reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(A.logits_bf16) + static_cast<int64_t>(row) * A.logits_stride);

        float lm = -INFINITY, ls = 0.0f;
        int32_t li = A.vocab_start;
        for (int vi = v0 + tid; vi < v1; vi += kC1VThr) {
            float vf[8];
            ptx_unpack_bf16x8(ptx_ld_stream_v4(vl + vi), vf);
            const int base = A.vocab_start + (vi << 3);
            if (greedy) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float x = vf[u];
                    if (x > lm || (x == lm && (base + u) < li)) { lm = x; li = base + u; }
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float x = vf[u] * inv_t;
                    if (x > lm) { ls = ls * __expf(lm - x) + 1.0f; lm = x; }
                    else if (x > -INFINITY) { ls += __expf(x - lm); }
                }
            }
        }
        // Warp + block reduce
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, lm, off);
            if (greedy) {
                const int32_t oi = __shfl_xor_sync(0xffffffffu, li, off);
                if (om > lm || (om == lm && oi < li)) { lm = om; li = oi; }
            } else {
                const float os = __shfl_xor_sync(0xffffffffu, ls, off);
                if (om > -INFINITY) {
                    const float mx = fmaxf(lm, om);
                    ls = (lm > -INFINITY ? ls * __expf(lm - mx) : 0.0f) + os * __expf(om - mx);
                    lm = mx;
                }
            }
        }
        if (lane == 0) { s_m[warp] = lm; s_s[warp] = ls; s_bi[warp] = li; }
        __syncthreads();
        if (warp == 0) {
            float wm = (lane < kC1VNw) ? s_m[lane] : -INFINITY;
            float ws = (lane < kC1VNw) ? s_s[lane] : 0.0f;
            int32_t wi = (lane < kC1VNw) ? s_bi[lane] : A.vocab_start;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, wm, off);
                if (greedy) {
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                    if (om > wm || (om == wm && oi < wi)) { wm = om; wi = oi; }
                } else {
                    const float os = __shfl_xor_sync(0xffffffffu, ws, off);
                    if (om > -INFINITY) {
                        const float mx = fmaxf(wm, om);
                        ws = (wm > -INFINITY ? ws * __expf(wm - mx) : 0.0f) + os * __expf(om - mx);
                        wm = mx;
                    }
                }
            }
            if (lane == 0) {
                float* dst = A.part_f32 + (row * kC1VGrid + c) * 4;
                dst[0] = wm;
                dst[1] = greedy ? __int_as_float(wi) : ws;
            }
        }
        __syncthreads();
    }

    // Barrier 1: merge 132 CTA partials & Lamport-push Phase 1 across 4 GPUs
    ptx_grid_barrier(A.bar_u64, bbase + kC1VGrid);

    if (c < T && tid == 0) {
        const int row = c;
        const int req = A.row_req[row];
        const float temp = A.temp[req];
        const bool greedy = (temp == 0.0f);
        float gm = -INFINITY, gs = 0.0f;
        int32_t gi = A.vocab_start;
        for (int b = 0; b < kC1VGrid; ++b) {
            const float* src = A.part_f32 + (row * kC1VGrid + b) * 4;
            const float bm = src[0];
            if (greedy) {
                const int32_t bi = __float_as_int(src[1]);
                if (bm > gm || (bm == gm && bi < gi)) { gm = bm; gi = bi; }
            } else if (bm > -INFINITY) {
                const float mx = fmaxf(gm, bm);
                gs = (gm > -INFINITY ? gs * __expf(gm - mx) : 0.0f) + src[1] * __expf(bm - mx);
                gm = mx;
            }
        }
        float dlog = -INFINITY;
        if (!greedy && row + 1 < T && A.row_local[row + 1] != 0) {
            const int64_t dtok = A.draft_tok[row + 1];
            if (dtok >= A.vocab_start && dtok < A.vocab_start + A.local_vocab) {
                const __nv_bfloat16* rl = static_cast<const __nv_bfloat16*>(A.logits_bf16) +
                                          static_cast<int64_t>(row) * A.logits_stride;
                dlog = __bfloat162float(rl[dtok - A.vocab_start]) / temp;
            }
        }
        for (int peer = 0; peer < W; ++peer) {
            float* dst = A.xpeers[peer] + static_cast<size_t>(par) * kParStride +
                         (row * 4 + A.rank) * kC1VWords;
            ptx_st_sys_f32(dst + 0, gm);
            ptx_st_sys_f32(dst + 1, greedy ? __int_as_float(gi) : gs);
            ptx_st_sys_f32(dst + 2, dlog);
            // Publish sentinel-clearing word last (with release fence!)
            asm volatile("fence.acq_rel.sys;" ::: "memory");
            ptx_st_sys_f32(dst + 3, 1.0f);
        }
    }

    // All CTAs spin-wait for all 4 ranks' Phase 1 stats
    if (tid < T * W) {
        const int row = tid / W;
        const int rk = tid % W;
        const float* src = xlocal + (row * 4 + rk) * kC1VWords;
        while (ptx_ld_sys_u32(src + 3) == kC1VSent) {}
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        s_g1[rk][row][0] = __uint_as_float(ptx_ld_sys_u32(src + 0));
        s_g1[rk][row][1] = __uint_as_float(ptx_ld_sys_u32(src + 1));
        s_g1[rk][row][2] = __uint_as_float(ptx_ld_sys_u32(src + 2));
    }
    __syncthreads();

    // Compute per-row global LSE & cumulative log_p in SMEM
    if (tid == 0) {
        for (int row = 0; row < T; ++row) {
            float m = -INFINITY;
            for (int rk = 0; rk < W; ++rk) m = fmaxf(m, c1v_nan_to_neginf(s_g1[rk][row][0]));
            float s = 0.0f;
            for (int rk = 0; rk < W; ++rk) {
                const float rm = c1v_nan_to_neginf(s_g1[rk][row][0]);
                if (rm > -INFINITY) s += s_g1[rk][row][1] * expf(rm - m);
            }
            s_lse[row] = m + logf(fmaxf(s, 1e-30f));
        }
        for (int row = 0; row < T; ++row) {
            const int req = A.row_req[row];
            const float temp = A.temp[req];
            const int step = A.row_local[row];
            float lp = 0.0f;
            if (temp > 0.0f) {
                const int start = row - step;
                for (int i = 0; i < step; ++i) {
                    if (A.draft_tok[start + i + 1] >= 0) {
                        float owned = -INFINITY;
                        for (int rk = 0; rk < W; ++rk) owned = fmaxf(owned, s_g1[rk][start + i][2]);
                        const float dlp = A.vp_logit[req * A.vp_stride + i] / temp - A.vp_lse[req * A.vp_stride + i];
                        lp = fminf(lp + (owned - s_lse[start + i] - dlp), 0.0f);
                    }
                }
            }
            s_logp[row] = lp;
        }
    }
    __syncthreads();

    // ---- PHASE 2: Residual mass for stochastic draft rows (skip entirely if all greedy!) ----
    bool any_stoch = false;
    for (int r = 0; r < n_req; ++r) {
        if (A.temp[A.req_idx[r]] > 0.0f) any_stoch = true;
    }

    if (any_stoch) {
        for (int row = 0; row < T; ++row) {
            const int req = A.row_req[row];
            const float temp = A.temp[req];
            const int step = A.row_local[row];
            float rmass = 0.0f;
            if (temp > 0.0f && step >= 1 && step < A.n_spec && row + 1 < T && A.row_local[row + 1] != 0 && A.draft_tok[row + 1] >= 0) {
                const float inv_t = (temp != 1.0f) ? (1.0f / temp) : 1.0f;
                const float lse = s_lse[row];
                const float dlse = A.vp_lse[req * A.vp_stride + step];
                const float p_tau = expf(s_logp[row]);
                const uint4* vl = reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(A.logits_bf16) + static_cast<int64_t>(row) * A.logits_stride);
                const uint4* vc = reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(A.cache_bf16) +
                    static_cast<int64_t>(req) * A.cache_stride_0 + static_cast<int64_t>(step) * A.cache_stride_1);
                for (int vi = v0 + tid; vi < v1; vi += kC1VThr) {
                    float fl[8], fc[8];
                    ptx_unpack_bf16x8(ptx_ld_stream_v4(vl + vi), fl);
                    ptx_unpack_bf16x8(ptx_ld_stream_v4(vc + vi), fc);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float diff = p_tau * __expf(fl[u] * inv_t - lse) - __expf(fc[u] * inv_t - dlse);
                        if (diff > 0.0f) rmass += diff;
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) rmass += __shfl_xor_sync(0xffffffffu, rmass, off);
            if (lane == 0) s_s[warp] = rmass;
            __syncthreads();
            if (warp == 0) {
                float w = (lane < kC1VNw) ? s_s[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
                if (lane == 0) A.part_f32[(row * kC1VGrid + c) * 4 + 2] = w;
            }
            __syncthreads();
        }
    }

    // Barrier 2: merge Phase 2 mass & Lamport-push across 4 GPUs
    ptx_grid_barrier(A.bar_u64, bbase + 2 * kC1VGrid);

    if (any_stoch) {
        if (c < T && tid == 0) {
            float sum = 0.0f;
            for (int b = 0; b < kC1VGrid; ++b) sum += A.part_f32[(c * kC1VGrid + b) * 4 + 2];
            for (int peer = 0; peer < W; ++peer) {
                float* dst = A.xpeers[peer] + static_cast<size_t>(par) * kParStride + kPhaseStride +
                             (c * 4 + A.rank) * kC1VWords;
                ptx_st_sys_f32(dst + 0, sum);
                asm volatile("fence.acq_rel.sys;" ::: "memory");
                ptx_st_sys_f32(dst + 1, 1.0f);
            }
        }
        if (tid < T * W) {
            const int row = tid / W;
            const int rk = tid % W;
            const float* src = xlocal + kPhaseStride + (row * 4 + rk) * kC1VWords;
            while (ptx_ld_sys_u32(src + 1) == kC1VSent) {}
            asm volatile("fence.acq_rel.sys;" ::: "memory");
            s_g2[rk][row] = __uint_as_float(ptx_ld_sys_u32(src + 0));
        }
        __syncthreads();
    }

    // Decide accepted count & tau per request (exact match to sampler_cxx::k_verify_decide)
    if (tid < n_req) {
        const int r = tid;
        const int req = A.req_idx[r];
        const int start = A.cs[r];
        const int end = A.ce[r];
        const int num_draft = end - start - 1;
        const float temp = A.temp[req];
        const int64_t seed = A.seeds[req];
        const bool greedy = (temp == 0.0f);

        auto greedy_top = [&](int row_idx) -> int64_t {
            float bm = -INFINITY;
            int32_t bi = 0;
            for (int rk = 0; rk < W; ++rk) {
                const float rm = c1v_nan_to_neginf(s_g1[rk][row_idx][0]);
                const int32_t ri = __float_as_int(s_g1[rk][row_idx][1]);
                if (rm > bm || (rm == bm && ri < bi)) { bm = rm; bi = ri; }
            }
            return static_cast<int64_t>(bi);
        };

        int accepted = 0;
        bool verifying = (num_draft >= 0);
        float lp = 0.0f;
        for (int i = 0; i < num_draft; ++i) {
            const int64_t raw = A.draft_tok[start + i + 1];
            const bool valid = (raw >= 0);
            const int64_t tok = valid ? raw : 0;
            if (greedy) {
                if (verifying) {
                    const int64_t top = greedy_top(start + i);
                    const bool okk = (top == tok) && valid;
                    verifying = okk;
                    if (okk) ++accepted;
                    if (c == 0) A.sampled_out[static_cast<int64_t>(r) * 8 + i] = okk ? tok : top;
                }
            } else {
                if (valid) {
                    float owned = -INFINITY;
                    for (int rk = 0; rk < W; ++rk) owned = fmaxf(owned, s_g1[rk][start + i][2]);
                    const float dlp = A.vp_logit[req * A.vp_stride + i] / temp - A.vp_lse[req * A.vp_stride + i];
                    lp = fminf(lp + (owned - s_lse[start + i] - dlp), 0.0f);
                }
                verifying = verifying && valid;
                if (verifying) {
                    const float prefix = expf(lp);
                    const int64_t follow = (i < num_draft - 1) ? A.draft_tok[start + i + 2] : -1;
                    float h = prefix;
                    if (follow >= 0) {
                        float wt = 0.0f;
                        for (int rk = 0; rk < W; ++rk) wt += s_g2[rk][start + i + 1];
                        const float denom = wt + 1.0f - prefix;
                        h = (denom > 0.0f) ? (wt / denom) : 1.0f;
                    }
                    const float u = tl_rand32(seed, A.pos[start + i], false);
                    if (u <= h) accepted = i + 1;
                    if (c == 0) A.sampled_out[static_cast<int64_t>(r) * 8 + i] = tok;
                }
            }
        }
        s_acc[r] = accepted;
        s_tau[r] = start + accepted;
        if (c == 0) {
            A.num_sampled_out[r] = accepted + 1;
            if (greedy) {
                const int64_t last_t = (start + accepted == end - 1)
                                           ? greedy_top(start + accepted)
                                           : A.sampled_out[static_cast<int64_t>(r) * 8 + accepted];
                A.sampled_out[static_cast<int64_t>(r) * 8 + accepted] = last_t;
                A.last_out[r] = last_t;
            }
        }
    }
    __syncthreads();

    // ---- PHASE 3: Stochastic Gumbel residual resample at row = tau[r] (skipped if greedy!) ----
    if (any_stoch) {
        for (int r = 0; r < n_req; ++r) {
            const int row = s_tau[r];
            const int req = A.row_req[row];
            const float temp = A.temp[req];
            float bv = -INFINITY;
            int32_t bi = A.vocab_start;
            if (temp > 0.0f) {
                const float inv_t = (temp != 1.0f) ? (1.0f / temp) : 1.0f;
                const int step = A.row_local[row];
                const bool use_draft = (row + 1 < T) && (A.row_local[row + 1] != 0) && (A.draft_tok[row + 1] >= 0);
                const float lp = use_draft ? s_logp[row] : 0.0f;
                const float lse = use_draft ? s_lse[row] : 0.0f;
                const float dlse = use_draft ? A.vp_lse[req * A.vp_stride + step] : 0.0f;
                const uint32_t h_base = murmur3_hash32_prefix(A.seeds[req], A.pos[row], false, 0u);
                const uint4* vl = reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(A.logits_bf16) + static_cast<int64_t>(row) * A.logits_stride);
                const uint4* vc = use_draft ? reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(A.cache_bf16) +
                    static_cast<int64_t>(req) * A.cache_stride_0 + static_cast<int64_t>(step) * A.cache_stride_1)
                                            : nullptr;
                for (int vi = v0 + tid; vi < v1; vi += kC1VThr) {
                    float fl[8], fc[8];
                    ptx_unpack_bf16x8(ptx_ld_stream_v4(vl + vi), fl);
                    if (use_draft) ptx_unpack_bf16x8(ptx_ld_stream_v4(vc + vi), fc);
                    const int base = A.vocab_start + (vi << 3);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int gtok = base + u;
                        float res = fl[u] * inv_t;
                        if (use_draft) {
                            const float shifted = (res - lse) + lp;
                            const float ratio = __expf((fc[u] * inv_t - dlse) - shifted);
                            res = (ratio < 1.0f) ? (shifted + log1pf(-ratio)) : -INFINITY;
                        }
                        if (res > -INFINITY) {
                            const float val = res + gumbel_noise32_from_prefix(h_base, static_cast<uint32_t>(gtok));
                            if (!isnan(val) && (val > bv || (val == bv && gtok < bi))) { bv = val; bi = gtok; }
                        }
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_bv[warp] = bv; s_bi[warp] = bi; }
            __syncthreads();
            if (warp == 0) {
                float wv = (lane < kC1VNw) ? s_bv[lane] : -INFINITY;
                int32_t wi = (lane < kC1VNw) ? s_bi[lane] : A.vocab_start;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                    if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
                }
                if (lane == 0) {
                    A.part_f32[(r * kC1VGrid + c) * 4 + 0] = wv;
                    A.part_f32[(r * kC1VGrid + c) * 4 + 1] = __int_as_float(wi);
                }
            }
            __syncthreads();
        }
    }

    // Barrier 3: merge Phase 3 resample winners & Lamport-push across 4 GPUs
    ptx_grid_barrier(A.bar_u64, bbase + 3 * kC1VGrid);

    if (any_stoch) {
        if (c < n_req && tid == 0) {
            float bv = -INFINITY;
            int32_t bi = A.vocab_start;
            for (int b = 0; b < kC1VGrid; ++b) {
                const float v = A.part_f32[(c * kC1VGrid + b) * 4 + 0];
                const int32_t idx = __float_as_int(A.part_f32[(c * kC1VGrid + b) * 4 + 1]);
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
            for (int peer = 0; peer < W; ++peer) {
                float* dst = A.xpeers[peer] + static_cast<size_t>(par) * kParStride + 2 * kPhaseStride +
                             (c * 4 + A.rank) * kC1VWords;
                ptx_st_sys_f32(dst + 0, bv);
                ptx_st_sys_f32(dst + 1, __int_as_float(bi));
                asm volatile("fence.acq_rel.sys;" ::: "memory");
                ptx_st_sys_f32(dst + 2, 1.0f);
            }
        }
        if (c == 0 && tid < n_req * W) {
            const int r = tid / W;
            const int rk = tid % W;
            const float* src = xlocal + 2 * kPhaseStride + (r * 4 + rk) * kC1VWords;
            while (ptx_ld_sys_u32(src + 2) == kC1VSent) {}
            asm volatile("fence.acq_rel.sys;" ::: "memory");
            s_g3v[rk][r] = __uint_as_float(ptx_ld_sys_u32(src + 0));
            s_g3i[rk][r] = static_cast<int32_t>(ptx_ld_sys_u32(src + 1));
        }
        __syncthreads();
        if (c == 0 && tid < n_req) {
            const int r = tid;
            if (A.temp[A.req_idx[r]] > 0.0f) {
                float bv = -INFINITY;
                int32_t bi = 0;
                for (int rk = 0; rk < W; ++rk) {
                    const float v = c1v_nan_to_neginf(s_g3v[rk][r]);
                    const int32_t idx = s_g3i[rk][r];
                    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
                }
                const int acc = s_acc[r];
                A.sampled_out[static_cast<int64_t>(r) * 8 + acc] = static_cast<int64_t>(bi);
                A.last_out[r] = static_cast<int64_t>(bi);
            }
        }
    }
}

}  // namespace

cudaError_t launch_ptx_shared_expert_fused(
    cudaStream_t stream,
    const void* x_bf16,
    const void* sw13_fp8,
    const float* sw13_sfb,
    const void* sw2_fp8,
    const float* sw2_sfb,
    void* sh_out_bf16,
    int32_t M) {
    if (M <= 0) return cudaSuccess;
    constexpr size_t kSmemBytes = 2 * 16 * 144 + 2 * 16 * 4 + 16 * 1152 * 4 + 16 * 656 + 16 * 5 * 4;
    static int s_attr_set[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 8 && !s_attr_set[dev]) {
        cudaFuncSetAttribute(k_ptx_shared_expert_fused,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kSmemBytes));
        s_attr_set[dev] = 1;
    }
    const int grid = (M + 15) / 16;
    k_ptx_shared_expert_fused<<<grid, 256, kSmemBytes, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const uint8_t*>(sw13_fp8), sw13_sfb,
        static_cast<const uint8_t*>(sw2_fp8), sw2_sfb,
        static_cast<__nv_bfloat16*>(sh_out_bf16), M);
    return cudaGetLastError();
}

cudaError_t launch_ptx_gate_router_top6(
    cudaStream_t stream,
    const void* x_bf16,
    const void* gate_w_bf16,
    const float* gate_b_f32,
    uint8_t* route_row_u8,
    float* logits_out_f32,
    const int32_t* ptok_in,
    const uint8_t* valid_mask,
    int32_t R,
    float route_scale) {
    if (R <= 0) return cudaSuccess;
    const int grid = (R + 15) / 16;
    k_ptx_gate_router_top6<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(gate_w_bf16),
        gate_b_f32, route_row_u8, logits_out_f32, ptok_in, valid_mask, R, route_scale);
    return cudaGetLastError();
}

cudaError_t launch_ptx_c1_verify_all(cudaStream_t stream, const PtxC1VerifyArgs& args) {
    if (args.T <= 0 || args.n_req <= 0 || args.T > kC1VMaxT || args.n_req > kC1VMaxQ) {
        return cudaErrorInvalidValue;
    }
    k_ptx_c1_verify_all<<<kC1VGrid, kC1VThr, 0, stream>>>(args);
    return cudaGetLastError();
}

namespace {

__global__ void __launch_bounds__(256) k_bf16_add_lora_f32(
    __nv_bfloat16* __restrict__ W,
    const float* __restrict__ B,
    const float* __restrict__ A,
    int32_t O_sub, int32_t I_sub, int32_t R,
    int32_t row_off, int32_t col_off, int32_t I_full,
    float scale) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(O_sub) * I_sub;
    if (idx >= total) return;
    const int32_t row = static_cast<int32_t>(idx / I_sub);
    const int32_t col = static_cast<int32_t>(idx - static_cast<int64_t>(row) * I_sub);
    const float* bp = B + static_cast<int64_t>(row_off + row) * R;
    const int32_t ac = col_off + col;
    float acc = 0.0f;
    for (int32_t k = 0; k < R; ++k) {
        acc += bp[k] * A[static_cast<int64_t>(k) * I_full + ac];
    }
    W[idx] = __float2bfloat16_rn(__bfloat162float(W[idx]) + scale * acc);
}

}  // namespace

cudaError_t launch_bf16_add_lora_f32(
    cudaStream_t stream,
    void* W_bf16,
    const float* B_f32,
    const float* A_f32,
    int32_t O_sub,
    int32_t I_sub,
    int32_t R,
    int32_t row_off,
    int32_t col_off,
    int32_t I_full,
    float scale) {
    const int64_t total = static_cast<int64_t>(O_sub) * I_sub;
    if (total <= 0 || R <= 0) return cudaSuccess;
    const int64_t grid = (total + 255) / 256;
    k_bf16_add_lora_f32<<<static_cast<uint32_t>(grid), 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(W_bf16), B_f32, A_f32,
        O_sub, I_sub, R, row_off, col_off, I_full, scale);
    return cudaGetLastError();
}

}  // namespace fpr::pure
