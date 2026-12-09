#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace fpr::pure {

// 1. Single-kernel fused Hopper PTX Shared Expert:
//    sh_out[M, 5120] = SwiGLU_clamped(x[M, 5120] @ sw13_fp8[1152, 5120]^T) @ sw2_fp8[5120, 640]^T
//    Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 + ld.global.nc.L1::no_allocate.L2::256B.v4.u32
//    with ZERO HBM round-trips for sh_gu[M, 1152] or sh_h[M, 640] (intermediate stays 100% in SMEM!).
cudaError_t launch_ptx_shared_expert_fused(
    cudaStream_t stream,
    const void* x_bf16,         // bf16 [M, 5120]
    const void* sw13_fp8,       // e4m3 [1152, 5120] ([576 gate; 576 up])
    const float* sw13_sfb,      // f32  [9, 40]  (128x128 block scales)
    const void* sw2_fp8,        // e4m3 [5120, 640] (576 + 64 zero-pad)
    const float* sw2_sfb,       // f32  [40, 5]  (128x128 block scales)
    void* sh_out_bf16,          // bf16 [M, 5120]
    int32_t M);

// 2. Single-kernel fused Hopper PTX MoE Gate GEMM + Top-6 Router:
//    logits[R, 384] = x[R, 5120] @ gate_w[384, 5120]^T  ->  sigmoid + bias top-6 -> 64B route_row[R]
//    Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 directly into SMEM [16, 384],
//    eliminating cublasLt gate_w launch + HBM round-trip of gate_logits (optional logits_out for debug/rtop_agw).
cudaError_t launch_ptx_gate_router_top6(
    cudaStream_t stream,
    const void* x_bf16,         // bf16 [R, 5120]
    const void* gate_w_bf16,    // bf16 [384, 5120]
    const float* gate_b_f32,    // f32  [384]
    uint8_t* route_row_u8,      // u8   [R, 64] (exact moe_raw 64-byte routing row)
    float* logits_out_f32,      // optional f32 [R, 384] (nullptr = skip HBM store!)
    const int32_t* ptok_in,     // optional i32 [R]
    const uint8_t* valid_mask,  // optional u8  [R]
    int32_t R,
    float route_scale);

// 3. Single-launch persistent Hopper PTX C1 Speculative Verification (TP4, T <= 8, n_req <= 4):
//    Replaces 7 separate launches (verify_stats + AG + verify_mass + AG + decide + resample + AG + finish)
//    with ONE persistent 132-CTA grid using Hopper L1::no_allocate streaming loads + NVLink Lamport exchange.
//    Scratch sizes per rank:
//      part_f32:  >= 8 * 132 * 4 floats (16.9 KB)
//      bar_u64:   >= 1 uint64 (zero-initialized once, monotonic)
//      xloc_f32:  >= 2 * 3 * 8 * 4 * 8 floats (double-buffered Lamport exchange across 3 phases, 6 KB)
struct PtxC1VerifyArgs {
    const void* logits_bf16;       // bf16 [T, local_vocab]
    int64_t logits_stride;
    const void* cache_bf16;        // bf16 [MR, n_spec, local_vocab]
    int64_t cache_stride_0;
    int64_t cache_stride_1;
    const float* vp_logit;         // f32  [MR+1, vp_stride]
    const float* vp_lse;           // f32  [MR+1, vp_stride]
    int64_t vp_stride;
    const int64_t* draft_tok;      // i64  [T]
    const int32_t* cs;             // i32  [n_req]
    const int32_t* ce;             // i32  [n_req]
    const int32_t* req_idx;        // i32  [n_req]
    const int32_t* row_req;        // i32  [T]
    const int32_t* row_local;      // i32  [T]
    const int64_t* pos;            // i64  [T]
    const float* temp;             // f32  [MR]
    const int64_t* seeds;          // i64  [MR]
    int64_t* sampled_out;          // i64  [n_req, 8]
    int32_t* num_sampled_out;      // i32  [n_req]
    int64_t* last_out;             // i64  [n_req]
    float* part_f32;               // scratch [8][132][4]
    uint64_t* bar_u64;             // monotonic 64-bit grid barrier
    float* xpeers[4];              // peer Lamport exchange buffers [2][3][8][4][8]
    int32_t rank;
    int32_t world_size;            // 4
    int32_t T;                     // <= 8
    int32_t n_req;                 // <= 4
    int32_t n_spec;                // 7
    int32_t local_vocab;           // 32320
    int32_t vocab_start;           // rank * 32320
};

cudaError_t launch_ptx_c1_verify_all(cudaStream_t stream, const PtxC1VerifyArgs& args);

// 4. Live in-memory FP32 LoRA delta merge onto BF16 weight matrix (supports TP4 row/col slices):
//    W_bf16[row, col] += scale * sum_k B_f32[(row_off+row)*R + k] * A_f32[k*I_full + (col_off+col)]
//    Eliminates 70s disk merge, 290 GB shard copies, and FP8 double-quantization error for pure-cxx serving!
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
    float scale);

}  // namespace fpr::pure
