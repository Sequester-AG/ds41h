// cuda_ops_pure.h -- Pure CUDA 13 + cuBLASLt linear algebra and utility kernels.
// ZERO Python, ZERO libtorch, ZERO Triton.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace fpr::pure {

// Per-device cuBLASLt handle + pre-allocated 32 MiB workspace (zero malloc in hot path).
class CublasLtPure {
public:
    CublasLtPure() = default;
    ~CublasLtPure();

    CublasLtPure(const CublasLtPure&) = delete;
    CublasLtPure& operator=(const CublasLtPure&) = delete;

    // Initialize handle & workspace on `device`.
    bool init(int device, size_t workspace_bytes = 32ULL * 1024 * 1024);

    // Row-major BF16 GEMM: D[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * D[M, N]
    // (ldA >= K, ldB >= K, ldD >= N; all in elements).
    bool gemm_bf16_tn(cudaStream_t stream,
                      int64_t M, int64_t N, int64_t K,
                      const void* A, int64_t ldA,
                      const void* B, int64_t ldB,
                      void* D, int64_t ldD,
                      float alpha = 1.0f, float beta = 0.0f) const;

    // Row-major BF16 GEMM producing FP32 output (e.g. LM head logits):
    // D_f32[M, N] = A_bf16[M, K] @ B_bf16[N, K]^T
    bool gemm_bf16_tn_f32out(cudaStream_t stream,
                             int64_t M, int64_t N, int64_t K,
                             const void* A_bf16, int64_t ldA,
                             const void* B_bf16, int64_t ldB,
                             float* D_f32, int64_t ldD,
                             float alpha = 1.0f, float beta = 0.0f) const;

    // Batched row-major BF16 GEMM (TN): for g in [0, G):
    // D[g, M, N] = A[g, M, K] @ B[g, N, K]^T
    bool gemm_bf16_tn_batched(cudaStream_t stream,
                              int64_t G, int64_t M, int64_t N, int64_t K,
                              const void* A, int64_t strideA, int64_t ldA,
                              const void* B, int64_t strideB, int64_t ldB,
                              void* D, int64_t strideD, int64_t ldD,
                              float alpha = 1.0f, float beta = 0.0f) const;

    // Batched row-major BF16 GEMM (NN): for g in [0, G):
    // D[g, M, N] = A[g, M, K] @ B[g, K, N]  (used for wo_aT [8, 4096, 1024])
    bool gemm_bf16_nn_batched(cudaStream_t stream,
                              int64_t G, int64_t M, int64_t N, int64_t K,
                              const void* A, int64_t strideA, int64_t ldA,
                              const void* B, int64_t strideB, int64_t ldB,
                              void* D, int64_t strideD, int64_t ldD,
                              float alpha = 1.0f, float beta = 0.0f) const;

private:
    int device_ = -1;
    void* handle_ = nullptr;  // cublasLtHandle_t
    void* workspace_ = nullptr;
    size_t workspace_bytes_ = 0;
};

// -----------------------------------------------------------------------------
// Pure CUDA utility kernels (all stream-ordered, zero host sync, zero malloc)
// -----------------------------------------------------------------------------

// Embed lookup + replicate into mHC 4-stream tensor rs[T, 4, D] (or single stream if hc_mult == 1).
// token_ids: int32[T], embed_table: bf16[vocab_size, D], out: bf16[T, hc_mult, D].
cudaError_t launch_embed_lookup_bf16(cudaStream_t stream,
                                     const int32_t* token_ids,
                                     const void* embed_table_bf16,
                                     void* out_bf16,
                                     int32_t T, int32_t D, int32_t hc_mult,
                                     int32_t vocab_size);

// Scatter vision embeddings into mHC tensor rs[T, hc_mult, D]:
// For each i in [0, n_mm): rs[dst_rows[i], 0..hc_mult-1, :] = mm_embeds[i, :]
cudaError_t launch_scatter_mm_bf16(cudaStream_t stream,
                                   const int32_t* dst_rows,
                                   const void* mm_embeds_bf16,
                                   void* rs_bf16,
                                   int32_t n_mm, int32_t D, int32_t hc_mult);

// Standard RMSNorm: out[t, d] = bf16(x[t, d] * rsqrt(mean(x^2) + eps) * w[d])
cudaError_t launch_rmsnorm_bf16(cudaStream_t stream,
                                const void* x_bf16,
                                const void* w_bf16,
                                void* out_bf16,
                                int32_t T, int32_t D, float eps);

// Per-token 1x128 FP8 E4M3 activation quantization matching DeepGEMM's MN-major TMA scale layout:
// x: bf16[M, K] (K % 128 == 0)
// xq: fp8_e4m3[M, K] row-major
// xs: fp32[K/128, sfa_stride] MN-major (xs[gb * sfa_stride + m] = scale for row m, group gb)
cudaError_t launch_fp8_act_quant_128(cudaStream_t stream,
                                     const void* x_bf16,
                                     void* xq_fp8,
                                     float* xs_f32,
                                     int32_t M, int32_t K, int32_t sfa_stride);

// Apply xgrammar bitmask to FP32 logits in-place:
// For each row r in [0, T), vocab v in [0, V): if ((bitmask[r * words + (v >> 5)] >> (v & 31)) & 1) == 0 -> logits[r, v] = -inf
cudaError_t launch_apply_bitmask_f32(cudaStream_t stream,
                                     float* logits_f32,
                                     const int32_t* bitmask_i32,
                                     int32_t T, int32_t V, int32_t words);

// Row-wise argmax of FP32 logits [T, V] -> out_ids [T] int32
cudaError_t launch_argmax_f32(cudaStream_t stream,
                              const float* logits_f32,
                              int32_t* out_ids,
                              int32_t T, int32_t V);

// Indexed row gather: out[i, :] = src[indices[i], :] for i in [0, n)
cudaError_t launch_gather_rows_bf16(cudaStream_t stream,
                                    const void* src_bf16,
                                    const int32_t* indices,
                                    void* out_bf16,
                                    int32_t n, int32_t D);

// Elementwise BF16 add: out[i] = a[i] + b[i]
cudaError_t launch_add_bf16(cudaStream_t stream,
                            const void* a_bf16,
                            const void* b_bf16,
                            void* out_bf16,
                            int64_t n);

// SwiGLU activation with optional clamp: out[r, d] = silu(clamp(gate, limit)) * clamp(up, limit)
cudaError_t launch_swiglu_bf16(cudaStream_t stream,
                               const void* gate_up_bf16,
                               void* out_bf16,
                               int32_t T, int32_t inter_dim, float limit);

// MoE router top-6 epilogue (exact match to moe_raw.cu k_router_top):
// scores = sqrt(softplus(logits)), top-6 of (scores + bias), weights = scores[sel] / (sum + 1e-20) * route_scale
// Writes 64-byte routing rows (ids[6] int32, wts[6] f32, ptok int32, pad[3]) for comm.ag_push2 + moe_v4r.route2r.
cudaError_t launch_router_top6(cudaStream_t stream,
                               const float* logits_f32,
                               const float* bias_f32,
                               uint8_t* route_rows_u8,
                               int32_t T, float route_scale,
                               const int32_t* ptok_in = nullptr,
                               const uint8_t* valid_mask = nullptr);

// Initialize layer-0 mHC per-row buffers: post=[1,0,0,0], comb=I_4, pre=[0.25,0.25,0.25,0.25] (or uniform).
cudaError_t launch_mhc_init_mix(cudaStream_t stream,
                                float* post_f32,
                                float* comb_f32,
                                float* pre_f32,
                                int32_t R);

// Pure CPU permutation matching mhcf.cu prep_f(): converts fa_raw[24, 20480] -> fnf[160, 16, 3, 32, 2]
void prep_mhc_fnf_cpu(const float* fa_raw_24x20480, float* fnf_out);

// Row-wise FP32 max-value + local argmax (for TP4 distributed greedy argmax across 4 ranks).
cudaError_t launch_argmax_val_f32(cudaStream_t stream,
                                  const float* logits_f32,
                                  int32_t* out_ids,
                                  float* out_vals,
                                  int32_t T, int32_t V_shard, int32_t vocab_offset);

// Build plain RoPE cos_sin table [max_pos, 64] (theta=10000, dim=64) for ratio-0 layers (L0, L1).
cudaError_t launch_build_cos_sin_c0(cudaStream_t stream,
                                    float* cos_sin_f32,
                                    int32_t max_pos);

// Pure CUDA port of vLLM fused_save_compress_norm (CR1 and CR2 with ring buffer).
// kv_score_f32: [T, 512 * ratio] fp32; state_ring_f32: [slots, state_block, 1024] fp32 (CR2 only);
// state_slots: [T] int64 (ring_slot * state_block + pos % state_block for CR2, or main_slot for CR1; -1 = skip);
// qsl: [num_reqs + 1] int32; tok_to_req: [T] int32; comp_norm_bf16: [512] bf16; latent_bf16: [T, 512] bf16 out.
cudaError_t launch_compress_norm(cudaStream_t stream,
                                 const float* kv_score_f32,
                                 const int64_t* positions,
                                 float* state_ring_f32,
                                 const int64_t* state_slots,
                                 const int32_t* qsl,
                                 const int32_t* tok_to_req,
                                 const void* comp_norm_bf16,
                                 void* latent_bf16,
                                 int32_t num_tokens,
                                 int32_t num_reqs,
                                 int32_t state_block,
                                 int32_t compress_ratio,
                                 float eps);

// Pure CUDA port of vLLM _rope_quant_insert_kernel (584-B V4 paged compressed KV record):
// 448 FP8 E4M3 NoPE + 64 BF16 GPT-J RoPE at (pos / ratio) * ratio + 7 UE8M0 scales + 1 zero pad.
cudaError_t launch_rope_quant_insert_v4(cudaStream_t stream,
                                        const void* latent_bf16,
                                        const int64_t* positions,
                                        const float* cos_sin_f32,
                                        uint8_t* kv_cache_u8,
                                        const int64_t* cache_slots,
                                        int32_t num_tokens,
                                        int64_t cache_stride_bytes,
                                        int32_t cache_block,
                                        int32_t compress_ratio);

// Pure CUDA port of vLLM _indexer_k_norm_rope_quant_store_kernel (132-B FP8 index key):
// RMSNorm(128) -> bf16 -> GPT-J RoPE on [64..127] at (pos / ratio) * ratio -> bf16 -> per-token FP8 + FP32 scale.
cudaError_t launch_indexer_k_norm_rope_store(cudaStream_t stream,
                                             const void* k_pre_bf16,
                                             const int64_t* positions,
                                             const float* cos_sin_f32,
                                             const void* k_norm_bf16,
                                             uint8_t* k_cache_u8,
                                             const int64_t* cache_slots,
                                             int32_t num_tokens,
                                             int64_t cache_stride_bytes,
                                             int32_t cache_block,
                                             int32_t compress_ratio,
                                             float eps);

// Pure CUDA port of vLLM FusedIndexerQRopeQuantTritonKernel (32 heads x 128 dims):
// GPT-J RoPE on [64..127] -> bf16 -> per-head power-of-2 FP8 scale -> FP8 Q + folded FP32 weights_out.
cudaError_t launch_indexer_q_rope_quant(cudaStream_t stream,
                                        const int64_t* positions,
                                        const void* q_bf16,
                                        const float* cos_sin_f32,
                                        const void* weights_bf16,
                                        void* q_fp8,
                                        float* weights_out_f32,
                                        int32_t num_tokens,
                                        float softmax_scale,
                                        float head_scale);

// Convert request-local compressed indices [R, topk] (or dense 0..comp_len-1 if local_topk==nullptr)
// into global FlashMLA slot indices via block_table[seq_of_row[r], idx / rpp] * rpp + (idx % rpp).
cudaError_t launch_local_to_global_topk(cudaStream_t stream,
                                        const int32_t* local_topk,
                                        const int32_t* block_table,
                                        int32_t ld_bt,
                                        const int32_t* seq_of_row,
                                        const int32_t* comp_len,
                                        int32_t* global_out,
                                        int32_t* topk_len_out,
                                        int32_t R,
                                        int32_t topk,
                                        int32_t rpp);

// Streaming 4-pass radix exact top-512 fallback for arbitrarily long rows (>262,144 positions, up to 655K+).
cudaError_t launch_radix_topk_512_long(cudaStream_t stream,
                                       const float* logits,
                                       int64_t ld_logits,
                                       const int32_t* lens,
                                       int32_t* out_topk,
                                       int32_t rows);

}  // namespace fpr::pure
