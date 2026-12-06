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

    // FP8 E4M3 rowwise-scaled TN GEMM: D_bf16[M, N] = (A_fp8[M, K] * A_scale[M]) @ (B_fp8[N, K] * B_scale[N])^T
    bool gemm_fp8_rowwise_tn(cudaStream_t stream,
                             int64_t M, int64_t N, int64_t K,
                             const void* A_fp8, int64_t ldA, const float* A_scale,
                             const void* B_fp8, int64_t ldB, const float* B_scale,
                             void* D_bf16, int64_t ldD) const;

private:
    int device_ = -1;
    void* handle_ = nullptr;  // cublasLtHandle_t
    void* workspace_ = nullptr;
    size_t workspace_bytes_ = 0;
    mutable void* plan_cache_ = nullptr;  // per-device cached descriptors + algo heuristics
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

// GPU-side expansion of compact per-sequence decode metadata into per-row arrays:
// Eliminates 65K-iter CPU loop and ~420 KB/step pageable H2D for win_indices + bt_row + comp_len + ring_slot.
cudaError_t launch_expand_decode_meta(cudaStream_t stream,
                                      int32_t R_b, int32_t S_b, int32_t S_cur, int32_t rps,
                                      int32_t ld_bt, int32_t need_bt_row,
                                      const int64_t* pos_d,
                                      const int64_t* comp_slot_cr1_d,
                                      const int32_t* bt_d,
                                      const int64_t* win_base_seq_d,
                                      const int32_t* win_pages_seq_d,
                                      const int32_t* ring_slot_seq_d,
                                      const int32_t* row0_seq_d,
                                      int32_t* seq_of_row_d,
                                      int32_t* qsl_d,
                                      int32_t* bt_row_d,
                                      int64_t* comp_slot_cr2_d,
                                      int64_t* ring_slot_d,
                                      int32_t* comp_len_cr1_d,
                                      int32_t* comp_len_cr2_d,
                                      int32_t* idx_nb_lens_d,
                                      int32_t* win_indices_d,
                                      int32_t* win_len_d);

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

// Per-128x128 block FP8 E4M3 weight quantization for DeepGemmPure:
// W_bf16[N, K] -> W_fp8[N, K] + SFB_f32[N/128, K/128] (row-major).
cudaError_t launch_fp8_weight_quant_128x128(cudaStream_t stream,
                                            const void* w_bf16,
                                            void* w_fp8,
                                            float* sfb_f32,
                                            int32_t N, int32_t K);

// Variable-length NVLink P2P All-Gather push + wait (zero padding rows, zero host sync!).
// Rank `rank` pushes its `n_rows` rows of `src_x` ([n_rows, 5120] bf16) and `src_rt` ([n_rows, 64] u8)
// into every peer j's ag_x[off_r .. off_r + n_rows) and ag_rt[off_r .. off_r + n_rows), bumps peer flags,
// and waits until all W ranks have signaled this rank's flag.
cudaError_t launch_varlen_ag_push2_wait(cudaStream_t stream,
                                        int32_t rank, int32_t world_size,
                                        int32_t n_rows, int32_t dst_row_off,
                                        const void* src_x, const void* src_rt,
                                        void* const peer_ag_x[4],
                                        void* const peer_ag_rt[4],
                                        uint32_t* const peer_flags[4],
                                        uint32_t* my_epoch,
                                        uint32_t* my_ticket);

// Variable-length NVLink P2P Reduce-Scatter push + sum (zero padding rows, zero host sync!).
// Rank `rank` pushes slice [row_off[j] .. row_off[j] + row_cnt[j]) of `part` ([T_total, 5120] bf16)
// into peer j's rs_recv[rank, 0 .. row_cnt[j]), signals peer j, then sums this rank's W receive slots
// into `out_y` ([row_cnt[rank], 5120] bf16) if row_cnt[rank] > 0.
cudaError_t launch_varlen_rs_push_sum(cudaStream_t stream,
                                      int32_t rank, int32_t world_size,
                                      const int32_t row_off[4], const int32_t row_cnt[4],
                                      const void* part,
                                      void* const peer_rs_recv[4],
                                      int32_t recv_slot_rows,
                                      uint32_t* const peer_flags[4],
                                      uint32_t* my_epoch,
                                      void* out_y);

// Generic row gather by byte stride: dst[i] = src[indices[i]] for i in [0, n_rows).
cudaError_t launch_gather_rows_bytes(cudaStream_t stream,
                                     const void* src,
                                     const int32_t* indices,
                                     void* dst,
                                     int32_t n_rows,
                                     int64_t row_bytes);

// Per-128x128 FP8 E4M3 weight quantization with optional K zero-padding (e.g. sw2 [5120, 576] -> [5120, 640]).
cudaError_t launch_fp8_weight_quant_pad_k(cudaStream_t stream,
                                          const void* w_bf16,
                                          void* w_fp8,
                                          float* sfb_f32,
                                          int32_t N, int32_t K_in, int32_t K_pad);

// Transpose + per-128x128 FP8 quantization for wo_a: wo_aT[G, K, N] bf16 -> wo_a[G, N, K] fp8 + sfb[G, N/128, K/128] f32.
cudaError_t launch_transpose_quant_wo_a(cudaStream_t stream,
                                        const void* wo_aT_bf16,
                                        void* wo_a_fp8,
                                        float* sfb_f32,
                                        int32_t G, int32_t K, int32_t N);

// Transpose + per-1x128 FP8 activation quantization for batched wo_a:
// x[M, G, K] bf16 -> xq[G, M, K] fp8 + xs[G * (K/128), sfa_stride] f32 MN-major.
cudaError_t launch_fp8_act_quant_128_bghk(cudaStream_t stream,
                                          const void* x_bf16,
                                          void* xq_fp8,
                                          float* xs_f32,
                                          int32_t M, int32_t G, int32_t K,
                                          int32_t sfa_stride);

// Zero-pad rows of BF16 matrix [M, K_in] -> [M, K_pad] (for DeepGEMM K%128 alignment on sw2).
cudaError_t launch_pad_bf16_k(cudaStream_t stream,
                              const void* src_bf16,
                              void* dst_bf16,
                              int32_t M, int32_t K_in, int32_t K_pad);

// Build combined [nq, topk_stride] indices + clen[nq] for FlashMLA sparse_prefill
// over gathered [0 .. N_comp) compressed KV + [N_comp .. N_comp + W) window KV.
cudaError_t launch_build_pf_indices(cudaStream_t stream,
                                    const int32_t* local_topk,
                                    const int32_t* comp_len,
                                    const int64_t* pos,
                                    int64_t seq_win_start,
                                    int32_t N_comp,
                                    int32_t topk_stride,
                                    int32_t* pf_indices,
                                    int32_t* pf_clen,
                                    int32_t nq,
                                    bool has_comp);

// Quantize BF16 weight [N, K] (or wo_aT [8, 4096, 1024] when wo_a_transpose=true) into
// w8a16.cu packed format [K/128, N/256, 32896] u8 with per-32x32 UE8M0 scales in [16..134].
cudaError_t launch_quant_pack_w8a16(cudaStream_t stream,
                                    const void* w_bf16,
                                    uint8_t* packed_u8,
                                    int32_t N, int32_t K,
                                    bool wo_a_transpose = false);

// DSpark aux capture: mean over 4 HC streams in FP32 -> BF16 into aux_dst[r, slot*5120 .. (slot+1)*5120].
cudaError_t launch_aux_mean_slot(cudaStream_t stream,
                                 const void* cur_rs_bf16,
                                 void* aux_dst_bf16,
                                 int32_t R, int32_t slot);

// DSpark 128-expert top-3 router -> 64-B routing row (6 int32 ids padded with -1, 6 fp32 wts padded with 0).
cudaError_t launch_router_top3_128(cudaStream_t stream,
                                   const float* logits_f32,
                                   const float* bias_f32,
                                   uint8_t* route_row_u8,
                                   int32_t R,
                                   float route_scale,
                                   const uint8_t* valid_u8 = nullptr);

// Index-select BF16 rows by int64 indices: out[i, d] = table[idx[i], d] (for Markov head embed lookup).
cudaError_t launch_gather_bf16_rows_i64(cudaStream_t stream,
                                        const void* table_bf16,
                                        const int64_t* idx_i64,
                                        void* out_bf16,
                                        int32_t N, int32_t D, int32_t vocab);

// Convert BF16 [n] -> FP32 [n] (for mtp.2.norm.weight at init).
cudaError_t launch_bf16_to_f32(cudaStream_t stream, const void* src_bf16, float* dst_f32, int32_t n);

// Copy column slice [R, K_out] from [R, K_in] starting at col0 (for DSpark sh_w2 TP4 shard at init).
cudaError_t launch_slice_bf16_cols(cudaStream_t stream,
                                   const void* src_bf16, void* dst_bf16,
                                   int32_t R, int32_t K_in, int32_t col0, int32_t K_out);

// General NVLink P2P All-Gather of `bytes_per_rank` bytes (16-B multiple) from rank `r`'s `src`
// into `peer_dst[p] + r * bytes_per_rank` for all `p in 0..W-1`, followed by flag wait.
// 100% GPU-side, zero host sync, CUDA-graph capturable!
cudaError_t launch_p2p_allgather_bytes(cudaStream_t stream,
                                       int32_t rank, int32_t world_size,
                                       const void* src,
                                       void* const peer_dst[4],
                                       uint32_t* const peer_flags[4],
                                       uint32_t* my_epoch,
                                       size_t bytes_per_rank);

// Fused inv_rope (dims 448..511 per 512-dim head) + vectorized transpose + per-1x128 FP8 quant for wo_a:
// o[M, G=8, K=4096] bf16 -> xq[G, M, K] fp8 + xs[G * (K/128), sfa_stride] f32 MN-major (ZERO writeback to o!).
cudaError_t launch_inv_rope_fp8_quant_128_bghk(cudaStream_t stream,
                                               const void* o_bf16,
                                               const int64_t* pos,
                                               const float* cos_sin,
                                               void* xq_fp8,
                                               float* xs_f32,
                                               int32_t M, int32_t G, int32_t K,
                                               int32_t sfa_stride);

// Fill a device buffer with a constant uint16 pattern (e.g. 0x8000 = -0.0 bf16 for Lamport RS slots).
cudaError_t launch_fill_u16(cudaStream_t stream, void* dst, size_t count_u16, uint16_t val);

}  // namespace fpr::pure
