#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace fpr::pure {

constexpr int kSamplerWsV = 4;
constexpr int kSamplerWsD = 8;

// Pure-CUDA replacements for all hot verification & drafting Triton kernels in
// fpr/kernels/head/sampler.py (v3 row-loop path: 1 CTA/row, zero atomics,
// CUDA-graph capturable, bit-exact RNG & tie-breaking).

void sampler_verify_stats_bf16(
    float* out_stats,           // [T, 4] fp32
    const void* logits_bf16,    // [T, local_vocab] bf16
    int64_t logits_stride,
    const int64_t* draft_tok,   // [T] int64
    int T,
    const int32_t* row_req,     // [T] int32
    const float* temp,          // [max_reqs] fp32
    const int32_t* bitmask,     // nullable [T, bm_stride] int32
    int64_t bm_stride,
    int local_vocab,
    int vocab_start,
    cudaStream_t stream);

void sampler_verify_mass_bf16(
    float* out_resid,           // [T, 4] fp32 (word 0 = mass)
    const float* g1,            // [TP, T, 4] fp32
    const void* logits_bf16,    // [T, local_vocab] bf16
    int64_t logits_stride,
    const void* cache_bf16,     // [max_reqs, n_spec, local_vocab] bf16
    int64_t cache_stride_0,
    int64_t cache_stride_1,
    const float* vp_logit,      // [max_reqs + 1, n_spec] fp32
    const float* vp_lse,        // [max_reqs + 1, n_spec] fp32
    int64_t vp_stride,
    const int64_t* draft_tok,   // [T] int64
    int T,
    const int32_t* row_req,     // [T] int32
    const int32_t* row_local,   // [T] int32
    const float* temp,          // [max_reqs] fp32
    const int32_t* bitmask,     // nullable [T, bm_stride] int32
    int64_t bm_stride,
    int local_vocab,
    int vocab_start,
    int n_spec,
    int TP,
    cudaStream_t stream);

void sampler_verify_decide(
    int64_t* sampled,           // [num_reqs, sampled_stride] int64
    int64_t sampled_stride,
    int32_t* num_sampled,       // [num_reqs] int32
    int32_t* tau,               // [num_reqs] int32
    const float* g1,            // [TP, T, 4] fp32
    const float* g2,            // [TP, T, 4] fp32
    const float* vp_logit,      // [max_reqs + 1, n_spec] fp32
    const float* vp_lse,        // [max_reqs + 1, n_spec] fp32
    int64_t vp_stride,
    const int64_t* draft_tok,   // [T] int64
    int T,
    const int32_t* cs,          // [num_reqs] int32
    const int32_t* ce,          // [num_reqs] int32
    const int32_t* req_idx,     // [num_reqs] int32
    const int64_t* pos,         // [T] int64
    const float* temp,          // [max_reqs] fp32
    const int64_t* seeds,       // [max_reqs] int64
    int num_reqs,
    int TP,
    cudaStream_t stream);

void sampler_verify_resample_bf16(
    float* out3,                // [num_reqs, 4] fp32 (word 1 = max val, word 2 = global tok)
    const int32_t* tau,         // [num_reqs] int32
    const float* g1,            // [TP, T, 4] fp32
    const void* logits_bf16,    // [T, local_vocab] bf16
    int64_t logits_stride,
    const void* cache_bf16,     // [max_reqs, n_spec, local_vocab] bf16
    int64_t cache_stride_0,
    int64_t cache_stride_1,
    const float* vp_logit,      // [max_reqs + 1, n_spec] fp32
    const float* vp_lse,        // [max_reqs + 1, n_spec] fp32
    int64_t vp_stride,
    const int64_t* draft_tok,   // [T] int64
    int T,
    const int32_t* row_req,     // [T] int32
    const int32_t* row_local,   // [T] int32
    const int64_t* pos,         // [T] int64
    const float* temp,          // [max_reqs] fp32
    const int64_t* seeds,       // [max_reqs] int64
    const int32_t* bitmask,     // nullable [T, bm_stride] int32
    int64_t bm_stride,
    int num_reqs,
    int local_vocab,
    int vocab_start,
    int TP,
    cudaStream_t stream);

void sampler_verify_finish(
    int64_t* sampled,           // [num_reqs, sampled_stride] int64
    int64_t sampled_stride,
    const int32_t* num_sampled, // [num_reqs] int32
    int64_t* last_tok,          // [num_reqs] int64
    const float* g3,            // [TP, num_reqs, 4] fp32
    int num_reqs,
    const int32_t* req_idx,     // [num_reqs] int32
    const float* temp,          // [max_reqs] fp32
    int TP,
    cudaStream_t stream);

void sampler_draft_noise(
    float* noise,               // [n_spec, n_reqs, local_vocab] fp32
    int64_t noise_stride_slot,
    int64_t noise_stride_row,
    const int32_t* idx,         // [n_reqs, n_spec] int32
    int64_t idx_stride_row,
    int64_t idx_stride_col,
    const int64_t* sample_pos,  // [n_reqs, n_spec] int64
    int64_t pos_stride_row,
    int64_t pos_stride_col,
    const int64_t* seeds,       // [max_reqs] int64
    const float* temp,          // [max_reqs] fp32
    int n_reqs,
    int n_spec,
    int local_vocab,
    int vocab_start,
    cudaStream_t stream);

void sampler_draft3_local_bf16(
    float* d_out,               // [rows, 8] fp32
    const void* base_bf16,      // [rows, local_vocab] bf16
    int64_t base_stride,
    const void* bias_bf16,      // [rows, local_vocab] bf16
    int64_t bias_stride,
    const float* noise,         // [rows, local_vocab] fp32
    int64_t noise_stride,
    void* cache_bf16,           // [max_reqs, n_spec, local_vocab] bf16
    int64_t cache_stride_0,
    int64_t cache_stride_1,
    int col,
    const int32_t* idx,         // [rows] strided int32
    int64_t idx_stride,
    const float* temp,          // [max_reqs] fp32
    int rows,
    int local_vocab,
    int vocab_start,
    cudaStream_t stream);

// Single-pass vectorized draft3_local with in-register Murmur3 Gumbel noise (eliminates 232 MB noise buffer!).
void sampler_draft3_local_fused_bf16(
    float* d_out,               // [rows, 8] fp32
    const void* base_bf16,      // [rows, local_vocab] bf16
    int64_t base_stride,
    const void* bias_bf16,      // [rows, local_vocab] bf16
    int64_t bias_stride,
    void* cache_bf16,           // [max_reqs, n_spec, local_vocab] bf16
    int64_t cache_stride_0,
    int64_t cache_stride_1,
    int col,
    const int32_t* idx,         // [rows] strided int32
    int64_t idx_stride,
    const int64_t* sample_pos,  // [rows] strided int64 (pos - 1 used for draft noise)
    int64_t pos_stride,
    const int64_t* seeds,       // [max_reqs] int64
    const float* temp,          // [max_reqs] fp32
    int rows,
    int local_vocab,
    int vocab_start,
    cudaStream_t stream);

void sampler_draft_combine_bf16(
    const float* gathered,      // [TP, rows, 8] fp32
    int rows,
    int64_t* draft_tokens,      // [rows, tokens_stride] int64
    int64_t tokens_stride,
    int col,
    void* emb_out_bf16,         // [rows, emb_stride] bf16
    int64_t emb_stride,
    const void* w1_bf16,        // [V, rank] bf16
    const int32_t* idx,         // [rows] strided int32
    int64_t idx_stride,
    float* token_logit,         // [max_reqs + 1, vp_stride] fp32
    float* lse,                 // [max_reqs + 1, vp_stride] fp32
    int64_t vp_stride,
    int sink_slot,
    int TP,
    int rank,
    cudaStream_t stream);

}  // namespace fpr::pure

extern "C" {

void fpr_sampler_verify_stats_bf16(
    float* out_stats, const void* logits_bf16, int64_t logits_stride,
    const int64_t* draft_tok, int T, const int32_t* row_req, const float* temp,
    const int32_t* bitmask, int64_t bm_stride, int local_vocab, int vocab_start,
    void* cuda_stream);

void fpr_sampler_verify_mass_bf16(
    float* out_resid, const float* g1, const void* logits_bf16, int64_t logits_stride,
    const void* cache_bf16, int64_t cache_stride_0, int64_t cache_stride_1,
    const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int T, const int32_t* row_req, const int32_t* row_local,
    const float* temp, const int32_t* bitmask, int64_t bm_stride,
    int local_vocab, int vocab_start, int n_spec, int TP, void* cuda_stream);

void fpr_sampler_verify_decide(
    int64_t* sampled, int64_t sampled_stride, int32_t* num_sampled, int32_t* tau,
    const float* g1, const float* g2, const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int T, const int32_t* cs, const int32_t* ce,
    const int32_t* req_idx, const int64_t* pos, const float* temp, const int64_t* seeds,
    int num_reqs, int TP, void* cuda_stream);

void fpr_sampler_verify_resample_bf16(
    float* out3, const int32_t* tau, const float* g1,
    const void* logits_bf16, int64_t logits_stride,
    const void* cache_bf16, int64_t cache_stride_0, int64_t cache_stride_1,
    const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int T, const int32_t* row_req, const int32_t* row_local,
    const int64_t* pos, const float* temp, const int64_t* seeds,
    const int32_t* bitmask, int64_t bm_stride,
    int num_reqs, int local_vocab, int vocab_start, int TP, void* cuda_stream);

void fpr_sampler_verify_finish(
    int64_t* sampled, int64_t sampled_stride, const int32_t* num_sampled, int64_t* last_tok,
    const float* g3, int num_reqs, const int32_t* req_idx, const float* temp,
    int TP, void* cuda_stream);

void fpr_sampler_draft_noise(
    float* noise, int64_t noise_stride_slot, int64_t noise_stride_row,
    const int32_t* idx, int64_t idx_stride_row, int64_t idx_stride_col,
    const int64_t* sample_pos, int64_t pos_stride_row, int64_t pos_stride_col,
    const int64_t* seeds, const float* temp,
    int n_reqs, int n_spec, int local_vocab, int vocab_start, void* cuda_stream);

void fpr_sampler_draft3_local_bf16(
    float* d_out, const void* base_bf16, int64_t base_stride,
    const void* bias_bf16, int64_t bias_stride,
    const float* noise, int64_t noise_stride,
    void* cache_bf16, int64_t cache_stride_0, int64_t cache_stride_1, int col,
    const int32_t* idx, int64_t idx_stride, const float* temp,
    int rows, int local_vocab, int vocab_start, void* cuda_stream);

void fpr_sampler_draft_combine_bf16(
    const float* gathered, int rows, int64_t* draft_tokens, int64_t tokens_stride, int col,
    void* emb_out_bf16, int64_t emb_stride, const void* w1_bf16,
    const int32_t* idx, int64_t idx_stride,
    float* token_logit, float* lse, int64_t vp_stride,
    int sink_slot, int TP, int rank, void* cuda_stream);

}  // extern "C"
