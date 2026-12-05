// flashmla_pure.h -- 100% Pure C-ABI wrapper around FlashMLA SM90a + SMXX CUDA kernels.
// ZERO Python, ZERO libtorch, ZERO dynamic GPU allocation on the hot path.
#pragma once

#include <stdint.h>
#include "../engine/mixed_cxx/fpr_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

// KV cache formats (matches FlashMLA ModelType enum)
enum {
    FPR_FMLA_FMT_V32 = 0,  // d_qk=576, 656 B/tok (V3.2 FP8)
    FPR_FMLA_FMT_V4  = 1,  // d_qk=512, 528 B/tok (DeepSeek-V4 / V4.1 on SM90)
};

// DecodingSchedMeta is 32 bytes (8 x int32) in FlashMLA params.h
#define FPR_FMLA_SCHED_META_INTS 8

typedef struct {
    FprCall call;
    int32_t batch_size;
    int32_t s_q;
    int32_t h_q;               // 64 or 128
    int32_t topk;
    int32_t extra_topk;        // 0 if no extra KV cache
    int32_t num_sms;           // e.g. 132 on H200
    const int32_t* topk_length;       // [batch_size] or nullptr
    const int32_t* extra_topk_length; // [batch_size] or nullptr
    int32_t* tile_scheduler_metadata; // [num_sm_parts, 8] int32 device buffer
    int32_t* num_splits;              // [batch_size + 1] int32 device buffer
} FprFlashMlaSchedMetaArgs;

typedef struct {
    FprCall call;
    int32_t b;
    int32_t s_q;
    int32_t h_q;               // 64 or 128
    int32_t d_qk;              // 512 (V4/V4.1) or 576 (V3.2)
    int32_t d_v;               // 512
    int32_t kv_format;         // FPR_FMLA_FMT_V4 or FPR_FMLA_FMT_V32
    int32_t num_blocks;
    int32_t page_block_size;   // 64
    int32_t topk;
    int32_t num_sms;           // 132 on H200
    float sm_scale;

    // Input tensors (device pointers)
    const void* q;             // bf16 [b, s_q, h_q, d_qk]
    const void* kv;            // uint8/fp8 [num_blocks, page_block_size, 1, kv_bytes_per_tok]
    const int32_t* indices;    // int32 [b, s_q, topk]
    const int32_t* topk_length;// int32 [b] or nullptr
    const float* attn_sink;    // fp32 [h_q] or nullptr

    // Optional extra KV cache (e.g. compressed KV alongside SWA KV)
    int32_t extra_num_blocks;
    int32_t extra_page_block_size;
    int32_t extra_topk;
    const void* extra_kv;
    const int32_t* extra_indices;
    const int32_t* extra_topk_length;

    // Strides (in elements; kv strides in bytes)
    int32_t stride_q_b;
    int32_t stride_q_s_q;
    int32_t stride_q_h_q;
    int32_t stride_kv_block;
    int32_t stride_kv_row;
    int32_t stride_indices_b;
    int32_t stride_indices_s_q;
    int32_t stride_extra_kv_block;
    int32_t stride_extra_kv_row;
    int32_t stride_extra_indices_b;
    int32_t stride_extra_indices_s_q;

    // Output tensors (caller-owned device buffers)
    void* out;                 // bf16 [b, s_q, h_q, d_v]
    int32_t stride_o_b;
    int32_t stride_o_s_q;
    int32_t stride_o_h_q;
    float* lse;                // fp32 [b, s_q, h_q] contiguous

    // Pre-allocated split-KV metadata & scratch buffers (caller-owned, zero malloc!)
    // If compute_sched_meta != 0, tile_scheduler_metadata & num_splits are filled first.
    int32_t compute_sched_meta;
    int32_t num_sm_parts;      // max(num_sms / s_q / (h_q / 64), 1)
    int32_t* tile_scheduler_metadata; // [num_sm_parts, 8] int32
    int32_t* num_splits;              // [b + 1] int32
    float* lse_accum;                 // [b + num_sm_parts, s_q, h_q] fp32
    float* o_accum;                   // [b + num_sm_parts, s_q, h_q, d_v] fp32
} FprFlashMlaSparseDecodeArgs;

typedef struct {
    FprCall call;
    int32_t s_q;
    int32_t s_kv;
    int32_t h_q;               // 8, 16, 32, 64, or 128
    int32_t h_kv;              // 1
    int32_t d_qk;              // 512 or 576
    int32_t d_v;               // 512
    int32_t topk;
    int32_t num_sms;           // 132
    float sm_scale;

    const void* q;             // bf16 [s_q, h_q, d_qk]
    const void* kv;            // bf16 [s_kv, h_kv, d_qk]
    const int32_t* indices;    // int32 [s_q, h_kv, topk]
    const float* attn_sink;    // fp32 [h_q] or nullptr
    const int32_t* topk_length;// int32 [s_q] or nullptr

    int32_t stride_q_s_q;
    int32_t stride_q_h_q;
    int32_t stride_kv_s_kv;
    int32_t stride_kv_h_kv;
    int32_t stride_indices_s_q;
    int32_t stride_indices_h_kv;

    // Caller-owned outputs (zero malloc!)
    void* out;                 // bf16 [s_q, h_q, d_v]
    int32_t stride_o_s_q;
    int32_t stride_o_h_q;
    float* max_logits;         // fp32 [s_q, h_q] contiguous
    float* lse;                // fp32 [s_q, h_q] contiguous
} FprFlashMlaSparsePrefillArgs;

// Helper to compute exact split-KV num_sm_parts on SM90a
static inline int32_t fpr_flashmla_sm90_num_sm_parts(int32_t num_sms, int32_t s_q, int32_t h_q) {
    int32_t denom = s_q * (h_q / 64);
    if (denom < 1) denom = 1;
    int32_t parts = num_sms / denom;
    return parts > 1 ? parts : 1;
}

const FprExtTable* fpr_flashmla_table(void);

#ifdef __cplusplus
}
#endif
