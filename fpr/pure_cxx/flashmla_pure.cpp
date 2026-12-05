// flashmla_pure.cpp -- 100% Pure C++20 C-ABI dispatcher into FlashMLA SM90a + SMXX CUDA kernels.
// ZERO Python, ZERO libtorch, ZERO runtime allocations.

#define FLASH_MLA_IS_BUILD_ON_CUDA 1

#include "flashmla_pure.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "params.h"
#include "cuda_kernels/legacy/sm90/decode/sparse/splitkv_mla.h"
#include "cuda_kernels/legacy/sm90/prefill/sparse/phase1.h"
#include "cuda_kernels/smxx/decode/combine/combine.h"
#include "cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.h"

static constexpr float kLog2E = 1.44269504088896340736f;

namespace {

int c_sched_meta(const void* p) {
    if (!p) return FPR_E_ARG;
    const auto& a = *static_cast<const FprFlashMlaSchedMetaArgs*>(p);
    if (a.batch_size <= 0 || a.s_q <= 0 || (a.h_q != 64 && a.h_q != 128) ||
        !a.tile_scheduler_metadata || !a.num_splits) {
        return FPR_E_ARG;
    }
    const int num_sms = a.num_sms > 0 ? a.num_sms : 132;
    const int num_sm_parts = fpr_flashmla_sm90_num_sm_parts(num_sms, a.s_q, a.h_q);

    GetDecodeSchedMetaParams mp{};
    mp.b = a.batch_size;
    mp.s_q = a.s_q;
    mp.block_size_topk = 64;
    mp.fixed_overhead_num_blocks = 5;
    mp.num_sm_parts = num_sm_parts;
    mp.topk = a.topk;
    mp.extra_topk = a.extra_topk;
    mp.topk_length = const_cast<int*>(a.topk_length);
    mp.extra_topk_length = const_cast<int*>(a.extra_topk_length);
    mp.seqlens_k_ptr = nullptr;
    mp.tile_scheduler_metadata_ptr = reinterpret_cast<DecodingSchedMeta*>(a.tile_scheduler_metadata);
    mp.num_splits_ptr = a.num_splits;
    mp.stream = a.call.stream;

    smxx::decode::run_get_decoding_sched_meta_kernel(mp);
    return (cudaGetLastError() == cudaSuccess) ? FPR_OK : FPR_E_CUDA;
}

int c_sparse_decode(const void* p) {
    if (!p) return FPR_E_ARG;
    const auto& a = *static_cast<const FprFlashMlaSparseDecodeArgs*>(p);
    if (a.b <= 0 || a.s_q <= 0 || (a.h_q != 64 && a.h_q != 128) ||
        (a.d_qk != 512 && a.d_qk != 576) || a.d_v != 512 ||
        !a.q || !a.kv || !a.indices || !a.out || !a.lse ||
        !a.tile_scheduler_metadata || !a.num_splits || !a.lse_accum || !a.o_accum) {
        return FPR_E_ARG;
    }

    const int num_sms = a.num_sms > 0 ? a.num_sms : 132;
    const int num_sm_parts = a.num_sm_parts > 0
                                 ? a.num_sm_parts
                                 : fpr_flashmla_sm90_num_sm_parts(num_sms, a.s_q, a.h_q);
    const ModelType mt = (a.kv_format == FPR_FMLA_FMT_V32 || a.d_qk == 576)
                             ? ModelType::V32
                             : ModelType::V4;

    if (a.compute_sched_meta) {
        GetDecodeSchedMetaParams mp{};
        mp.b = a.b;
        mp.s_q = a.s_q;
        mp.block_size_topk = 64;
        mp.fixed_overhead_num_blocks = 5;
        mp.num_sm_parts = num_sm_parts;
        mp.topk = a.topk;
        mp.extra_topk = a.extra_topk;
        mp.topk_length = const_cast<int*>(a.topk_length);
        mp.extra_topk_length = const_cast<int*>(a.extra_topk_length);
        mp.seqlens_k_ptr = nullptr;
        mp.tile_scheduler_metadata_ptr = reinterpret_cast<DecodingSchedMeta*>(a.tile_scheduler_metadata);
        mp.num_splits_ptr = a.num_splits;
        mp.stream = a.call.stream;
        smxx::decode::run_get_decoding_sched_meta_kernel(mp);
    }

    SparseAttnDecodeParams params{};
    params.b = a.b;
    params.s_q = a.s_q;
    params.h_q = a.h_q;
    params.h_kv = 1;
    params.d_qk = a.d_qk;
    params.d_v = a.d_v;
    params.sm_scale = a.sm_scale;
    params.sm_scale_div_log2 = a.sm_scale * kLog2E;
    params.num_blocks = a.num_blocks;
    params.page_block_size = a.page_block_size;
    params.topk = a.topk;
    params.model_type = mt;
    params.extra_model_type = mt;

    params.q = const_cast<bf16*>(reinterpret_cast<const bf16*>(a.q));
    params.kv = const_cast<bf16*>(reinterpret_cast<const bf16*>(a.kv));
    params.indices = const_cast<int*>(a.indices);
    params.topk_length = const_cast<int*>(a.topk_length);
    params.attn_sink = const_cast<float*>(a.attn_sink);
    params.lse = a.lse;
    params.out = reinterpret_cast<bf16*>(a.out);

    params.extra_num_blocks = a.extra_num_blocks;
    params.extra_page_block_size = a.extra_page_block_size;
    params.extra_topk = a.extra_topk;
    params.extra_kv = const_cast<bf16*>(reinterpret_cast<const bf16*>(a.extra_kv));
    params.extra_indices = const_cast<int*>(a.extra_indices);
    params.extra_topk_length = const_cast<int*>(a.extra_topk_length);

    params.stride_q_b = a.stride_q_b;
    params.stride_q_s_q = a.stride_q_s_q;
    params.stride_q_h_q = a.stride_q_h_q;
    params.stride_kv_block = a.stride_kv_block;
    params.stride_kv_row = a.stride_kv_row;
    params.stride_indices_b = a.stride_indices_b;
    params.stride_indices_s_q = a.stride_indices_s_q;
    params.stride_lse_b = a.s_q * a.h_q;
    params.stride_lse_s_q = a.h_q;
    params.stride_o_b = a.stride_o_b;
    params.stride_o_s_q = a.stride_o_s_q;
    params.stride_o_h_q = a.stride_o_h_q;

    params.stride_extra_kv_block = a.stride_extra_kv_block;
    params.stride_extra_kv_row = a.stride_extra_kv_row;
    params.stride_extra_indices_b = a.stride_extra_indices_b;
    params.stride_extra_indices_s_q = a.stride_extra_indices_s_q;

    params.num_sm = num_sms;
    params.stream = a.call.stream;
    params.enable_split_kv = true;

    params.tile_scheduler_metadata_ptr = reinterpret_cast<DecodingSchedMeta*>(a.tile_scheduler_metadata);
    params.num_splits_ptr = a.num_splits;
    params.num_sm_parts = num_sm_parts;
    params.lse_accum = a.lse_accum;
    params.o_accum = a.o_accum;
    params.stride_lse_accum_split = a.s_q * a.h_q;
    params.stride_lse_accum_s_q = a.h_q;
    params.stride_o_accum_split = a.s_q * a.h_q * a.d_v;
    params.stride_o_accum_s_q = a.h_q * a.d_v;
    params.stride_o_accum_h_q = a.d_v;

    if (mt == ModelType::V4) {
        if (a.h_q == 64) {
            legacy::sm90::decode::sparse::run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::V4, 64>(params);
        } else {
            legacy::sm90::decode::sparse::run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::V4, 128>(params);
        }
    } else {
        if (a.h_q == 64) {
            legacy::sm90::decode::sparse::run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::V32, 64>(params);
        } else {
            legacy::sm90::decode::sparse::run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::V32, 128>(params);
        }
    }
    smxx::decode::run_flash_mla_combine_kernel(params);
    return (cudaGetLastError() == cudaSuccess) ? FPR_OK : FPR_E_CUDA;
}

int c_sparse_prefill(const void* p) {
    if (!p) return FPR_E_ARG;
    const auto& a = *static_cast<const FprFlashMlaSparsePrefillArgs*>(p);
    if (a.s_q <= 0 || a.s_kv <= 0 || (a.d_qk != 512 && a.d_qk != 576) || a.d_v != 512 ||
        !a.q || !a.kv || !a.indices || !a.out || !a.max_logits || !a.lse) {
        return FPR_E_ARG;
    }

    SparseAttnFwdParams params{};
    params.s_q = a.s_q;
    params.s_kv = a.s_kv;
    params.h_q = a.h_q;
    params.h_kv = a.h_kv > 0 ? a.h_kv : 1;
    params.d_qk = a.d_qk;
    params.d_v = a.d_v;
    params.topk = a.topk;
    params.sm_scale = a.sm_scale;
    params.sm_scale_div_log2 = a.sm_scale * kLog2E;

    params.q = const_cast<bf16*>(reinterpret_cast<const bf16*>(a.q));
    params.kv = const_cast<bf16*>(reinterpret_cast<const bf16*>(a.kv));
    params.indices = const_cast<int*>(a.indices);
    params.attn_sink = const_cast<float*>(a.attn_sink);
    params.topk_length = const_cast<int*>(a.topk_length);

    params.stride_q_s_q = a.stride_q_s_q;
    params.stride_q_h_q = a.stride_q_h_q;
    params.stride_kv_s_kv = a.stride_kv_s_kv;
    params.stride_kv_h_kv = a.stride_kv_h_kv;
    params.stride_indices_s_q = a.stride_indices_s_q;
    params.stride_indices_h_kv = a.stride_indices_h_kv;

    params.out = reinterpret_cast<bf16*>(a.out);
    params.max_logits = a.max_logits;
    params.lse = a.lse;
    params.stride_out_s_q = a.stride_o_s_q;
    params.stride_out_h_q = a.stride_o_h_q;

    params.mode = SparseAttnFwdMode::Prefill;
    params.num_sm = a.num_sms > 0 ? a.num_sms : 132;
    params.stream = a.call.stream;

    const bool has_tl = (a.topk_length != nullptr);
    if (a.d_qk == 512) {
        if (has_tl) {
            legacy::sm90::prefill::sparse_fwd::run_fwd_phase1_kernel<512, true>(params);
        } else {
            legacy::sm90::prefill::sparse_fwd::run_fwd_phase1_kernel<512, false>(params);
        }
    } else {
        if (has_tl) {
            legacy::sm90::prefill::sparse_fwd::run_fwd_phase1_kernel<576, true>(params);
        } else {
            legacy::sm90::prefill::sparse_fwd::run_fwd_phase1_kernel<576, false>(params);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? FPR_OK : FPR_E_CUDA;
}

static const FprFnEntry k_fmla_fns[] = {
    {"flashmla.sched_meta",     c_sched_meta,     nullptr, (int64_t)sizeof(FprFlashMlaSchedMetaArgs)},
    {"flashmla.sparse_decode",  c_sparse_decode,  nullptr, (int64_t)sizeof(FprFlashMlaSparseDecodeArgs)},
    {"flashmla.sparse_prefill", c_sparse_prefill, nullptr, (int64_t)sizeof(FprFlashMlaSparsePrefillArgs)},
};

static const FprExtTable k_fmla_table = {
    FPR_CABI_VERSION,
    "flashmla",
    "pure-cxx-m4",
    3,
    k_fmla_fns,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) const FprExtTable* fpr_flashmla_table(void) {
    return &k_fmla_table;
}
