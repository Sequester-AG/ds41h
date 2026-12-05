#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace fpr::pure {

// Pure-CUDA replacements for the 4 Triton glue kernels + aux_of in fpr/kernels/head/hsd.py.
// Zero Python, zero Triton, zero libtorch; 100% CUDA-graph capturable.

void hsd_pre_glue(int64_t* draft_sampled,
                  const int64_t* by_slot, int64_t by_stride,
                  const int64_t* tok_slot, const int64_t* tok_j, int T,
                  int64_t* ctx_pos, int64_t* ctx_slot,
                  const int64_t* tpos, const int64_t* tslot, int NT,
                  cudaStream_t stream);

void hsd_post_glue(const int32_t* num_sampled,
                   const int64_t* last,
                   const int64_t* g_dslot,
                   const int64_t* g_p0,
                   int n_total,
                   int32_t* dmi,
                   int64_t* dmp,
                   int64_t* anc,
                   int r0, int Dp,
                   const int64_t* wbase,
                   const int64_t* wpages,
                   const int64_t* rstart,
                   const int64_t* lslot,
                   int64_t* q_pos,
                   int64_t* q_slot,
                   int32_t* idx_out, int64_t idx_stride,
                   int64_t* gns,
                   int K, int NBW, int WIN, bool use_pool, int ring_len, int max_seqs,
                   cudaStream_t stream);

void hsd_x0_glue(void* x0_bf16,
                 const void* emb_bf16,
                 const int64_t* anc,
                 int r0, int64_t noise_id,
                 int Dp, int K, int HC, int D,
                 cudaStream_t stream);

void hsd_out_glue(int64_t* by_slot, int64_t by_stride,
                  const int64_t* last,
                  const int64_t* drafts, int64_t drafts_stride,
                  const int64_t* g_dslot,
                  const int64_t* gns,
                  int n_total, int r0, int Dp,
                  const int64_t* seq_of_d,
                  int64_t* next_ids, int64_t next_stride,
                  int32_t* num_emitted,
                  int max_seqs_plus_1, int K,
                  cudaStream_t stream);

// Mean over HC (=4) streams in FP32, rounded once to BF16: [n, HC, D] -> [n, D].
void hsd_aux_mean_bf16(const void* xn_bf16, void* out_bf16, int n, int HC, int D, cudaStream_t stream);

}  // namespace fpr::pure

extern "C" {

void fpr_hsd_pre_glue(int64_t* draft_sampled, const int64_t* by_slot, int64_t by_stride,
                      const int64_t* tok_slot, const int64_t* tok_j, int T,
                      int64_t* ctx_pos, int64_t* ctx_slot,
                      const int64_t* tpos, const int64_t* tslot, int NT,
                      void* cuda_stream);

void fpr_hsd_post_glue(const int32_t* num_sampled, const int64_t* last,
                       const int64_t* g_dslot, const int64_t* g_p0, int n_total,
                       int32_t* dmi, int64_t* dmp, int64_t* anc,
                       int r0, int Dp,
                       const int64_t* wbase, const int64_t* wpages,
                       const int64_t* rstart, const int64_t* lslot,
                       int64_t* q_pos, int64_t* q_slot,
                       int32_t* idx_out, int64_t idx_stride, int64_t* gns,
                       int K, int NBW, int WIN, int use_pool, int ring_len, int max_seqs,
                       void* cuda_stream);

void fpr_hsd_x0_glue(void* x0_bf16, const void* emb_bf16, const int64_t* anc,
                     int r0, int64_t noise_id, int Dp, int K, int HC, int D,
                     void* cuda_stream);

void fpr_hsd_out_glue(int64_t* by_slot, int64_t by_stride,
                      const int64_t* last, const int64_t* drafts, int64_t drafts_stride,
                      const int64_t* g_dslot, const int64_t* gns,
                      int n_total, int r0, int Dp, const int64_t* seq_of_d,
                      int64_t* next_ids, int64_t next_stride, int32_t* num_emitted,
                      int max_seqs_plus_1, int K, void* cuda_stream);

void fpr_hsd_aux_mean_bf16(const void* xn_bf16, void* out_bf16, int n, int HC, int D, void* cuda_stream);

}  // extern "C"
