#include "hsd_glue_cxx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace fpr::pure {

namespace {

// Floor-division and non-negative modulo matching Python/Triton semantics for negative pos.
__device__ __forceinline__ int64_t py_floordiv(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

__device__ __forceinline__ int64_t py_mod(int64_t a, int64_t b) {
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

__global__ void k_pre_glue(int64_t* __restrict__ ds,
                           const int64_t* __restrict__ by, int64_t by_stride,
                           const int64_t* __restrict__ tok_slot,
                           const int64_t* __restrict__ tok_j, int T,
                           int64_t* __restrict__ ctx_pos,
                           int64_t* __restrict__ ctx_slot,
                           const int64_t* __restrict__ tpos,
                           const int64_t* __restrict__ tslot, int NT) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < T) {
        int64_t j = tok_j[o];
        if (j >= 0) {
            int64_t sl = tok_slot[o];
            ds[o] = by[sl * by_stride + j];
        } else {
            ds[o] = -1;
        }
    }
    if (o < NT) {
        ctx_pos[o] = tpos[o];
        ctx_slot[o] = tslot[o];
    }
}

// 1 CTA per drafting row q (blockDim.x = 256 >= WIN + K).
__global__ void k_post_glue(const int32_t* __restrict__ ns_ptr,
                            const int64_t* __restrict__ last_ptr,
                            const int64_t* __restrict__ g_dslot,
                            const int64_t* __restrict__ g_p0,
                            int n_total,
                            int32_t* __restrict__ dmi,
                            int64_t* __restrict__ dmp,
                            int64_t* __restrict__ anc,
                            int r0, int Dp,
                            const int64_t* __restrict__ wbase,
                            const int64_t* __restrict__ wpages,
                            const int64_t* __restrict__ rstart,
                            const int64_t* __restrict__ lslot,
                            int64_t* __restrict__ q_pos,
                            int64_t* __restrict__ q_slot,
                            int32_t* __restrict__ idx_out, int64_t idx_stride,
                            int64_t* __restrict__ gns,
                            int K, int NBW, int WIN, bool use_pool, int ring_len, int max_seqs) {
    int q = blockIdx.x;
    if (q >= n_total) return;
    int tid = threadIdx.x;

    int64_t dslot = g_dslot[q];
    bool ok = (dslot >= 0);
    int64_t ns = ok ? int64_t(ns_ptr[q]) : int64_t(1);
    int64_t p0 = g_p0[q];

    if (tid == 0) {
        gns[q] = ns;
        anc[q] = ok ? last_ptr[q] : int64_t(0);
    }
    if (tid < K) {
        dmi[int64_t(q) * K + tid] = ok ? int32_t(dslot) : int32_t(-1);
        dmp[int64_t(q) * K + tid] = p0 + ns + 1 + tid;
    }

    int j = q - r0;
    if (j >= 0 && j < Dp) {
        int total_w = WIN + K;
        if (tid < total_w) {
            int64_t Q = p0 + ns;
            int64_t pos = Q - WIN + tid;
            int64_t rs = rstart[j];
            int64_t slot = -1;
            if (use_pool) {
                int64_t blk = py_floordiv(pos, 32) - wbase[j];
                if (blk < 0) blk = 0;
                if (blk >= NBW) blk = NBW - 1;
                int64_t page = wpages[int64_t(j) * NBW + blk];
                if (page >= 0 && pos >= rs && pos >= 0) {
                    slot = page * 32 + py_mod(pos, 32);
                }
            } else {
                int64_t seq = lslot[j];
                if (pos >= rs && pos >= 0 && seq < max_seqs) {
                    slot = seq * ring_len + py_mod(pos, ring_len);
                }
            }
            for (int t = 0; t < K; ++t) {
                idx_out[int64_t(j * K + t) * idx_stride + tid] = int32_t(slot);
            }
            if (tid >= WIN) {
                int kt = tid - WIN;
                q_pos[int64_t(j) * K + kt] = pos;
                q_slot[int64_t(j) * K + kt] = slot;
            }
        }
    }
}

// Grid: (Dp, K, ceil(D / 256)), Block: 256.
__global__ void k_x0_glue(__nv_bfloat16* __restrict__ x0,
                          const __nv_bfloat16* __restrict__ emb,
                          const int64_t* __restrict__ anc,
                          int r0, int64_t noise_id,
                          int K, int HC, int D) {
    int64_t j = blockIdx.x;
    int t = blockIdx.y;
    int o = blockIdx.z * blockDim.x + threadIdx.x;
    if (o >= D) return;
    int64_t tok = (t == 0) ? anc[r0 + j] : noise_id;
    __nv_bfloat16 v = emb[tok * D + o];
    int64_t base = ((j * K + t) * HC) * D;
    for (int c = 0; c < HC; ++c) {
        x0[base + int64_t(c) * D + o] = v;
    }
}

// Grid: (n_total), Block: 32 (>= K+1, by_stride, next_stride).
__global__ void k_out_glue(int64_t* __restrict__ by, int64_t by_stride,
                           const int64_t* __restrict__ last_ptr,
                           const int64_t* __restrict__ drafts, int64_t drafts_stride,
                           const int64_t* __restrict__ g_dslot,
                           const int64_t* __restrict__ gns,
                           int n_total, int r0, int Dp,
                           const int64_t* __restrict__ seq_of_d,
                           int64_t* __restrict__ next_ids, int64_t next_stride,
                           int32_t* __restrict__ nemit,
                           int max_seqs_plus_1, int K) {
    int q = blockIdx.x;
    if (q >= n_total) return;
    int kk = threadIdx.x;

    int64_t dslot = g_dslot[q];
    bool ok = (dslot >= 0);
    int64_t slot = ok ? dslot : (int64_t(q / Dp) * max_seqs_plus_1 + (max_seqs_plus_1 - 1));

    int64_t v = 0;
    if (kk == 0) {
        v = last_ptr[q];
    } else if (kk <= K) {
        v = drafts[int64_t(q) * drafts_stride + (kk - 1)];
    }

    if (kk < by_stride) {
        by[slot * by_stride + kk] = (kk <= K) ? v : int64_t(-1);
    }

    int j = q - r0;
    if (j >= 0 && j < Dp) {
        int64_t si = seq_of_d[j];
        if (kk < next_stride) {
            next_ids[si * next_stride + kk] = (kk <= K) ? v : int64_t(0);
        }
        if (kk == 0) {
            nemit[si] = ok ? int32_t(gns[q]) : int32_t(0);
        }
    }
}

__global__ void k_aux_mean_bf16(const __nv_bfloat16* __restrict__ xn,
                                __nv_bfloat16* __restrict__ out,
                                int n, int HC, int D) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(n) * D;
    if (idx >= total) return;
    int row = int(idx / D);
    int col = int(idx % D);
    float acc = 0.0f;
    int64_t base = int64_t(row) * HC * D + col;
    for (int c = 0; c < HC; ++c) {
        acc += __bfloat162float(xn[base + int64_t(c) * D]);
    }
    out[idx] = __float2bfloat16_rn(acc / float(HC));
}

}  // namespace

void hsd_pre_glue(int64_t* draft_sampled,
                  const int64_t* by_slot, int64_t by_stride,
                  const int64_t* tok_slot, const int64_t* tok_j, int T,
                  int64_t* ctx_pos, int64_t* ctx_slot,
                  const int64_t* tpos, const int64_t* tslot, int NT,
                  cudaStream_t stream) {
    int n = std::max(T, NT);
    if (n <= 0) return;
    k_pre_glue<<<(n + 255) / 256, 256, 0, stream>>>(
        draft_sampled, by_slot, by_stride, tok_slot, tok_j, T,
        ctx_pos, ctx_slot, tpos, tslot, NT);
}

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
                   cudaStream_t stream) {
    if (n_total <= 0) return;
    int threads = 1;
    while (threads < WIN + K) threads <<= 1;
    if (threads < 32) threads = 32;
    k_post_glue<<<n_total, threads, 0, stream>>>(
        num_sampled, last, g_dslot, g_p0, n_total,
        dmi, dmp, anc, r0, Dp,
        wbase, wpages, rstart, lslot,
        q_pos, q_slot, idx_out, idx_stride, gns,
        K, NBW, WIN, use_pool, ring_len, max_seqs);
}

void hsd_x0_glue(void* x0_bf16,
                 const void* emb_bf16,
                 const int64_t* anc,
                 int r0, int64_t noise_id,
                 int Dp, int K, int HC, int D,
                 cudaStream_t stream) {
    if (Dp <= 0 || K <= 0) return;
    dim3 grid(Dp, K, (D + 255) / 256);
    k_x0_glue<<<grid, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x0_bf16),
        static_cast<const __nv_bfloat16*>(emb_bf16),
        anc, r0, noise_id, K, HC, D);
}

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
                  cudaStream_t stream) {
    if (n_total <= 0) return;
    int threads = 32;
    while (threads < by_stride || threads < next_stride || threads <= K) threads <<= 1;
    k_out_glue<<<n_total, threads, 0, stream>>>(
        by_slot, by_stride, last, drafts, drafts_stride,
        g_dslot, gns, n_total, r0, Dp, seq_of_d,
        next_ids, next_stride, num_emitted, max_seqs_plus_1, K);
}

void hsd_aux_mean_bf16(const void* xn_bf16, void* out_bf16, int n, int HC, int D, cudaStream_t stream) {
    int64_t total = int64_t(n) * D;
    if (total <= 0) return;
    k_aux_mean_bf16<<<int((total + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(xn_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        n, HC, D);
}

}  // namespace fpr::pure

extern "C" {

void fpr_hsd_pre_glue(int64_t* draft_sampled, const int64_t* by_slot, int64_t by_stride,
                      const int64_t* tok_slot, const int64_t* tok_j, int T,
                      int64_t* ctx_pos, int64_t* ctx_slot,
                      const int64_t* tpos, const int64_t* tslot, int NT,
                      void* cuda_stream) {
    fpr::pure::hsd_pre_glue(draft_sampled, by_slot, by_stride, tok_slot, tok_j, T,
                            ctx_pos, ctx_slot, tpos, tslot, NT,
                            static_cast<cudaStream_t>(cuda_stream));
}

void fpr_hsd_post_glue(const int32_t* num_sampled, const int64_t* last,
                       const int64_t* g_dslot, const int64_t* g_p0, int n_total,
                       int32_t* dmi, int64_t* dmp, int64_t* anc,
                       int r0, int Dp,
                       const int64_t* wbase, const int64_t* wpages,
                       const int64_t* rstart, const int64_t* lslot,
                       int64_t* q_pos, int64_t* q_slot,
                       int32_t* idx_out, int64_t idx_stride, int64_t* gns,
                       int K, int NBW, int WIN, int use_pool, int ring_len, int max_seqs,
                       void* cuda_stream) {
    fpr::pure::hsd_post_glue(num_sampled, last, g_dslot, g_p0, n_total,
                             dmi, dmp, anc, r0, Dp,
                             wbase, wpages, rstart, lslot,
                             q_pos, q_slot, idx_out, idx_stride, gns,
                             K, NBW, WIN, use_pool != 0, ring_len, max_seqs,
                             static_cast<cudaStream_t>(cuda_stream));
}

void fpr_hsd_x0_glue(void* x0_bf16, const void* emb_bf16, const int64_t* anc,
                     int r0, int64_t noise_id, int Dp, int K, int HC, int D,
                     void* cuda_stream) {
    fpr::pure::hsd_x0_glue(x0_bf16, emb_bf16, anc, r0, noise_id, Dp, K, HC, D,
                           static_cast<cudaStream_t>(cuda_stream));
}

void fpr_hsd_out_glue(int64_t* by_slot, int64_t by_stride,
                      const int64_t* last, const int64_t* drafts, int64_t drafts_stride,
                      const int64_t* g_dslot, const int64_t* gns,
                      int n_total, int r0, int Dp, const int64_t* seq_of_d,
                      int64_t* next_ids, int64_t next_stride, int32_t* num_emitted,
                      int max_seqs_plus_1, int K, void* cuda_stream) {
    fpr::pure::hsd_out_glue(by_slot, by_stride, last, drafts, drafts_stride,
                            g_dslot, gns, n_total, r0, Dp, seq_of_d,
                            next_ids, next_stride, num_emitted, max_seqs_plus_1, K,
                            static_cast<cudaStream_t>(cuda_stream));
}

void fpr_hsd_aux_mean_bf16(const void* xn_bf16, void* out_bf16, int n, int HC, int D, void* cuda_stream) {
    fpr::pure::hsd_aux_mean_bf16(xn_bf16, out_bf16, n, HC, D, static_cast<cudaStream_t>(cuda_stream));
}

}  // extern "C"
