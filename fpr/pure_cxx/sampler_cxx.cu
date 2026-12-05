#include "sampler_cxx.h"
#include "sampler_rng.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace fpr::pure {

namespace {

constexpr int kBlockThreads = 256;
constexpr int kWarpsPerBlock = kBlockThreads / 32;
constexpr int kMaxTP = 8;

__device__ __forceinline__ float div_t(float x, float t) {
    return (t != 1.0f) ? (x / t) : x;
}

__device__ __forceinline__ float nan_to_neg_inf(float v) {
    return isnan(v) ? -INFINITY : v;
}

__device__ __forceinline__ bool token_allowed(const int32_t* bm, int64_t bm_stride, int64_t row, int global_tok) {
    if (!bm) return true;
    int32_t word = bm[row * bm_stride + (global_tok >> 5)];
    return ((word >> (global_tok & 31)) & 1) != 0;
}

// Tie-breaking argmax matching Triton tl.argmax: strictly greater wins, or equal with smaller index.
struct ValIdx {
    float val;
    int idx;
};

__device__ __forceinline__ ValIdx reduce_max_val_idx(ValIdx a, ValIdx b) {
    float av = nan_to_neg_inf(a.val);
    float bv = nan_to_neg_inf(b.val);
    if (bv > av || (bv == av && b.idx < a.idx)) return {bv, b.idx};
    return {av, a.idx};
}

__device__ __forceinline__ ValIdx block_reduce_argmax(ValIdx v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ValIdx o{__shfl_xor_sync(0xffffffff, v.val, off), __shfl_xor_sync(0xffffffff, v.idx, off)};
        v = reduce_max_val_idx(v, o);
    }
    __shared__ float s_val[kWarpsPerBlock];
    __shared__ int s_idx[kWarpsPerBlock];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_val[warp] = v.val;
        s_idx[warp] = v.idx;
    }
    __syncthreads();
    if (warp == 0) {
        ValIdx w = (lane < kWarpsPerBlock) ? ValIdx{s_val[lane], s_idx[lane]} : ValIdx{-INFINITY, 0x7fffffff};
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ValIdx o{__shfl_xor_sync(0xffffffff, w.val, off), __shfl_xor_sync(0xffffffff, w.idx, off)};
            w = reduce_max_val_idx(w, o);
        }
        if (lane == 0) {
            s_val[0] = w.val;
            s_idx[0] = w.idx;
        }
    }
    __syncthreads();
    return {s_val[0], s_idx[0]};
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    __shared__ float smem[kWarpsPerBlock];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < kWarpsPerBlock) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w += __shfl_xor_sync(0xffffffff, w, off);
        }
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    }
    __shared__ float smem[kWarpsPerBlock];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < kWarpsPerBlock) ? smem[lane] : -INFINITY;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w = fmaxf(w, __shfl_xor_sync(0xffffffff, w, off));
        }
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    return smem[0];
}

// Compute logsumexp across TP ranks for a given row in g1[TP, T, WS_V].
__device__ __forceinline__ float g1_row_lse(const float* g1, int T, int64_t row, int TP) {
    float top = -INFINITY;
    float ms[kMaxTP];
    float ss[kMaxTP];
    for (int r = 0; r < TP; ++r) {
        const float* p = g1 + (int64_t(r) * T + row) * kSamplerWsV;
        ms[r] = p[0];
        ss[r] = p[1];
        top = fmaxf(top, ms[r]);
    }
    float total = 0.0f;
    for (int r = 0; r < TP; ++r) {
        if (ms[r] > -INFINITY) {
            total += ss[r] * expf(ms[r] - top);
        }
    }
    return top + logf(total);
}

// Compute log_p prefix up to `step` for a request starting at `start`.
__device__ __forceinline__ float compute_log_p(
    const float* g1, int T,
    const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int64_t req, int64_t start, int64_t step,
    float temp, int TP) {
    float log_p = 0.0f;
    for (int64_t s = 0; s < step; ++s) {
        if (draft_tok[start + s + 1] < 0) continue;
        float lse = g1_row_lse(g1, T, start + s, TP);
        float owned = -INFINITY;
        for (int r = 0; r < TP; ++r) {
            owned = fmaxf(owned, g1[(int64_t(r) * T + start + s) * kSamplerWsV + 2]);
        }
        float d_lp = vp_logit[req * vp_stride + s] / temp - vp_lse[req * vp_stride + s];
        float term = owned - lse - d_lp;
        log_p = fminf(log_p + term, 0.0f);
    }
    return log_p;
}

// ============================================================================
// Verification kernels
// ============================================================================

__global__ void k_verify_stats_bf16(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ logits, int64_t logits_stride,
    const int64_t* __restrict__ draft_tok, int T,
    const int32_t* __restrict__ row_req,
    const float* __restrict__ temp_ptr,
    const int32_t* __restrict__ bitmask, int64_t bm_stride,
    int local_vocab, int vocab_start) {
    int64_t row = blockIdx.x;
    if (row >= T) return;

    int32_t req = row_req[row];
    float temp = temp_ptr[req];
    float t = (temp > 0.0f) ? temp : 1.0f;
    const __nv_bfloat16* row_logits = logits + row * logits_stride;

    // Pass 1: find max (and argmax for greedy)
    ValIdx best{-INFINITY, vocab_start};
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        int gtok = vocab_start + i;
        float x = token_allowed(bitmask, bm_stride, row, gtok)
                      ? div_t(__bfloat162float(row_logits[i]), t)
                      : -INFINITY;
        best = reduce_max_val_idx(best, {x, gtok});
    }
    best = block_reduce_argmax(best);

    float s_out = 0.0f;
    if (temp == 0.0f) {
        s_out = float(best.idx);
    } else {
        float sum_exp = 0.0f;
        if (best.val > -INFINITY) {
            for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
                int gtok = vocab_start + i;
                float x = token_allowed(bitmask, bm_stride, row, gtok)
                              ? div_t(__bfloat162float(row_logits[i]), t)
                              : -INFINITY;
                if (x > -INFINITY) {
                    sum_exp += expf(x - best.val);
                }
            }
        }
        s_out = block_reduce_sum(sum_exp);
    }

    if (threadIdx.x == 0) {
        float owned = -INFINITY;
        if (row + 1 < T) {
            int64_t dtok = draft_tok[row + 1];
            int64_t loc = dtok - vocab_start;
            if (loc >= 0 && loc < local_vocab) {
                if (token_allowed(bitmask, bm_stride, row, int(dtok))) {
                    owned = __bfloat162float(row_logits[loc]) / t;
                }
            }
        }
        float* o = out + row * kSamplerWsV;
        o[0] = best.val;
        o[1] = s_out;
        o[2] = owned;
    }
}

__global__ void k_verify_mass_bf16(
    float* __restrict__ out,
    const float* __restrict__ g1,
    const __nv_bfloat16* __restrict__ logits, int64_t logits_stride,
    const __nv_bfloat16* __restrict__ cache, int64_t cache_stride_0, int64_t cache_stride_1,
    const float* __restrict__ vp_logit, const float* __restrict__ vp_lse, int64_t vp_stride,
    const int64_t* __restrict__ draft_tok, int T,
    const int32_t* __restrict__ row_req, const int32_t* __restrict__ row_local,
    const float* __restrict__ temp_ptr,
    const int32_t* __restrict__ bitmask, int64_t bm_stride,
    int local_vocab, int vocab_start, int n_spec, int TP) {
    int64_t row = blockIdx.x;
    if (row >= T) return;

    int64_t req = row_req[row];
    float temp = temp_ptr[req];
    int64_t step = row_local[row];
    bool has_next = (row + 1 < T);
    int32_t next_pos = has_next ? row_local[row + 1] : 0;
    bool not_bonus = has_next && (next_pos != 0);
    int64_t rejected = has_next ? draft_tok[row + 1] : -1;
    bool need = (temp != 0.0f) && not_bonus && (rejected >= 0) && (step >= 1) && (step < n_spec);

    if (!need) {
        if (threadIdx.x == 0) out[row * kSamplerWsV] = 0.0f;
        return;
    }

    __shared__ float s_p_tau;
    __shared__ float s_lse;
    __shared__ float s_dlse;
    if (threadIdx.x == 0) {
        int64_t start = row - step;
        float log_p = compute_log_p(g1, T, vp_logit, vp_lse, vp_stride, draft_tok, req, start, step, temp, TP);
        s_p_tau = expf(log_p);
        s_lse = g1_row_lse(g1, T, row, TP);
        s_dlse = vp_lse[req * vp_stride + step];
    }
    __syncthreads();

    float p_tau = s_p_tau;
    float lse = s_lse;
    float d_lse = s_dlse;
    const __nv_bfloat16* row_logits = logits + row * logits_stride;
    const __nv_bfloat16* row_cache = cache + req * cache_stride_0 + step * cache_stride_1;

    float mass = 0.0f;
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        int gtok = vocab_start + i;
        float x = token_allowed(bitmask, bm_stride, row, gtok)
                      ? div_t(__bfloat162float(row_logits[i]), temp)
                      : -INFINITY;
        float d_lp = div_t(__bfloat162float(row_cache[i]), temp) - d_lse;
        float diff = p_tau * expf(x - lse) - expf(d_lp);
        if (diff > 0.0f) mass += diff;
    }
    float total_mass = block_reduce_sum(mass);
    if (threadIdx.x == 0) {
        out[row * kSamplerWsV] = total_mass;
    }
}

__global__ void k_verify_decide(
    int64_t* __restrict__ sampled, int64_t sampled_stride,
    int32_t* __restrict__ num_sampled, int32_t* __restrict__ tau,
    const float* __restrict__ g1, const float* __restrict__ g2,
    const float* __restrict__ vp_logit, const float* __restrict__ vp_lse, int64_t vp_stride,
    const int64_t* __restrict__ draft_tok, int T,
    const int32_t* __restrict__ cs, const int32_t* __restrict__ ce,
    const int32_t* __restrict__ req_idx, const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ temp_ptr, const int64_t* __restrict__ seeds_ptr,
    int num_reqs, int TP) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_reqs) return;

    int64_t req = req_idx[r];
    int64_t start = cs[r];
    int64_t end = ce[r];
    int64_t num_draft = end - start - 1;
    int64_t seed = seeds_ptr[req];
    float temp = temp_ptr[req];
    bool greedy = (temp == 0.0f);

    auto greedy_top_at = [&](int64_t row_idx) -> int64_t {
        float best_m = -INFINITY;
        int best_r = 0;
        for (int rk = 0; rk < TP; ++rk) {
            float m = nan_to_neg_inf(g1[(int64_t(rk) * T + row_idx) * kSamplerWsV]);
            if (m > best_m) {
                best_m = m;
                best_r = rk;
            }
        }
        return static_cast<int64_t>(g1[(int64_t(best_r) * T + row_idx) * kSamplerWsV + 1]);
    };

    int64_t accepted = 0;
    bool verifying = (num_draft >= 0);
    float log_p = 0.0f;

    for (int64_t i = 0; i < num_draft; ++i) {
        int64_t raw = draft_tok[start + i + 1];
        bool valid = (raw >= 0);
        int64_t token = valid ? raw : 0;

        if (greedy) {
            if (verifying) {
                int64_t top = greedy_top_at(start + i);
                bool okk = (top == token) && valid;
                verifying = okk;
                if (okk) ++accepted;
                sampled[int64_t(r) * sampled_stride + i] = okk ? token : top;
            }
        } else {
            if (valid) {
                float lse = g1_row_lse(g1, T, start + i, TP);
                float owned = -INFINITY;
                for (int rk = 0; rk < TP; ++rk) {
                    owned = fmaxf(owned, g1[(int64_t(rk) * T + start + i) * kSamplerWsV + 2]);
                }
                float d_lp = vp_logit[req * vp_stride + i] / temp - vp_lse[req * vp_stride + i];
                log_p = fminf(log_p + (owned - lse - d_lp), 0.0f);
            }
            verifying = verifying && valid;
            if (verifying) {
                float prefix = expf(log_p);
                int64_t follow = (i < num_draft - 1) ? draft_tok[start + i + 2] : -1;
                float h = prefix;
                if (follow >= 0) {
                    float weight = 0.0f;
                    for (int rk = 0; rk < TP; ++rk) {
                        weight += g2[(int64_t(rk) * T + start + i + 1) * kSamplerWsV];
                    }
                    float denom = weight + 1.0f - prefix;
                    h = (denom > 0.0f) ? (weight / denom) : 1.0f;
                }
                float u = tl_rand32(seed, pos_ptr[start + i], false);
                if (u <= h) {
                    accepted = i + 1;
                }
                sampled[int64_t(r) * sampled_stride + i] = token;
            }
        }
    }

    num_sampled[r] = static_cast<int32_t>(accepted + 1);
    if (greedy && (start + accepted == end - 1)) {
        sampled[int64_t(r) * sampled_stride + accepted] = greedy_top_at(start + accepted);
    }
    tau[r] = static_cast<int32_t>(start + accepted);
}

__global__ void k_verify_resample_bf16(
    float* __restrict__ out3,
    const int32_t* __restrict__ tau,
    const float* __restrict__ g1,
    const __nv_bfloat16* __restrict__ logits, int64_t logits_stride,
    const __nv_bfloat16* __restrict__ cache, int64_t cache_stride_0, int64_t cache_stride_1,
    const float* __restrict__ vp_logit, const float* __restrict__ vp_lse, int64_t vp_stride,
    const int64_t* __restrict__ draft_tok, int T,
    const int32_t* __restrict__ row_req, const int32_t* __restrict__ row_local,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ temp_ptr, const int64_t* __restrict__ seeds_ptr,
    const int32_t* __restrict__ bitmask, int64_t bm_stride,
    int num_reqs, int local_vocab, int vocab_start, int TP) {
    int r = blockIdx.x;
    if (r >= num_reqs) return;

    int64_t row = tau[r];
    int64_t req = row_req[row];
    float temp = temp_ptr[req];
    float* o = out3 + int64_t(r) * kSamplerWsV;
    if (temp == 0.0f) {
        if (threadIdx.x == 0) {
            o[1] = -INFINITY;
            o[2] = float(vocab_start);
        }
        return;
    }

    int64_t seed = seeds_ptr[req];
    int64_t pos = pos_ptr[row];
    int64_t step = row_local[row];
    bool has_next = (row + 1 < T);
    int32_t next_pos = has_next ? row_local[row + 1] : 0;
    bool not_bonus = has_next && (next_pos != 0);
    int64_t rejected = has_next ? draft_tok[row + 1] : -1;
    bool use_draft = not_bonus && (rejected >= 0);

    __shared__ float s_log_p;
    __shared__ float s_lse;
    __shared__ float s_dlse;
    if (threadIdx.x == 0) {
        if (use_draft) {
            int64_t start = row - step;
            s_log_p = compute_log_p(g1, T, vp_logit, vp_lse, vp_stride, draft_tok, req, start, step, temp, TP);
            s_lse = g1_row_lse(g1, T, row, TP);
            s_dlse = vp_lse[req * vp_stride + step];
        } else {
            s_log_p = 0.0f;
            s_lse = 0.0f;
            s_dlse = 0.0f;
        }
    }
    __syncthreads();

    float log_p = s_log_p;
    float lse = s_lse;
    float d_lse = s_dlse;
    const __nv_bfloat16* row_logits = logits + row * logits_stride;
    const __nv_bfloat16* row_cache = use_draft ? (cache + req * cache_stride_0 + step * cache_stride_1) : nullptr;

    ValIdx best{-INFINITY, vocab_start};
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        int gtok = vocab_start + i;
        float x = token_allowed(bitmask, bm_stride, row, gtok)
                      ? div_t(__bfloat162float(row_logits[i]), temp)
                      : -INFINITY;
        float residual = x;
        if (use_draft) {
            float t_lp = x - lse;
            float d_lp = div_t(__bfloat162float(row_cache[i]), temp) - d_lse;
            float shifted = t_lp + log_p;
            float ratio = expf(d_lp - shifted);
            residual = (ratio < 1.0f) ? (shifted + log1pf(-ratio)) : -INFINITY;
        }
        float nz = gumbel_noise32(seed, pos, static_cast<uint32_t>(gtok), false);
        best = reduce_max_val_idx(best, {residual + nz, gtok});
    }
    best = block_reduce_argmax(best);
    if (threadIdx.x == 0) {
        o[1] = best.val;
        o[2] = float(best.idx);
    }
}

__global__ void k_verify_finish(
    int64_t* __restrict__ sampled, int64_t sampled_stride,
    const int32_t* __restrict__ num_sampled, int64_t* __restrict__ last_tok,
    const float* __restrict__ g3, int num_reqs,
    const int32_t* __restrict__ req_idx, const float* __restrict__ temp_ptr,
    int TP) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_reqs) return;

    int64_t req = req_idx[r];
    float temp = temp_ptr[req];
    int64_t ns = num_sampled[r];
    int64_t last = sampled[int64_t(r) * sampled_stride + (ns - 1)];
    if (temp != 0.0f) {
        float best_v = -INFINITY;
        int best_r = 0;
        for (int rk = 0; rk < TP; ++rk) {
            float v = nan_to_neg_inf(g3[(int64_t(rk) * num_reqs + r) * kSamplerWsV + 1]);
            if (v > best_v) {
                best_v = v;
                best_r = rk;
            }
        }
        last = static_cast<int64_t>(g3[(int64_t(best_r) * num_reqs + r) * kSamplerWsV + 2]);
        sampled[int64_t(r) * sampled_stride + (ns - 1)] = last;
    }
    last_tok[r] = last;
}

// ============================================================================
// Drafting kernels
// ============================================================================

__global__ void k_draft_noise(
    float* __restrict__ noise, int64_t noise_stride_slot, int64_t noise_stride_row,
    const int32_t* __restrict__ idx, int64_t idx_stride_row, int64_t idx_stride_col,
    const int64_t* __restrict__ sample_pos, int64_t pos_stride_row, int64_t pos_stride_col,
    const int64_t* __restrict__ seeds, const float* __restrict__ temp_ptr,
    int n_reqs, int n_spec, int local_vocab, int vocab_start) {
    int64_t row = blockIdx.x;
    int64_t col = blockIdx.y;
    int i = blockIdx.z * blockDim.x + threadIdx.x;
    if (row >= n_reqs || col >= n_spec || i >= local_vocab) return;

    int64_t req = idx[row * idx_stride_row + col * idx_stride_col];
    if (req < 0) return;
    float temp = temp_ptr[req];
    if (temp == 0.0f) return;

    int64_t seed = seeds[req];
    int64_t pos = sample_pos[row * pos_stride_row + col * pos_stride_col] - 1;
    float nz = gumbel_noise32(seed, pos, static_cast<uint32_t>(vocab_start + i), true);
    noise[col * noise_stride_slot + row * noise_stride_row + i] = nz;
}

__global__ void k_draft3_local_bf16(
    float* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ base, int64_t base_stride,
    const __nv_bfloat16* __restrict__ bias, int64_t bias_stride,
    const float* __restrict__ noise, int64_t noise_stride,
    __nv_bfloat16* __restrict__ cache, int64_t cache_stride_0, int64_t cache_stride_1, int col,
    const int32_t* __restrict__ idx, int64_t idx_stride,
    const float* __restrict__ temp_ptr,
    int rows, int local_vocab, int vocab_start) {
    int64_t row = blockIdx.x;
    if (row >= rows) return;

    int64_t req = idx[row * idx_stride];
    bool valid = (req >= 0);
    float temp = valid ? temp_ptr[req] : 0.0f;

    const __nv_bfloat16* row_base = base + row * base_stride;
    const __nv_bfloat16* row_bias = bias + row * bias_stride;
    const float* row_noise = noise + row * noise_stride;
    __nv_bfloat16* row_cache = valid ? (cache + req * cache_stride_0 + int64_t(col) * cache_stride_1) : nullptr;

    // Pass 1: compute rounded bf16 logits, cache if temp != 0, find Gumbel argmax & raw max(logits/T).
    ValIdx best{-INFINITY, vocab_start};
    float max_lt = -INFINITY;
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        __nv_bfloat16 lg_bf16 = __float2bfloat16_rn(__bfloat162float(row_base[i]) + __bfloat162float(row_bias[i]));
        float lg = __bfloat162float(lg_bf16);
        float x = lg;
        if (temp != 0.0f) {
            if (valid) row_cache[i] = lg_bf16;
            float lt = div_t(lg, temp);
            max_lt = fmaxf(max_lt, lt);
            x = lt + row_noise[i];
        }
        best = reduce_max_val_idx(best, {x, vocab_start + i});
    }
    best = block_reduce_argmax(best);

    float m_out = 0.0f;
    float s_out = 1.0f;
    if (temp != 0.0f) {
        m_out = block_reduce_max(max_lt);
        float sum_exp = 0.0f;
        if (m_out > -INFINITY) {
            for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
                __nv_bfloat16 lg_bf16 = __float2bfloat16_rn(__bfloat162float(row_base[i]) + __bfloat162float(row_bias[i]));
                float lt = div_t(__bfloat162float(lg_bf16), temp);
                sum_exp += expf(lt - m_out);
            }
        }
        s_out = block_reduce_sum(sum_exp);
    }

    if (threadIdx.x == 0) {
        int win_loc = best.idx - vocab_start;
        float win_lg = -INFINITY;
        if (win_loc >= 0 && win_loc < local_vocab) {
            __nv_bfloat16 lg_bf16 = __float2bfloat16_rn(__bfloat162float(row_base[win_loc]) + __bfloat162float(row_bias[win_loc]));
            win_lg = __bfloat162float(lg_bf16);
        }
        float* o = d_out + row * kSamplerWsD;
        o[0] = best.val;
        o[1] = float(best.idx);
        o[2] = win_lg;
        o[3] = m_out;
        o[4] = s_out;
    }
}

__global__ void k_draft_combine_bf16(
    const float* __restrict__ gathered, int rows,
    int64_t* __restrict__ draft_tokens, int64_t tokens_stride, int col,
    __nv_bfloat16* __restrict__ emb_out, int64_t emb_stride,
    const __nv_bfloat16* __restrict__ w1,
    const int32_t* __restrict__ idx, int64_t idx_stride,
    float* __restrict__ token_logit, float* __restrict__ lse_out, int64_t vp_stride,
    int sink_slot, int TP, int rank) {
    int64_t row = blockIdx.x;
    if (row >= rows) return;

    __shared__ int64_t s_token;
    if (threadIdx.x == 0) {
        float best_v = -INFINITY;
        int win = 0;
        float ms[kMaxTP];
        float ss[kMaxTP];
        float top = -INFINITY;
        for (int rk = 0; rk < TP; ++rk) {
            const float* q = gathered + (int64_t(rk) * rows + row) * kSamplerWsD;
            float v = q[0];
            if (v > best_v) {
                best_v = v;
                win = rk;
            }
            ms[rk] = q[3];
            ss[rk] = q[4];
            top = fmaxf(top, ms[rk]);
        }
        const float* qw = gathered + (int64_t(win) * rows + row) * kSamplerWsD;
        int64_t token = static_cast<int64_t>(qw[1]);
        float win_logit = qw[2];
        float total = 0.0f;
        for (int rk = 0; rk < TP; ++rk) {
            if (ms[rk] > -INFINITY) total += ss[rk] * expf(ms[rk] - top);
        }
        float lse = top + logf(total);

        int64_t req = idx[row * idx_stride];
        int64_t slot = (req >= 0) ? req : int64_t(sink_slot);
        draft_tokens[row * tokens_stride + col] = token;
        token_logit[slot * vp_stride + col] = win_logit;
        lse_out[slot * vp_stride + col] = lse;
        s_token = token;
    }
    __syncthreads();

    int64_t tok = s_token;
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        emb_out[row * emb_stride + i] = w1[tok * rank + i];
    }
}

}  // namespace

void sampler_verify_stats_bf16(
    float* out_stats, const void* logits_bf16, int64_t logits_stride,
    const int64_t* draft_tok, int T, const int32_t* row_req, const float* temp,
    const int32_t* bitmask, int64_t bm_stride, int local_vocab, int vocab_start,
    cudaStream_t stream) {
    if (T <= 0) return;
    k_verify_stats_bf16<<<T, kBlockThreads, 0, stream>>>(
        out_stats, static_cast<const __nv_bfloat16*>(logits_bf16), logits_stride,
        draft_tok, T, row_req, temp, bitmask, bm_stride, local_vocab, vocab_start);
}

void sampler_verify_mass_bf16(
    float* out_resid, const float* g1, const void* logits_bf16, int64_t logits_stride,
    const void* cache_bf16, int64_t cache_stride_0, int64_t cache_stride_1,
    const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int T, const int32_t* row_req, const int32_t* row_local,
    const float* temp, const int32_t* bitmask, int64_t bm_stride,
    int local_vocab, int vocab_start, int n_spec, int TP, cudaStream_t stream) {
    if (T <= 0) return;
    k_verify_mass_bf16<<<T, kBlockThreads, 0, stream>>>(
        out_resid, g1, static_cast<const __nv_bfloat16*>(logits_bf16), logits_stride,
        static_cast<const __nv_bfloat16*>(cache_bf16), cache_stride_0, cache_stride_1,
        vp_logit, vp_lse, vp_stride, draft_tok, T, row_req, row_local, temp,
        bitmask, bm_stride, local_vocab, vocab_start, n_spec, TP);
}

void sampler_verify_decide(
    int64_t* sampled, int64_t sampled_stride, int32_t* num_sampled, int32_t* tau,
    const float* g1, const float* g2, const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int T, const int32_t* cs, const int32_t* ce,
    const int32_t* req_idx, const int64_t* pos, const float* temp, const int64_t* seeds,
    int num_reqs, int TP, cudaStream_t stream) {
    if (num_reqs <= 0) return;
    k_verify_decide<<<(num_reqs + 127) / 128, 128, 0, stream>>>(
        sampled, sampled_stride, num_sampled, tau, g1, g2, vp_logit, vp_lse, vp_stride,
        draft_tok, T, cs, ce, req_idx, pos, temp, seeds, num_reqs, TP);
}

void sampler_verify_resample_bf16(
    float* out3, const int32_t* tau, const float* g1,
    const void* logits_bf16, int64_t logits_stride,
    const void* cache_bf16, int64_t cache_stride_0, int64_t cache_stride_1,
    const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int T, const int32_t* row_req, const int32_t* row_local,
    const int64_t* pos, const float* temp, const int64_t* seeds,
    const int32_t* bitmask, int64_t bm_stride,
    int num_reqs, int local_vocab, int vocab_start, int TP, cudaStream_t stream) {
    if (num_reqs <= 0) return;
    k_verify_resample_bf16<<<num_reqs, kBlockThreads, 0, stream>>>(
        out3, tau, g1, static_cast<const __nv_bfloat16*>(logits_bf16), logits_stride,
        static_cast<const __nv_bfloat16*>(cache_bf16), cache_stride_0, cache_stride_1,
        vp_logit, vp_lse, vp_stride, draft_tok, T, row_req, row_local, pos, temp, seeds,
        bitmask, bm_stride, num_reqs, local_vocab, vocab_start, TP);
}

void sampler_verify_finish(
    int64_t* sampled, int64_t sampled_stride, const int32_t* num_sampled, int64_t* last_tok,
    const float* g3, int num_reqs, const int32_t* req_idx, const float* temp,
    int TP, cudaStream_t stream) {
    if (num_reqs <= 0) return;
    k_verify_finish<<<(num_reqs + 127) / 128, 128, 0, stream>>>(
        sampled, sampled_stride, num_sampled, last_tok, g3, num_reqs, req_idx, temp, TP);
}

void sampler_draft_noise(
    float* noise, int64_t noise_stride_slot, int64_t noise_stride_row,
    const int32_t* idx, int64_t idx_stride_row, int64_t idx_stride_col,
    const int64_t* sample_pos, int64_t pos_stride_row, int64_t pos_stride_col,
    const int64_t* seeds, const float* temp,
    int n_reqs, int n_spec, int local_vocab, int vocab_start, cudaStream_t stream) {
    if (n_reqs <= 0 || n_spec <= 0 || local_vocab <= 0) return;
    dim3 grid(n_reqs, n_spec, (local_vocab + 255) / 256);
    k_draft_noise<<<grid, 256, 0, stream>>>(
        noise, noise_stride_slot, noise_stride_row,
        idx, idx_stride_row, idx_stride_col,
        sample_pos, pos_stride_row, pos_stride_col,
        seeds, temp, n_reqs, n_spec, local_vocab, vocab_start);
}

void sampler_draft3_local_bf16(
    float* d_out, const void* base_bf16, int64_t base_stride,
    const void* bias_bf16, int64_t bias_stride,
    const float* noise, int64_t noise_stride,
    void* cache_bf16, int64_t cache_stride_0, int64_t cache_stride_1, int col,
    const int32_t* idx, int64_t idx_stride, const float* temp,
    int rows, int local_vocab, int vocab_start, cudaStream_t stream) {
    if (rows <= 0) return;
    k_draft3_local_bf16<<<rows, kBlockThreads, 0, stream>>>(
        d_out, static_cast<const __nv_bfloat16*>(base_bf16), base_stride,
        static_cast<const __nv_bfloat16*>(bias_bf16), bias_stride,
        noise, noise_stride, static_cast<__nv_bfloat16*>(cache_bf16),
        cache_stride_0, cache_stride_1, col, idx, idx_stride, temp,
        rows, local_vocab, vocab_start);
}

void sampler_draft_combine_bf16(
    const float* gathered, int rows, int64_t* draft_tokens, int64_t tokens_stride, int col,
    void* emb_out_bf16, int64_t emb_stride, const void* w1_bf16,
    const int32_t* idx, int64_t idx_stride,
    float* token_logit, float* lse, int64_t vp_stride,
    int sink_slot, int TP, int rank, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (rank <= 256) ? 256 : 512;
    k_draft_combine_bf16<<<rows, threads, 0, stream>>>(
        gathered, rows, draft_tokens, tokens_stride, col,
        static_cast<__nv_bfloat16*>(emb_out_bf16), emb_stride,
        static_cast<const __nv_bfloat16*>(w1_bf16),
        idx, idx_stride, token_logit, lse, vp_stride, sink_slot, TP, rank);
}

}  // namespace fpr::pure

extern "C" {

void fpr_sampler_verify_stats_bf16(
    float* out_stats, const void* logits_bf16, int64_t logits_stride,
    const int64_t* draft_tok, int T, const int32_t* row_req, const float* temp,
    const int32_t* bitmask, int64_t bm_stride, int local_vocab, int vocab_start,
    void* cuda_stream) {
    fpr::pure::sampler_verify_stats_bf16(
        out_stats, logits_bf16, logits_stride, draft_tok, T, row_req, temp,
        bitmask, bm_stride, local_vocab, vocab_start, static_cast<cudaStream_t>(cuda_stream));
}

void fpr_sampler_verify_mass_bf16(
    float* out_resid, const float* g1, const void* logits_bf16, int64_t logits_stride,
    const void* cache_bf16, int64_t cache_stride_0, int64_t cache_stride_1,
    const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int T, const int32_t* row_req, const int32_t* row_local,
    const float* temp, const int32_t* bitmask, int64_t bm_stride,
    int local_vocab, int vocab_start, int n_spec, int TP, void* cuda_stream) {
    fpr::pure::sampler_verify_mass_bf16(
        out_resid, g1, logits_bf16, logits_stride, cache_bf16, cache_stride_0, cache_stride_1,
        vp_logit, vp_lse, vp_stride, draft_tok, T, row_req, row_local, temp,
        bitmask, bm_stride, local_vocab, vocab_start, n_spec, TP, static_cast<cudaStream_t>(cuda_stream));
}

void fpr_sampler_verify_decide(
    int64_t* sampled, int64_t sampled_stride, int32_t* num_sampled, int32_t* tau,
    const float* g1, const float* g2, const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int T, const int32_t* cs, const int32_t* ce,
    const int32_t* req_idx, const int64_t* pos, const float* temp, const int64_t* seeds,
    int num_reqs, int TP, void* cuda_stream) {
    fpr::pure::sampler_verify_decide(
        sampled, sampled_stride, num_sampled, tau, g1, g2, vp_logit, vp_lse, vp_stride,
        draft_tok, T, cs, ce, req_idx, pos, temp, seeds, num_reqs, TP, static_cast<cudaStream_t>(cuda_stream));
}

void fpr_sampler_verify_resample_bf16(
    float* out3, const int32_t* tau, const float* g1,
    const void* logits_bf16, int64_t logits_stride,
    const void* cache_bf16, int64_t cache_stride_0, int64_t cache_stride_1,
    const float* vp_logit, const float* vp_lse, int64_t vp_stride,
    const int64_t* draft_tok, int T, const int32_t* row_req, const int32_t* row_local,
    const int64_t* pos, const float* temp, const int64_t* seeds,
    const int32_t* bitmask, int64_t bm_stride,
    int num_reqs, int local_vocab, int vocab_start, int TP, void* cuda_stream) {
    fpr::pure::sampler_verify_resample_bf16(
        out3, tau, g1, logits_bf16, logits_stride, cache_bf16, cache_stride_0, cache_stride_1,
        vp_logit, vp_lse, vp_stride, draft_tok, T, row_req, row_local, pos, temp, seeds,
        bitmask, bm_stride, num_reqs, local_vocab, vocab_start, TP, static_cast<cudaStream_t>(cuda_stream));
}

void fpr_sampler_verify_finish(
    int64_t* sampled, int64_t sampled_stride, const int32_t* num_sampled, int64_t* last_tok,
    const float* g3, int num_reqs, const int32_t* req_idx, const float* temp,
    int TP, void* cuda_stream) {
    fpr::pure::sampler_verify_finish(
        sampled, sampled_stride, num_sampled, last_tok, g3, num_reqs, req_idx, temp, TP,
        static_cast<cudaStream_t>(cuda_stream));
}

void fpr_sampler_draft_noise(
    float* noise, int64_t noise_stride_slot, int64_t noise_stride_row,
    const int32_t* idx, int64_t idx_stride_row, int64_t idx_stride_col,
    const int64_t* sample_pos, int64_t pos_stride_row, int64_t pos_stride_col,
    const int64_t* seeds, const float* temp,
    int n_reqs, int n_spec, int local_vocab, int vocab_start, void* cuda_stream) {
    fpr::pure::sampler_draft_noise(
        noise, noise_stride_slot, noise_stride_row, idx, idx_stride_row, idx_stride_col,
        sample_pos, pos_stride_row, pos_stride_col, seeds, temp,
        n_reqs, n_spec, local_vocab, vocab_start, static_cast<cudaStream_t>(cuda_stream));
}

void fpr_sampler_draft3_local_bf16(
    float* d_out, const void* base_bf16, int64_t base_stride,
    const void* bias_bf16, int64_t bias_stride,
    const float* noise, int64_t noise_stride,
    void* cache_bf16, int64_t cache_stride_0, int64_t cache_stride_1, int col,
    const int32_t* idx, int64_t idx_stride, const float* temp,
    int rows, int local_vocab, int vocab_start, void* cuda_stream) {
    fpr::pure::sampler_draft3_local_bf16(
        d_out, base_bf16, base_stride, bias_bf16, bias_stride, noise, noise_stride,
        cache_bf16, cache_stride_0, cache_stride_1, col, idx, idx_stride, temp,
        rows, local_vocab, vocab_start, static_cast<cudaStream_t>(cuda_stream));
}

void fpr_sampler_draft_combine_bf16(
    const float* gathered, int rows, int64_t* draft_tokens, int64_t tokens_stride, int col,
    void* emb_out_bf16, int64_t emb_stride, const void* w1_bf16,
    const int32_t* idx, int64_t idx_stride,
    float* token_logit, float* lse, int64_t vp_stride,
    int sink_slot, int TP, int rank, void* cuda_stream) {
    fpr::pure::sampler_draft_combine_bf16(
        gathered, rows, draft_tokens, tokens_stride, col,
        emb_out_bf16, emb_stride, w1_bf16, idx, idx_stride,
        token_logit, lse, vp_stride, sink_slot, TP, rank, static_cast<cudaStream_t>(cuda_stream));
}

}  // extern "C"
