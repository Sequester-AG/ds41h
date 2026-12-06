// cuda_ops_pure.cu -- Pure CUDA 13 + cuBLASLt linear algebra and utility kernels.
// ZERO Python, ZERO libtorch, ZERO Triton.

#include "cuda_ops_pure.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace fpr::pure {

// -----------------------------------------------------------------------------
// CublasLtPure implementation with per-device cached descriptors & heuristics
// -----------------------------------------------------------------------------

namespace {

struct LtPlanKey {
    uint8_t op_kind;   // 0 = TN BF16, 1 = NN BF16, 2 = TN FP8 E4M3 rowwise-scaled
    uint8_t out_type;  // 0 = BF16, 1 = F32
    int64_t G, M, N, K;
    int64_t ldA, strideA, ldB, strideB, ldD, strideD;
    bool operator==(const LtPlanKey& o) const {
        return op_kind == o.op_kind && out_type == o.out_type &&
               G == o.G && M == o.M && N == o.N && K == o.K &&
               ldA == o.ldA && strideA == o.strideA &&
               ldB == o.ldB && strideB == o.strideB &&
               ldD == o.ldD && strideD == o.strideD;
    }
};

struct LtPlanEntry {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr;
    cublasLtMatrixLayout_t layout_a = nullptr;
    cublasLtMatrixLayout_t layout_d = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct LtPlanCache {
    static constexpr uint32_t kCap = 8192;  // power-of-two flat open-addressed POD table (0 heap nodes!)
    static constexpr uint32_t kMask = kCap - 1;
    uint32_t count = 0;
    uint8_t used[kCap] = {};
    LtPlanKey keys[kCap] = {};
    LtPlanEntry vals[kCap] = {};

    static uint32_t hash_key(const LtPlanKey& k) noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix((uint64_t(k.op_kind) << 8) | k.out_type);
        mix(uint64_t(k.G)); mix(uint64_t(k.M)); mix(uint64_t(k.N)); mix(uint64_t(k.K));
        mix(uint64_t(k.ldA)); mix(uint64_t(k.strideA));
        mix(uint64_t(k.ldB)); mix(uint64_t(k.strideB));
        mix(uint64_t(k.ldD)); mix(uint64_t(k.strideD));
        h ^= h >> 33;
        return static_cast<uint32_t>(h);
    }

    const LtPlanEntry* find(const LtPlanKey& k) const noexcept {
        uint32_t idx = hash_key(k) & kMask;
        for (uint32_t step = 0; step < kCap; ++step) {
            if (!used[idx]) return nullptr;
            if (keys[idx] == k) return &vals[idx];
            idx = (idx + 1u) & kMask;
        }
        return nullptr;
    }

    const LtPlanEntry* insert(const LtPlanKey& k, const LtPlanEntry& v) noexcept {
        if (count >= (kCap * 3u) / 4u) clear();
        uint32_t idx = hash_key(k) & kMask;
        for (uint32_t step = 0; step < kCap; ++step) {
            if (!used[idx] || keys[idx] == k) {
                if (!used[idx]) ++count;
                used[idx] = 1;
                keys[idx] = k;
                vals[idx] = v;
                return &vals[idx];
            }
            idx = (idx + 1u) & kMask;
        }
        return nullptr;
    }

    void clear() {
        for (uint32_t i = 0; i < kCap; ++i) {
            if (!used[i]) continue;
            if (vals[i].layout_d) cublasLtMatrixLayoutDestroy(vals[i].layout_d);
            if (vals[i].layout_a) cublasLtMatrixLayoutDestroy(vals[i].layout_a);
            if (vals[i].layout_b) cublasLtMatrixLayoutDestroy(vals[i].layout_b);
            if (vals[i].op_desc) cublasLtMatmulDescDestroy(vals[i].op_desc);
            used[i] = 0;
        }
        count = 0;
    }
    ~LtPlanCache() { clear(); }
};

const LtPlanEntry* get_or_build_plan(cublasLtHandle_t handle, size_t ws_bytes, LtPlanCache* cache, const LtPlanKey& key,
                                     const void* a_scale_hint = nullptr, const void* b_scale_hint = nullptr) {
    if (const LtPlanEntry* hit = cache->find(key)) return hit;

    LtPlanEntry e{};
    cublasLtMatmulPreference_t pref = nullptr;
    cublasOperation_t op_a = (key.op_kind == 1) ? CUBLAS_OP_N : CUBLAS_OP_T;
    cublasOperation_t op_b = CUBLAS_OP_N;
    cudaDataType_t dt_in = (key.op_kind == 2) ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    cudaDataType_t dt_out = (key.out_type == 0) ? CUDA_R_16BF : CUDA_R_32F;
    int32_t batch = static_cast<int32_t>(key.G);

    bool ok = false;
    do {
        if (cublasLtMatmulDescCreate(&e.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulDescSetAttribute(e.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulDescSetAttribute(e.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) != CUBLAS_STATUS_SUCCESS) break;
        if (key.op_kind == 2) {
            int8_t fast_accum = 1;
            int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
            if (cublasLtMatmulDescSetAttribute(e.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) != CUBLAS_STATUS_SUCCESS) break;
            if (cublasLtMatmulDescSetAttribute(e.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) != CUBLAS_STATUS_SUCCESS) break;
            if (cublasLtMatmulDescSetAttribute(e.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) != CUBLAS_STATUS_SUCCESS) break;
            if (cublasLtMatmulDescSetAttribute(e.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_hint, sizeof(a_scale_hint)) != CUBLAS_STATUS_SUCCESS) break;
            if (cublasLtMatmulDescSetAttribute(e.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_hint, sizeof(b_scale_hint)) != CUBLAS_STATUS_SUCCESS) break;
        }

        if (key.op_kind != 1) {
            if (cublasLtMatrixLayoutCreate(&e.layout_b, dt_in, key.K, key.N, key.ldB) != CUBLAS_STATUS_SUCCESS) break;
        } else {
            if (cublasLtMatrixLayoutCreate(&e.layout_b, dt_in, key.N, key.K, key.ldB) != CUBLAS_STATUS_SUCCESS) break;
        }
        if (cublasLtMatrixLayoutCreate(&e.layout_a, dt_in, key.K, key.M, key.ldA) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&e.layout_d, dt_out, key.N, key.M, key.ldD) != CUBLAS_STATUS_SUCCESS) break;

        if (key.G > 1) {
            cublasLtMatrixLayoutSetAttribute(e.layout_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(e.layout_a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(e.layout_d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(e.layout_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &key.strideB, sizeof(key.strideB));
            cublasLtMatrixLayoutSetAttribute(e.layout_a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &key.strideA, sizeof(key.strideA));
            cublasLtMatrixLayoutSetAttribute(e.layout_d, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &key.strideD, sizeof(key.strideD));
        }

        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &ws_bytes, sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS) break;

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(handle, e.op_desc, e.layout_b, e.layout_a, e.layout_d, e.layout_d,
                                           pref, 1, &heur, &returned) != CUBLAS_STATUS_SUCCESS || returned == 0) {
            break;
        }
        e.algo = heur.algo;
        ok = true;
    } while (false);

    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (!ok) {
        if (e.layout_d) cublasLtMatrixLayoutDestroy(e.layout_d);
        if (e.layout_a) cublasLtMatrixLayoutDestroy(e.layout_a);
        if (e.layout_b) cublasLtMatrixLayoutDestroy(e.layout_b);
        if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
        return nullptr;
    }
    return cache->insert(key, e);
}

}  // namespace

CublasLtPure::~CublasLtPure() {
    if (plan_cache_) {
        delete static_cast<LtPlanCache*>(plan_cache_);
        plan_cache_ = nullptr;
    }
    if (device_ >= 0) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(device_);
        if (workspace_) cudaFree(workspace_);
        if (handle_) cublasLtDestroy(static_cast<cublasLtHandle_t>(handle_));
        cudaSetDevice(prev);
    }
    workspace_ = nullptr;
    handle_ = nullptr;
    device_ = -1;
}

bool CublasLtPure::init(int device, size_t workspace_bytes) {
    device_ = device;
    workspace_bytes_ = workspace_bytes;
    int prev = 0;
    cudaGetDevice(&prev);
    if (cudaSetDevice(device) != cudaSuccess) return false;

    cublasLtHandle_t h = nullptr;
    if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        cudaSetDevice(prev);
        return false;
    }
    void* ws = nullptr;
    if (workspace_bytes > 0 && cudaMalloc(&ws, workspace_bytes) != cudaSuccess) {
        cublasLtDestroy(h);
        cudaSetDevice(prev);
        return false;
    }
    handle_ = h;
    workspace_ = ws;
    if (!plan_cache_) plan_cache_ = new LtPlanCache();
    cudaSetDevice(prev);
    return true;
}

bool CublasLtPure::gemm_bf16_tn(cudaStream_t stream,
                                int64_t M, int64_t N, int64_t K,
                                const void* A, int64_t ldA,
                                const void* B, int64_t ldB,
                                void* D, int64_t ldD,
                                float alpha, float beta) const {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    auto handle = static_cast<cublasLtHandle_t>(handle_);
    auto* cache = static_cast<LtPlanCache*>(plan_cache_);
    const LtPlanEntry* p = get_or_build_plan(handle, workspace_bytes_, cache,
                                             LtPlanKey{0, 0, 1, M, N, K, ldA, 0, ldB, 0, ldD, 0});
    if (!p) return false;
    return cublasLtMatmul(handle, p->op_desc, &alpha, B, p->layout_b, A, p->layout_a,
                          &beta, D, p->layout_d, D, p->layout_d,
                          &p->algo, workspace_, workspace_bytes_, stream) == CUBLAS_STATUS_SUCCESS;
}

bool CublasLtPure::gemm_bf16_tn_f32out(cudaStream_t stream,
                                       int64_t M, int64_t N, int64_t K,
                                       const void* A_bf16, int64_t ldA,
                                       const void* B_bf16, int64_t ldB,
                                       float* D_f32, int64_t ldD,
                                       float alpha, float beta) const {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    auto handle = static_cast<cublasLtHandle_t>(handle_);
    auto* cache = static_cast<LtPlanCache*>(plan_cache_);
    const LtPlanEntry* p = get_or_build_plan(handle, workspace_bytes_, cache,
                                             LtPlanKey{0, 1, 1, M, N, K, ldA, 0, ldB, 0, ldD, 0});
    if (!p) return false;
    return cublasLtMatmul(handle, p->op_desc, &alpha, B_bf16, p->layout_b, A_bf16, p->layout_a,
                          &beta, D_f32, p->layout_d, D_f32, p->layout_d,
                          &p->algo, workspace_, workspace_bytes_, stream) == CUBLAS_STATUS_SUCCESS;
}

bool CublasLtPure::gemm_bf16_tn_batched(cudaStream_t stream,
                                        int64_t G, int64_t M, int64_t N, int64_t K,
                                        const void* A, int64_t strideA, int64_t ldA,
                                        const void* B, int64_t strideB, int64_t ldB,
                                        void* D, int64_t strideD, int64_t ldD,
                                        float alpha, float beta) const {
    if (G <= 0 || M <= 0 || N <= 0 || K <= 0) return true;
    auto handle = static_cast<cublasLtHandle_t>(handle_);
    auto* cache = static_cast<LtPlanCache*>(plan_cache_);
    const LtPlanEntry* p = get_or_build_plan(handle, workspace_bytes_, cache,
                                             LtPlanKey{0, 0, G, M, N, K, ldA, strideA, ldB, strideB, ldD, strideD});
    if (!p) return false;
    return cublasLtMatmul(handle, p->op_desc, &alpha, B, p->layout_b, A, p->layout_a,
                          &beta, D, p->layout_d, D, p->layout_d,
                          &p->algo, workspace_, workspace_bytes_, stream) == CUBLAS_STATUS_SUCCESS;
}

bool CublasLtPure::gemm_bf16_nn_batched(cudaStream_t stream,
                                        int64_t G, int64_t M, int64_t N, int64_t K,
                                        const void* A, int64_t strideA, int64_t ldA,
                                        const void* B, int64_t strideB, int64_t ldB,
                                        void* D, int64_t strideD, int64_t ldD,
                                        float alpha, float beta) const {
    if (G <= 0 || M <= 0 || N <= 0 || K <= 0) return true;
    auto handle = static_cast<cublasLtHandle_t>(handle_);
    auto* cache = static_cast<LtPlanCache*>(plan_cache_);
    const LtPlanEntry* p = get_or_build_plan(handle, workspace_bytes_, cache,
                                             LtPlanKey{1, 0, G, M, N, K, ldA, strideA, ldB, strideB, ldD, strideD});
    if (!p) return false;
    return cublasLtMatmul(handle, p->op_desc, &alpha, B, p->layout_b, A, p->layout_a,
                          &beta, D, p->layout_d, D, p->layout_d,
                          &p->algo, workspace_, workspace_bytes_, stream) == CUBLAS_STATUS_SUCCESS;
}

bool CublasLtPure::gemm_fp8_rowwise_tn(cudaStream_t stream,
                                       int64_t M, int64_t N, int64_t K,
                                       const void* A_fp8, int64_t ldA, const float* A_scale,
                                       const void* B_fp8, int64_t ldB, const float* B_scale,
                                       void* D_bf16, int64_t ldD) const {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    auto handle = static_cast<cublasLtHandle_t>(handle_);
    auto* cache = static_cast<LtPlanCache*>(plan_cache_);
    // Column-major mapping: op_a = B[K, N]^T (scaled by B_scale[N]), op_b = A[K, M] (scaled by A_scale[M])
    const LtPlanEntry* p = get_or_build_plan(handle, workspace_bytes_, cache,
                                             LtPlanKey{2, 0, 1, M, N, K, ldA, 0, ldB, 0, ldD, 0},
                                             B_scale, A_scale);
    if (!p) return false;
    if (cublasLtMatmulDescSetAttribute(p->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_scale, sizeof(B_scale)) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatmulDescSetAttribute(p->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_scale, sizeof(A_scale)) != CUBLAS_STATUS_SUCCESS) return false;
    float alpha = 1.0f, beta = 0.0f;
    return cublasLtMatmul(handle, p->op_desc, &alpha, B_fp8, p->layout_b, A_fp8, p->layout_a,
                          &beta, nullptr, p->layout_d, D_bf16, p->layout_d,
                          &p->algo, workspace_, workspace_bytes_, stream) == CUBLAS_STATUS_SUCCESS;
}

// -----------------------------------------------------------------------------
// Pure CUDA utility kernels
// -----------------------------------------------------------------------------

namespace {

__global__ void __launch_bounds__(256) k_embed_lookup_bf16(const int32_t* __restrict__ ids,
                                                           const __nv_bfloat16* __restrict__ table,
                                                           __nv_bfloat16* __restrict__ out,
                                                           int32_t T, int32_t D, int32_t hc_mult, int32_t vocab) {
    const int row = blockIdx.x;
    if (row >= T) return;
    int32_t tok = ids[row];
    if (tok < 0 || tok >= vocab) tok = 0;
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(table + static_cast<int64_t>(tok) * D);
        uint4* dst4 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * hc_mult * D);
        for (int d = threadIdx.x; d < D8; d += blockDim.x) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(src4 + d));
            #pragma unroll
            for (int c = 0; c < hc_mult; ++c) {
                dst4[static_cast<int64_t>(c) * D8 + d] = v;
            }
        }
        return;
    }
    const __nv_bfloat16* src = table + static_cast<int64_t>(tok) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        for (int c = 0; c < hc_mult; ++c) {
            out[(static_cast<int64_t>(row) * hc_mult + c) * D + d] = v;
        }
    }
}

__global__ void __launch_bounds__(256) k_expand_decode_meta(
    int32_t R_b, int32_t S_b, int32_t S_cur, int32_t rps,
    int32_t ld_bt, int32_t need_bt_row,
    const int64_t* __restrict__ pos_d,
    const int64_t* __restrict__ comp_slot_cr1_d,
    const int32_t* __restrict__ bt_d,
    const int64_t* __restrict__ win_base_seq_d,
    const int32_t* __restrict__ win_pages_seq_d,
    const int32_t* __restrict__ ring_slot_seq_d,
    const int32_t* __restrict__ row0_seq_d,
    int32_t* __restrict__ seq_of_row_d,
    int32_t* __restrict__ qsl_d,
    int32_t* __restrict__ bt_row_d,
    int64_t* __restrict__ comp_slot_cr2_d,
    int64_t* __restrict__ ring_slot_d,
    int32_t* __restrict__ comp_len_cr1_d,
    int32_t* __restrict__ comp_len_cr2_d,
    int32_t* __restrict__ idx_nb_lens_d,
    int32_t* __restrict__ win_indices_d,
    int32_t* __restrict__ win_len_d) {
    // 1 CTA per row (blockIdx.x in [0, R_b)), 128 threads/CTA: expands 128 window indices + bt_row in parallel!
    const int32_t row = blockIdx.x;
    if (row == 0) {
        for (int32_t s = threadIdx.x; s <= S_b; s += blockDim.x) {
            qsl_d[s] = (s < S_cur) ? row0_seq_d[s] : (s * rps);
        }
    }
    if (row >= R_b) return;
    const int32_t s = row / rps;
    const bool is_real = (s < S_cur);
    const int64_t p = pos_d[row];
    const int64_t w_lo = (p > 127) ? (p - 127) : 0;
    const int32_t w_cnt = is_real ? static_cast<int32_t>(p - w_lo + 1) : 1;

    if (threadIdx.x == 0) {
        seq_of_row_d[row] = s;
        if (is_real) {
            const int64_t ps = comp_slot_cr1_d[row];
            comp_slot_cr2_d[row] = (ps >= 0) ? ((ps >> 7) * 64 + ((ps & 127) >> 1)) : -1;
            const int32_t cl1 = static_cast<int32_t>(p + 1);
            comp_len_cr1_d[row] = cl1;
            comp_len_cr2_d[row] = cl1 >> 1;
            idx_nb_lens_d[row] = (cl1 + 7) >> 3;
            const int32_t rslot = ring_slot_seq_d[s];
            ring_slot_d[row] = (rslot >= 0) ? (static_cast<int64_t>(rslot) * 8 + (p & 7)) : -1;
            win_len_d[row] = w_cnt;
        } else {
            comp_slot_cr2_d[row] = -1;
            comp_len_cr1_d[row] = 1;
            comp_len_cr2_d[row] = 0;
            idx_nb_lens_d[row] = 1;
            ring_slot_d[row] = -1;
            win_len_d[row] = 1;
        }
    }

    // Expand 128 window indices in parallel across lanes 0..127
    if (threadIdx.x < 128) {
        int32_t val = -1;
        if (is_real) {
            if (threadIdx.x < w_cnt) {
                const int64_t kv_pos = w_lo + threadIdx.x;
                const int64_t blk = kv_pos >> 5;
                const int32_t off = static_cast<int32_t>(kv_pos & 31);
                const int64_t wbase = win_base_seq_d[s];
                const int64_t idx = blk - wbase;
                const int32_t pg = (idx >= 0 && idx < 8) ? win_pages_seq_d[static_cast<int64_t>(s) * 8 + idx] : -1;
                val = (pg >= 0) ? (pg * 32 + off) : -1;
            }
        } else if (threadIdx.x == 0) {
            val = 0;
        }
        win_indices_d[static_cast<int64_t>(row) * 128 + threadIdx.x] = val;
    }

    // Expand bt_row_d[row, 0..ld_bt) = bt_d[s, 0..ld_bt)
    if (need_bt_row) {
        const int32_t* src_bt = bt_d + static_cast<int64_t>(s) * ld_bt;
        int32_t* dst_bt = bt_row_d + static_cast<int64_t>(row) * ld_bt;
        for (int32_t j = threadIdx.x; j < ld_bt; j += blockDim.x) {
            dst_bt[j] = is_real ? src_bt[j] : 0;
        }
    }
}

__global__ void k_scatter_mm_bf16(const int32_t* __restrict__ dst_rows,
                                  const __nv_bfloat16* __restrict__ mm,
                                  __nv_bfloat16* __restrict__ rs,
                                  int32_t n_mm, int32_t D, int32_t hc_mult) {
    const int i = blockIdx.x;
    if (i >= n_mm) return;
    const int32_t row = dst_rows[i];
    if (row < 0) return;
    const __nv_bfloat16* src = mm + static_cast<int64_t>(i) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        for (int c = 0; c < hc_mult; ++c) {
            rs[(static_cast<int64_t>(row) * hc_mult + c) * D + d] = v;
        }
    }
}

__global__ void k_rmsnorm_bf16(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int32_t T, int32_t D, float eps) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * D;
    __nv_bfloat16* orow = out + static_cast<int64_t>(row) * D;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sum_sq += v * v;
    }
    // Warp + block reduction
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffffu, val, off);
        if (lane == 0) smem[0] = rsqrtf(val / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]);
        orow[d] = __float2bfloat16(v);
    }
}

__device__ __forceinline__ uint4 ptx_ld_cs_v4(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint16_t ptx_cvt_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
                 : "=h"(out)
                 : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float ptx_rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__global__ void __launch_bounds__(256) k_fp8_act_quant_128(const __nv_bfloat16* __restrict__ x,
                                                           __nv_fp8_e4m3* __restrict__ xq,
                                                           float* __restrict__ xs,
                                                           int32_t M, int32_t K, int32_t sfa_stride) {
    // Half-warp (16 threads) per (row m, 128-elem group gb): 16B uint4 streaming load -> PTX e4m3x2 -> 8B uint2 store!
    const int64_t num_groups = K >> 7;
    const int64_t gidx = (static_cast<int64_t>(blockIdx.x) << 4) + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    if (gidx >= static_cast<int64_t>(M) * num_groups) return;

    const int32_t m = static_cast<int32_t>(gidx / num_groups);
    const int32_t gb = static_cast<int32_t>(gidx - static_cast<int64_t>(m) * num_groups);
    const int64_t base8 = (static_cast<int64_t>(m) * (K >> 3)) + (static_cast<int64_t>(gb) << 4) + lane16;

    const uint4 raw = ptx_ld_cs_v4(reinterpret_cast<const uint4*>(x) + base8);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

    float amax = fmaxf(fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))),
                       fmaxf(fmaxf(fabsf(f45.x), fabsf(f45.y)), fmaxf(fabsf(f67.x), fabsf(f67.y))));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    const float inv_s = ptx_rcp_approx(scale);

    const uint16_t p01 = ptx_cvt_e4m3x2(f01.x * inv_s, f01.y * inv_s);
    const uint16_t p23 = ptx_cvt_e4m3x2(f23.x * inv_s, f23.y * inv_s);
    const uint16_t p45 = ptx_cvt_e4m3x2(f45.x * inv_s, f45.y * inv_s);
    const uint16_t p67 = ptx_cvt_e4m3x2(f67.x * inv_s, f67.y * inv_s);
    uint2 out8;
    out8.x = static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
    out8.y = static_cast<uint32_t>(p45) | (static_cast<uint32_t>(p67) << 16);
    reinterpret_cast<uint2*>(xq)[base8] = out8;

    if (lane16 == 0) {
        xs[static_cast<int64_t>(gb) * sfa_stride + m] = scale;
    }
}

__global__ void k_apply_bitmask_f32(float* __restrict__ logits,
                                    const int32_t* __restrict__ bitmask,
                                    int32_t T, int32_t V, int32_t words) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * V;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / V);
    const int32_t v = static_cast<int32_t>(idx % V);
    const int32_t w = bitmask[static_cast<int64_t>(r) * words + (v >> 5)];
    if (((w >> (v & 31)) & 1) == 0) {
        logits[idx] = -INFINITY;
    }
}

__global__ void k_argmax_f32(const float* __restrict__ logits,
                             int32_t* __restrict__ out_ids,
                             int32_t T, int32_t V) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const float* lr = logits + static_cast<int64_t>(row) * V;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = lr[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        best_v = (lane < nwarps) ? sv[lane] : -INFINITY;
        best_i = (lane < nwarps) ? si[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_ids[row] = best_i;
    }
}

__global__ void k_gather_rows_bf16(const __nv_bfloat16* __restrict__ src,
                                   const int32_t* __restrict__ indices,
                                   __nv_bfloat16* __restrict__ out,
                                   int32_t n, int32_t D) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int32_t srow = indices[i];
    const __nv_bfloat16* sp = src + static_cast<int64_t>(srow) * D;
    __nv_bfloat16* dp = out + static_cast<int64_t>(i) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dp[d] = sp[d];
}

__global__ void k_add_bf16(const __nv_bfloat16* __restrict__ a,
                           const __nv_bfloat16* __restrict__ b,
                           __nv_bfloat16* __restrict__ out,
                           int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

__global__ void k_swiglu_bf16(const __nv_bfloat16* __restrict__ gu,
                              __nv_bfloat16* __restrict__ out,
                              int32_t T, int32_t inter_dim, float limit) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * inter_dim;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / inter_dim);
    const int32_t d = static_cast<int32_t>(idx % inter_dim);
    const int64_t row_off = static_cast<int64_t>(r) * (2 * inter_dim);
    float g = __bfloat162float(gu[row_off + d]);
    float u = __bfloat162float(gu[row_off + inter_dim + d]);
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(silu * u);
}

}  // namespace

cudaError_t launch_embed_lookup_bf16(cudaStream_t stream,
                                     const int32_t* token_ids,
                                     const void* embed_table_bf16,
                                     void* out_bf16,
                                     int32_t T, int32_t D, int32_t hc_mult,
                                     int32_t vocab_size) {
    if (T <= 0) return cudaSuccess;
    k_embed_lookup_bf16<<<T, 256, 0, stream>>>(
        token_ids,
        static_cast<const __nv_bfloat16*>(embed_table_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        T, D, hc_mult, vocab_size);
    return cudaGetLastError();
}

cudaError_t launch_scatter_mm_bf16(cudaStream_t stream,
                                   const int32_t* dst_rows,
                                   const void* mm_embeds_bf16,
                                   void* rs_bf16,
                                   int32_t n_mm, int32_t D, int32_t hc_mult) {
    if (n_mm <= 0) return cudaSuccess;
    k_scatter_mm_bf16<<<n_mm, 256, 0, stream>>>(
        dst_rows,
        static_cast<const __nv_bfloat16*>(mm_embeds_bf16),
        static_cast<__nv_bfloat16*>(rs_bf16),
        n_mm, D, hc_mult);
    return cudaGetLastError();
}

cudaError_t launch_rmsnorm_bf16(cudaStream_t stream,
                                const void* x_bf16,
                                const void* w_bf16,
                                void* out_bf16,
                                int32_t T, int32_t D, float eps) {
    if (T <= 0) return cudaSuccess;
    k_rmsnorm_bf16<<<T, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(w_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        T, D, eps);
    return cudaGetLastError();
}

cudaError_t launch_fp8_act_quant_128(cudaStream_t stream,
                                     const void* x_bf16,
                                     void* xq_fp8,
                                     float* xs_f32,
                                     int32_t M, int32_t K, int32_t sfa_stride) {
    if (M <= 0 || K <= 0) return cudaSuccess;
    const int64_t total_groups = static_cast<int64_t>(M) * (K / 128);
    constexpr int kGroupsPerBlk = 16;  // 256 threads / 16 threads per group
    const int grid = static_cast<int>((total_groups + kGroupsPerBlk - 1) / kGroupsPerBlk);
    k_fp8_act_quant_128<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<__nv_fp8_e4m3*>(xq_fp8),
        xs_f32, M, K, sfa_stride);
    return cudaGetLastError();
}

cudaError_t launch_apply_bitmask_f32(cudaStream_t stream,
                                     float* logits_f32,
                                     const int32_t* bitmask_i32,
                                     int32_t T, int32_t V, int32_t words) {
    if (T <= 0 || V <= 0) return cudaSuccess;
    const int64_t total = static_cast<int64_t>(T) * V;
    const int grid = static_cast<int>((total + 255) / 256);
    k_apply_bitmask_f32<<<grid, 256, 0, stream>>>(logits_f32, bitmask_i32, T, V, words);
    return cudaGetLastError();
}

cudaError_t launch_argmax_f32(cudaStream_t stream,
                              const float* logits_f32,
                              int32_t* out_ids,
                              int32_t T, int32_t V) {
    if (T <= 0 || V <= 0) return cudaSuccess;
    k_argmax_f32<<<T, 256, 0, stream>>>(logits_f32, out_ids, T, V);
    return cudaGetLastError();
}

cudaError_t launch_gather_rows_bf16(cudaStream_t stream,
                                    const void* src_bf16,
                                    const int32_t* indices,
                                    void* out_bf16,
                                    int32_t n, int32_t D) {
    if (n <= 0) return cudaSuccess;
    k_gather_rows_bf16<<<n, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), indices,
        static_cast<__nv_bfloat16*>(out_bf16), n, D);
    return cudaGetLastError();
}

cudaError_t launch_add_bf16(cudaStream_t stream,
                            const void* a_bf16,
                            const void* b_bf16,
                            void* out_bf16,
                            int64_t n) {
    if (n <= 0) return cudaSuccess;
    const int grid = static_cast<int>((n + 255) / 256);
    k_add_bf16<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(b_bf16),
        static_cast<__nv_bfloat16*>(out_bf16), n);
    return cudaGetLastError();
}

cudaError_t launch_swiglu_bf16(cudaStream_t stream,
                               const void* gate_up_bf16,
                               void* out_bf16,
                               int32_t T, int32_t inter_dim, float limit) {
    if (T <= 0 || inter_dim <= 0) return cudaSuccess;
    const int64_t total = static_cast<int64_t>(T) * inter_dim;
    const int grid = static_cast<int>((total + 255) / 256);
    k_swiglu_bf16<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up_bf16),
        static_cast<__nv_bfloat16*>(out_bf16), T, inter_dim, limit);
    return cudaGetLastError();
}

namespace {

__global__ void k_router_top6_pure(const float* __restrict__ logits,
                                   const float* __restrict__ bias,
                                   uint8_t* __restrict__ row,
                                   int32_t T, float route_scale,
                                   const int32_t* __restrict__ ptok_in,
                                   const uint8_t* __restrict__ valid_mask) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= T) return;
    if (valid_mask && !valid_mask[warp]) {
        // Exact match to moe_raw.cu:1560: padding row = ids -1, weights 0, prescale 0, pad 0
        if (lane < 16) {
            reinterpret_cast<uint32_t*>(row + static_cast<size_t>(warp) * 64)[lane] =
                (lane < 6) ? 0xFFFFFFFFu : 0u;
        }
        return;
    }

    constexpr int NEXP = 384;
    float sc[12], sel[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int e = i * 32 + lane;
        const float x = logits[static_cast<size_t>(warp) * NEXP + e];
        sc[i] = sqrtf(x > 20.0f ? x : log1pf(expf(x)));
        sel[i] = sc[i] + bias[e];
    }

    float pick[6];
    int pid[6];
    unsigned taken = 0;
#pragma unroll
    for (int r = 0; r < 6; ++r) {
        float bv = -INFINITY;
        int bi = 1 << 30;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            if (!((taken >> i) & 1) && sel[i] > bv) {
                bv = sel[i];
                bi = i * 32 + lane;
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        pid[r] = bi;
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        float sr = 0.0f;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            if (i * 32 + lane == bi) sr = sc[i];
        }
        pick[r] = __shfl_sync(0xffffffffu, sr, bi & 31);
    }

    if (lane == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < 6; ++r) sum += pick[r];
        const float inv = route_scale / (sum + 1e-20f);
        uint8_t* dst = row + static_cast<size_t>(warp) * 64;
        int32_t* dst_ids = reinterpret_cast<int32_t*>(dst);
        float* dst_wts = reinterpret_cast<float*>(dst + 24);
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            dst_ids[r] = pid[r];
            dst_wts[r] = pick[r] * inv;
        }
        int32_t* dst_meta = reinterpret_cast<int32_t*>(dst + 48);
        dst_meta[0] = ptok_in ? ptok_in[warp] : 0;
        dst_meta[1] = 0;
        dst_meta[2] = 0;
        dst_meta[3] = 0;
    }
}

__global__ void k_mhc_init_mix(float* __restrict__ post,
                               float* __restrict__ comb,
                               float* __restrict__ pre,
                               int32_t R) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    float* p = post + static_cast<size_t>(r) * 4;
    float* c = comb + static_cast<size_t>(r) * 16;
    float* pr = pre + static_cast<size_t>(r) * 4;
    p[0] = 0.0f; p[1] = 0.0f; p[2] = 0.0f; p[3] = 0.0f;
    for (int i = 0; i < 16; ++i) c[i] = ((i / 4) == (i % 4)) ? 1.0f : 0.0f;
    // Exact match to engine.py:2029: layer-0 lag0 = [1, 0, 0, 0]
    pr[0] = 1.0f; pr[1] = 0.0f; pr[2] = 0.0f; pr[3] = 0.0f;
}

__global__ void k_argmax_val_f32(const float* __restrict__ logits,
                                 int32_t* __restrict__ out_ids,
                                 float* __restrict__ out_vals,
                                 int32_t T, int32_t V_shard, int32_t vocab_offset) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const float* lr = logits + static_cast<int64_t>(row) * V_shard;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V_shard; i += blockDim.x) {
        float v = lr[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        best_v = (lane < nwarps) ? sv[lane] : -INFINITY;
        best_i = (lane < nwarps) ? si[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_ids[row] = best_i + vocab_offset;
            out_vals[row] = best_v;
        }
    }
}

}  // namespace

cudaError_t launch_router_top6(cudaStream_t stream,
                               const float* logits_f32,
                               const float* bias_f32,
                               uint8_t* route_rows_u8,
                               int32_t T, float route_scale,
                               const int32_t* ptok_in,
                               const uint8_t* valid_mask) {
    if (T <= 0) return cudaSuccess;
    const int warps_per_blk = 8;
    const int grid = (T + warps_per_blk - 1) / warps_per_blk;
    k_router_top6_pure<<<grid, warps_per_blk * 32, 0, stream>>>(
        logits_f32, bias_f32, route_rows_u8, T, route_scale, ptok_in, valid_mask);
    return cudaGetLastError();
}

cudaError_t launch_mhc_init_mix(cudaStream_t stream,
                                float* post_f32,
                                float* comb_f32,
                                float* pre_f32,
                                int32_t R) {
    if (R <= 0) return cudaSuccess;
    k_mhc_init_mix<<<(R + 255) / 256, 256, 0, stream>>>(post_f32, comb_f32, pre_f32, R);
    return cudaGetLastError();
}

void prep_mhc_fnf_cpu(const float* fa_raw_24x20480, float* fnf_out) {
    // Exact CPU mirror of mhcf.cu prep_f():
    // Input: fa_raw [24, HC=4, NCH=160, CW=32]
    // Output: fnf [NCH=160, KS=16, NT=3, 32, 2]
    constexpr int HC = 4, NCH = 160, CW = 32, KS = 16, NT = 3;
    for (int ch = 0; ch < NCH; ++ch) {
        for (int s = 0; s < KS; ++s) {
            for (int nt = 0; nt < NT; ++nt) {
                for (int l = 0; l < 32; ++l) {
                    const int nn = 8 * nt + (l >> 2);
                    for (int q = 0; q < 2; ++q) {
                        const int kk = 8 * s + (l & 3) + 4 * q;  // in [0, HC*CW = 128)
                        const int hc = kk / CW;
                        const int cw = kk % CW;
                        const size_t src_idx =
                            ((static_cast<size_t>(nn) * HC + hc) * NCH + ch) * CW + cw;
                        const size_t dst_idx =
                            ((((static_cast<size_t>(ch) * KS + s) * NT + nt) * 32 + l) * 2 + q);
                        fnf_out[dst_idx] = fa_raw_24x20480[src_idx];
                    }
                }
            }
        }
    }
}

cudaError_t launch_argmax_val_f32(cudaStream_t stream,
                                  const float* logits_f32,
                                  int32_t* out_ids,
                                  float* out_vals,
                                  int32_t T, int32_t V_shard, int32_t vocab_offset) {
    if (T <= 0 || V_shard <= 0) return cudaSuccess;
    k_argmax_val_f32<<<T, 256, 0, stream>>>(logits_f32, out_ids, out_vals, T, V_shard, vocab_offset);
    return cudaGetLastError();
}

namespace {

// 1. Plain RoPE cos_sin table [max_pos, 64] (theta=10000, dim=64) for ratio-0 layers (L0, L1)
__global__ void k_build_cos_sin_c0(float* __restrict__ out, int32_t max_pos) {
    const int pos = blockIdx.x * blockDim.y + threadIdx.y;
    const int j = threadIdx.x;  // 0..31
    if (pos >= max_pos || j >= 32) return;
    const float inv_freq = 1.0f / powf(10000.0f, static_cast<float>(2 * j) / 64.0f);
    const float angle = static_cast<float>(pos) * inv_freq;
    float s = 0.0f, c = 0.0f;
    sincosf(angle, &s, &c);
    float* row = out + static_cast<int64_t>(pos) * 64;
    row[j] = c;
    row[32 + j] = s;
}

// Helper: 512-thread CTA RMSNorm + bf16 store (exact match to _store_latent)
__device__ __forceinline__ void d_store_latent_512(
    float val, int32_t t,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ latent,
    float eps) {
    // 512 threads: 16 warps, 1 dim per thread
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    float sq = val * val;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    __shared__ float sm[16];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 16) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) sm[0] = rsqrtf(s * (1.0f / 512.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];
    const float w = __bfloat162float(norm_weight[d]);
    latent[static_cast<int64_t>(t) * 512 + d] = __float2bfloat16(val * inv_rms * w);
}

// 2. Exact CUDA port of vLLM _fused_save_compress_norm_kernel (512 threads/CTA)
__global__ void k_compress_norm_512(
    const float* __restrict__ raw,
    const int64_t* __restrict__ positions,
    float* __restrict__ state,
    const int64_t* __restrict__ state_slots,
    const int32_t* __restrict__ qsl,
    const int32_t* __restrict__ req_ids,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ latent,
    int32_t num_tokens,
    int32_t num_reqs,
    int32_t state_block,
    int32_t compress_ratio,
    float eps) {
    const int pid = blockIdx.x;
    const int d = threadIdx.x;  // 0..511
    const int64_t raw_stride = 512 * compress_ratio;
    const int64_t state_row_stride = 1024;
    const int64_t state_stride = static_cast<int64_t>(state_block) * state_row_stride;

    if (compress_ratio == 2 && pid < num_reqs) {
        const int32_t start = qsl[pid];
        const int32_t end = qsl[pid + 1];
        if (start >= end) return;
        const int64_t sslot = state_slots[start];
        if (sslot < 0) return;
        const int64_t pos = positions[start];
        if (((pos + 1) & 1LL) == 0) {
            const float* ring = state + (sslot / state_block) * state_stride;
            const int64_t prev_off = ((pos - 1) % state_block + state_block) % state_block;
            const float* prev = ring + prev_off * state_row_stride;
            const float* curr = raw + static_cast<int64_t>(start) * raw_stride;
            const float kv_prev = prev[d];
            const float sc_prev = prev[512 + d];
            const float kv_curr = curr[d];
            const float sc_curr = curr[512 + d];
            // Ensure all lanes finish reading ring before tail store overwrites ring!
            __syncthreads();
            const float peak = fmaxf(sc_prev, sc_curr);
            const float wp = expf(sc_prev - peak);
            const float wc = expf(sc_curr - peak);
            const float pooled = (kv_prev * wp + kv_curr * wc) / (wp + wc);
            d_store_latent_512(pooled, start, norm_weight, latent, eps);
        } else {
            __syncthreads();
        }
        const int32_t n_rows = min(end - start, state_block);
        for (int32_t k = 0; k < n_rows; ++k) {
            const int32_t tok = end - n_rows + k;
            const int64_t sl = state_slots[tok];
            if (sl >= 0) {
                float* dst = state + (sl / state_block) * state_stride + (sl % state_block) * state_row_stride;
                const float* src = raw + static_cast<int64_t>(tok) * raw_stride;
                dst[d] = src[d];
                dst[512 + d] = src[512 + d];
            }
        }
        return;
    }

    int32_t t = (pid - num_reqs) * compress_ratio;
    if (compress_ratio == 2) {
        if (t >= num_tokens) return;
        t += static_cast<int32_t>((positions[t] + 1) & 1LL);
    }
    if (t >= num_tokens) return;
    const int64_t sslot = state_slots[t];
    if (sslot < 0) return;

    float pooled = 0.0f;
    if (compress_ratio == 1) {
        pooled = raw[static_cast<int64_t>(t) * raw_stride + d];
    } else {
        const int32_t rid = req_ids[t];
        if (t == qsl[rid]) return;
        const float* prev = raw + static_cast<int64_t>(t - 1) * raw_stride;
        const float* curr = raw + static_cast<int64_t>(t) * raw_stride;
        const float kv_prev = prev[d];
        const float sc_prev = prev[512 + d];
        const float kv_curr = curr[d];
        const float sc_curr = curr[512 + d];
        const float peak = fmaxf(sc_prev, sc_curr);
        const float wp = expf(sc_prev - peak);
        const float wc = expf(sc_curr - peak);
        pooled = (kv_prev * wp + kv_curr * wc) / (wp + wc);
    }
    d_store_latent_512(pooled, t, norm_weight, latent, eps);
}

// 3. Exact CUDA port of vLLM _rope_quant_insert_kernel (584-B V4 paged record, 512 threads/CTA)
__global__ void k_rope_quant_insert_v4_512(
    const __nv_bfloat16* __restrict__ latent,
    const int64_t* __restrict__ positions,
    const float* __restrict__ cos_sin,
    uint8_t* __restrict__ cache,
    const int64_t* __restrict__ cache_slots,
    int32_t num_tokens,
    int64_t cache_stride_bytes,
    int32_t cache_block,
    int32_t compress_ratio) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int64_t slot = cache_slots[t];
    if (slot < 0) return;
    const int64_t pos = positions[t];
    if (((pos + 1) % compress_ratio) != 0) return;

    const int d = threadIdx.x;  // 0..511
    const float val = __bfloat162float(latent[static_cast<int64_t>(t) * 512 + d]);

    uint8_t* page = cache + (slot / cache_block) * cache_stride_bytes;
    const int64_t tok_in_blk = slot % cache_block;
    uint8_t* values = page + tok_in_blk * 576;
    uint8_t* scales = page + static_cast<int64_t>(cache_block) * 576 + tok_in_blk * 8;

    // 8 groups of 64 dims -> 2 warps per group; compute amax per 64-elem group via shared mem
    const int grp = d >> 6;        // 0..7
    const int in_grp = d & 63;     // 0..63
    const int lane = d & 31;
    const int half = in_grp >> 5;  // 0 or 1
    float a = fabsf(val);
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    __shared__ float grp_max[8][2];
    if (lane == 0) grp_max[grp][half] = a;
    __syncthreads();

    if (d < 448) {
        const float amax = fmaxf(fmaxf(grp_max[grp][0], grp_max[grp][1]), 1e-4f);
        // Bit-exact IEEE-754 power-of-two ceil(amax / 448.0f) + exact reciprocal + PTX e4m3 convert
        const uint32_t xu = __float_as_uint(amax * (1.0f / 448.0f));
        const uint32_t eu = (xu + 0x007fffffu) & 0x7f800000u;
        const float inv_s = __uint_as_float(0x7f000000u - eu);
        const uint16_t packed = ptx_cvt_e4m3x2(val * inv_s, 0.0f);
        values[d] = static_cast<uint8_t>(packed & 0xffu);
        if (in_grp == 0) {
            scales[grp] = static_cast<uint8_t>(eu >> 23);
        }
    } else {
        if (d == 448) scales[7] = 0;
        // GPT-J interleaved RoPE on dims [448..511] (32 pairs) at compressed pos (pos / ratio) * ratio
        const int r = d - 448;      // 0..63
        const int pair = r >> 1;    // 0..31
        const int is_odd = r & 1;
        const int64_t cpos = (pos / compress_ratio) * compress_ratio;
        const float* cs = cos_sin + cpos * 64;
        const float c = cs[pair];
        const float s = cs[32 + pair];
        const float v_even = __bfloat162float(latent[static_cast<int64_t>(t) * 512 + 448 + pair * 2]);
        const float v_odd = __bfloat162float(latent[static_cast<int64_t>(t) * 512 + 448 + pair * 2 + 1]);
        const float rot = is_odd ? (v_odd * c + v_even * s) : (v_even * c - v_odd * s);
        __nv_bfloat16* rope_dst = reinterpret_cast<__nv_bfloat16*>(values + 448);
        rope_dst[r] = __float2bfloat16(rot);
    }
}

// 4. Exact CUDA port of vLLM _indexer_k_norm_rope_quant_store_kernel (128 threads/CTA, 132-B FP8 record)
__global__ void k_indexer_k_norm_rope_store_128(
    const __nv_bfloat16* __restrict__ k_pre,
    const int64_t* __restrict__ positions,
    const float* __restrict__ cos_sin,
    const __nv_bfloat16* __restrict__ k_norm,
    uint8_t* __restrict__ k_cache,
    const int64_t* __restrict__ cache_slots,
    int32_t num_tokens,
    int64_t cache_stride_bytes,
    int32_t cache_block,
    int32_t compress_ratio,
    float eps) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int64_t slot = cache_slots[t];
    if (slot < 0) return;
    const int64_t pos = positions[t];
    if (((pos + 1) % compress_ratio) != 0) return;

    const int d = threadIdx.x;  // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;

    // RMSNorm(128) with bf16 roundtrip
    float k = __bfloat162float(k_pre[static_cast<int64_t>(t) * 128 + d]);
    float sq = k * k;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? sm[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = sm[0];
    const float w = __bfloat162float(k_norm[d]);
    __shared__ float kn[128];
    kn[d] = __bfloat162float(__float2bfloat16(k * inv_rms * w));
    __syncthreads();

    // GPT-J RoPE on dims [64..127] at (pos / ratio) * ratio, bf16 roundtrip
    float rot = kn[d];
    if (d >= 64) {
        const int r = d - 64;
        const int pair = r >> 1;
        const int is_odd = r & 1;
        const int64_t cpos = (pos / compress_ratio) * compress_ratio;
        const float* cs = cos_sin + cpos * 64;
        const float c = cs[pair];
        const float s = cs[32 + pair];
        const float ve = kn[64 + pair * 2];
        const float vo = kn[64 + pair * 2 + 1];
        rot = is_odd ? (vo * c + ve * s) : (ve * c - vo * s);
    }
    rot = __bfloat162float(__float2bfloat16(rot));

    // Per-token FP8 (single 128-wide block) + one FP32 scale
    float a = fabsf(rot);
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    if (lane == 0) sm[warp] = a;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 4) ? sm[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) sm[0] = fmaxf(m, 1e-4f);
    }
    __syncthreads();

    // Bit-exact IEEE-754 power-of-two ceil(sm[0] / 448.0f) + exact reciprocal + PTX e4m3 convert
    const uint32_t xu = __float_as_uint(sm[0] * (1.0f / 448.0f));
    const uint32_t eu = (xu + 0x007fffffu) & 0x7f800000u;
    const float inv_scale = __uint_as_float(0x7f000000u - eu);
    const uint16_t packed = ptx_cvt_e4m3x2(rot * inv_scale, 0.0f);

    uint8_t* page = k_cache + (slot / cache_block) * cache_stride_bytes;
    const int64_t tok_in_blk = slot % cache_block;
    uint8_t* val_ptr = page + tok_in_blk * 128;
    float* scale_ptr = reinterpret_cast<float*>(page + static_cast<int64_t>(cache_block) * 128 + tok_in_blk * 4);
    val_ptr[d] = static_cast<uint8_t>(packed & 0xffu);
    if (d == 0) *scale_ptr = __uint_as_float(eu);
}

// 5. Exact CUDA port of vLLM FusedIndexerQRopeQuantTritonKernel (grid=(T, 32), block=128)
__global__ void k_indexer_q_rope_quant_128(
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_in,
    const float* __restrict__ cos_sin,
    const __nv_bfloat16* __restrict__ weights_in,
    __nv_fp8_e4m3* __restrict__ q_fp8,
    float* __restrict__ weights_out,
    int32_t num_tokens,
    float softmax_scale,
    float head_scale) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;  // 0..31
    if (t >= num_tokens) return;
    const int d = threadIdx.x;  // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;

    const int64_t base = (static_cast<int64_t>(t) * 32 + h) * 128;
    float v = __bfloat162float(q_in[base + d]);
    if (d >= 64) {
        const int r = d - 64;
        const int pair = r >> 1;
        const int is_odd = r & 1;
        const int64_t pos = positions[t];
        const float* cs = cos_sin + pos * 64;
        const float c = cs[pair];
        const float s = cs[32 + pair];
        const float ve = __bfloat162float(q_in[base + 64 + pair * 2]);
        const float vo = __bfloat162float(q_in[base + 64 + pair * 2 + 1]);
        const float rot = is_odd ? (vo * c + ve * s) : (ve * c - vo * s);
        v = __bfloat162float(__float2bfloat16(rot));
    }

    float a = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = a;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 4) ? sm[lane] : 0.0f;
        for (int off = 2; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) sm[0] = fmaxf(m, 1e-4f);
    }
    __syncthreads();

    // Bit-exact IEEE-754 power-of-two ceil(sm[0] / 448.0f) + exact reciprocal (2 int ops, 0 log2f/exp2f/fdiv!)
    const uint32_t xu = __float_as_uint(sm[0] * (1.0f / 448.0f));
    const uint32_t eu = (xu + 0x007fffffu) & 0x7f800000u;
    const float q_scale = __uint_as_float(eu);
    const float inv_q_scale = __uint_as_float(0x7f000000u - eu);
    const float qv_f = v * inv_q_scale;
    const uint16_t packed = ptx_cvt_e4m3x2(qv_f, 0.0f);
    reinterpret_cast<uint8_t*>(q_fp8)[base + d] = static_cast<uint8_t>(packed & 0xffu);
    if (d == 0) {
        const float w = __bfloat162float(weights_in[static_cast<int64_t>(t) * 32 + h]);
        weights_out[static_cast<int64_t>(t) * 32 + h] = w * q_scale * softmax_scale * head_scale;
    }
}

// 6. Convert request-local compressed indices -> global FlashMLA paged slots
__global__ void k_local_to_global_topk(
    const int32_t* __restrict__ local_topk,
    const int32_t* __restrict__ block_table,
    int32_t ld_bt,
    const int32_t* __restrict__ seq_of_row,
    const int32_t* __restrict__ comp_len,
    int32_t* __restrict__ global_out,
    int32_t* __restrict__ topk_len_out,
    int32_t R,
    int32_t topk,
    int32_t rpp) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int32_t clen = comp_len[r];
    const int32_t seq = seq_of_row[r];
    const int32_t out_len = (clen < topk) ? clen : topk;
    if (threadIdx.x == 0) topk_len_out[r] = (out_len > 0) ? out_len : 0;
    const int32_t* bt = (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * ld_bt) : nullptr;
    int32_t* dst = global_out + static_cast<int64_t>(r) * topk;
    for (int j = threadIdx.x; j < topk; j += blockDim.x) {
        int32_t g = -1;
        if (bt && j < out_len) {
            const int32_t loc = local_topk ? local_topk[static_cast<int64_t>(r) * topk + j] : j;
            if (loc >= 0 && loc < clen) {
                const int32_t blk = loc / rpp;
                const int32_t off = loc % rpp;
                if (blk < ld_bt) {
                    const int32_t pg = bt[blk];
                    if (pg >= 0) g = pg * rpp + off;
                }
            }
        }
        dst[j] = g;
    }
}

__device__ __forceinline__ uint32_t f32_to_ukey(float f) {
    const uint32_t b = __float_as_uint(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;  // NaN highest
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 7. Streaming 4-pass 8-bit exact radix top-512 for arbitrarily long rows (>262,144 up to 655K+)
__global__ void k_radix_topk_512_long(const float* __restrict__ logits,
                                      int64_t ld_logits,
                                      const int32_t* __restrict__ lens,
                                      int32_t* __restrict__ out_topk,
                                      int32_t rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;  // 0..255
    const int32_t n = lens[r];
    int32_t* dst = out_topk + static_cast<int64_t>(r) * 512;
    if (n <= 512) {
        for (int j = tid; j < 512; j += blockDim.x) dst[j] = (j < n) ? j : -1;
        return;
    }
    const float* row = logits + static_cast<int64_t>(r) * ld_logits;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int32_t s_need;
    __shared__ int32_t s_cnt;
    __shared__ int32_t s_pos[512];

    if (tid == 0) { s_prefix = 0u; s_mask = 0u; s_need = 512; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int sh = 24 - 8 * pass;
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pfx = s_prefix;
        const uint32_t msk = s_mask;
        for (int32_t i = tid; i < n; i += blockDim.x) {
            const uint32_t k = f32_to_ukey(row[i]);
            if ((k & msk) == pfx) {
                atomicAdd(&hist[(k >> sh) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int32_t acc = 0;
            int32_t need = s_need;
            int32_t chosen = 0;
            for (int d = 255; d >= 0; --d) {
                int32_t c = static_cast<int32_t>(hist[d]);
                if (acc + c >= need) {
                    chosen = d;
                    s_need = need - acc;
                    break;
                }
                acc += c;
            }
            s_prefix = pfx | (static_cast<uint32_t>(chosen) << sh);
            s_mask = msk | (0xffu << sh);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    // First collect strictly greater than thresh
    for (int32_t i = tid; i < n; i += blockDim.x) {
        if (f32_to_ukey(row[i]) > thresh) {
            int32_t slot = atomicAdd(&s_cnt, 1);
            if (slot < 512) s_pos[slot] = i;
        }
    }
    __syncthreads();
    // Fill remaining ties == thresh (lowest positions first via chunked scan)
    const int32_t gt_cnt = s_cnt;
    if (gt_cnt < 512) {
        if (tid == 0) {
            int32_t cur = gt_cnt;
            for (int32_t i = 0; i < n && cur < 512; ++i) {
                if (f32_to_ukey(row[i]) == thresh) {
                    s_pos[cur++] = i;
                }
            }
            s_cnt = cur;
        }
    }
    __syncthreads();

    // Bitonic sort 512 positions ascending
    for (int j = tid; j < 512; j += blockDim.x) {
        if (j >= s_cnt) s_pos[j] = 0x7fffffff;
    }
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < 512; idx += blockDim.x) {
                const int ixj = idx ^ j;
                if (ixj > idx) {
                    const int32_t a = s_pos[idx];
                    const int32_t b = s_pos[ixj];
                    const bool asc = ((idx & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_pos[idx] = b;
                        s_pos[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int j = tid; j < 512; j += blockDim.x) {
        int32_t p = s_pos[j];
        dst[j] = (p == 0x7fffffff) ? -1 : p;
    }
}

}  // namespace

cudaError_t launch_build_cos_sin_c0(cudaStream_t stream, float* cos_sin_f32, int32_t max_pos) {
    if (max_pos <= 0) return cudaSuccess;
    dim3 blk(32, 8);
    dim3 grd((max_pos + 7) / 8);
    k_build_cos_sin_c0<<<grd, blk, 0, stream>>>(cos_sin_f32, max_pos);
    return cudaGetLastError();
}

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
                                 float eps) {
    if (num_tokens <= 0) return cudaSuccess;
    const int32_t nreq = (compress_ratio == 2) ? num_reqs : 0;
    const int32_t grid = nreq + (num_tokens + compress_ratio - 1) / compress_ratio;
    k_compress_norm_512<<<grid, 512, 0, stream>>>(
        kv_score_f32, positions, state_ring_f32, state_slots, qsl, tok_to_req,
        static_cast<const __nv_bfloat16*>(comp_norm_bf16),
        static_cast<__nv_bfloat16*>(latent_bf16),
        num_tokens, nreq, state_block, compress_ratio, eps);
    return cudaGetLastError();
}

cudaError_t launch_rope_quant_insert_v4(cudaStream_t stream,
                                        const void* latent_bf16,
                                        const int64_t* positions,
                                        const float* cos_sin_f32,
                                        uint8_t* kv_cache_u8,
                                        const int64_t* cache_slots,
                                        int32_t num_tokens,
                                        int64_t cache_stride_bytes,
                                        int32_t cache_block,
                                        int32_t compress_ratio) {
    if (num_tokens <= 0) return cudaSuccess;
    k_rope_quant_insert_v4_512<<<num_tokens, 512, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(latent_bf16),
        positions, cos_sin_f32, kv_cache_u8, cache_slots,
        num_tokens, cache_stride_bytes, cache_block, compress_ratio);
    return cudaGetLastError();
}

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
                                             float eps) {
    if (num_tokens <= 0) return cudaSuccess;
    k_indexer_k_norm_rope_store_128<<<num_tokens, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_pre_bf16),
        positions, cos_sin_f32,
        static_cast<const __nv_bfloat16*>(k_norm_bf16),
        k_cache_u8, cache_slots, num_tokens,
        cache_stride_bytes, cache_block, compress_ratio, eps);
    return cudaGetLastError();
}

cudaError_t launch_indexer_q_rope_quant(cudaStream_t stream,
                                        const int64_t* positions,
                                        const void* q_bf16,
                                        const float* cos_sin_f32,
                                        const void* weights_bf16,
                                        void* q_fp8,
                                        float* weights_out_f32,
                                        int32_t num_tokens,
                                        float softmax_scale,
                                        float head_scale) {
    if (num_tokens <= 0) return cudaSuccess;
    dim3 grd(num_tokens, 32);
    k_indexer_q_rope_quant_128<<<grd, 128, 0, stream>>>(
        positions,
        static_cast<const __nv_bfloat16*>(q_bf16),
        cos_sin_f32,
        static_cast<const __nv_bfloat16*>(weights_bf16),
        static_cast<__nv_fp8_e4m3*>(q_fp8),
        weights_out_f32, num_tokens, softmax_scale, head_scale);
    return cudaGetLastError();
}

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
                                        int32_t rpp) {
    if (R <= 0) return cudaSuccess;
    k_local_to_global_topk<<<R, 256, 0, stream>>>(
        local_topk, block_table, ld_bt, seq_of_row, comp_len,
        global_out, topk_len_out, R, topk, rpp);
    return cudaGetLastError();
}

cudaError_t launch_radix_topk_512_long(cudaStream_t stream,
                                       const float* logits,
                                       int64_t ld_logits,
                                       const int32_t* lens,
                                       int32_t* out_topk,
                                       int32_t rows) {
    if (rows <= 0) return cudaSuccess;
    k_radix_topk_512_long<<<rows, 256, 0, stream>>>(logits, ld_logits, lens, out_topk, rows);
    return cudaGetLastError();
}

namespace {

// Per-128x128 block FP8 E4M3 weight quantization (1 CTA = 256 threads per 128x128 tile)
__global__ void k_fp8_weight_quant_128x128(const __nv_bfloat16* __restrict__ w_in,
                                           __nv_fp8_e4m3* __restrict__ w_out,
                                           float* __restrict__ sfb,
                                           int32_t N, int32_t K) {
    const int nb = K / 128;
    const int ni = blockIdx.y;
    const int ki = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255
    const int r0 = ni * 128;
    const int c0 = ki * 128;

    float amax = 0.0f;
    for (int idx = tid; idx < 128 * 128; idx += blockDim.x) {
        const int r = r0 + (idx >> 7);
        const int c = c0 + (idx & 127);
        if (r < N && c < K) {
            amax = fmaxf(amax, fabsf(__bfloat162float(w_in[static_cast<int64_t>(r) * K + c])));
        }
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        sm[0] = fmaxf(m, 1e-4f) / 448.0f;
        sfb[static_cast<int64_t>(ni) * nb + ki] = sm[0];
    }
    __syncthreads();
    const float inv_s = 1.0f / sm[0];
    for (int idx = tid; idx < 128 * 128; idx += blockDim.x) {
        const int r = r0 + (idx >> 7);
        const int c = c0 + (idx & 127);
        if (r < N && c < K) {
            float v = __bfloat162float(w_in[static_cast<int64_t>(r) * K + c]) * inv_s;
            w_out[static_cast<int64_t>(r) * K + c] = __nv_fp8_e4m3(fminf(fmaxf(v, -448.0f), 448.0f));
        }
    }
}

struct PeerPtrs4 {
    void* p[4];
};
struct PeerFlags4 {
    uint32_t* f[4];
};
struct RankSlices4 {
    int32_t off[4];
    int32_t cnt[4];
};

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__global__ void k_varlen_ag_push2(int32_t W, int32_t n_rows, int32_t dst_off, int32_t ncta_per_peer,
                                  const uint4* __restrict__ src_x, const uint4* __restrict__ src_rt,
                                  PeerPtrs4 ag_x, PeerPtrs4 ag_rt, PeerFlags4 flags) {
    const int peer = blockIdx.x / ncta_per_peer;
    const int cid = blockIdx.x % ncta_per_peer;
    if (peer >= W) return;

    if (n_rows > 0) {
        // 5120 bf16 = 10240 B = 640 uint4 per row; 64 B route = 4 uint4 per row
        constexpr int64_t kXU4 = 640;
        constexpr int64_t kRtU4 = 4;
        const int64_t total_x = static_cast<int64_t>(n_rows) * kXU4;
        const int64_t total_rt = static_cast<int64_t>(n_rows) * kRtU4;
        uint4* dst_x = reinterpret_cast<uint4*>(ag_x.p[peer]) + static_cast<int64_t>(dst_off) * kXU4;
        uint4* dst_rt = reinterpret_cast<uint4*>(ag_rt.p[peer]) + static_cast<int64_t>(dst_off) * kRtU4;

        const int64_t stride = static_cast<int64_t>(ncta_per_peer) * blockDim.x;
        const int64_t base = static_cast<int64_t>(cid) * blockDim.x + threadIdx.x;
        for (int64_t i = base; i < total_x; i += stride) {
            dst_x[i] = src_x[i];
        }
        for (int64_t i = base; i < total_rt; i += stride) {
            dst_rt[i] = src_rt[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        atomicAdd_system(flags.f[peer], 1u);
    }
}

__global__ void k_nvlink_wait_flag(const uint32_t* __restrict__ flag, uint32_t* __restrict__ epoch, uint32_t signals) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t ep = *epoch + 1u;
        *epoch = ep;
        const uint32_t target = ep * signals;
        while (static_cast<int32_t>(ld_acq_sys(flag) - target) < 0) {
            __nanosleep(32);
        }
    }
}

__global__ void k_varlen_rs_push(int32_t rank, int32_t W, int32_t ncta_per_peer, int32_t recv_slot_rows,
                                 RankSlices4 slices, const uint4* __restrict__ part,
                                 PeerPtrs4 rs_recv, PeerFlags4 flags) {
    const int peer = blockIdx.x / ncta_per_peer;
    const int cid = blockIdx.x % ncta_per_peer;
    if (peer >= W) return;

    const int32_t cnt = slices.cnt[peer];
    if (cnt > 0) {
        constexpr int64_t kXU4 = 640;  // 5120 bf16 = 640 uint4
        const int64_t total = static_cast<int64_t>(cnt) * kXU4;
        const uint4* src = part + static_cast<int64_t>(slices.off[peer]) * kXU4;
        uint4* dst = reinterpret_cast<uint4*>(rs_recv.p[peer]) +
                     static_cast<int64_t>(rank) * recv_slot_rows * kXU4;
        const int64_t stride = static_cast<int64_t>(ncta_per_peer) * blockDim.x;
        const int64_t base = static_cast<int64_t>(cid) * blockDim.x + threadIdx.x;
        for (int64_t i = base; i < total; i += stride) {
            dst[i] = src[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        atomicAdd_system(flags.f[peer], 1u);
    }
}

__global__ void k_varlen_rs_sum(int32_t W, int32_t n_rows, int32_t recv_slot_rows,
                                const __nv_bfloat16* __restrict__ recv,
                                __nv_bfloat16* __restrict__ out_y) {
    // 128-bit vectorized uint4 loads/stores (8 bf16 = 16 bytes per thread step!)
    constexpr int64_t kD8 = 640;  // 5120 bf16 = 640 uint4 (16 B)
    const int64_t total = static_cast<int64_t>(n_rows) * kD8;
    const int64_t slot_stride = static_cast<int64_t>(recv_slot_rows) * kD8;
    const uint4* r4 = reinterpret_cast<const uint4*>(recv);
    uint4* o4 = reinterpret_cast<uint4*>(out_y);
    const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx0; i < total; i += step) {
        uint4 v0 = r4[i];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        float2 a0 = __bfloat1622float2(b0[0]);
        float2 a1 = __bfloat1622float2(b0[1]);
        float2 a2 = __bfloat1622float2(b0[2]);
        float2 a3 = __bfloat1622float2(b0[3]);
        for (int s = 1; s < W; ++s) {
            uint4 vs = r4[i + s * slot_stride];
            const __nv_bfloat162* bs = reinterpret_cast<const __nv_bfloat162*>(&vs);
            float2 t0 = __bfloat1622float2(bs[0]);
            float2 t1 = __bfloat1622float2(bs[1]);
            float2 t2 = __bfloat1622float2(bs[2]);
            float2 t3 = __bfloat1622float2(bs[3]);
            a0.x += t0.x; a0.y += t0.y;
            a1.x += t1.x; a1.y += t1.y;
            a2.x += t2.x; a2.y += t2.y;
            a3.x += t3.x; a3.y += t3.y;
        }
        uint4 outv;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&outv);
        ob[0] = __floats2bfloat162_rn(a0.x, a0.y);
        ob[1] = __floats2bfloat162_rn(a1.x, a1.y);
        ob[2] = __floats2bfloat162_rn(a2.x, a2.y);
        ob[3] = __floats2bfloat162_rn(a3.x, a3.y);
        o4[i] = outv;
    }
}

}  // namespace

cudaError_t launch_fp8_weight_quant_128x128(cudaStream_t stream,
                                            const void* w_bf16,
                                            void* w_fp8,
                                            float* sfb_f32,
                                            int32_t N, int32_t K) {
    if (N <= 0 || K <= 0) return cudaSuccess;
    dim3 grd((K + 127) / 128, (N + 127) / 128);
    k_fp8_weight_quant_128x128<<<grd, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w_bf16),
        static_cast<__nv_fp8_e4m3*>(w_fp8),
        sfb_f32, N, K);
    return cudaGetLastError();
}

cudaError_t launch_varlen_ag_push2_wait(cudaStream_t stream,
                                        int32_t rank, int32_t world_size,
                                        int32_t n_rows, int32_t dst_row_off,
                                        const void* src_x, const void* src_rt,
                                        void* const peer_ag_x[4],
                                        void* const peer_ag_rt[4],
                                        uint32_t* const peer_flags[4],
                                        uint32_t* my_epoch,
                                        uint32_t* /*my_ticket*/) {
    constexpr int32_t kNcta = 32;
    PeerPtrs4 ax{}, art{};
    PeerFlags4 fl{};
    for (int i = 0; i < 4; ++i) {
        ax.p[i] = peer_ag_x[i];
        art.p[i] = peer_ag_rt[i];
        fl.f[i] = peer_flags[i];
    }
    k_varlen_ag_push2<<<world_size * kNcta, 512, 0, stream>>>(
        world_size, n_rows, dst_row_off, kNcta,
        static_cast<const uint4*>(src_x), static_cast<const uint4*>(src_rt),
        ax, art, fl);
    k_nvlink_wait_flag<<<1, 1, 0, stream>>>(peer_flags[rank], my_epoch, static_cast<uint32_t>(world_size * kNcta));
    return cudaGetLastError();
}

cudaError_t launch_varlen_rs_push_sum(cudaStream_t stream,
                                      int32_t rank, int32_t world_size,
                                      const int32_t row_off[4], const int32_t row_cnt[4],
                                      const void* part,
                                      void* const peer_rs_recv[4],
                                      int32_t recv_slot_rows,
                                      uint32_t* const peer_flags[4],
                                      uint32_t* my_epoch,
                                      void* out_y) {
    constexpr int32_t kNcta = 32;
    PeerPtrs4 rr{};
    PeerFlags4 fl{};
    RankSlices4 sl{};
    for (int i = 0; i < 4; ++i) {
        rr.p[i] = peer_rs_recv[i];
        fl.f[i] = peer_flags[i];
        sl.off[i] = row_off[i];
        sl.cnt[i] = row_cnt[i];
    }
    k_varlen_rs_push<<<world_size * kNcta, 512, 0, stream>>>(
        rank, world_size, kNcta, recv_slot_rows, sl,
        static_cast<const uint4*>(part), rr, fl);
    k_nvlink_wait_flag<<<1, 1, 0, stream>>>(peer_flags[rank], my_epoch, static_cast<uint32_t>(world_size * kNcta));
    if (row_cnt[rank] > 0) {
        const int64_t total_u4 = static_cast<int64_t>(row_cnt[rank]) * 640;
        const int32_t need = static_cast<int32_t>((total_u4 + 255) / 256);
        const int32_t grid = (need > 528) ? 528 : (need < 1 ? 1 : need);
        k_varlen_rs_sum<<<grid, 256, 0, stream>>>(
            world_size, row_cnt[rank], recv_slot_rows,
            static_cast<const __nv_bfloat16*>(peer_rs_recv[rank]),
            static_cast<__nv_bfloat16*>(out_y));
    }
    return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// Generic byte-stride row gather (used for L21 tail compaction)
// -----------------------------------------------------------------------------
__global__ void k_gather_rows_bytes_u4(const uint8_t* __restrict__ src,
                                       const int32_t* __restrict__ indices,
                                       uint8_t* __restrict__ dst,
                                       int32_t n_rows, int64_t row_bytes) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int32_t srow = indices[row];
    if (srow < 0) return;
    const uint4* __restrict__ s = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(srow) * row_bytes);
    uint4* __restrict__ d = reinterpret_cast<uint4*>(dst + static_cast<int64_t>(row) * row_bytes);
    const int64_t n4 = row_bytes >> 4;
    for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
        d[i] = s[i];
    }
}

__global__ void k_gather_rows_bytes_u32(const uint8_t* __restrict__ src,
                                        const int32_t* __restrict__ indices,
                                        uint8_t* __restrict__ dst,
                                        int32_t n_rows, int64_t row_bytes) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int32_t srow = indices[row];
    if (srow < 0) return;
    const uint32_t* __restrict__ s = reinterpret_cast<const uint32_t*>(src + static_cast<int64_t>(srow) * row_bytes);
    uint32_t* __restrict__ d = reinterpret_cast<uint32_t*>(dst + static_cast<int64_t>(row) * row_bytes);
    const int64_t n4 = row_bytes >> 2;
    for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
        d[i] = s[i];
    }
}

__global__ void k_gather_rows_bytes_u8(const uint8_t* __restrict__ src,
                                       const int32_t* __restrict__ indices,
                                       uint8_t* __restrict__ dst,
                                       int32_t n_rows, int64_t row_bytes) {
    const int32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int32_t srow = indices[row];
    if (srow < 0) return;
    const uint8_t* __restrict__ s = src + static_cast<int64_t>(srow) * row_bytes;
    uint8_t* __restrict__ d = dst + static_cast<int64_t>(row) * row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) {
        d[i] = s[i];
    }
}

cudaError_t launch_gather_rows_bytes(cudaStream_t stream,
                                     const void* src,
                                     const int32_t* indices,
                                     void* dst,
                                     int32_t n_rows,
                                     int64_t row_bytes) {
    if (n_rows <= 0 || row_bytes <= 0) return cudaSuccess;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | static_cast<uintptr_t>(row_bytes)) & 15u) == 0;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | static_cast<uintptr_t>(row_bytes)) & 3u) == 0;
    const int threads = (row_bytes >= 1024) ? 256 : 64;
    if (aligned16) {
        k_gather_rows_bytes_u4<<<n_rows, threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), indices, static_cast<uint8_t*>(dst), n_rows, row_bytes);
    } else if (aligned4) {
        k_gather_rows_bytes_u32<<<n_rows, threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), indices, static_cast<uint8_t*>(dst), n_rows, row_bytes);
    } else {
        k_gather_rows_bytes_u8<<<n_rows, threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), indices, static_cast<uint8_t*>(dst), n_rows, row_bytes);
    }
    return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// FP8 weight quantization with optional K padding & wo_a transpose
// -----------------------------------------------------------------------------
__global__ void k_fp8_weight_quant_pad_k(const __nv_bfloat16* __restrict__ w,
                                         uint8_t* __restrict__ wq,
                                         float* __restrict__ sfb,
                                         int32_t N, int32_t K_in, int32_t K_pad) {
    const int32_t nb = blockIdx.y;
    const int32_t kb = blockIdx.x;
    const int32_t n0 = nb * 128;
    const int32_t k0 = kb * 128;
    const int32_t KB = K_pad / 128;

    float amax = 0.0f;
    for (int idx = threadIdx.x; idx < 128 * 128; idx += blockDim.x) {
        const int r = idx >> 7;
        const int c = idx & 127;
        const int n = n0 + r;
        const int k = k0 + c;
        if (n < N && k < K_in) {
            amax = fmaxf(amax, fabsf(__bfloat162float(w[static_cast<int64_t>(n) * K_in + k])));
        }
    }
    __shared__ float smem[8];
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float v = smem[threadIdx.x];
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, off));
        if (threadIdx.x == 0) smem[0] = v;
    }
    __syncthreads();
    const float scale = fmaxf(smem[0] / 448.0f, 1e-12f);
    const float inv_s = 1.0f / scale;
    if (threadIdx.x == 0) sfb[nb * KB + kb] = scale;

    for (int idx = threadIdx.x; idx < 128 * 128; idx += blockDim.x) {
        const int r = idx >> 7;
        const int c = idx & 127;
        const int n = n0 + r;
        const int k = k0 + c;
        if (n < N && k < K_pad) {
            float v = (k < K_in) ? (__bfloat162float(w[static_cast<int64_t>(n) * K_in + k]) * inv_s) : 0.0f;
            v = fminf(fmaxf(v, -448.0f), 448.0f);
            __nv_fp8_e4m3 f8(v);
            wq[static_cast<int64_t>(n) * K_pad + k] = f8.__x;
        }
    }
}

cudaError_t launch_fp8_weight_quant_pad_k(cudaStream_t stream,
                                          const void* w_bf16,
                                          void* w_fp8,
                                          float* sfb_f32,
                                          int32_t N, int32_t K_in, int32_t K_pad) {
    if (N <= 0 || K_pad <= 0) return cudaSuccess;
    dim3 grid((K_pad + 127) / 128, (N + 127) / 128, 1);
    k_fp8_weight_quant_pad_k<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w_bf16),
        static_cast<uint8_t*>(w_fp8), sfb_f32, N, K_in, K_pad);
    return cudaGetLastError();
}

__global__ void k_transpose_quant_wo_a(const __nv_bfloat16* __restrict__ wo_aT,
                                       uint8_t* __restrict__ wo_a_fp8,
                                       float* __restrict__ sfb,
                                       int32_t G, int32_t K, int32_t N) {
    const int32_t g = blockIdx.z;
    const int32_t nb = blockIdx.y;
    const int32_t kb = blockIdx.x;
    const int32_t NB = N / 128;
    const int32_t KB = K / 128;
    const int32_t n0 = nb * 128;
    const int32_t k0 = kb * 128;
    const __nv_bfloat16* __restrict__ src_g = wo_aT + static_cast<int64_t>(g) * K * N;
    uint8_t* __restrict__ dst_g = wo_a_fp8 + static_cast<int64_t>(g) * N * K;

    float amax = 0.0f;
    for (int idx = threadIdx.x; idx < 128 * 128; idx += blockDim.x) {
        const int r = idx >> 7;
        const int c = idx & 127;
        amax = fmaxf(amax, fabsf(__bfloat162float(src_g[static_cast<int64_t>(k0 + c) * N + (n0 + r)])));
    }
    __shared__ float smem[8];
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float v = smem[threadIdx.x];
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, off));
        if (threadIdx.x == 0) smem[0] = v;
    }
    __syncthreads();
    const float scale = fmaxf(smem[0] / 448.0f, 1e-12f);
    const float inv_s = 1.0f / scale;
    if (threadIdx.x == 0) sfb[(static_cast<int64_t>(g) * NB + nb) * KB + kb] = scale;

    for (int idx = threadIdx.x; idx < 128 * 128; idx += blockDim.x) {
        const int r = idx >> 7;
        const int c = idx & 127;
        float v = __bfloat162float(src_g[static_cast<int64_t>(k0 + c) * N + (n0 + r)]) * inv_s;
        v = fminf(fmaxf(v, -448.0f), 448.0f);
        __nv_fp8_e4m3 f8(v);
        dst_g[static_cast<int64_t>(n0 + r) * K + (k0 + c)] = f8.__x;
    }
}

cudaError_t launch_transpose_quant_wo_a(cudaStream_t stream,
                                        const void* wo_aT_bf16,
                                        void* wo_a_fp8,
                                        float* sfb_f32,
                                        int32_t G, int32_t K, int32_t N) {
    if (G <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    dim3 grid(K / 128, N / 128, G);
    k_transpose_quant_wo_a<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(wo_aT_bf16),
        static_cast<uint8_t*>(wo_a_fp8), sfb_f32, G, K, N);
    return cudaGetLastError();
}

__global__ void k_fp8_act_quant_128_bghk(const __nv_bfloat16* __restrict__ x,
                                         uint8_t* __restrict__ xq,
                                         float* __restrict__ xs,
                                         int32_t M, int32_t G, int32_t K, int32_t sfa_stride) {
    const int32_t KB = K >> 7;
    const int32_t gkb = blockIdx.x;
    const int32_t m = blockIdx.y;
    const int32_t g = gkb / KB;
    const int32_t kb = gkb % KB;
    if (m >= M || g >= G) return;

    const __nv_bfloat16* __restrict__ src = x + (static_cast<int64_t>(m) * G + g) * K + kb * 128;
    uint8_t* __restrict__ dst = xq + (static_cast<int64_t>(g) * M + m) * K + kb * 128;

    float v = __bfloat162float(src[threadIdx.x]);
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_w[4];
    if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m0 = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
        s_w[0] = fmaxf(m0 / 448.0f, 1e-12f);
    }
    __syncthreads();
    const float scale = s_w[0];
    if (threadIdx.x == 0) xs[static_cast<int64_t>(gkb) * sfa_stride + m] = scale;
    float qv = fminf(fmaxf(v / scale, -448.0f), 448.0f);
    __nv_fp8_e4m3 f8(qv);
    dst[threadIdx.x] = f8.__x;
}

cudaError_t launch_fp8_act_quant_128_bghk(cudaStream_t stream,
                                          const void* x_bf16,
                                          void* xq_fp8,
                                          float* xs_f32,
                                          int32_t M, int32_t G, int32_t K,
                                          int32_t sfa_stride) {
    if (M <= 0 || G <= 0 || K <= 0) return cudaSuccess;
    dim3 grid(G * (K / 128), M, 1);
    k_fp8_act_quant_128_bghk<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<uint8_t*>(xq_fp8), xs_f32, M, G, K, sfa_stride);
    return cudaGetLastError();
}

__global__ void k_pad_bf16_k(const __nv_bfloat16* __restrict__ src,
                             __nv_bfloat16* __restrict__ dst,
                             int32_t M, int32_t K_in, int32_t K_pad) {
    const int32_t m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* __restrict__ s = src + static_cast<int64_t>(m) * K_in;
    __nv_bfloat16* __restrict__ d = dst + static_cast<int64_t>(m) * K_pad;
    for (int k = threadIdx.x; k < K_pad; k += blockDim.x) {
        d[k] = (k < K_in) ? s[k] : __float2bfloat16(0.0f);
    }
}

cudaError_t launch_pad_bf16_k(cudaStream_t stream,
                              const void* src_bf16,
                              void* dst_bf16,
                              int32_t M, int32_t K_in, int32_t K_pad) {
    if (M <= 0 || K_pad <= 0) return cudaSuccess;
    k_pad_bf16_k<<<M, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<__nv_bfloat16*>(dst_bf16), M, K_in, K_pad);
    return cudaGetLastError();
}

__global__ void k_build_pf_indices(const int32_t* __restrict__ local_topk,
                                   const int32_t* __restrict__ comp_len,
                                   const int64_t* __restrict__ pos,
                                   int64_t seq_win_start,
                                   int32_t N_comp,
                                   int32_t topk_stride,
                                   int32_t* __restrict__ pf_indices,
                                   int32_t* __restrict__ pf_clen,
                                   int32_t nq,
                                   int32_t has_comp) {
    const int32_t q = blockIdx.x;
    if (q >= nq) return;
    const int64_t p = pos[q];
    const int64_t w_lo = (p > 127) ? (p - 127) : 0;
    const int32_t w_cnt = static_cast<int32_t>(p - w_lo + 1);
    const int32_t c_cnt = has_comp ? min(comp_len[q], 512) : 0;
    const int32_t total = c_cnt + w_cnt;
    int32_t* __restrict__ out = pf_indices + static_cast<int64_t>(q) * topk_stride;
    if (threadIdx.x == 0) pf_clen[q] = total;

    for (int32_t i = threadIdx.x; i < topk_stride; i += blockDim.x) {
        int32_t val = -1;
        if (i < c_cnt) {
            val = local_topk ? local_topk[static_cast<int64_t>(q) * 512 + i] : i;
            if (val < 0 || val >= N_comp) val = -1;
        } else if (i < total) {
            const int64_t kv_p = w_lo + (i - c_cnt);
            val = N_comp + static_cast<int32_t>(kv_p - seq_win_start);
        }
        out[i] = val;
    }
}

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
                                    bool has_comp) {
    if (nq <= 0) return cudaSuccess;
    k_build_pf_indices<<<nq, 256, 0, stream>>>(
        local_topk, comp_len, pos, seq_win_start, N_comp, topk_stride,
        pf_indices, pf_clen, nq, has_comp ? 1 : 0);
    return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// Quantize BF16 weight -> w8a16.cu packed format [K/128, N/256, 32896] u8
// Exact bit-compatible port of w8a16.py _maps() + _scale_pos() + repack().
// -----------------------------------------------------------------------------
template <bool kWoATranspose>
__global__ void k_quant_pack_w8a16(const __nv_bfloat16* __restrict__ w_bf16,
                                   uint8_t* __restrict__ packed,
                                   int32_t N, int32_t K) {
    constexpr int32_t HW = 16384;
    constexpr int32_t HB = 16448;
    constexpr int32_t CHUNK = 32896;

    const int32_t t_idx = blockIdx.x;   // tile in [0, N/256)
    const int32_t c_idx = blockIdx.y;   // chunk in [0, K/128)
    const int32_t tiles = N >> 8;
    uint8_t* __restrict__ dst = packed + (static_cast<int64_t>(c_idx) * tiles + t_idx) * CHUNK;

    auto read_w = [&](int32_t row_in_tile, int32_t k_in_chunk) -> float {
        const int32_t n = (t_idx << 8) + row_in_tile;
        const int32_t k = (c_idx << 7) + k_in_chunk;
        if constexpr (kWoATranspose) {
            // wo_aT is [8, 4096, 1024] -> logical [8192, 4096] where g = n / 1024, d = n % 1024
            const int32_t g = n >> 10;
            const int32_t d = n & 1023;
            return __bfloat162float(w_bf16[(static_cast<int64_t>(g) * 4096 + k) * 1024 + d]);
        } else {
            return __bfloat162float(w_bf16[static_cast<int64_t>(n) * K + k]);
        }
    };

    // 1. Compute 32 UE8M0 scales: 8 row-blocks (rb in 0..7) x 4 k-blocks (kb in 0..3), each 32x32!
    // One warp (32 threads) per (rb, kb) block? We have 256 threads = 8 warps, run 4 passes of 8 blocks!
    __shared__ uint8_t s_ue8[8][4];
    __shared__ float s_inv[8][4];
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    for (int32_t kb = 0; kb < 4; ++kb) {
        const int32_t rb = warp;  // 0..7
        float amax = 0.0f;
        const int32_t r0 = rb * 32;
        const int32_t k0 = kb * 32;
        for (int32_t rr = 0; rr < 32; ++rr) {
            amax = fmaxf(amax, fabsf(read_w(r0 + rr, k0 + lane)));
        }
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        if (lane == 0) {
            int32_t e = 16;
            if (amax > 0.0f) {
                float lg = ceilf(log2f(amax / 448.0f));
                e = static_cast<int32_t>(lg) + 127;
                if (e < 16) e = 16;
                if (e > 134) e = 134;
            }
            s_ue8[rb][kb] = static_cast<uint8_t>(e);
            s_inv[rb][kb] = ldexpf(1.0f, 127 - e);
            const int32_t sc_off = (rb >> 2) * HB + HW + kb * 4 + (rb & 3);
            dst[sc_off] = static_cast<uint8_t>(e);
        }
    }
    // Zero the 48-byte pad in both halves
    if (threadIdx.x < 48) {
        dst[HW + 16 + threadIdx.x] = 0;
        dst[HB + HW + 16 + threadIdx.x] = 0;
    }
    __syncthreads();

    // 2. Pack all 32,768 fragment bytes across both halves (c in 0..1, q in 0..16383)
    for (int32_t p = threadIdx.x; p < 2 * HW; p += blockDim.x) {
        const int32_t c = p >> 14;
        const int32_t q = p & (HW - 1);
        const int32_t kb = q >> 12;
        const int32_t m = (q >> 11) & 1;
        const int32_t w = (q >> 9) & 3;
        const int32_t ln = (q >> 4) & 31;
        const int32_t b = q & 15;
        const int32_t g = ln >> 2;
        const int32_t t = ln & 3;
        const int32_t word = b >> 2;
        const int32_t bi = b & 3;
        const int32_t s16 = word >> 1;
        const int32_t khi = word & 1;
        const int32_t row = c * 128 + m * 64 + w * 16 + g + 8 * (bi >> 1);
        const int32_t k = kb * 32 + s16 * 16 + khi * 8 + 2 * t + (bi & 1);

        const float val = read_w(row, k) * s_inv[row >> 5][kb];
        const float clamped = fminf(fmaxf(val, -448.0f), 448.0f);
        __nv_fp8_e4m3 f8(clamped);
        dst[c * HB + q] = f8.__x;
    }
}

cudaError_t launch_quant_pack_w8a16(cudaStream_t stream,
                                    const void* w_bf16,
                                    uint8_t* packed_u8,
                                    int32_t N, int32_t K,
                                    bool wo_a_transpose) {
    if (N <= 0 || K <= 0) return cudaSuccess;
    dim3 grid(N / 256, K / 128, 1);
    if (wo_a_transpose) {
        k_quant_pack_w8a16<true><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(w_bf16), packed_u8, N, K);
    } else {
        k_quant_pack_w8a16<false><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(w_bf16), packed_u8, N, K);
    }
    return cudaGetLastError();
}

// =============================================================================
// DSpark Aux Capture, 128-Expert Top-3 Router, Markov Gather, and P2P AllGather
// =============================================================================

__global__ void __launch_bounds__(256) k_aux_mean_slot(const __nv_bfloat16* __restrict__ cur_rs,
                                                       __nv_bfloat16* __restrict__ aux_dst,
                                                       int32_t R, int32_t slot) {
    constexpr int32_t kD8 = 640;  // 5120 bf16 = 640 uint4 (8 bf16 each)
    const int32_t row = blockIdx.x;
    if (row >= R) return;
    const uint4* s0 = reinterpret_cast<const uint4*>(cur_rs + static_cast<int64_t>(row) * 4 * 5120);
    uint4* dst = reinterpret_cast<uint4*>(aux_dst + (static_cast<int64_t>(row) * 3 + slot) * 5120);
    for (int i = threadIdx.x; i < kD8; i += blockDim.x) {
        const uint4 a = ptx_ld_cs_v4(s0 + i);
        const uint4 b = ptx_ld_cs_v4(s0 + i + kD8);
        const uint4 c = ptx_ld_cs_v4(s0 + i + 2 * kD8);
        const uint4 d = ptx_ld_cs_v4(s0 + i + 3 * kD8);
        auto avg2 = [](uint32_t ua, uint32_t ub, uint32_t uc, uint32_t ud) -> uint32_t {
            float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub));
            float2 fc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uc));
            float2 fd = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ud));
            __nv_bfloat162 r = __floats2bfloat162_rn((fa.x + fb.x + fc.x + fd.x) * 0.25f,
                                                     (fa.y + fb.y + fc.y + fd.y) * 0.25f);
            return *reinterpret_cast<const uint32_t*>(&r);
        };
        uint4 out4;
        out4.x = avg2(a.x, b.x, c.x, d.x);
        out4.y = avg2(a.y, b.y, c.y, d.y);
        out4.z = avg2(a.z, b.z, c.z, d.z);
        out4.w = avg2(a.w, b.w, c.w, d.w);
        dst[i] = out4;
    }
}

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
                                      int32_t* win_len_d) {
    if (R_b <= 0) return cudaSuccess;
    k_expand_decode_meta<<<R_b, 128, 0, stream>>>(
        R_b, S_b, S_cur, rps, ld_bt, need_bt_row,
        pos_d, comp_slot_cr1_d, bt_d, win_base_seq_d, win_pages_seq_d, ring_slot_seq_d, row0_seq_d,
        seq_of_row_d, qsl_d, bt_row_d, comp_slot_cr2_d, ring_slot_d,
        comp_len_cr1_d, comp_len_cr2_d, idx_nb_lens_d, win_indices_d, win_len_d);
    return cudaGetLastError();
}

cudaError_t launch_aux_mean_slot(cudaStream_t stream,
                                 const void* cur_rs_bf16,
                                 void* aux_dst_bf16,
                                 int32_t R, int32_t slot) {
    if (R <= 0) return cudaSuccess;
    k_aux_mean_slot<<<R, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(cur_rs_bf16),
        static_cast<__nv_bfloat16*>(aux_dst_bf16), R, slot);
    return cudaGetLastError();
}

__global__ void k_router_top3_128(const float* __restrict__ logits,
                                  const float* __restrict__ bias,
                                  uint8_t* __restrict__ route_row,
                                  int32_t R, float route_scale,
                                  const uint8_t* __restrict__ valid) {
    const int32_t row = blockIdx.x;
    if (row >= R) return;
    const int32_t lane = threadIdx.x;  // 0..31 (1 warp handles 128 experts = 4 per lane!)
    unsigned* dst = reinterpret_cast<unsigned*>(route_row + static_cast<int64_t>(row) * 64);

    if (valid && valid[row] == 0) {
        if (lane < 16) dst[lane] = (lane < 6) ? 0xFFFFFFFFu : 0u;
        return;
    }

    float sc[4], sel[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = i * 32 + lane;
        const float x = logits[static_cast<int64_t>(row) * 128 + e];
        sc[i] = sqrtf(x > 20.0f ? x : log1pf(expf(x)));
        sel[i] = sc[i] + bias[e];
    }
    int pid[3];
    float pick[3];
    unsigned taken = 0u;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float bv = -INFINITY;
        int bi = 1 << 30;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!((taken >> i) & 1u) && sel[i] > bv) {
                bv = sel[i];
                bi = i * 32 + lane;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        pid[k] = bi;
        if ((bi & 31) == lane) taken |= (1u << (bi >> 5));
        float sr = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i * 32 + lane == bi) sr = sc[i];
        }
        pick[k] = __shfl_sync(0xffffffffu, sr, bi & 31);
    }
    const float sum = pick[0] + pick[1] + pick[2] + 1e-20f;
    if (lane < 16) {
        unsigned word = 0u;
        if (lane < 3) word = static_cast<unsigned>(pid[lane]);
        else if (lane < 6) word = 0xFFFFFFFFu;
        else if (lane < 9) word = __float_as_uint(pick[lane - 6] / sum * route_scale);
        dst[lane] = word;
    }
}

cudaError_t launch_router_top3_128(cudaStream_t stream,
                                   const float* logits_f32,
                                   const float* bias_f32,
                                   uint8_t* route_row_u8,
                                   int32_t R, float route_scale,
                                   const uint8_t* valid_u8) {
    if (R <= 0) return cudaSuccess;
    k_router_top3_128<<<R, 32, 0, stream>>>(logits_f32, bias_f32, route_row_u8, R, route_scale, valid_u8);
    return cudaGetLastError();
}

__global__ void k_gather_bf16_rows_i64(const __nv_bfloat16* __restrict__ table,
                                       const int64_t* __restrict__ idx,
                                       __nv_bfloat16* __restrict__ out,
                                       int32_t N, int32_t D, int32_t vocab) {
    const int32_t r = blockIdx.x;
    if (r >= N) return;
    int64_t id = idx[r];
    if (id < 0 || id >= vocab) id = 0;
    const __nv_bfloat16* src = table + id * D;
    __nv_bfloat16* dst = out + static_cast<int64_t>(r) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

cudaError_t launch_gather_bf16_rows_i64(cudaStream_t stream,
                                        const void* table_bf16,
                                        const int64_t* idx_i64,
                                        void* out_bf16,
                                        int32_t N, int32_t D, int32_t vocab) {
    if (N <= 0 || D <= 0) return cudaSuccess;
    const int thr = (D < 256) ? D : 256;
    k_gather_bf16_rows_i64<<<N, thr, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(table_bf16), idx_i64,
        static_cast<__nv_bfloat16*>(out_bf16), N, D, vocab);
    return cudaGetLastError();
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int32_t n) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

cudaError_t launch_bf16_to_f32(cudaStream_t stream, const void* src_bf16, float* dst_f32, int32_t n) {
    if (n <= 0) return cudaSuccess;
    k_bf16_to_f32<<<(n + 255) / 256, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(src_bf16), dst_f32, n);
    return cudaGetLastError();
}

__global__ void k_slice_bf16_cols(const __nv_bfloat16* __restrict__ src,
                                  __nv_bfloat16* __restrict__ dst,
                                  int32_t R, int32_t K_in, int32_t col0, int32_t K_out) {
    const int32_t r = blockIdx.x;
    if (r >= R) return;
    const __nv_bfloat16* s = src + static_cast<int64_t>(r) * K_in + col0;
    __nv_bfloat16* d = dst + static_cast<int64_t>(r) * K_out;
    for (int c = threadIdx.x; c < K_out; c += blockDim.x) d[c] = s[c];
}

cudaError_t launch_slice_bf16_cols(cudaStream_t stream,
                                   const void* src_bf16, void* dst_bf16,
                                   int32_t R, int32_t K_in, int32_t col0, int32_t K_out) {
    if (R <= 0 || K_out <= 0) return cudaSuccess;
    k_slice_bf16_cols<<<R, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<__nv_bfloat16*>(dst_bf16), R, K_in, col0, K_out);
    return cudaGetLastError();
}

__device__ __forceinline__ void ptx_st_wt_v4(uint4* p, const uint4& v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void ptx_red_release_sys(uint32_t* p, uint32_t inc) {
    asm volatile("red.release.sys.global.add.u32 [%0], %1;" :: "l"(p), "r"(inc) : "memory");
}

__device__ __forceinline__ uint32_t ptx_ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__global__ void k_p2p_ag_push(int32_t rank, int32_t W, int32_t ncta_per_peer,
                              const uint4* __restrict__ src, size_t n16,
                              PeerPtrs4 dsts, PeerFlags4 flags) {
    const int32_t peer = blockIdx.x / ncta_per_peer;
    const int32_t b = blockIdx.x % ncta_per_peer;
    if (peer >= W) return;
    uint4* dst = reinterpret_cast<uint4*>(dsts.p[peer]) + static_cast<size_t>(rank) * n16;
    const size_t step = static_cast<size_t>(ncta_per_peer) * blockDim.x;
    if (peer != rank) {
        for (size_t i = static_cast<size_t>(b) * blockDim.x + threadIdx.x; i < n16; i += step) {
            ptx_st_wt_v4(dst + i, __ldg(src + i));
        }
    } else {
        for (size_t i = static_cast<size_t>(b) * blockDim.x + threadIdx.x; i < n16; i += step) {
            dst[i] = __ldg(src + i);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        ptx_red_release_sys(flags.f[peer], 1u);
    }
}

// Single-CTA 128-thread (4 warps = 1 warp/peer) fused P2P allgather + wait for small payloads (<= 64 KB).
// Signals kNcta (16) per peer so it shares (peer_flags, my_epoch) seamlessly with k_p2p_ag_push!
__global__ void __launch_bounds__(128) k_p2p_ag_small_fused(
    int32_t rank, int32_t W, uint32_t sig_per_peer,
    const uint4* __restrict__ src, size_t n16,
    PeerPtrs4 dsts, PeerFlags4 flags, uint32_t* my_epoch) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp < W) {
        const int peer = (rank + 1 + warp) % W;
        uint4* dst = reinterpret_cast<uint4*>(dsts.p[peer]) + static_cast<size_t>(rank) * n16;
        if (peer != rank) {
            for (size_t i = lane; i < n16; i += 32) {
                ptx_st_wt_v4(dst + i, __ldg(src + i));
            }
        } else {
            for (size_t i = lane; i < n16; i += 32) {
                dst[i] = __ldg(src + i);
            }
        }
        __syncwarp();
        if (lane == 0) {
            ptx_red_release_sys(flags.f[peer], sig_per_peer);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t ep = (*my_epoch) + 1u;
        *my_epoch = ep;
        const uint32_t target = ep * (static_cast<uint32_t>(W) * sig_per_peer);
        while (static_cast<int32_t>(ptx_ld_acquire_sys(flags.f[rank]) - target) < 0) {
            __nanosleep(32);
        }
    }
}

__global__ void k_inv_rope_fp8_quant_128_bghk(const __nv_bfloat16* __restrict__ o,
                                              const int64_t* __restrict__ pos,
                                              const float* __restrict__ cos_sin,
                                              uint8_t* __restrict__ xq,
                                              float* __restrict__ xs,
                                              int32_t M, int32_t G, int32_t K, int32_t sfa_stride) {
    // 8 warps/CTA, 1 warp (32 lanes x 4 elems = 128 elems) per (m, g, kb).
    // ZERO shared memory, ZERO __syncthreads, ZERO writeback to o_buf!
    const int32_t KB = K >> 7;
    const int32_t total_gkb = G * KB;
    const int64_t widx = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (widx >= static_cast<int64_t>(M) * total_gkb) return;

    const int32_t m = static_cast<int32_t>(widx / total_gkb);
    const int32_t gkb = static_cast<int32_t>(widx - static_cast<int64_t>(m) * total_gkb);
    const int32_t g = gkb / KB;
    const int32_t kb = gkb - g * KB;

    const int64_t src_base4 = ((static_cast<int64_t>(m) * G + g) * (K >> 2)) + (static_cast<int64_t>(kb) << 5) + lane;
    const int64_t dst_base4 = ((static_cast<int64_t>(g) * M + m) * (K >> 2)) + (static_cast<int64_t>(kb) << 5) + lane;

    const uint2 raw = reinterpret_cast<const uint2*>(o)[src_base4];
    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));

    // Each head is 512 dims (4 blocks of 128); dims 448..511 are (kb & 3) == 3 && lane >= 16!
    if ((kb & 3) == 3 && lane >= 16) {
        const float* cs = cos_sin + __ldg(pos + m) * 64;
        const int p0 = (lane - 16) * 2;
        const int p1 = p0 + 1;
        const float c0 = __ldg(cs + p0), s0 = __ldg(cs + 32 + p0);
        const float c1 = __ldg(cs + p1), s1 = __ldg(cs + 32 + p1);
        const float a0 = __fadd_rn(__fmul_rn(f01.x, c0), __fmul_rn(f01.y, s0));
        const float b0 = __fsub_rn(__fmul_rn(f01.y, c0), __fmul_rn(f01.x, s0));
        const float a1 = __fadd_rn(__fmul_rn(f23.x, c1), __fmul_rn(f23.y, s1));
        const float b1 = __fsub_rn(__fmul_rn(f23.y, c1), __fmul_rn(f23.x, s1));
        f01.x = __bfloat162float(__float2bfloat16_rn(a0));
        f01.y = __bfloat162float(__float2bfloat16_rn(b0));
        f23.x = __bfloat162float(__float2bfloat16_rn(a1));
        f23.y = __bfloat162float(__float2bfloat16_rn(b1));
    }

    float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    const float inv_s = __fdividef(1.0f, scale);

    const uint16_t q01 = ptx_cvt_e4m3x2(f01.x * inv_s, f01.y * inv_s);
    const uint16_t q23 = ptx_cvt_e4m3x2(f23.x * inv_s, f23.y * inv_s);
    reinterpret_cast<uint32_t*>(xq)[dst_base4] = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);

    if (lane == 0) xs[static_cast<int64_t>(gkb) * sfa_stride + m] = scale;
}

cudaError_t launch_inv_rope_fp8_quant_128_bghk(cudaStream_t stream,
                                               const void* o_bf16,
                                               const int64_t* pos,
                                               const float* cos_sin,
                                               void* xq_fp8,
                                               float* xs_f32,
                                               int32_t M, int32_t G, int32_t K,
                                               int32_t sfa_stride) {
    if (M <= 0 || G <= 0 || K <= 0) return cudaSuccess;
    const int64_t nwarps = static_cast<int64_t>(M) * G * (K >> 7);
    const int64_t blocks = (nwarps + 7) / 8;
    k_inv_rope_fp8_quant_128_bghk<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(o_bf16), pos, cos_sin,
        static_cast<uint8_t*>(xq_fp8), xs_f32, M, G, K, sfa_stride);
    return cudaGetLastError();
}

__global__ void k_fill_u16(uint32_t* __restrict__ dst32, size_t n32, uint32_t val32) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t st = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n32; idx += st) dst32[idx] = val32;
}

cudaError_t launch_fill_u16(cudaStream_t stream, void* dst, size_t count_u16, uint16_t val) {
    if (count_u16 == 0) return cudaSuccess;
    const size_t n32 = count_u16 / 2;
    const uint32_t val32 = static_cast<uint32_t>(val) | (static_cast<uint32_t>(val) << 16);
    k_fill_u16<<<528, 256, 0, stream>>>(static_cast<uint32_t*>(dst), n32, val32);
    return cudaGetLastError();
}

cudaError_t launch_p2p_allgather_bytes(cudaStream_t stream,
                                       int32_t rank, int32_t world_size,
                                       const void* src,
                                       void* const peer_dst[4],
                                       uint32_t* const peer_flags[4],
                                       uint32_t* my_epoch,
                                       size_t bytes_per_rank) {
    // Fixed ncta_per_peer = 16 across all calls sharing (peer_flags, my_epoch) so epoch * signals never drifts!
    constexpr int32_t kNcta = 16;
    PeerPtrs4 dsts{};
    PeerFlags4 fl{};
    for (int i = 0; i < 4; ++i) {
        dsts.p[i] = peer_dst[i];
        fl.f[i] = peer_flags[i];
    }
    const size_t n16 = bytes_per_rank / 16;
    if (bytes_per_rank <= 65536 && world_size <= 4) {
        k_p2p_ag_small_fused<<<1, 128, 0, stream>>>(
            rank, world_size, static_cast<uint32_t>(kNcta),
            static_cast<const uint4*>(src), n16, dsts, fl, my_epoch);
        return cudaGetLastError();
    }
    k_p2p_ag_push<<<world_size * kNcta, 256, 0, stream>>>(
        rank, world_size, kNcta, static_cast<const uint4*>(src), n16, dsts, fl);
    k_nvlink_wait_flag<<<1, 1, 0, stream>>>(peer_flags[rank], my_epoch, static_cast<uint32_t>(world_size * kNcta));
    return cudaGetLastError();
}

}  // namespace fpr::pure
