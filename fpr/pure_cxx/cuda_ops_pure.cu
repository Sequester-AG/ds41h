// cuda_ops_pure.cu -- Pure CUDA 13 + cuBLASLt linear algebra and utility kernels.
// ZERO Python, ZERO libtorch, ZERO Triton.

#include "cuda_ops_pure.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdio>

namespace fpr::pure {

// -----------------------------------------------------------------------------
// CublasLtPure implementation
// -----------------------------------------------------------------------------

CublasLtPure::~CublasLtPure() {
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
    cudaSetDevice(prev);
    return true;
}

namespace {

bool run_lt_tn(cublasLtHandle_t handle, void* ws, size_t ws_bytes, cudaStream_t stream,
               cudaDataType_t out_type,
               int64_t M, int64_t N, int64_t K,
               const void* A, int64_t ldA,
               const void* B, int64_t ldB,
               void* D, int64_t ldD,
               float alpha, float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    // Row-major D[M, N] = A[M, K] @ B[N, K]^T  <==>  Col-major D^T[N, M] = B^T[N, K]^T @ A^T[K, M]
    // In col-major: op(B_cm)[N, K] with B_cm stored as [K, N] (ldB) -> OP_T
    //               op(A_cm)[K, M] with A_cm stored as [K, M] (ldA) -> OP_N
    //               D_cm[N, M] with ldD
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr, layout_a = nullptr, layout_d = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;

    bool ok = false;
    do {
        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) break;

        if (cublasLtMatrixLayoutCreate(&layout_b, CUDA_R_16BF, K, N, ldB) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&layout_a, CUDA_R_16BF, K, M, ldA) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&layout_d, out_type, N, M, ldD) != CUBLAS_STATUS_SUCCESS) break;

        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &ws_bytes, sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS) break;

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(handle, op_desc, layout_b, layout_a, layout_d, layout_d,
                                           pref, 1, &heur, &returned) != CUBLAS_STATUS_SUCCESS || returned == 0) {
            break;
        }

        cublasStatus_t st = cublasLtMatmul(handle, op_desc,
                                           &alpha,
                                           B, layout_b,
                                           A, layout_a,
                                           &beta,
                                           D, layout_d,
                                           D, layout_d,
                                           &heur.algo, ws, ws_bytes, stream);
        ok = (st == CUBLAS_STATUS_SUCCESS);
    } while (false);

    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layout_d) cublasLtMatrixLayoutDestroy(layout_d);
    if (layout_a) cublasLtMatrixLayoutDestroy(layout_a);
    if (layout_b) cublasLtMatrixLayoutDestroy(layout_b);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    return ok;
}

}  // namespace

bool CublasLtPure::gemm_bf16_tn(cudaStream_t stream,
                                int64_t M, int64_t N, int64_t K,
                                const void* A, int64_t ldA,
                                const void* B, int64_t ldB,
                                void* D, int64_t ldD,
                                float alpha, float beta) const {
    return run_lt_tn(static_cast<cublasLtHandle_t>(handle_), workspace_, workspace_bytes_,
                     stream, CUDA_R_16BF, M, N, K, A, ldA, B, ldB, D, ldD, alpha, beta);
}

bool CublasLtPure::gemm_bf16_tn_f32out(cudaStream_t stream,
                                       int64_t M, int64_t N, int64_t K,
                                       const void* A_bf16, int64_t ldA,
                                       const void* B_bf16, int64_t ldB,
                                       float* D_f32, int64_t ldD,
                                       float alpha, float beta) const {
    return run_lt_tn(static_cast<cublasLtHandle_t>(handle_), workspace_, workspace_bytes_,
                     stream, CUDA_R_32F, M, N, K, A_bf16, ldA, B_bf16, ldB, D_f32, ldD, alpha, beta);
}

bool CublasLtPure::gemm_bf16_tn_batched(cudaStream_t stream,
                                        int64_t G, int64_t M, int64_t N, int64_t K,
                                        const void* A, int64_t strideA, int64_t ldA,
                                        const void* B, int64_t strideB, int64_t ldB,
                                        void* D, int64_t strideD, int64_t ldD,
                                        float alpha, float beta) const {
    if (G <= 0 || M <= 0 || N <= 0 || K <= 0) return true;
    auto handle = static_cast<cublasLtHandle_t>(handle_);
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr, layout_a = nullptr, layout_d = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    int32_t batch = static_cast<int32_t>(G);

    bool ok = false;
    do {
        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) break;

        if (cublasLtMatrixLayoutCreate(&layout_b, CUDA_R_16BF, K, N, ldB) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&layout_a, CUDA_R_16BF, K, M, ldA) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&layout_d, CUDA_R_16BF, N, M, ldD) != CUBLAS_STATUS_SUCCESS) break;

        cublasLtMatrixLayoutSetAttribute(layout_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        cublasLtMatrixLayoutSetAttribute(layout_a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        cublasLtMatrixLayoutSetAttribute(layout_d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        cublasLtMatrixLayoutSetAttribute(layout_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB));
        cublasLtMatrixLayoutSetAttribute(layout_a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA));
        cublasLtMatrixLayoutSetAttribute(layout_d, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideD, sizeof(strideD));

        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &workspace_bytes_, sizeof(workspace_bytes_)) != CUBLAS_STATUS_SUCCESS) break;

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(handle, op_desc, layout_b, layout_a, layout_d, layout_d,
                                           pref, 1, &heur, &returned) != CUBLAS_STATUS_SUCCESS || returned == 0) {
            break;
        }
        cublasStatus_t st = cublasLtMatmul(handle, op_desc,
                                           &alpha, B, layout_b, A, layout_a,
                                           &beta, D, layout_d, D, layout_d,
                                           &heur.algo, workspace_, workspace_bytes_, stream);
        ok = (st == CUBLAS_STATUS_SUCCESS);
    } while (false);

    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layout_d) cublasLtMatrixLayoutDestroy(layout_d);
    if (layout_a) cublasLtMatrixLayoutDestroy(layout_a);
    if (layout_b) cublasLtMatrixLayoutDestroy(layout_b);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    return ok;
}

bool CublasLtPure::gemm_bf16_nn_batched(cudaStream_t stream,
                                        int64_t G, int64_t M, int64_t N, int64_t K,
                                        const void* A, int64_t strideA, int64_t ldA,
                                        const void* B, int64_t strideB, int64_t ldB,
                                        void* D, int64_t strideD, int64_t ldD,
                                        float alpha, float beta) const {
    if (G <= 0 || M <= 0 || N <= 0 || K <= 0) return true;
    // Row-major D[M, N] = A[M, K] @ B[K, N]  <==>  Col-major D^T[N, M] = B^T[N, K] (OP_N) @ A^T[K, M] (OP_N)
    auto handle = static_cast<cublasLtHandle_t>(handle_);
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr, layout_a = nullptr, layout_d = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    cublasOperation_t op_n = CUBLAS_OP_N;
    int32_t batch = static_cast<int32_t>(G);

    bool ok = false;
    do {
        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) break;

        if (cublasLtMatrixLayoutCreate(&layout_b, CUDA_R_16BF, N, K, ldB) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&layout_a, CUDA_R_16BF, K, M, ldA) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&layout_d, CUDA_R_16BF, N, M, ldD) != CUBLAS_STATUS_SUCCESS) break;

        cublasLtMatrixLayoutSetAttribute(layout_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        cublasLtMatrixLayoutSetAttribute(layout_a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        cublasLtMatrixLayoutSetAttribute(layout_d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        cublasLtMatrixLayoutSetAttribute(layout_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideB, sizeof(strideB));
        cublasLtMatrixLayoutSetAttribute(layout_a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideA, sizeof(strideA));
        cublasLtMatrixLayoutSetAttribute(layout_d, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strideD, sizeof(strideD));

        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &workspace_bytes_, sizeof(workspace_bytes_)) != CUBLAS_STATUS_SUCCESS) break;

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(handle, op_desc, layout_b, layout_a, layout_d, layout_d,
                                           pref, 1, &heur, &returned) != CUBLAS_STATUS_SUCCESS || returned == 0) {
            break;
        }
        cublasStatus_t st = cublasLtMatmul(handle, op_desc,
                                           &alpha, B, layout_b, A, layout_a,
                                           &beta, D, layout_d, D, layout_d,
                                           &heur.algo, workspace_, workspace_bytes_, stream);
        ok = (st == CUBLAS_STATUS_SUCCESS);
    } while (false);

    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layout_d) cublasLtMatrixLayoutDestroy(layout_d);
    if (layout_a) cublasLtMatrixLayoutDestroy(layout_a);
    if (layout_b) cublasLtMatrixLayoutDestroy(layout_b);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    return ok;
}

// -----------------------------------------------------------------------------
// Pure CUDA utility kernels
// -----------------------------------------------------------------------------

namespace {

__global__ void k_embed_lookup_bf16(const int32_t* __restrict__ ids,
                                    const __nv_bfloat16* __restrict__ table,
                                    __nv_bfloat16* __restrict__ out,
                                    int32_t T, int32_t D, int32_t hc_mult, int32_t vocab) {
    const int row = blockIdx.x;
    if (row >= T) return;
    int32_t tok = ids[row];
    if (tok < 0 || tok >= vocab) tok = 0;
    const __nv_bfloat16* src = table + static_cast<int64_t>(tok) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        for (int c = 0; c < hc_mult; ++c) {
            out[(static_cast<int64_t>(row) * hc_mult + c) * D + d] = v;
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

__global__ void k_fp8_act_quant_128(const __nv_bfloat16* __restrict__ x,
                                    __nv_fp8_e4m3* __restrict__ xq,
                                    float* __restrict__ xs,
                                    int32_t M, int32_t K, int32_t sfa_stride) {
    // One warp (32 threads) per (row m, 128-elem group gb): 4 elements per lane
    const int64_t num_groups = K / 128;
    const int64_t gidx = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gidx >= static_cast<int64_t>(M) * num_groups) return;

    const int32_t m = static_cast<int32_t>(gidx / num_groups);
    const int32_t gb = static_cast<int32_t>(gidx % num_groups);
    const int64_t base = static_cast<int64_t>(m) * K + static_cast<int64_t>(gb) * 128 + lane * 4;

    float v0 = __bfloat162float(x[base + 0]);
    float v1 = __bfloat162float(x[base + 1]);
    float v2 = __bfloat162float(x[base + 2]);
    float v3 = __bfloat162float(x[base + 3]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float scale = fmaxf(amax, 1e-4f) / 448.0f;
    const float inv_s = 1.0f / scale;

    xq[base + 0] = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv_s, -448.0f), 448.0f));
    xq[base + 1] = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv_s, -448.0f), 448.0f));
    xq[base + 2] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv_s, -448.0f), 448.0f));
    xq[base + 3] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv_s, -448.0f), 448.0f));

    if (lane == 0) {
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
    const int warps_per_blk = 8;
    const int grid = static_cast<int>((total_groups + warps_per_blk - 1) / warps_per_blk);
    k_fp8_act_quant_128<<<grid, warps_per_blk * 32, 0, stream>>>(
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
        const float exponent = ceilf(log2f(amax * (1.0f / 448.0f)));
        const float scaled = val * exp2f(-exponent);
        const __nv_fp8_e4m3 qv(fminf(fmaxf(scaled, -448.0f), 448.0f));
        values[d] = *reinterpret_cast<const uint8_t*>(&qv);
        if (in_grp == 0) {
            const float enc = fminf(fmaxf(exponent + 127.0f, 0.0f), 255.0f);
            scales[grp] = static_cast<uint8_t>(enc);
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

    const float amax = sm[0];
    const float exponent = ceilf(log2f(amax * (1.0f / 448.0f)));
    const float inv_scale = exp2f(-exponent);
    const __nv_fp8_e4m3 qv(fminf(fmaxf(rot * inv_scale, -448.0f), 448.0f));

    uint8_t* page = k_cache + (slot / cache_block) * cache_stride_bytes;
    const int64_t tok_in_blk = slot % cache_block;
    uint8_t* val_ptr = page + tok_in_blk * 128;
    float* scale_ptr = reinterpret_cast<float*>(page + static_cast<int64_t>(cache_block) * 128 + tok_in_blk * 4);
    val_ptr[d] = *reinterpret_cast<const uint8_t*>(&qv);
    if (d == 0) *scale_ptr = exp2f(exponent);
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

    const float q_scale = exp2f(ceilf(log2f(__fdiv_rn(sm[0], 448.0f))));
    const float qv_f = __fdiv_rn(v, q_scale);
    q_fp8[base + d] = __nv_fp8_e4m3(fminf(fmaxf(qv_f, -448.0f), 448.0f));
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

}  // namespace fpr::pure
