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
                                   const int32_t* __restrict__ ptok_in) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= T) return;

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
                               const int32_t* ptok_in) {
    if (T <= 0) return cudaSuccess;
    const int warps_per_blk = 8;
    const int grid = (T + warps_per_blk - 1) / warps_per_blk;
    k_router_top6_pure<<<grid, warps_per_blk * 32, 0, stream>>>(
        logits_f32, bias_f32, route_rows_u8, T, route_scale, ptok_in);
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

}  // namespace fpr::pure
