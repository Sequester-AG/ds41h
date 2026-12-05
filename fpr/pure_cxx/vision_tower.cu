#include "vision_tower.h"
#include "safetensors_reader.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace fpr::pure {

namespace {

inline void cuda_check(cudaError_t err, const char* expr) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + expr + ": " + cudaGetErrorString(err));
    }
}

inline void cublas_check(cublasStatus_t st, const char* expr) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLASLt error in ") + expr + " (code " + std::to_string(int(st)) + ")");
    }
}

#define CUDA_OK(x) cuda_check((x), #x)
#define CUBLAS_OK(x) cublas_check((x), #x)

// ============================================================================
// Pure-CUDA Vision Tower Kernels (BF16 I/O, FP32 accumulation)
// ============================================================================

__global__ void k_add_bias_bf16(__nv_bfloat16* __restrict__ y,
                                const __nv_bfloat16* __restrict__ bias,
                                int M, int N) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(M) * N;
    if (idx >= total) return;
    int col = int(idx % N);
    float v = __bfloat162float(y[idx]) + __bfloat162float(bias[col]);
    y[idx] = __float2bfloat16_rn(v);
}

__global__ void k_add_bias_residual_bf16(__nv_bfloat16* __restrict__ res,
                                         const __nv_bfloat16* __restrict__ y,
                                         const __nv_bfloat16* __restrict__ bias,
                                         int M, int N) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(M) * N;
    if (idx >= total) return;
    int col = int(idx % N);
    float v = __bfloat162float(res[idx]) + __bfloat162float(y[idx]) + __bfloat162float(bias[col]);
    res[idx] = __float2bfloat16_rn(v);
}

__global__ void k_add_residual_bf16(__nv_bfloat16* __restrict__ res,
                                    const __nv_bfloat16* __restrict__ y,
                                    int M, int N) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(M) * N;
    if (idx >= total) return;
    float v = __bfloat162float(res[idx]) + __bfloat162float(y[idx]);
    res[idx] = __float2bfloat16_rn(v);
}

// 1 CTA (256 threads) per row; D = 1024 -> 4 elems/thread.
__global__ void k_rmsnorm_bf16(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int N, int D, float eps) {
    int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* xr = x + int64_t(row) * D;
    __nv_bfloat16* yr = out + int64_t(row) * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq += v * v;
    }

    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
    }
    __shared__ float smem[32];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    int nwarps = blockDim.x >> 5;
    if (warp == 0) {
        total_sq = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total_sq += __shfl_xor_sync(0xffffffff, total_sq, off);
        }
        if (lane == 0) smem[0] = rsqrtf(total_sq / float(D) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv_rms * __bfloat162float(w[i]);
        yr[i] = __float2bfloat16_rn(v);
    }
}

// Compute 2D RoPE cos/sin tables [N, 32] in FP32 (dim = head_dim/2 = 32, 16 h-freqs + 16 w-freqs).
__global__ void k_rope_2d_tables_f32(float* __restrict__ cos_tab,
                                     float* __restrict__ sin_tab,
                                     int n_h, int n_w, float theta) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_h * n_w;
    if (n >= total) return;
    int hi = n / n_w;
    int wi = n % n_w;
    float* cp = cos_tab + int64_t(n) * 32;
    float* sp = sin_tab + int64_t(n) * 32;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float inv_f = 1.0f / powf(theta, float(2 * k) / 32.0f);
        float ah = float(hi) * inv_f;
        float aw = float(wi) * inv_f;
        cp[k] = cosf(ah);
        sp[k] = sinf(ah);
        cp[16 + k] = cosf(aw);
        sp[16 + k] = sinf(aw);
    }
}

// Split qkv[N, 3*D] (+ bias[3*D]) into Q, K, V [N, H, 64] and apply 2D split-half RoPE to Q and K.
// Grid: (N, H), Block: 32 threads (each thread handles pair (d, d+32)).
__global__ void k_qkv_bias_rope_bf16(const __nv_bfloat16* __restrict__ qkv,
                                     const __nv_bfloat16* __restrict__ bias,
                                     const float* __restrict__ cos_tab,
                                     const float* __restrict__ sin_tab,
                                     __nv_bfloat16* __restrict__ Q,
                                     __nv_bfloat16* __restrict__ K,
                                     __nv_bfloat16* __restrict__ V,
                                     int N, int H) {
    int n = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;  // 0..31
    if (n >= N || h >= H || d >= 32) return;

    int D = H * 64;
    int64_t in_row = int64_t(n) * (3 * D);
    int64_t out_off = (int64_t(n) * H + h) * 64;
    int hd = h * 64;

    float c = cos_tab[int64_t(n) * 32 + d];
    float s = sin_tab[int64_t(n) * 32 + d];

    // Q
    float q1 = __bfloat162float(qkv[in_row + hd + d]) + __bfloat162float(bias[hd + d]);
    float q2 = __bfloat162float(qkv[in_row + hd + d + 32]) + __bfloat162float(bias[hd + d + 32]);
    Q[out_off + d] = __float2bfloat16_rn(q1 * c - q2 * s);
    Q[out_off + d + 32] = __float2bfloat16_rn(q2 * c + q1 * s);

    // K
    int k_base = D + hd;
    float k1 = __bfloat162float(qkv[in_row + k_base + d]) + __bfloat162float(bias[k_base + d]);
    float k2 = __bfloat162float(qkv[in_row + k_base + d + 32]) + __bfloat162float(bias[k_base + d + 32]);
    K[out_off + d] = __float2bfloat16_rn(k1 * c - k2 * s);
    K[out_off + d + 32] = __float2bfloat16_rn(k2 * c + k1 * s);

    // V (no RoPE)
    int v_base = 2 * D + hd;
    float v1 = __bfloat162float(qkv[in_row + v_base + d]) + __bfloat162float(bias[v_base + d]);
    float v2 = __bfloat162float(qkv[in_row + v_base + d + 32]) + __bfloat162float(bias[v_base + d + 32]);
    V[out_off + d] = __float2bfloat16_rn(v1);
    V[out_off + d + 32] = __float2bfloat16_rn(v2);
}

// Tiled bidirectional FlashAttention-2 forward for head_dim = 64.
// Grid: (ceil(N / 4), H), Block: 128 threads (4 warps = 4 query rows per CTA).
// Shared memory: K_smem[32][64] + V_smem[32][64] BF16 = 8 KB.
__global__ void k_vit_flash_attn_bf16(const __nv_bfloat16* __restrict__ Q,
                                      const __nv_bfloat16* __restrict__ K,
                                      const __nv_bfloat16* __restrict__ V,
                                      __nv_bfloat16* __restrict__ O,
                                      int N, int H, float scale) {
    constexpr int BQ = 4;
    constexpr int BK = 32;
    int warp = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31;  // 0..31
    int h = blockIdx.y;
    int qi = blockIdx.x * BQ + warp;

    __shared__ __nv_bfloat16 K_s[BK][64];
    __shared__ __nv_bfloat16 V_s[BK][64];

    float q0 = 0.0f, q1 = 0.0f;
    bool q_valid = (qi < N);
    if (q_valid) {
        int64_t q_off = (int64_t(qi) * H + h) * 64;
        q0 = __bfloat162float(Q[q_off + lane]) * scale;
        q1 = __bfloat162float(Q[q_off + lane + 32]) * scale;
    }

    float o0 = 0.0f, o1 = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int k0 = 0; k0 < N; k0 += BK) {
        // Cooperative load of K_s[0..BK-1][0..63] and V_s[0..BK-1][0..63]
        // 128 threads load 32 * 64 = 2048 elements -> 16 elems/thread (8 per K, 8 per V)
        for (int idx = threadIdx.x; idx < BK * 64; idx += blockDim.x) {
            int j = idx >> 6;
            int d = idx & 63;
            int kj = k0 + j;
            if (kj < N) {
                int64_t kv_off = (int64_t(kj) * H + h) * 64 + d;
                K_s[j][d] = K[kv_off];
                V_s[j][d] = V[kv_off];
            } else {
                K_s[j][d] = __float2bfloat16_rn(0.0f);
                V_s[j][d] = __float2bfloat16_rn(0.0f);
            }
        }
        __syncthreads();

        if (q_valid) {
            int tile_len = min(BK, N - k0);
            float scores[BK];
            float m_tile = -INFINITY;
            for (int j = 0; j < tile_len; ++j) {
                float dot = q0 * __bfloat162float(K_s[j][lane]) +
                            q1 * __bfloat162float(K_s[j][lane + 32]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, off);
                }
                scores[j] = dot;
                m_tile = fmaxf(m_tile, dot);
            }

            float m_new = fmaxf(m_i, m_tile);
            float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
            o0 *= alpha;
            o1 *= alpha;
            l_i *= alpha;

            float l_tile = 0.0f;
            for (int j = 0; j < tile_len; ++j) {
                float p = expf(scores[j] - m_new);
                l_tile += p;
                o0 += p * __bfloat162float(V_s[j][lane]);
                o1 += p * __bfloat162float(V_s[j][lane + 32]);
            }
            l_i += l_tile;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        int64_t o_off = (int64_t(qi) * H + h) * 64;
        O[o_off + lane] = __float2bfloat16_rn(o0 * inv_l);
        O[o_off + lane + 32] = __float2bfloat16_rn(o1 * inv_l);
    }
}

__global__ void k_silu_and_mul_bf16(const __nv_bfloat16* __restrict__ gate_up,
                                    __nv_bfloat16* __restrict__ out,
                                    int N, int inter_dim) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(N) * inter_dim;
    if (idx >= total) return;
    int row = int(idx / inter_dim);
    int col = int(idx % inter_dim);
    int64_t base = int64_t(row) * (2 * inter_dim);
    float g = __bfloat162float(gate_up[base + col]);
    float u = __bfloat162float(gate_up[base + inter_dim + col]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
}

// Exact F.unfold spatial merge for downsample_ratio = 3:
// src: [n_vit_h * n_vit_w, D] BF16
// dst: [n_llm_h * n_llm_w, D * 9] BF16, channel-major: col = c * 9 + (di * 3 + dj)
__global__ void k_aligner_unfold_bf16(const __nv_bfloat16* __restrict__ src,
                                      __nv_bfloat16* __restrict__ dst,
                                      int n_vit_h, int n_vit_w,
                                      int n_llm_h, int n_llm_w,
                                      int D, int r) {
    int rr = r * r;
    int align_in = D * rr;
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(n_llm_h) * n_llm_w * align_in;
    if (idx >= total) return;

    int m = int(idx / align_in);
    int col = int(idx % align_in);
    int bi = m / n_llm_w;
    int bj = m % n_llm_w;
    int c = col / rr;
    int p = col % rr;
    int di = p / r;
    int dj = p % r;
    int hi = bi * r + di;
    int wi = bj * r + dj;

    if (hi < n_vit_h && wi < n_vit_w) {
        dst[idx] = src[int64_t(hi * n_vit_w + wi) * D + c];
    } else {
        dst[idx] = __float2bfloat16_rn(0.0f);
    }
}

__global__ void k_bias_gelu_bf16(__nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ bias,
                                 int M, int N) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(M) * N;
    if (idx >= total) return;
    int col = int(idx % N);
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[col]);
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    x[idx] = __float2bfloat16_rn(g);
}

// Build final DeepSeek-V4.1 image token span:
// [IMAGE_START, row0[0..lw-1], IMAGE_NEWLINE, row1[0..lw-1], IMAGE_NEWLINE, ..., IMAGE_END]
// Total rows = lh * (lw + 1) + 2, width = llm_D (5120).
__global__ void k_scatter_delimiters_bf16(const __nv_bfloat16* __restrict__ aligned,
                                          const __nv_bfloat16* __restrict__ tok_start,
                                          const __nv_bfloat16* __restrict__ tok_nl,
                                          const __nv_bfloat16* __restrict__ tok_end,
                                          __nv_bfloat16* __restrict__ out,
                                          int lh, int lw, int llm_D) {
    int total_rows = lh * (lw + 1) + 2;
    int row = blockIdx.x;
    if (row >= total_rows) return;
    const __nv_bfloat16* src = nullptr;
    if (row == 0) {
        src = tok_start;
    } else if (row == total_rows - 1) {
        src = tok_end;
    } else {
        int inner = row - 1;
        int stride = lw + 1;
        int bi = inner / stride;
        int bj = inner % stride;
        if (bj == lw) {
            src = tok_nl;
        } else {
            src = aligned + int64_t(bi * lw + bj) * llm_D;
        }
    }
    __nv_bfloat16* dst = out + int64_t(row) * llm_D;
    for (int i = threadIdx.x; i < llm_D; i += blockDim.x) {
        dst[i] = src[i];
    }
}

struct BlockWeights {
    __nv_bfloat16* norm1 = nullptr;
    __nv_bfloat16* wqkv_w = nullptr;
    __nv_bfloat16* wqkv_b = nullptr;
    __nv_bfloat16* wo_w = nullptr;
    __nv_bfloat16* wo_b = nullptr;
    __nv_bfloat16* norm2 = nullptr;
    __nv_bfloat16* mlp_w1 = nullptr;
    __nv_bfloat16* mlp_w2 = nullptr;
};

}  // namespace

struct VisionTower::Impl {
    int device_id = 0;
    VisionConfig cfg;
    cublasLtHandle_t lt_handle = nullptr;

    // Single contiguous GPU slab for all 266 weights (256-byte aligned sub-allocations)
    uint8_t* weight_slab = nullptr;
    size_t weight_slab_bytes = 0;

    // Workspace for cuBLASLt (32 MiB)
    void* lt_workspace = nullptr;
    size_t lt_workspace_bytes = 32 * 1024 * 1024;

    // Dynamic activation scratch (grown lazily to max N seen)
    int cap_N = 0;
    int cap_M = 0;
    __nv_bfloat16* d_patches = nullptr;
    __nv_bfloat16* d_x = nullptr;       // [cap_N, D]
    __nv_bfloat16* d_norm = nullptr;    // [cap_N, D]
    __nv_bfloat16* d_qkv = nullptr;     // [cap_N, 3*D]
    __nv_bfloat16* d_q = nullptr;       // [cap_N, D]
    __nv_bfloat16* d_k = nullptr;       // [cap_N, D]
    __nv_bfloat16* d_v = nullptr;       // [cap_N, D]
    __nv_bfloat16* d_attn = nullptr;    // [cap_N, D]
    __nv_bfloat16* d_mlp1 = nullptr;    // [cap_N, 2*INTER]
    __nv_bfloat16* d_mlp_act = nullptr; // [cap_N, INTER]
    float* d_cos = nullptr;             // [cap_N, 32]
    float* d_sin = nullptr;             // [cap_N, 32]
    __nv_bfloat16* d_unfold = nullptr;  // [cap_M, D * r * r]
    __nv_bfloat16* d_align1 = nullptr;  // [cap_M, LLM_D]
    __nv_bfloat16* d_aligned = nullptr; // [cap_M, LLM_D]

    // Weight pointers inside weight_slab
    __nv_bfloat16* patch_w = nullptr;
    __nv_bfloat16* patch_b = nullptr;
    std::vector<BlockWeights> blocks;
    __nv_bfloat16* final_norm = nullptr;
    __nv_bfloat16* align_w1 = nullptr;
    __nv_bfloat16* align_b1 = nullptr;
    __nv_bfloat16* align_w2 = nullptr;
    __nv_bfloat16* align_b2 = nullptr;
    __nv_bfloat16* tok_start = nullptr;
    __nv_bfloat16* tok_nl = nullptr;
    __nv_bfloat16* tok_end = nullptr;

    ~Impl() {
        cudaSetDevice(device_id);
        free_scratch();
        if (lt_workspace) cudaFree(lt_workspace);
        if (weight_slab) cudaFree(weight_slab);
        if (lt_handle) cublasLtDestroy(lt_handle);
    }

    void free_scratch() {
        auto cf = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cf(d_patches); cf(d_x); cf(d_norm); cf(d_qkv);
        cf(d_q); cf(d_k); cf(d_v); cf(d_attn);
        cf(d_mlp1); cf(d_mlp_act); cf(d_cos); cf(d_sin);
        cf(d_unfold); cf(d_align1); cf(d_aligned);
        cap_N = 0;
        cap_M = 0;
    }

    void ensure_scratch(int N, int M) {
        if (N <= cap_N && M <= cap_M) return;
        free_scratch();
        int new_N = std::max(N, 1024);
        int new_M = std::max(M, 256);
        int D = cfg.hidden_size;
        int patch_dim = 3 * cfg.patch_size * cfg.patch_size;
        int align_in = D * cfg.downsample_ratio * cfg.downsample_ratio;

        CUDA_OK(cudaMalloc(&d_patches, size_t(new_N) * patch_dim * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_x, size_t(new_N) * D * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_norm, size_t(new_N) * D * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_qkv, size_t(new_N) * 3 * D * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_q, size_t(new_N) * D * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_k, size_t(new_N) * D * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_v, size_t(new_N) * D * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_attn, size_t(new_N) * D * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_mlp1, size_t(new_N) * 2 * cfg.inter_dim * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_mlp_act, size_t(new_N) * cfg.inter_dim * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_cos, size_t(new_N) * 32 * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sin, size_t(new_N) * 32 * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_unfold, size_t(new_M) * align_in * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_align1, size_t(new_M) * cfg.llm_hidden_size * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_aligned, size_t(new_M) * cfg.llm_hidden_size * sizeof(__nv_bfloat16)));
        cap_N = new_N;
        cap_M = new_M;
    }

    // Row-major Y[M, N] = X[M, K] @ W[N, K]^T (BF16 in/out, FP32 compute).
    void gemm_bf16_nt(const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y,
                      int M, int N, int K, cudaStream_t stream) {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t heur {};
        int returned = 0;

        CUBLAS_OK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_t = CUBLAS_OP_T;
        cublasOperation_t op_n = CUBLAS_OP_N;
        CUBLAS_OK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
        CUBLAS_OK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));

        // Column-major view: Y_cm[N, M] = W_cm[K, N]^T @ X_cm[K, M]
        CUBLAS_OK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K));
        CUBLAS_OK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K));
        CUBLAS_OK(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N));

        CUBLAS_OK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_OK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_workspace_bytes, sizeof(lt_workspace_bytes)));

        CUBLAS_OK(cublasLtMatmulAlgoGetHeuristic(
            lt_handle, op, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned));
        if (returned == 0) {
            cublasLtMatmulPreferenceDestroy(pref);
            cublasLtMatrixLayoutDestroy(c_desc);
            cublasLtMatrixLayoutDestroy(b_desc);
            cublasLtMatrixLayoutDestroy(a_desc);
            cublasLtMatmulDescDestroy(op);
            throw std::runtime_error("cuBLASLt: no heuristic for BF16 GEMM (" +
                                     std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + ")");
        }

        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_OK(cublasLtMatmul(
            lt_handle, op, &alpha,
            W, a_desc,
            X, b_desc,
            &beta,
            Y, c_desc,
            Y, c_desc,
            &heur.algo,
            lt_workspace, lt_workspace_bytes,
            stream));

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(c_desc);
        cublasLtMatrixLayoutDestroy(b_desc);
        cublasLtMatrixLayoutDestroy(a_desc);
        cublasLtMatmulDescDestroy(op);
    }

    void run_aligned(const void* patches_bf16, bool patches_on_device,
                     int n_vit_h, int n_vit_w,
                     __nv_bfloat16* aligned_out,
                     cudaStream_t stream) {
        int N = n_vit_h * n_vit_w;
        int r = cfg.downsample_ratio;
        int lh = (n_vit_h + r - 1) / r;
        int lw = (n_vit_w + r - 1) / r;
        int M = lh * lw;
        int D = cfg.hidden_size;
        int H = cfg.num_heads;
        int patch_dim = 3 * cfg.patch_size * cfg.patch_size;

        ensure_scratch(N, M);

        const __nv_bfloat16* patches_dev = nullptr;
        if (patches_on_device) {
            patches_dev = static_cast<const __nv_bfloat16*>(patches_bf16);
        } else {
            CUDA_OK(cudaMemcpyAsync(d_patches, patches_bf16,
                                    size_t(N) * patch_dim * sizeof(__nv_bfloat16),
                                    cudaMemcpyHostToDevice, stream));
            patches_dev = d_patches;
        }

        // 1. Patch embedding: x = patches @ patch_w^T + patch_b
        gemm_bf16_nt(patches_dev, patch_w, d_x, N, D, patch_dim, stream);
        {
            int64_t total = int64_t(N) * D;
            k_add_bias_bf16<<<int((total + 255) / 256), 256, 0, stream>>>(d_x, patch_b, N, D);
        }

        // 2. 2D RoPE cos/sin tables
        k_rope_2d_tables_f32<<<(N + 255) / 256, 256, 0, stream>>>(
            d_cos, d_sin, n_vit_h, n_vit_w, cfg.rope_theta);

        // 3. 32 ViT blocks
        float attn_scale = 1.0f / std::sqrt(float(cfg.head_dim));
        dim3 qkv_grid(N, H);
        dim3 attn_grid((N + 3) / 4, H);
        int64_t nd_total = int64_t(N) * D;
        int64_t inter_total = int64_t(N) * cfg.inter_dim;

        for (int l = 0; l < cfg.num_layers; ++l) {
            const BlockWeights& bw = blocks[l];

            // Pre-attention RMSNorm
            k_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, bw.norm1, d_norm, N, D, cfg.rms_norm_eps);

            // QKV projection + bias + 2D RoPE
            gemm_bf16_nt(d_norm, bw.wqkv_w, d_qkv, N, 3 * D, D, stream);
            k_qkv_bias_rope_bf16<<<qkv_grid, 32, 0, stream>>>(
                d_qkv, bw.wqkv_b, d_cos, d_sin, d_q, d_k, d_v, N, H);

            // Bidirectional FlashAttention-2
            k_vit_flash_attn_bf16<<<attn_grid, 128, 0, stream>>>(
                d_q, d_k, d_v, d_attn, N, H, attn_scale);

            // Output projection + bias + residual
            gemm_bf16_nt(d_attn, bw.wo_w, d_norm, N, D, D, stream);
            k_add_bias_residual_bf16<<<int((nd_total + 255) / 256), 256, 0, stream>>>(
                d_x, d_norm, bw.wo_b, N, D);

            // Pre-MLP RMSNorm
            k_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, bw.norm2, d_norm, N, D, cfg.rms_norm_eps);

            // SwiGLU MLP + residual
            gemm_bf16_nt(d_norm, bw.mlp_w1, d_mlp1, N, 2 * cfg.inter_dim, D, stream);
            k_silu_and_mul_bf16<<<int((inter_total + 255) / 256), 256, 0, stream>>>(
                d_mlp1, d_mlp_act, N, cfg.inter_dim);
            gemm_bf16_nt(d_mlp_act, bw.mlp_w2, d_norm, N, D, cfg.inter_dim, stream);
            k_add_residual_bf16<<<int((nd_total + 255) / 256), 256, 0, stream>>>(
                d_x, d_norm, N, D);
        }

        // 4. Final ViT RMSNorm
        k_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, final_norm, d_norm, N, D, cfg.rms_norm_eps);

        // 5. Aligner spatial merge (3x3 unfold) + MLP (w1 + GELU + w2)
        int align_in = D * r * r;
        int64_t unf_total = int64_t(M) * align_in;
        k_aligner_unfold_bf16<<<int((unf_total + 255) / 256), 256, 0, stream>>>(
            d_norm, d_unfold, n_vit_h, n_vit_w, lh, lw, D, r);

        gemm_bf16_nt(d_unfold, align_w1, d_align1, M, cfg.llm_hidden_size, align_in, stream);
        int64_t m_llm_total = int64_t(M) * cfg.llm_hidden_size;
        k_bias_gelu_bf16<<<int((m_llm_total + 255) / 256), 256, 0, stream>>>(
            d_align1, align_b1, M, cfg.llm_hidden_size);

        gemm_bf16_nt(d_align1, align_w2, aligned_out, M, cfg.llm_hidden_size, cfg.llm_hidden_size, stream);
        k_add_bias_bf16<<<int((m_llm_total + 255) / 256), 256, 0, stream>>>(
            aligned_out, align_b2, M, cfg.llm_hidden_size);
    }
};

VisionTower::VisionTower(const std::string& model_dir, int device_id, VisionConfig cfg)
    : cfg_(cfg), device_id_(device_id), impl_(std::make_unique<Impl>()) {
    impl_->device_id = device_id;
    impl_->cfg = cfg;
    CUDA_OK(cudaSetDevice(device_id));
    CUBLAS_OK(cublasLtCreate(&impl_->lt_handle));
    CUDA_OK(cudaMalloc(&impl_->lt_workspace, impl_->lt_workspace_bytes));

    auto reader = SafetensorsReader::open(model_dir);

    struct LoadItem {
        std::string name;
        std::vector<int64_t> shape;
        __nv_bfloat16** dst_ptr;
        TensorView tv;
        size_t offset = 0;
    };

    int D = cfg.hidden_size;
    int patch_dim = 3 * cfg.patch_size * cfg.patch_size;
    int align_in = D * cfg.downsample_ratio * cfg.downsample_ratio;
    int LD = cfg.llm_hidden_size;
    impl_->blocks.resize(cfg.num_layers);

    std::vector<LoadItem> items;
    items.reserve(266);
    auto add = [&](std::string name, std::vector<int64_t> shape, __nv_bfloat16** dst) {
        items.push_back(LoadItem{std::move(name), std::move(shape), dst, {}, 0});
    };

    add("vision.patch_embed.proj.weight", {D, patch_dim}, &impl_->patch_w);
    add("vision.patch_embed.proj.bias", {D}, &impl_->patch_b);

    for (int l = 0; l < cfg.num_layers; ++l) {
        std::string p = "vision.blocks." + std::to_string(l) + ".";
        auto& bw = impl_->blocks[l];
        add(p + "norm1.weight", {D}, &bw.norm1);
        add(p + "attn.wqkv.weight", {3 * D, D}, &bw.wqkv_w);
        add(p + "attn.wqkv.bias", {3 * D}, &bw.wqkv_b);
        add(p + "attn.wo.weight", {D, D}, &bw.wo_w);
        add(p + "attn.wo.bias", {D}, &bw.wo_b);
        add(p + "norm2.weight", {D}, &bw.norm2);
        add(p + "mlp.w1.weight", {2 * cfg.inter_dim, D}, &bw.mlp_w1);
        add(p + "mlp.w2.weight", {D, cfg.inter_dim}, &bw.mlp_w2);
    }

    add("vision.norm.weight", {D}, &impl_->final_norm);
    add("aligner.w1.weight", {LD, align_in}, &impl_->align_w1);
    add("aligner.w1.bias", {LD}, &impl_->align_b1);
    add("aligner.w2.weight", {LD, LD}, &impl_->align_w2);
    add("aligner.w2.bias", {LD}, &impl_->align_b2);
    add("image_start", {LD}, &impl_->tok_start);
    add("image_newline", {LD}, &impl_->tok_nl);
    add("image_end", {LD}, &impl_->tok_end);

    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
    size_t total_bytes = 0;
    for (auto& it : items) {
        it.tv = reader->require(it.name, DType::BF16, it.shape);
        it.offset = total_bytes;
        total_bytes += align256(it.tv.nbytes);
    }

    CUDA_OK(cudaMalloc(&impl_->weight_slab, total_bytes));
    impl_->weight_slab_bytes = total_bytes;
    weight_bytes_ = total_bytes;

    for (auto& it : items) {
        uint8_t* dst = impl_->weight_slab + it.offset;
        CUDA_OK(cudaMemcpy(dst, it.tv.data, it.tv.nbytes, cudaMemcpyHostToDevice));
        *it.dst_ptr = reinterpret_cast<__nv_bfloat16*>(dst);
    }
}

VisionTower::~VisionTower() = default;

void VisionTower::encode_aligned(const void* patches_bf16, bool patches_on_device,
                                 int n_vit_h, int n_vit_w,
                                 void* aligned_bf16_device,
                                 cudaStream_t stream) {
    CUDA_OK(cudaSetDevice(device_id_));
    impl_->run_aligned(patches_bf16, patches_on_device, n_vit_h, n_vit_w,
                       static_cast<__nv_bfloat16*>(aligned_bf16_device), stream);
    CUDA_OK(cudaGetLastError());
}

void VisionTower::encode_one(const void* patches_bf16, bool patches_on_device,
                             int n_vit_h, int n_vit_w,
                             void* out_bf16_device,
                             cudaStream_t stream) {
    CUDA_OK(cudaSetDevice(device_id_));
    int r = cfg_.downsample_ratio;
    int lh = (n_vit_h + r - 1) / r;
    int lw = (n_vit_w + r - 1) / r;
    int M = lh * lw;
    impl_->ensure_scratch(n_vit_h * n_vit_w, M);
    impl_->run_aligned(patches_bf16, patches_on_device, n_vit_h, n_vit_w, impl_->d_aligned, stream);

    int total_rows = lh * (lw + 1) + 2;
    k_scatter_delimiters_bf16<<<total_rows, 256, 0, stream>>>(
        impl_->d_aligned, impl_->tok_start, impl_->tok_nl, impl_->tok_end,
        static_cast<__nv_bfloat16*>(out_bf16_device),
        lh, lw, cfg_.llm_hidden_size);
    CUDA_OK(cudaGetLastError());
}

}  // namespace fpr::pure

// ============================================================================
// Plain C ABI
// ============================================================================

struct fpr_vision_handle {
    std::unique_ptr<fpr::pure::VisionTower> tower;
};

extern "C" {

fpr_vision_handle_t* fpr_vision_create(const char* model_dir, int device_id) {
    try {
        auto* h = new fpr_vision_handle();
        h->tower = std::make_unique<fpr::pure::VisionTower>(model_dir, device_id);
        return h;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fpr_vision_create failed: %s\n", e.what());
        return nullptr;
    }
}

void fpr_vision_destroy(fpr_vision_handle_t* h) {
    delete h;
}

int fpr_vision_encode_one(fpr_vision_handle_t* h,
                          const void* patches_bf16,
                          int patches_on_device,
                          int n_vit_h,
                          int n_vit_w,
                          void* out_bf16_device,
                          void* cuda_stream) {
    if (!h || !h->tower) return -1;
    try {
        h->tower->encode_one(patches_bf16, patches_on_device != 0, n_vit_h, n_vit_w,
                             out_bf16_device, static_cast<cudaStream_t>(cuda_stream));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fpr_vision_encode_one failed: %s\n", e.what());
        return -2;
    }
}

int fpr_vision_num_output_tokens(int n_vit_h, int n_vit_w) {
    return fpr::pure::VisionTower::num_output_tokens(n_vit_h, n_vit_w);
}

}  // extern "C"
