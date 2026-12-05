#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fpr::pure {

enum class DgGemmType : int {
    Normal = 0,
    Batched = 1,
    MGroupedContiguous = 2,
    MGroupedMasked = 3,
};

struct DgKernelSpec {
    std::string dir_name;
    std::string cubin_path;
    bool sfb_major_k = true;  // true = Major::K, false = Major::MN
    uint32_t shape_m = 0;     // 0 = dynamic M
    uint32_t shape_n = 0;
    uint32_t shape_k = 0;
    uint32_t num_groups = 1;
    uint32_t block_m = 0;
    uint32_t block_n = 0;
    uint32_t block_k = 128;
    uint32_t swizzle_a = 128;
    uint32_t swizzle_b = 128;
    uint32_t swizzle_d = 128;
    uint32_t num_stages = 4;
    uint32_t num_tma_threads = 128;
    uint32_t num_math_threads = 256;
    uint32_t num_tma_multicast = 1;
    bool is_multicast_on_a = false;
    uint32_t num_sms = 128;
    DgGemmType gemm_type = DgGemmType::Normal;

    uint32_t block_threads() const { return num_tma_threads + num_math_threads; }
    uint32_t smem_bytes(uint32_t K) const;
    uint32_t grid_dim_x(uint32_t M, uint32_t N) const;
};

// 100% Pure C++20 + CUDA Driver API DeepGEMM FP8 launcher.
// Reads compiled `sm90_fp8_gemm_1d2d.*` cubins directly from $DG_JIT_CACHE_DIR/cache,
// constructs Hopper TMA descriptors via `cuTensorMapEncodeTiled`, and launches via
// `cuLaunchKernelEx`. ZERO Python, ZERO libtorch, ZERO graph capture, ZERO runtime JIT.
class DeepGemmPure {
public:
    explicit DeepGemmPure(const std::string& cache_dir);
    ~DeepGemmPure();

    DeepGemmPure(const DeepGemmPure&) = delete;
    DeepGemmPure& operator=(const DeepGemmPure&) = delete;

    // Number of indexed cubin kernels parsed from disk.
    size_t num_indexed_kernels() const;

    // Select the best cached kernel spec for (gemm_type, M, N, K, num_groups, preferred_sms).
    // Returns nullptr if no cached cubin matches (never triggers runtime JIT!).
    const DgKernelSpec* select_kernel(DgGemmType gemm_type,
                                      uint32_t M, uint32_t N, uint32_t K,
                                      uint32_t num_groups = 1,
                                      uint32_t preferred_sms = 128) const;

    // Check wait-free whether a cached cubin exists for the given shape.
    bool has_kernel(DgGemmType gemm_type, uint32_t M, uint32_t N, uint32_t K,
                    uint32_t num_groups = 1, uint32_t preferred_sms = 128) const {
        return select_kernel(gemm_type, M, N, K, num_groups, preferred_sms) != nullptr;
    }

    // Preload a cubin onto devices [0..ndev-1] (CUlibrary + CUfunction + dynamic SMEM attr).
    bool preload_kernel(const DgKernelSpec* spec, int ndev = -1);

    // Launch Normal FP8 GEMM: D[M, N] (bf16, stride y_ld) = A[M, K] (fp8) @ B[N, K]^T (fp8)
    // with per-1x128 SFA[M, K/128] (fp32, col-major stride (1, sfa_stride)) and per-128x128 SFB.
    // Returns true if launched, false if no cached kernel or alignment/driver failure.
    bool launch_gemm_fp8(int dev, cudaStream_t stream,
                         uint32_t M, uint32_t N, uint32_t K,
                         uint32_t y_ld, uint32_t sfa_stride,
                         const void* a_fp8, const float* sfa,
                         const void* b_fp8, float* sfb,
                         void* d_bf16,
                         uint32_t preferred_sms = 128);

    // Launch Batched FP8 Einsum "bhr,hdr->bhd" (G=num_groups heads, M=batch, N=D, K=R):
    // A: [M, G, K] with strides (K, M*K, 1), SFA: [M, G, K/128] with col-major stride sfa_stride,
    // B: [G, N, K] contiguous, D: [M, G, N] with strides (y_ld, N, 1).
    bool launch_batched_fp8(int dev, cudaStream_t stream,
                            uint32_t G, uint32_t M, uint32_t N, uint32_t K,
                            uint32_t y_ld, uint32_t sfa_stride,
                            const void* a_fp8, const float* sfa,
                            const void* b_fp8, float* sfb,
                            void* d_bf16,
                            uint32_t preferred_sms = 128);

    const std::vector<DgKernelSpec>& specs() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Parse a single DeepGEMM `kernel.cu` file into a DgKernelSpec (pure CPU, no CUDA needed).
bool parse_dg_kernel_cu(const std::string& cu_text, DgKernelSpec* out);

}  // namespace fpr::pure

extern "C" {

typedef struct fpr_dg_pure_handle fpr_dg_pure_handle_t;

fpr_dg_pure_handle_t* fpr_dg_pure_create(const char* cache_dir);
void fpr_dg_pure_destroy(fpr_dg_pure_handle_t* h);
int fpr_dg_pure_has_gemm(fpr_dg_pure_handle_t* h, uint32_t M, uint32_t N, uint32_t K, uint32_t sms);
int fpr_dg_pure_launch_gemm(fpr_dg_pure_handle_t* h, int dev, void* cuda_stream,
                            uint32_t M, uint32_t N, uint32_t K,
                            uint32_t y_ld, uint32_t sfa_stride,
                            const void* a_fp8, const float* sfa,
                            const void* b_fp8, float* sfb,
                            void* d_bf16, uint32_t sms);

}  // extern "C"
