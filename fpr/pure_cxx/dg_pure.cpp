// dg_pure.cpp -- 100% Pure C++20 implementation of fpr_dg_table() (dg_cabi.h)
// backed directly by DeepGemmPure (405 cached SM90a TMA cubins via CUDA Driver API).
// ZERO Python, ZERO libtorch, ZERO callBoxed, ZERO global num_sms lock.

#include "deepgemm_pure.h"
#include "../kernels/attn_dense/dg_cabi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>

namespace {

std::mutex g_init_mu;
std::unique_ptr<fpr::pure::DeepGemmPure> g_dg;

fpr::pure::DeepGemmPure* get_dg() {
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (!g_dg) {
        const char* env_dir = std::getenv("FPR_DG_CACHE_DIR");
        std::string dir;
        if (env_dir && *env_dir) {
            dir = env_dir;
        } else {
            const char* jit = std::getenv("DG_JIT_CACHE_DIR");
            if (jit && *jit) {
                dir = std::string(jit) + "/cache";
            } else {
                dir = "/data/claude-ds/r8_stage/cache/deepgemm/cache";
            }
        }
        g_dg = std::make_unique<fpr::pure::DeepGemmPure>(dir);
    }
    return g_dg.get();
}

static inline bool view_ok(const FprDgView& v, int min_dim, int max_dim, int32_t dt) {
    return v.ptr != nullptr && v.ndim >= min_dim && v.ndim <= max_dim && v.dtype == dt;
}

static int c_dg_fp8_gemm_nt(const void* p) {
    if (!p) return FPR_E_ARG;
    const auto& args = *static_cast<const FprDgGemmArgs*>(p);
    if (!view_ok(args.a, 2, 2, FPR_DG_E4M3) ||
        !view_ok(args.sfa, 2, 2, FPR_DG_F32) ||
        !view_ok(args.b, 2, 2, FPR_DG_E4M3) ||
        !view_ok(args.sfb, 2, 2, FPR_DG_F32) ||
        !view_ok(args.d, 2, 2, FPR_DG_BF16)) {
        return FPR_E_ARG;
    }
    const uint32_t M = static_cast<uint32_t>(args.a.sizes[0]);
    const uint32_t K = static_cast<uint32_t>(args.a.sizes[1]);
    const uint32_t N = static_cast<uint32_t>(args.b.sizes[0]);
    if (static_cast<uint32_t>(args.b.sizes[1]) != K ||
        static_cast<uint32_t>(args.d.sizes[0]) != M ||
        static_cast<uint32_t>(args.d.sizes[1]) != N) {
        return FPR_E_SHAPE;
    }
    if (M == 0 || N == 0 || K == 0) return FPR_OK;
    const uint32_t y_ld = static_cast<uint32_t>(args.d.strides[0]);
    // SFA is MN-major [M, K/128] with strides (1, sfa_stride)
    const uint32_t sfa_stride = (args.sfa.strides[0] == 1)
                                    ? static_cast<uint32_t>(args.sfa.strides[1])
                                    : static_cast<uint32_t>(M);
    const uint32_t sms = args.num_sms > 0 ? static_cast<uint32_t>(args.num_sms) : 128u;
    auto* dg = get_dg();
    if (!dg) return FPR_E_INIT;
    const bool ok = dg->launch_gemm_fp8(
        args.call.device, args.call.stream,
        M, N, K, y_ld, sfa_stride,
        args.a.ptr, static_cast<const float*>(args.sfa.ptr),
        args.b.ptr, static_cast<float*>(args.sfb.ptr),
        args.d.ptr, sms);
    return ok ? FPR_OK : FPR_E_SHAPE;
}

static int c_dg_fp8_einsum(const void* p) {
    if (!p) return FPR_E_ARG;
    const auto& args = *static_cast<const FprDgEinsumArgs*>(p);
    // einsum("bhr,hdr->bhd"):
    // a: [M=b, G=h, K=r] E4M3
    // b: [G=h, N=d, K=r] E4M3
    // d: [M=b, G=h, N=d] BF16
    if (!view_ok(args.a, 3, 3, FPR_DG_E4M3) ||
        !view_ok(args.sfa, 2, 3, FPR_DG_F32) ||
        !view_ok(args.b, 3, 3, FPR_DG_E4M3) ||
        !view_ok(args.sfb, 2, 3, FPR_DG_F32) ||
        !view_ok(args.d, 3, 3, FPR_DG_BF16)) {
        return FPR_E_ARG;
    }
    const uint32_t M = static_cast<uint32_t>(args.a.sizes[0]);
    const uint32_t G = static_cast<uint32_t>(args.a.sizes[1]);
    const uint32_t K = static_cast<uint32_t>(args.a.sizes[2]);
    const uint32_t N = static_cast<uint32_t>(args.b.sizes[1]);
    if (static_cast<uint32_t>(args.b.sizes[0]) != G ||
        static_cast<uint32_t>(args.b.sizes[2]) != K ||
        static_cast<uint32_t>(args.d.sizes[0]) != M ||
        static_cast<uint32_t>(args.d.sizes[1]) != G ||
        static_cast<uint32_t>(args.d.sizes[2]) != N) {
        return FPR_E_SHAPE;
    }
    if (M == 0 || G == 0 || N == 0 || K == 0) return FPR_OK;
    const uint32_t y_ld = static_cast<uint32_t>(args.d.strides[0]);
    const uint32_t sfa_stride = (args.sfa.ndim == 3 && args.sfa.strides[0] == 1)
                                    ? static_cast<uint32_t>(args.sfa.strides[2])
                                    : static_cast<uint32_t>(M);
    const uint32_t sms = args.num_sms > 0 ? static_cast<uint32_t>(args.num_sms) : 128u;
    auto* dg = get_dg();
    if (!dg) return FPR_E_INIT;
    const bool ok = dg->launch_batched_fp8(
        args.call.device, args.call.stream,
        G, M, N, K, y_ld, sfa_stride,
        args.a.ptr, static_cast<const float*>(args.sfa.ptr),
        args.b.ptr, static_cast<float*>(args.sfb.ptr),
        args.d.ptr, sms);
    return ok ? FPR_OK : FPR_E_SHAPE;
}

static const FprFnEntry k_dg_fns[] = {
    {"dg.fp8_gemm_nt", c_dg_fp8_gemm_nt, nullptr, (int64_t)sizeof(FprDgGemmArgs)},
    {"dg.fp8_einsum",  c_dg_fp8_einsum,  nullptr, (int64_t)sizeof(FprDgEinsumArgs)},
};

static const FprExtTable k_dg_table = {
    FPR_CABI_VERSION,
    "dg",
    "pure-cxx-m4",
    2,
    k_dg_fns,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) const FprExtTable* fpr_dg_table(void) {
    return &k_dg_table;
}

extern "C" __attribute__((visibility("default"))) int fpr_dg_pure_init_cache(const char* cache_dir) {
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (!cache_dir || !*cache_dir) return FPR_E_ARG;
    g_dg = std::make_unique<fpr::pure::DeepGemmPure>(cache_dir);
    if (g_dg->num_indexed_kernels() == 0) return FPR_E_INIT;

    // Preload every cubin selectable across all 6 DeepSeek-V4.1-Flash dense shapes and all M in [1..18432]
    // BEFORE any multi-GPU NVLink spin-wait runs (cuLibraryLoadFromFile serializes across active CUDA contexts!).
    struct Shape { fpr::pure::DgGemmType t; uint32_t G, N, K; };
    static constexpr Shape kShapes[] = {
        {fpr::pure::DgGemmType::Normal,  1, 1792,  5120},
        {fpr::pure::DgGemmType::Normal,  1, 32768, 1280},
        {fpr::pure::DgGemmType::Normal,  1, 5120,  8192},
        {fpr::pure::DgGemmType::Normal,  1, 1152,  5120},
        {fpr::pure::DgGemmType::Normal,  1, 5120,   640},
        {fpr::pure::DgGemmType::Batched, 8, 1024,  4096},
    };
    static constexpr uint32_t kSmsList[] = {108u, 112u, 114u, 116u, 120u, 124u, 128u, 132u};
    std::unordered_set<const fpr::pure::DgKernelSpec*> to_load;
    for (const auto& s : kShapes) {
        for (uint32_t sms : kSmsList) {
            for (uint32_t M = 1; M <= 36864; M += (M < 512 ? 1 : 64)) {
                if (const auto* sp = g_dg->select_kernel(s.t, M, s.N, s.K, s.G, sms)) {
                    to_load.insert(sp);
                }
            }
        }
    }
    int ok_cnt = 0;
    for (const auto* sp : to_load) {
        if (g_dg->preload_kernel(sp, 4)) ++ok_cnt;
    }
    std::fprintf(stderr, "[fpr_dg_pure] preloaded %d/%zu DeepGEMM FP8 cubins across 4 GPUs\n",
                 ok_cnt, to_load.size());
    return FPR_OK;
}
