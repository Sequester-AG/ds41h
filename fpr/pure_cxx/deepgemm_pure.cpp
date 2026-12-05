#include "deepgemm_pure.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace fpr::pure {

namespace {

constexpr int kMaxDev = 8;
constexpr int kTmaCacheSlots = 4096;  // power of 2

inline uint32_t align_up_u32(uint32_t x, uint32_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

inline CUtensorMapSwizzle to_tma_swizzle(uint32_t mode) {
    switch (mode) {
        case 32: return CU_TENSOR_MAP_SWIZZLE_32B;
        case 64: return CU_TENSOR_MAP_SWIZZLE_64B;
        case 128: return CU_TENSOR_MAP_SWIZZLE_128B;
        default: return CU_TENSOR_MAP_SWIZZLE_NONE;
    }
}

struct DriverApi {
    using LibLoadFileFn = CUresult (*)(CUlibrary*, const char*, CUjit_option*, void**, unsigned int,
                                       CUlibraryOption*, void**, unsigned int);
    using LibGetCountFn = CUresult (*)(unsigned int*, CUlibrary);
    using LibEnumKernelsFn = CUresult (*)(CUkernel*, unsigned int, CUlibrary);
    using KernelGetFuncFn = CUresult (*)(CUfunction*, CUkernel);
    using FuncSetAttrFn = CUresult (*)(CUfunction, CUfunction_attribute, int);
    using TmaEncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                          const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                          const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    using TmaReplaceAddrFn = CUresult (*)(CUtensorMap*, void*);
    using LaunchKernelExFn = CUresult (*)(const CUlaunchConfig*, CUfunction, void**, void**);

    LibLoadFileFn lib_load_file = nullptr;
    LibGetCountFn lib_get_count = nullptr;
    LibEnumKernelsFn lib_enum_kernels = nullptr;
    KernelGetFuncFn kernel_get_func = nullptr;
    FuncSetAttrFn func_set_attr = nullptr;
    TmaEncodeTiledFn tma_encode_tiled = nullptr;
    TmaReplaceAddrFn tma_replace_addr = nullptr;
    LaunchKernelExFn launch_kernel_ex = nullptr;
    bool ok = false;

    template <class Fn>
    static Fn resolve(const char* name) {
        static constexpr unsigned int kVers[] = {13000, 12080, 12040, 12030, 12000};
        for (unsigned int ver : kVers) {
            void* p = nullptr;
            cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
            if (cudaGetDriverEntryPointByVersion(name, &p, ver, cudaEnableDefault, &q) == cudaSuccess &&
                q == cudaDriverEntryPointSuccess && p != nullptr) {
                return reinterpret_cast<Fn>(p);
            }
        }
        return nullptr;
    }

    DriverApi() {
        lib_load_file = resolve<LibLoadFileFn>("cuLibraryLoadFromFile");
        lib_get_count = resolve<LibGetCountFn>("cuLibraryGetKernelCount");
        lib_enum_kernels = resolve<LibEnumKernelsFn>("cuLibraryEnumerateKernels");
        kernel_get_func = resolve<KernelGetFuncFn>("cuKernelGetFunction");
        func_set_attr = resolve<FuncSetAttrFn>("cuFuncSetAttribute");
        tma_encode_tiled = resolve<TmaEncodeTiledFn>("cuTensorMapEncodeTiled");
        tma_replace_addr = resolve<TmaReplaceAddrFn>("cuTensorMapReplaceAddress");
        launch_kernel_ex = resolve<LaunchKernelExFn>("cuLaunchKernelEx");
        ok = lib_load_file && lib_get_count && lib_enum_kernels && kernel_get_func &&
             func_set_attr && tma_encode_tiled && tma_replace_addr && launch_kernel_ex;
    }
};

inline const DriverApi& drv_api() {
    static const DriverApi a;
    return a;
}

std::string trim(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

}  // namespace

uint32_t DgKernelSpec::smem_bytes(uint32_t K) const {
    uint32_t smem_d = align_up_u32(block_m * block_n * 2u, 1024u);
    uint32_t smem_a = block_m * block_k * 1u;
    uint32_t smem_b = block_n * block_k * 1u;
    uint32_t smem_sfa = align_up_u32(block_m * 4u, 128u);
    bool uniform_sfb = (block_k % block_n == 0);
    uint32_t shape_k_scales = ceil_div_u32(K, block_k);
    uint32_t smem_sfb = align_up_u32(shape_k_scales * (uniform_sfb ? 1u : 2u) * 4u, 8u);
    uint32_t smem_barriers = 2u * num_stages * 8u;
    return smem_d + num_stages * (smem_a + smem_b + smem_sfa) + smem_sfb + smem_barriers;
}

uint32_t DgKernelSpec::grid_dim_x(uint32_t M, uint32_t N) const {
    uint32_t m_blocks = ceil_div_u32(M, block_m);
    uint32_t n_blocks = ceil_div_u32(N, block_n);
    uint32_t total = m_blocks * n_blocks * num_groups;
    uint32_t g = std::min(num_sms, total);
    if (num_tma_multicast > 1) {
        g = align_up_u32(std::max(g, num_tma_multicast), num_tma_multicast);
        if (g > num_sms) g = (num_sms / num_tma_multicast) * num_tma_multicast;
    }
    return std::max(1u, g);
}

bool parse_dg_kernel_cu(const std::string& cu_text, DgKernelSpec* out) {
    if (!out) return false;
    const std::string needle = "sm90_fp8_gemm_1d2d_impl<";
    size_t pos = cu_text.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    size_t end = cu_text.find(">);", pos);
    if (end == std::string::npos) end = cu_text.find(">)", pos);
    if (end == std::string::npos) return false;

    std::string args_str = cu_text.substr(pos, end - pos);
    std::vector<std::string> toks;
    size_t start = 0;
    while (start < args_str.size()) {
        size_t comma = args_str.find(',', start);
        if (comma == std::string::npos) {
            toks.push_back(trim(std::string_view(args_str).substr(start)));
            break;
        }
        toks.push_back(trim(std::string_view(args_str).substr(start, comma - start)));
        start = comma + 1;
    }
    if (toks.size() < 18) return false;

    DgKernelSpec sp;
    sp.sfb_major_k = (toks[0].find("Major::K") != std::string::npos);
    auto u32 = [&](size_t i) -> uint32_t {
        return static_cast<uint32_t>(std::strtoul(toks[i].c_str(), nullptr, 10));
    };
    sp.shape_m = u32(1);
    sp.shape_n = u32(2);
    sp.shape_k = u32(3);
    sp.num_groups = u32(4);
    sp.block_m = u32(5);
    sp.block_n = u32(6);
    sp.block_k = u32(7);
    sp.swizzle_a = u32(8);
    sp.swizzle_b = u32(9);
    sp.swizzle_d = u32(10);
    sp.num_stages = u32(11);
    sp.num_tma_threads = u32(12);
    sp.num_math_threads = u32(13);
    sp.num_tma_multicast = u32(14);
    sp.is_multicast_on_a = (toks[15] == "true" || toks[15] == "1");
    sp.num_sms = u32(16);

    if (toks[17].find("Batched") != std::string::npos) sp.gemm_type = DgGemmType::Batched;
    else if (toks[17].find("MGroupedContiguous") != std::string::npos) sp.gemm_type = DgGemmType::MGroupedContiguous;
    else if (toks[17].find("MGroupedMasked") != std::string::npos) sp.gemm_type = DgGemmType::MGroupedMasked;
    else sp.gemm_type = DgGemmType::Normal;

    if (sp.block_m == 0 || sp.block_n == 0 || sp.block_k != 128) return false;
    *out = std::move(sp);
    return true;
}

struct DeepGemmPure::Impl {
    std::string cache_dir;
    std::vector<DgKernelSpec> specs;

    struct LoadedKernel {
        CUlibrary lib = nullptr;
        CUkernel kern = nullptr;
        CUfunction fn[kMaxDev] = {};
        uint32_t max_smem_set[kMaxDev] = {};
    };

    struct TmaTemplateKey {
        const DgKernelSpec* spec = nullptr;
        uint32_t M = 0, N = 0, K = 0, y_ld = 0, sfa_stride = 0;
        bool operator==(const TmaTemplateKey& o) const {
            return spec == o.spec && M == o.M && N == o.N && K == o.K &&
                   y_ld == o.y_ld && sfa_stride == o.sfa_stride;
        }
    };

    struct TmaTemplate {
        TmaTemplateKey key;
        CUtensorMap map_a {};
        CUtensorMap map_b {};
        CUtensorMap map_d {};
        CUtensorMap map_sfa {};
        bool ok = false;
    };

    std::mutex mu;
    std::unordered_map<const DgKernelSpec*, std::unique_ptr<LoadedKernel>> loaded;
    std::atomic<const TmaTemplate*> tma_slots[kTmaCacheSlots];
    std::vector<std::unique_ptr<TmaTemplate>> tma_owned;
    int ndev = 0;

    Impl() {
        for (int i = 0; i < kTmaCacheSlots; ++i) {
            tma_slots[i].store(nullptr, std::memory_order_relaxed);
        }
        if (cudaGetDeviceCount(&ndev) != cudaSuccess) ndev = 0;
        if (ndev > kMaxDev) ndev = kMaxDev;
    }

    static uint64_t hash_tma_key(const TmaTemplateKey& k) {
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
        mix(reinterpret_cast<uint64_t>(k.spec));
        mix(k.M); mix(k.N); mix(k.K); mix(k.y_ld); mix(k.sfa_stride);
        return h;
    }

    const TmaTemplate* find_tma_waitfree(const TmaTemplateKey& k) const {
        uint64_t h = hash_tma_key(k);
        for (int i = 0; i < kTmaCacheSlots; ++i) {
            const TmaTemplate* t = tma_slots[(h + i) & (kTmaCacheSlots - 1)].load(std::memory_order_acquire);
            if (!t) return nullptr;
            if (t->key == k) return t;
        }
        return nullptr;
    }

    const TmaTemplate* get_or_build_tma(const TmaTemplateKey& k,
                                        const void* a_ptr, const void* b_ptr,
                                        void* d_ptr, const float* sfa_ptr) {
        if (const TmaTemplate* ex = find_tma_waitfree(k)) return ex;
        std::lock_guard<std::mutex> lk(mu);
        if (const TmaTemplate* ex = find_tma_waitfree(k)) return ex;

        const auto& A = drv_api();
        auto tpl = std::make_unique<TmaTemplate>();
        tpl->key = k;
        const DgKernelSpec& sp = *k.spec;

        const bool batched = (sp.gemm_type == DgGemmType::Batched);
        const uint32_t G = sp.num_groups;
        const uint32_t box_a_k = (sp.swizzle_a == 0) ? sp.block_k : sp.swizzle_a;
        const uint32_t box_b_k = (sp.swizzle_b == 0) ? sp.block_k : sp.swizzle_b;
        const uint32_t box_d_n = (sp.swizzle_d == 0) ? sp.block_n : (sp.swizzle_d / 2u);

        auto enc_ok = true;
        if (!batched) {
            // 2D A [M, K] FP8
            cuuint64_t gdim_a[2] = {k.K, k.M};
            cuuint64_t gstr_a[1] = {k.K};
            cuuint32_t bdim_a[2] = {box_a_k, sp.block_m};
            cuuint32_t estr_a[2] = {1, 1};
            enc_ok &= (A.tma_encode_tiled(
                &tpl->map_a, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(a_ptr),
                gdim_a, gstr_a, bdim_a, estr_a,
                CU_TENSOR_MAP_INTERLEAVE_NONE, to_tma_swizzle(sp.swizzle_a),
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);

            // 2D B [N, K] FP8
            cuuint64_t gdim_b[2] = {k.K, k.N};
            cuuint64_t gstr_b[1] = {k.K};
            cuuint32_t bdim_b[2] = {box_b_k, sp.block_n};
            cuuint32_t estr_b[2] = {1, 1};
            enc_ok &= (A.tma_encode_tiled(
                &tpl->map_b, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(b_ptr),
                gdim_b, gstr_b, bdim_b, estr_b,
                CU_TENSOR_MAP_INTERLEAVE_NONE, to_tma_swizzle(sp.swizzle_b),
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);

            // 2D D [M, N] BF16 with row stride y_ld
            cuuint64_t gdim_d[2] = {k.N, k.M};
            cuuint64_t gstr_d[1] = {uint64_t(k.y_ld) * 2u};
            cuuint32_t bdim_d[2] = {box_d_n, sp.block_m};
            cuuint32_t estr_d[2] = {1, 1};
            enc_ok &= (A.tma_encode_tiled(
                &tpl->map_d, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d_ptr,
                gdim_d, gstr_d, bdim_d, estr_d,
                CU_TENSOR_MAP_INTERLEAVE_NONE, to_tma_swizzle(sp.swizzle_d),
                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);

            // 2D SFA [M, K/128] col-major FP32 (inner = M, outer = K/128, stride = sfa_stride * 4)
            cuuint64_t gdim_s[2] = {k.M, ceil_div_u32(k.K, 128u)};
            cuuint64_t gstr_s[1] = {uint64_t(k.sfa_stride) * 4u};
            cuuint32_t bdim_s[2] = {sp.block_m, 1u};
            cuuint32_t estr_s[2] = {1, 1};
            enc_ok &= (A.tma_encode_tiled(
                &tpl->map_sfa, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<float*>(sfa_ptr),
                gdim_s, gstr_s, bdim_s, estr_s,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
        } else {
            // 3D A [G, M, K] FP8
            cuuint64_t gdim_a[3] = {k.K, k.M, G};
            cuuint64_t gstr_a[2] = {k.K, uint64_t(k.M) * k.K};
            cuuint32_t bdim_a[3] = {box_a_k, sp.block_m, 1u};
            cuuint32_t estr_a[3] = {1, 1, 1};
            enc_ok &= (A.tma_encode_tiled(
                &tpl->map_a, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(a_ptr),
                gdim_a, gstr_a, bdim_a, estr_a,
                CU_TENSOR_MAP_INTERLEAVE_NONE, to_tma_swizzle(sp.swizzle_a),
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);

            // 3D B [G, N, K] FP8
            cuuint64_t gdim_b[3] = {k.K, k.N, G};
            cuuint64_t gstr_b[2] = {k.K, uint64_t(k.N) * k.K};
            cuuint32_t bdim_b[3] = {box_b_k, sp.block_n, 1u};
            cuuint32_t estr_b[3] = {1, 1, 1};
            enc_ok &= (A.tma_encode_tiled(
                &tpl->map_b, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(b_ptr),
                gdim_b, gstr_b, bdim_b, estr_b,
                CU_TENSOR_MAP_INTERLEAVE_NONE, to_tma_swizzle(sp.swizzle_b),
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);

            // 3D D [M, G, N] BF16 with strides (y_ld, N, 1) -> (inner=N, mid=M, outer=G)
            cuuint64_t gdim_d[3] = {k.N, k.M, G};
            cuuint64_t gstr_d[2] = {uint64_t(k.y_ld) * 2u, uint64_t(k.N) * 2u};
            cuuint32_t bdim_d[3] = {box_d_n, sp.block_m, 1u};
            cuuint32_t estr_d[3] = {1, 1, 1};
            enc_ok &= (A.tma_encode_tiled(
                &tpl->map_d, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, d_ptr,
                gdim_d, gstr_d, bdim_d, estr_d,
                CU_TENSOR_MAP_INTERLEAVE_NONE, to_tma_swizzle(sp.swizzle_d),
                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);

            // 2D SFA [M, G * (K/128)] col-major FP32
            cuuint64_t gdim_s[2] = {k.M, uint64_t(G) * ceil_div_u32(k.K, 128u)};
            cuuint64_t gstr_s[1] = {uint64_t(k.sfa_stride) * 4u};
            cuuint32_t bdim_s[2] = {sp.block_m, 1u};
            cuuint32_t estr_s[2] = {1, 1};
            enc_ok &= (A.tma_encode_tiled(
                &tpl->map_sfa, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<float*>(sfa_ptr),
                gdim_s, gstr_s, bdim_s, estr_s,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
        }

        tpl->ok = enc_ok;
        const TmaTemplate* raw = tpl.get();
        tma_owned.push_back(std::move(tpl));
        uint64_t h = hash_tma_key(k);
        for (int i = 0; i < kTmaCacheSlots; ++i) {
            int idx = int((h + i) & (kTmaCacheSlots - 1));
            if (tma_slots[idx].load(std::memory_order_relaxed) == nullptr) {
                tma_slots[idx].store(raw, std::memory_order_release);
                break;
            }
        }
        return raw;
    }

    LoadedKernel* ensure_loaded(const DgKernelSpec* spec, int dev, uint32_t smem) {
        std::lock_guard<std::mutex> lk(mu);
        const auto& A = drv_api();
        if (!A.ok || dev < 0 || dev >= kMaxDev) return nullptr;

        auto& ptr = loaded[spec];
        if (!ptr) {
            auto lk_obj = std::make_unique<LoadedKernel>();
            if (A.lib_load_file(&lk_obj->lib, spec->cubin_path.c_str(),
                                nullptr, nullptr, 0, nullptr, nullptr, 0) != CUDA_SUCCESS || !lk_obj->lib) {
                return nullptr;
            }
            unsigned int nk = 0;
            if (A.lib_get_count(&nk, lk_obj->lib) != CUDA_SUCCESS || nk == 0) return nullptr;
            std::vector<CUkernel> ks(nk);
            if (A.lib_enum_kernels(ks.data(), nk, lk_obj->lib) != CUDA_SUCCESS) return nullptr;
            lk_obj->kern = ks[0];
            ptr = std::move(lk_obj);
        }

        if (!ptr->fn[dev]) {
            int prev_dev = 0;
            cudaGetDevice(&prev_dev);
            cudaSetDevice(dev);
            CUfunction fn = nullptr;
            if (A.kernel_get_func(&fn, ptr->kern) != CUDA_SUCCESS || !fn) {
                cudaSetDevice(prev_dev);
                return nullptr;
            }
            if (spec->num_tma_multicast > 8) {
                A.func_set_attr(fn, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1);
            }
            ptr->fn[dev] = fn;
            cudaSetDevice(prev_dev);
        }

        if (smem > 48u * 1024u && smem > ptr->max_smem_set[dev]) {
            int prev_dev = 0;
            cudaGetDevice(&prev_dev);
            cudaSetDevice(dev);
            if (A.func_set_attr(ptr->fn[dev], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(smem)) == CUDA_SUCCESS) {
                ptr->max_smem_set[dev] = smem;
            }
            cudaSetDevice(prev_dev);
        }
        return ptr.get();
    }

    bool launch_impl(DgGemmType gtype, int dev, cudaStream_t stream,
                     uint32_t G, uint32_t M, uint32_t N, uint32_t K,
                     uint32_t y_ld, uint32_t sfa_stride,
                     const void* a_fp8, const float* sfa,
                     const void* b_fp8, float* sfb,
                     void* d_bf16, uint32_t preferred_sms,
                     const DgKernelSpec* spec) {
        if (!spec || !drv_api().ok) return false;
        if (((reinterpret_cast<uintptr_t>(a_fp8) | reinterpret_cast<uintptr_t>(sfa) |
              reinterpret_cast<uintptr_t>(b_fp8) | reinterpret_cast<uintptr_t>(d_bf16)) & 15u) != 0) {
            return false;
        }
        uint32_t smem = spec->smem_bytes(K);
        LoadedKernel* lk = ensure_loaded(spec, dev, smem);
        if (!lk || !lk->fn[dev]) return false;

        TmaTemplateKey tkey{spec, M, N, K, y_ld, sfa_stride};
        const TmaTemplate* tpl = get_or_build_tma(tkey, a_fp8, b_fp8, d_bf16, sfa);
        if (!tpl || !tpl->ok) return false;

        const auto& A = drv_api();
        CUtensorMap map_a = tpl->map_a;
        CUtensorMap map_b = tpl->map_b;
        CUtensorMap map_d = tpl->map_d;
        CUtensorMap map_sfa = tpl->map_sfa;
        if (A.tma_replace_addr(&map_a, const_cast<void*>(a_fp8)) != CUDA_SUCCESS ||
            A.tma_replace_addr(&map_b, const_cast<void*>(b_fp8)) != CUDA_SUCCESS ||
            A.tma_replace_addr(&map_d, d_bf16) != CUDA_SUCCESS ||
            A.tma_replace_addr(&map_sfa, const_cast<float*>(sfa)) != CUDA_SUCCESS) {
            return false;
        }

        int* grouped_layout = nullptr;
        uint32_t shape_m = M, shape_n = N, shape_k = K;
        void* params[9] = {
            &sfb, &grouped_layout,
            &shape_m, &shape_n, &shape_k,
            &map_a, &map_b, &map_d, &map_sfa
        };

        CUlaunchAttribute attrs[2];
        int na = 0;
        if (spec->num_tma_multicast > 1) {
            std::memset(&attrs[na], 0, sizeof(attrs[na]));
            attrs[na].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            attrs[na].value.clusterDim.x = spec->num_tma_multicast;
            attrs[na].value.clusterDim.y = 1;
            attrs[na].value.clusterDim.z = 1;
            ++na;
        }
        std::memset(&attrs[na], 0, sizeof(attrs[na]));
        attrs[na].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attrs[na].value.programmaticStreamSerializationAllowed = 1;
        ++na;

        CUlaunchConfig cfg {};
        cfg.gridDimX = spec->grid_dim_x(M, N);
        cfg.gridDimY = 1;
        cfg.gridDimZ = 1;
        cfg.blockDimX = spec->block_threads();
        cfg.blockDimY = 1;
        cfg.blockDimZ = 1;
        cfg.sharedMemBytes = smem;
        cfg.hStream = reinterpret_cast<CUstream>(stream);
        cfg.attrs = attrs;
        cfg.numAttrs = na;

        (void)gtype; (void)G; (void)preferred_sms;
        return A.launch_kernel_ex(&cfg, lk->fn[dev], params, nullptr) == CUDA_SUCCESS;
    }
};

DeepGemmPure::DeepGemmPure(const std::string& cache_dir) : impl_(std::make_unique<Impl>()) {
    namespace fs = std::filesystem;
    impl_->cache_dir = cache_dir;
    fs::path root(cache_dir);
    if (fs::exists(root / "cache") && fs::is_directory(root / "cache")) {
        root = root / "cache";
    }
    if (!fs::exists(root)) return;

    std::error_code ec;
    for (const auto& de : fs::directory_iterator(root, ec)) {
        if (!de.is_directory()) continue;
        std::string dn = de.path().filename().string();
        if (dn.rfind("sm90_fp8_gemm_1d2d", 0) != 0) continue;
        fs::path cu = de.path() / "kernel.cu";
        fs::path cubin = de.path() / "kernel.cubin";
        if (!fs::exists(cu) || !fs::exists(cubin)) continue;

        std::ifstream ifs(cu);
        if (!ifs) continue;
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        DgKernelSpec sp;
        if (parse_dg_kernel_cu(text, &sp)) {
            sp.dir_name = dn;
            sp.cubin_path = cubin.string();
            impl_->specs.push_back(std::move(sp));
        }
    }
}

DeepGemmPure::~DeepGemmPure() = default;

size_t DeepGemmPure::num_indexed_kernels() const {
    return impl_->specs.size();
}

const std::vector<DgKernelSpec>& DeepGemmPure::specs() const {
    return impl_->specs;
}

const DgKernelSpec* DeepGemmPure::select_kernel(DgGemmType gemm_type,
                                                uint32_t M, uint32_t N, uint32_t K,
                                                uint32_t num_groups,
                                                uint32_t preferred_sms) const {
    const DgKernelSpec* best = nullptr;
    int best_score = -1;
    for (const auto& sp : impl_->specs) {
        if (sp.gemm_type != gemm_type) continue;
        if (sp.shape_n != N || sp.shape_k != K) continue;
        if (sp.num_groups != num_groups) continue;
        if (sp.shape_m != 0 && sp.shape_m != M) continue;

        // Heuristic score: prefer exact preferred_sms, then highest waves efficiency & lowest tile waste.
        int score = 0;
        if (sp.num_sms == preferred_sms) score += 100000;
        else score += 50000 - int(std::abs(int(sp.num_sms) - int(preferred_sms))) * 100;

        uint32_t m_blocks = ceil_div_u32(M, sp.block_m);
        uint32_t n_blocks = ceil_div_u32(N, sp.block_n);
        uint32_t total_blocks = m_blocks * n_blocks * num_groups;
        uint32_t waves = ceil_div_u32(total_blocks, sp.num_sms);
        uint32_t waste_m = m_blocks * sp.block_m - M;
        score -= int(waves) * 500;
        score -= int(waste_m) * 4;
        if (sp.shape_m == M) score += 5000;
        score += int(sp.num_stages) * 10;

        if (!best || score > best_score) {
            best = &sp;
            best_score = score;
        }
    }
    return best;
}

bool DeepGemmPure::preload_kernel(const DgKernelSpec* spec, int ndev) {
    if (!spec) return false;
    int n = (ndev > 0) ? std::min(ndev, impl_->ndev) : impl_->ndev;
    uint32_t smem = spec->smem_bytes(spec->shape_k);
    for (int d = 0; d < n; ++d) {
        if (!impl_->ensure_loaded(spec, d, smem)) return false;
    }
    return true;
}

bool DeepGemmPure::launch_gemm_fp8(int dev, cudaStream_t stream,
                                   uint32_t M, uint32_t N, uint32_t K,
                                   uint32_t y_ld, uint32_t sfa_stride,
                                   const void* a_fp8, const float* sfa,
                                   const void* b_fp8, float* sfb,
                                   void* d_bf16, uint32_t preferred_sms) {
    const DgKernelSpec* sp = select_kernel(DgGemmType::Normal, M, N, K, 1, preferred_sms);
    return impl_->launch_impl(DgGemmType::Normal, dev, stream, 1, M, N, K, y_ld, sfa_stride,
                              a_fp8, sfa, b_fp8, sfb, d_bf16, preferred_sms, sp);
}

bool DeepGemmPure::launch_batched_fp8(int dev, cudaStream_t stream,
                                      uint32_t G, uint32_t M, uint32_t N, uint32_t K,
                                      uint32_t y_ld, uint32_t sfa_stride,
                                      const void* a_fp8, const float* sfa,
                                      const void* b_fp8, float* sfb,
                                      void* d_bf16, uint32_t preferred_sms) {
    const DgKernelSpec* sp = select_kernel(DgGemmType::Batched, M, N, K, G, preferred_sms);
    return impl_->launch_impl(DgGemmType::Batched, dev, stream, G, M, N, K, y_ld, sfa_stride,
                              a_fp8, sfa, b_fp8, sfb, d_bf16, preferred_sms, sp);
}

}  // namespace fpr::pure

struct fpr_dg_pure_handle {
    std::unique_ptr<fpr::pure::DeepGemmPure> dg;
};

extern "C" {

fpr_dg_pure_handle_t* fpr_dg_pure_create(const char* cache_dir) {
    try {
        auto* h = new fpr_dg_pure_handle();
        h->dg = std::make_unique<fpr::pure::DeepGemmPure>(cache_dir ? cache_dir : "");
        return h;
    } catch (...) {
        return nullptr;
    }
}

void fpr_dg_pure_destroy(fpr_dg_pure_handle_t* h) {
    delete h;
}

int fpr_dg_pure_has_gemm(fpr_dg_pure_handle_t* h, uint32_t M, uint32_t N, uint32_t K, uint32_t sms) {
    if (!h || !h->dg) return 0;
    return h->dg->has_kernel(fpr::pure::DgGemmType::Normal, M, N, K, 1, sms) ? 1 : 0;
}

int fpr_dg_pure_launch_gemm(fpr_dg_pure_handle_t* h, int dev, void* cuda_stream,
                            uint32_t M, uint32_t N, uint32_t K,
                            uint32_t y_ld, uint32_t sfa_stride,
                            const void* a_fp8, const float* sfa,
                            const void* b_fp8, float* sfb,
                            void* d_bf16, uint32_t sms) {
    if (!h || !h->dg) return 0;
    return h->dg->launch_gemm_fp8(dev, static_cast<cudaStream_t>(cuda_stream),
                                  M, N, K, y_ld, sfa_stride,
                                  a_fp8, sfa, b_fp8, sfb, d_bf16, sms) ? 1 : 0;
}

}  // extern "C"
