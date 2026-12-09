// engine_pure.cpp -- 100% Pure C++20 + CUDA 13 4-GPU DeepSeek-V4.1-Flash Engine.
// ZERO Python, ZERO libtorch, ZERO Triton, ZERO vLLM!

#include "engine_pure.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>

#include "../engine/mixed_cxx/fpr_cabi.h"
#include "../kernels/attn_dense/dense_cabi.h"
#include "../kernels/attn_dense/dg_cabi.h"
#include "../kernels/attn_dense/gather_k_cabi.h"
#include "../kernels/attn_dense/ropeq64_cabi.h"
#include "../kernels/attn_dense/w8a16_cabi.h"
#include "../kernels/engram/engram_cabi.h"
#include "../kernels/hsdtail/ctx3_cabi.h"
#include "../kernels/hsdtail/dtail_cabi.h"
#include "../kernels/indexer2f/idx2f_fcand8_cabi.h"
#include "../kernels/indexer2f/idx2f_pf4_cabi.h"
#include "../kernels/indexer2f/idx2f_topk_cabi.h"
#include "../kernels/indexer2f/idx2f_topk4_cabi.h"
#include "../kernels/mhc_fuse/mhcf_cabi.h"
#include "../kernels/moe_v4/moe_v4_cabi.h"
#include "../kernels/moe_x2/moe_x2_cabi.h"
#include "../kernels/pagecopy/pagecopy_cabi.h"
#include "../kernels/sp_layer/comm_cabi.h"
#include "../kernels/sp_layer/comm_c1_cabi.h"
#include "../kernels/sp_layer/mhc_cabi.h"
#include "cuda_ops_pure.h"
#include "ptx_fused_ops.h"
#include "deepgemm_pure.h"
#include "engram_pure.h"
#include "flashmla_pure.h"
#include "hsd_glue_cxx.h"
#include "moe_prefill_pure_cabi.h"
#include "safetensors_reader.h"
#include "sampler_cxx.h"
#include "sampler_rng.h"
#include "vision_tower.h"
#include "wcache_pure.h"
#include "c1mega_pure.h"

namespace fpr::pure {

namespace {

constexpr int kNumLayers = 40;
constexpr int kDSparkBlocks = 3;
constexpr int kNumWinLayers = kNumLayers + kDSparkBlocks;  // 43 (40 target + 3 DSpark drafter)
constexpr int kDSparkExperts = 128;
constexpr int kHsdMaxSlots = 320;
constexpr int kHsdMaxSlotsP1 = kHsdMaxSlots + 1;
constexpr int kHsdMaxMr = 4 * kHsdMaxSlotsP1;  // 1284
constexpr int kMaxSpecK = 7;
constexpr int kHsdMaxSeqsPerRank = 80;
constexpr int kHsdMaxSPerRank = kHsdMaxSeqsPerRank * (kMaxSpecK + 1);  // 640
constexpr int kHsdMaxRdPerRank = kHsdMaxSeqsPerRank * kMaxSpecK;       // 560
constexpr int kHsdNbw = 6;
constexpr int kHsdIdxW = 192;
constexpr int kMarkovRank = 256;
constexpr int64_t kNoiseId = 128799;
constexpr int kHidden = 5120;
constexpr int kHcMult = 4;
constexpr int kNumHeads = 64;
constexpr int kHeadDim = 512;
constexpr int kQLora = 1280;
constexpr int kKvLora = 512;
constexpr int kOGroups = 8;
constexpr int kOLora = 1024;
constexpr int kNumExperts = 384;
constexpr int kTopKExperts = 6;
constexpr int kSharedInterLocal = 576;  // 2304 / 4
constexpr int kVocabSize = 129280;
constexpr int kVocabShard = 32320;      // 129280 / 4
constexpr int kPageTokens = 64;
constexpr int kWinPageTokens = 32;
constexpr int kKvBytesPerTokV4 = 584;   // 576 raw + 8 ue8m0 scales
constexpr int kIdxKeyBytes = 132;       // 128 fp8 + 4 fp32 scale
// Exact geometry.py 576-byte aligned per-layer page strides:
constexpr int kWinLayerPageBytes = 19008;  // ceil_576(32 * 584)
constexpr int kCompPageBytesCR2 = 19008;   // ceil_576(32 * 584) for L2, L8, L14
constexpr int kCompPageBytesCR1 = 37440;   // ceil_576(64 * 584) for L20
constexpr int kIdxPageBytesCR2 = 4608;     // ceil_576(32 * 132) for L2, L8, L14
constexpr int kIdxPageBytesCR1 = 8640;     // ceil_576(64 * 132) for L20
constexpr int kMaxBtCols = 10240;          // 655,360 / 64
constexpr int kImageRouteLo = 129264;
constexpr int kImageRouteHi = 129268;
constexpr float kRmsEps = 1e-20f;
constexpr float kHcEps = 1e-6f;
constexpr int kHcSinkhornIters = 20;
constexpr float kRouteScale = 1.5f;
constexpr float kSwigluLimit = 10.0f;
constexpr float kSmScale = 0.044194173824159216f;  // 1.0f / sqrt(512.0f)

constexpr int kCompressRatio[kNumLayers] = {
    0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};

// Which KV pool index (0..3 for layers {2,8,14,20}, or -1 for window-only L0/L1) each layer uses
inline int kv_pool_of_layer(int L) {
    if (L < 2) return -1;
    if (L < 8) return 0;   // source L2
    if (L < 14) return 1;  // source L8
    if (L < 20) return 2;  // source L14
    return 3;              // source L20
}

inline bool is_kv_source_layer(int L) {
    return L == 2 || L == 8 || L == 14 || L == 20;
}

inline bool is_index_layer(int L) {
    return L == 2 || L == 8 || L == 14 || L == 20 || L == 24 || L == 28 || L == 32 || L == 36;
}

inline int comp_page_bytes_of_pool(int pool) {
    return (pool < 3) ? kCompPageBytesCR2 : kCompPageBytesCR1;
}

inline int idx_page_bytes_of_pool(int pool) {
    return (pool < 3) ? kIdxPageBytesCR2 : kIdxPageBytesCR1;
}

inline bool is_engram_layer(int L) {
    return L == 1 || L == 14;
}

inline int engram_lidx(int L) {
    return (L == 1) ? 0 : 1;
}

double mono_now_s() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

// Simple RAII CUDA device buffer (zero libtorch!)
struct DevBuf {
    int dev = -1;
    void* ptr = nullptr;
    size_t bytes = 0;
    bool owned = true;

    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : dev(o.dev), ptr(o.ptr), bytes(o.bytes), owned(o.owned) {
        o.dev = -1; o.ptr = nullptr; o.bytes = 0; o.owned = true;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            dev = o.dev; ptr = o.ptr; bytes = o.bytes; owned = o.owned;
            o.dev = -1; o.ptr = nullptr; o.bytes = 0; o.owned = true;
        }
        return *this;
    }

    void view_of(const DevBuf& base, size_t offset, size_t nbytes) noexcept {
        reset();
        dev = base.dev;
        ptr = static_cast<uint8_t*>(base.ptr) + offset;
        bytes = nbytes;
        owned = false;
    }

    bool alloc(int d, size_t nbytes, bool zero = false) {
        reset();
        if (nbytes == 0) return true;
        int prev = 0;
        cudaGetDevice(&prev);
        if (cudaSetDevice(d) != cudaSuccess) return false;
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, nbytes);
        if (e == cudaSuccess && zero) e = cudaMemset(p, 0, nbytes);
        cudaSetDevice(prev);
        if (e != cudaSuccess) {
            if (p) cudaFree(p);
            return false;
        }
        dev = d;
        ptr = p;
        bytes = nbytes;
        owned = true;
        return true;
    }

    void reset() {
        if (owned && ptr && dev >= 0) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(dev);
            cudaFree(ptr);
            cudaSetDevice(prev);
        }
        ptr = nullptr;
        bytes = 0;
        dev = -1;
        owned = true;
    }
};

// Flat open-addressed POD hash table for CUDA Graph lookup (0 heap nodes, 1 cache-line probe)
template <uint32_t Cap = 256>
struct FlatGraphMap {
    static constexpr uint32_t kMask = Cap - 1u;
    uint8_t used[Cap] = {};
    uint64_t keys[Cap] = {};
    cudaGraphExec_t vals[Cap] = {};

    static inline uint32_t hash_u64(uint64_t k) noexcept {
        return static_cast<uint32_t>((k * 11400714819323198485ULL) >> 52) & kMask;
    }
    cudaGraphExec_t find(uint64_t k) const noexcept {
        uint32_t idx = hash_u64(k);
        for (uint32_t s = 0; s < Cap; ++s) {
            if (!used[idx]) return nullptr;
            if (keys[idx] == k) return vals[idx];
            idx = (idx + 1u) & kMask;
        }
        return nullptr;
    }
    void insert(uint64_t k, cudaGraphExec_t v) noexcept {
        uint32_t idx = hash_u64(k);
        for (uint32_t s = 0; s < Cap; ++s) {
            if (!used[idx] || keys[idx] == k) {
                used[idx] = 1; keys[idx] = k; vals[idx] = v; return;
            }
            idx = (idx + 1u) & kMask;
        }
    }
    void destroy_all() noexcept {
        for (uint32_t i = 0; i < Cap; ++i) {
            if (used[i] && vals[i]) {
                cudaGraphExecDestroy(vals[i]);
                vals[i] = nullptr;
                used[i] = 0;
            }
        }
    }
};

// Simple RAII page-locked host buffer for zero-stall async PCIe DMA
struct PinBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    PinBuf() = default;
    ~PinBuf() { reset(); }
    PinBuf(const PinBuf&) = delete;
    PinBuf& operator=(const PinBuf&) = delete;
    PinBuf(PinBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    PinBuf& operator=(PinBuf&& o) noexcept {
        if (this != &o) { reset(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }

    bool alloc(size_t nbytes) {
        reset();
        if (nbytes == 0) return true;
        void* p = nullptr;
        if (cudaHostAlloc(&p, nbytes, cudaHostAllocDefault) != cudaSuccess) return false;
        ptr = p;
        bytes = nbytes;
        return true;
    }

    void reset() {
        if (ptr) cudaFreeHost(ptr);
        ptr = nullptr;
        bytes = 0;
    }
};

// Direct file pread -> pinned staging -> GPU async DMA helper
bool load_wcache_tensor_to_gpu(int dev,
                               cudaStream_t stream,
                               const std::string& file_path,
                               const WCacheTensorEntry& entry,
                               void* pinned_stage,
                               size_t stage_bytes,
                               DevBuf* dst,
                               std::string* err) {
    if (!dst->alloc(dev, entry.nbytes, false)) {
        if (err) *err = "cudaMalloc failed for " + entry.key + "." + entry.name + " (" + std::to_string(entry.nbytes) + " B)";
        return false;
    }
    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "open failed: " + file_path;
        return false;
    }
    uint64_t done = 0;
    while (done < entry.nbytes) {
        size_t chunk = static_cast<size_t>(std::min<uint64_t>(stage_bytes, entry.nbytes - done));
        ssize_t n = ::pread(fd, pinned_stage, chunk, static_cast<off_t>(entry.offset + done));
        if (n != static_cast<ssize_t>(chunk)) {
            ::close(fd);
            if (err) *err = "pread failed on " + file_path;
            return false;
        }
        cudaError_t e = cudaMemcpyAsync(static_cast<uint8_t*>(dst->ptr) + done, pinned_stage, chunk,
                                        cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            ::close(fd);
            if (err) *err = "cudaMemcpyAsync H2D failed for " + entry.key + "." + entry.name;
            return false;
        }
        done += chunk;
    }
    ::close(fd);
    return true;
}

const WCacheTensorEntry* find_tensor(const WCacheFileIndex& fi, const std::string& name) {
    for (const auto& t : fi.tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

// Resolved C-ABI function pointers from our 29 pure C-ABI shared libraries (27 M3 + dg + flashmla)
using FprCabiFn = int (*)(const void*);

struct PureKernelTable {
    std::vector<void*> dl_handles;

    FprCabiFn pagecopy_copy = nullptr;
    FprCabiFn mhcf_init = nullptr;
    FprCabiFn mhcf_fa = nullptr;
    FprCabiFn mhcf_frow = nullptr;
    FprCabiFn mhcf_fmix = nullptr;
    FprCabiFn mhcf_fb_out = nullptr;
    FprCabiFn mhcf_fb_mix = nullptr;
    FprCabiFn mhcf_frow_rs = nullptr;
    FprCabiFn mhcf_frow_rsl = nullptr;
    FprCabiFn comm_c1_init = nullptr;
    FprCabiFn comm_c1_ag_push2v_wait = nullptr;
    FprCabiFn comm_c1_ag_rt = nullptr;
    FprCabiFn comm_c1_ag_push_noep = nullptr;
    FprCabiFn comm_c1_rtop_agw = nullptr;
    FprCabiFn comm_c1_rs_cpushv = nullptr;
    FprCabiFn comm_c1_rs_pushv = nullptr;
    FprCabiFn comm_c1_rs_sumv = nullptr;
    FprCabiFn comm_c1_rs_cpushl = nullptr;
    FprCabiFn comm_c1_rs_cpushl_push = nullptr;
    FprCabiFn comm_c1_swiglu_aq128_576 = nullptr;
    FprCabiFn comm_c1_quant_rows = nullptr;
    FprCabiFn mhc_k1a_x = nullptr;
    FprCabiFn mhc_k1b_out = nullptr;
    FprCabiFn attn_norm_rope2 = nullptr;
    FprCabiFn attn_norm_rope = nullptr;
    FprCabiFn attn_rope_q_insert = nullptr;
    FprCabiFn attn_inv_rope = nullptr;
    FprCabiFn gatherk_gather = nullptr;
    FprCabiFn w8a16_init = nullptr;
    FprCabiFn w8a16_gemm = nullptr;
    FprCabiFn engram_hash = nullptr;
    FprCabiFn engram_gather = nullptr;
    FprCabiFn engram_inject = nullptr;
    FprCabiFn comm_ag_push = nullptr;
    FprCabiFn comm_ag_push2 = nullptr;
    FprCabiFn comm_wait = nullptr;
    FprCabiFn comm_rs_push = nullptr;
    FprCabiFn comm_rs_sum = nullptr;
    FprCabiFn comm_peer_copy = nullptr;
    FprCabiFn moe_v4_init = nullptr;
    FprCabiFn moe_v4_gemm1r = nullptr;
    FprCabiFn moe_v4_gemm2r = nullptr;
    FprCabiFn moe_v4_swiglu = nullptr;
    FprCabiFn moe_v4_prepr6 = nullptr;
    FprCabiFn moe_v4_combine = nullptr;
    FprCabiFn moe_v4r_init = nullptr;
    FprCabiFn moe_v4r_route2r = nullptr;
    FprCabiFn moe_x2_init = nullptr;
    FprCabiFn moe_x2_run_w4a8 = nullptr;
    FprCabiFn moe_x2_quant_tok = nullptr;
    FprCabiFn moe_x2_gather_q8 = nullptr;
    FprCabiFn moe_x2_gemm12_w4a8 = nullptr;
    FprCabiFn moe_prefill_run = nullptr;
    int64_t (*moe_prefill_ws_bytes)(int64_t, int64_t, int64_t, int64_t, int64_t) = nullptr;
    FprCabiFn idx_f8_init = nullptr;
    FprCabiFn idx_f8_prep = nullptr;
    FprCabiFn idx_f8_logits = nullptr;
    FprCabiFn idx_f8_logits_dense = nullptr;
    FprCabiFn idx_f8_remap = nullptr;
    FprCabiFn idx_pf4_init = nullptr;
    FprCabiFn idx_pf4_logits_prefill = nullptr;
    FprCabiFn idx_topk_init = nullptr;
    FprCabiFn idx_topk_block_max = nullptr;
    FprCabiFn idx_topk_topk = nullptr;
    FprCabiFn idx_topk_select_blocks = nullptr;
    FprCabiFn idx_topk_prep2 = nullptr;
    FprCabiFn idx_topk4_init = nullptr;
    FprCabiFn idx_topk4_topk4 = nullptr;
    FprCabiFn dg_fp8_gemm_nt = nullptr;
    FprCabiFn dg_fp8_einsum = nullptr;
    FprCabiFn fmla_sched_meta = nullptr;
    FprCabiFn fmla_sparse_decode = nullptr;
    FprCabiFn fmla_sparse_prefill = nullptr;
    FprCabiFn ctx3_norm_insert3 = nullptr;
    FprCabiFn dtail_run = nullptr;
    FprCabiFn ropeq64_inv_rope_fp8_quant = nullptr;
    // Optional C1 Hopper Megakernels (c1mega_k7 + c1d_k7 + c1idx_host)
    FprCabiFn c1m_info = nullptr;
    FprCabiFn c1m_maps = nullptr;
    FprCabiFn c1m_pack_layer = nullptr;
    FprCabiFn c1m_run = nullptr;
    FprCabiFn c1d_info = nullptr;
    FprCabiFn c1d_maps = nullptr;
    FprCabiFn c1d_pack_layer = nullptr;
    FprCabiFn c1d_run = nullptr;
    FprCabiFn c1ix_info = nullptr;
    FprCabiFn c1ix_maps = nullptr;
    FprCabiFn c1ix_pack_ix = nullptr;
    FprCabiFn c1ix_pack_eg = nullptr;
    FprCabiFn c1ix_pack_e0 = nullptr;
    FprCabiFn c1ix_aux3_mean = nullptr;

    ~PureKernelTable() {
        for (void* h : dl_handles) {
            if (h) dlclose(h);
        }
    }

    const FprExtTable* open_table(const std::string& path, const char* sym, std::string* err) {
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            const char* de = dlerror();
            if (err) *err = "dlopen(" + path + "): " + (de ? de : "?");
            return nullptr;
        }
        dl_handles.push_back(h);
        using TblFn = const FprExtTable* (*)();
        auto fn = reinterpret_cast<TblFn>(dlsym(h, sym));
        if (!fn) {
            if (err) *err = "dlsym(" + path + ", " + sym + ") failed";
            return nullptr;
        }
        const FprExtTable* t = fn();
        if (!t || t->abi_version != FPR_CABI_VERSION) {
            if (err) *err = "ABI mismatch in " + path;
            return nullptr;
        }
        return t;
    }

    static FprCabiFn resolve_fn(const FprExtTable* t, const char* name, int64_t expected_size, std::string* err) {
        for (int i = 0; i < t->n_fns; ++i) {
            if (t->fns[i].name && std::strcmp(t->fns[i].name, name) == 0) {
                if (expected_size > 0 && t->fns[i].args_size != expected_size) {
                    if (err) {
                        *err = std::string(name) + ": args_size mismatch (" +
                               std::to_string(t->fns[i].args_size) + " vs " + std::to_string(expected_size) + ")";
                    }
                    return nullptr;
                }
                return t->fns[i].fn;
            }
        }
        if (err) *err = std::string("missing C-ABI fn ") + name;
        return nullptr;
    }

    bool load_all(const std::string& dir, const std::string& dg_cache_dir, std::string* err) {
        auto load = [&](const char* so_name, const char* sym) -> const FprExtTable* {
            return open_table(dir + "/" + so_name, sym, err);
        };
        const FprExtTable* t_pc = load("libfpr_k_pagecopy.so", "fpr_pagecopy_table");
        const FprExtTable* t_mhcf = load("libfpr_k_mhcf.so", "fpr_mhcf_table");
        const FprExtTable* t_mhc = load("libfpr_k_mhc.so", "fpr_mhc_table");
        const FprExtTable* t_ad = load("libfpr_k_attn_dense.so", "fpr_attn_dense_table");
        const FprExtTable* t_gk = load("libfpr_k_gatherk.so", "fpr_gatherk_table");
        const FprExtTable* t_w8 = load("libfpr_k_w8a16.so", "fpr_w8a16_table");
        const FprExtTable* t_eg = load("libfpr_k_engram.so", "fpr_engram_table");
        const FprExtTable* t_cm = load("libfpr_k_comm.so", "fpr_comm_table");
        const FprExtTable* t_cm1 = load("libfpr_k_comm_c1.so", "fpr_comm_c1_table");
        const FprExtTable* t_mv4 = load("libfpr_k_moe_v4.so", "fpr_moe_v4_table");
        const FprExtTable* t_mv4r = load("libfpr_k_moe_v4r.so", "fpr_moe_v4r_table");
        const FprExtTable* t_mx2 = load("libfpr_k_moe_x2.so", "fpr_moe_x2_table");
        const FprExtTable* t_if8 = load("libfpr_k_idx2f_fcand8.so", "fpr_idx2f_fcand8_table");
        const FprExtTable* t_pf4 = load("libfpr_k_idx2f_pf4.so", "fpr_idx2f_pf4_table");
        const FprExtTable* t_itk = load("libfpr_k_idx2f_topk.so", "fpr_idx2f_topk_table");
        const FprExtTable* t_itk4 = load("libfpr_k_idx2f_topk4.so", "fpr_idx2f_topk4_table");
        const FprExtTable* t_dg = load("libfpr_dg_pure.so", "fpr_dg_table");
        const FprExtTable* t_fm = load("libfpr_flashmla_pure.so", "fpr_flashmla_table");
        if (!t_pc || !t_mhcf || !t_mhc || !t_ad || !t_gk || !t_w8 || !t_eg ||
            !t_cm || !t_cm1 || !t_mv4 || !t_mv4r || !t_mx2 || !t_if8 || !t_pf4 || !t_itk || !t_itk4 || !t_dg || !t_fm) {
            return false;
        }
        // Optional fast single-pass W4A8/W4A16 Prefill MoE & fused HSD ctx3 libraries
        {
            std::string mpf_err;
            if (const FprExtTable* t_mpf = open_table(dir + "/libfpr_k_moe_prefill.so", "fpr_moe_prefill_table", &mpf_err)) {
                moe_prefill_run = resolve_fn(t_mpf, "moe_prefill.run", sizeof(FprMoePrefillRunArgs), &mpf_err);
                moe_prefill_ws_bytes = reinterpret_cast<int64_t (*)(int64_t, int64_t, int64_t, int64_t, int64_t)>(
                    dlsym(dl_handles.back(), "fpr_moe_prefill_ws_bytes"));
            }
            std::string ctx3_err;
            if (const FprExtTable* t_ctx3 = open_table(dir + "/libfpr_k_ctx3.so", "fpr_ctx3_table", &ctx3_err)) {
                ctx3_norm_insert3 = resolve_fn(t_ctx3, "ctx3.norm_insert3", sizeof(FprCtx3NormInsert3Args), &ctx3_err);
            }
            std::string dt_err;
            if (const FprExtTable* t_dt = open_table(dir + "/libfpr_k_dtail.so", "fpr_dtail_table", &dt_err)) {
                dtail_run = resolve_fn(t_dt, "dtail.dtail", sizeof(FprDtailArgs), &dt_err);
            }
            std::string rq_err;
            if (const FprExtTable* t_rq = open_table(dir + "/libfpr_k_ropeq64.so", "fpr_ropeq64_table", &rq_err)) {
                ropeq64_inv_rope_fp8_quant = resolve_fn(t_rq, "ropeq64.inv_rope_fp8_quant", sizeof(FprRopeq64InvRopeFp8QuantArgs), &rq_err);
            }
            std::string c1_err;
            if (const FprExtTable* t_c1m = open_table(dir + "/libfpr_k_c1mega_k7.so", "fpr_c1m_table", &c1_err)) {
                c1m_info = resolve_fn(t_c1m, "c1m.info", sizeof(FprC1mInfoArgs), &c1_err);
                c1m_maps = resolve_fn(t_c1m, "c1m.maps", sizeof(FprC1mMapsArgs), &c1_err);
                c1m_pack_layer = resolve_fn(t_c1m, "c1m.pack_layer", sizeof(FprC1mPackLayerArgs), &c1_err);
                c1m_run = resolve_fn(t_c1m, "c1m.run", sizeof(FprC1mRunArgs), &c1_err);
            }
            if (const FprExtTable* t_c1d = open_table(dir + "/libfpr_k_c1d_k7.so", "fpr_c1m_table", &c1_err)) {
                c1d_info = resolve_fn(t_c1d, "c1m.info", sizeof(FprC1mInfoArgs), &c1_err);
                c1d_maps = resolve_fn(t_c1d, "c1m.maps", sizeof(FprC1mMapsArgs), &c1_err);
                c1d_pack_layer = resolve_fn(t_c1d, "c1m.pack_layer", sizeof(FprC1mPackLayerArgs), &c1_err);
                c1d_run = resolve_fn(t_c1d, "c1m.run", sizeof(FprC1mRunArgs), &c1_err);
            }
            if (const FprExtTable* t_c1ix = open_table(dir + "/libfpr_k_c1idx_host.so", "fpr_c1ix_table", &c1_err)) {
                c1ix_info = resolve_fn(t_c1ix, "c1ix.info", sizeof(FprC1ixInfoArgs), &c1_err);
                c1ix_maps = resolve_fn(t_c1ix, "c1ix.ix_maps", sizeof(FprC1ixMapsArgs), &c1_err);
                c1ix_pack_ix = resolve_fn(t_c1ix, "c1ix.pack_ix", sizeof(FprC1ixPackIxArgs), &c1_err);
                c1ix_pack_eg = resolve_fn(t_c1ix, "c1ix.pack_eg", sizeof(FprC1ixPackEgArgs), &c1_err);
                c1ix_pack_e0 = resolve_fn(t_c1ix, "c1ix.pack_e0", sizeof(FprC1ixPackE0Args), &c1_err);
                c1ix_aux3_mean = resolve_fn(t_c1ix, "c1ix.aux3_mean", sizeof(FprC1ixAux3MeanArgs), &c1_err);
            }
        }

        // Initialize DeepGEMM pure cubin cache on libfpr_dg_pure.so
        if (!dg_cache_dir.empty()) {
            using DgInitFn = int (*)(const char*);
            void* dg_h = nullptr;
            for (void* h : dl_handles) {
                if (dlsym(h, "fpr_dg_pure_init_cache")) { dg_h = h; break; }
            }
            auto dg_init = dg_h ? reinterpret_cast<DgInitFn>(dlsym(dg_h, "fpr_dg_pure_init_cache")) : nullptr;
            if (dg_init && dg_init(dg_cache_dir.c_str()) != FPR_OK) {
                if (err) *err = "fpr_dg_pure_init_cache failed for " + dg_cache_dir;
                return false;
            }
        }

        auto R = [&](const FprExtTable* t, const char* n, int64_t sz, FprCabiFn& out) -> bool {
            out = resolve_fn(t, n, sz, err);
            return out != nullptr;
        };
        return R(t_pc, "pagecopy.copy", sizeof(FprPagecopyArgs), pagecopy_copy) &&
               R(t_mhcf, "mhcf.init", sizeof(FprMhcfInitArgs), mhcf_init) &&
               R(t_mhcf, "mhcf.fa", sizeof(FprMhcfFaArgs), mhcf_fa) &&
               R(t_mhcf, "mhcf.frow", sizeof(FprMhcfFrowArgs), mhcf_frow) &&
               R(t_mhcf, "mhcf.fmix", sizeof(FprMhcfFmixArgs), mhcf_fmix) &&
               R(t_mhcf, "mhcf.fb_out", sizeof(FprMhcfFbOutArgs), mhcf_fb_out) &&
               R(t_mhcf, "mhcf.fb_mix", sizeof(FprMhcfFbMixArgs), mhcf_fb_mix) &&
               R(t_mhcf, "mhcf.frow_rs", sizeof(FprMhcfFrowRsArgs), mhcf_frow_rs) &&
               R(t_mhcf, "mhcf.frow_rsl", sizeof(FprMhcfFrowRslArgs), mhcf_frow_rsl) &&
               R(t_cm1, "comm_c1.init", sizeof(FprCommC1InitArgs), comm_c1_init) &&
               R(t_cm1, "comm_c1.ag_push2v_wait", sizeof(FprCommC1AgPush2vWaitArgs), comm_c1_ag_push2v_wait) &&
               R(t_cm1, "comm_c1.ag_rt", sizeof(FprCommC1AgRtArgs), comm_c1_ag_rt) &&
               R(t_cm1, "comm_c1.ag_push_noep", sizeof(FprCommC1AgPushNoepArgs), comm_c1_ag_push_noep) &&
               R(t_cm1, "comm_c1.rtop_agw", sizeof(FprCommC1RtopAgwArgs), comm_c1_rtop_agw) &&
               R(t_cm1, "comm_c1.rs_cpushv", sizeof(FprCommC1RsCpushvArgs), comm_c1_rs_cpushv) &&
               R(t_cm1, "comm_c1.rs_pushv", sizeof(FprCommC1RsPushvArgs), comm_c1_rs_pushv) &&
               R(t_cm1, "comm_c1.rs_sumv", sizeof(FprCommC1RsSumvArgs), comm_c1_rs_sumv) &&
               R(t_cm1, "comm_c1.rs_cpushl", sizeof(FprCommC1RsCpushlArgs), comm_c1_rs_cpushl) &&
               R(t_cm1, "comm_c1.rs_cpushl_push", sizeof(FprCommC1RsCpushlArgs), comm_c1_rs_cpushl_push) &&
               R(t_cm1, "comm_c1.swiglu_aq128_576", sizeof(FprCommC1SwigluAqArgs), comm_c1_swiglu_aq128_576) &&
               R(t_cm1, "comm_c1.quant_rows", sizeof(FprCommC1QuantRowsArgs), comm_c1_quant_rows) &&
               R(t_mhc, "mhc.k1a_x", sizeof(FprMhcK1aXArgs), mhc_k1a_x) &&
               R(t_mhc, "mhc.k1b_out", sizeof(FprMhcK1bOutArgs), mhc_k1b_out) &&
               R(t_ad, "attn_dense.norm_rope2", sizeof(FprAttnDenseNormRope2Args), attn_norm_rope2) &&
               R(t_ad, "attn_dense.norm_rope", sizeof(FprAttnDenseNormRopeArgs), attn_norm_rope) &&
               R(t_ad, "attn_dense.rope_q_insert", sizeof(FprAttnDenseRopeQInsertArgs), attn_rope_q_insert) &&
               R(t_ad, "attn_dense.inv_rope", sizeof(FprAttnDenseInvRopeArgs), attn_inv_rope) &&
               R(t_gk, "gatherk.gather", sizeof(FprGatherkGatherArgs), gatherk_gather) &&
               R(t_w8, "w8a16.init", sizeof(FprW8a16InitArgs), w8a16_init) &&
               R(t_w8, "w8a16.gemm", sizeof(FprW8a16GemmArgs), w8a16_gemm) &&
               R(t_eg, "engram.hash", sizeof(FprEngramHashArgs), engram_hash) &&
               R(t_eg, "engram.gather", sizeof(FprEngramGatherArgs), engram_gather) &&
               R(t_eg, "engram.inject", sizeof(FprEngramInjectArgs), engram_inject) &&
               R(t_cm, "comm.ag_push", sizeof(FprCommAgPushArgs), comm_ag_push) &&
               R(t_cm, "comm.ag_push2", sizeof(FprCommAgPush2Args), comm_ag_push2) &&
               R(t_cm, "comm.wait", sizeof(FprCommWaitArgs), comm_wait) &&
               R(t_cm, "comm.rs_push", sizeof(FprCommRsPushArgs), comm_rs_push) &&
               R(t_cm, "comm.rs_sum", sizeof(FprCommRsSumArgs), comm_rs_sum) &&
               R(t_cm, "comm.peer_copy", sizeof(FprCommPeerCopyArgs), comm_peer_copy) &&
               R(t_mv4, "moe_v4.init", sizeof(MoeV4InitArgs), moe_v4_init) &&
               R(t_mv4, "moe_v4.gemm1r", sizeof(MoeV4Gemm1rArgs), moe_v4_gemm1r) &&
               R(t_mv4, "moe_v4.gemm2r", sizeof(MoeV4Gemm2rArgs), moe_v4_gemm2r) &&
               R(t_mv4, "moe_v4.swiglu", sizeof(MoeV4SwigluArgs), moe_v4_swiglu) &&
               R(t_mv4, "moe_v4.prepr6", sizeof(MoeV4Prepr6Args), moe_v4_prepr6) &&
               R(t_mv4, "moe_v4.combine", sizeof(MoeV4CombineArgs), moe_v4_combine) &&
               R(t_mv4r, "moe_v4r.init", sizeof(MoeV4InitArgs), moe_v4r_init) &&
               R(t_mv4r, "moe_v4r.route2r", sizeof(MoeV4Route2rArgs), moe_v4r_route2r) &&
               R(t_mx2, "moe_x2.init", sizeof(FprMoeX2InitArgs), moe_x2_init) &&
               R(t_mx2, "moe_x2.run_w4a8", sizeof(FprMoeX2RunArgs), moe_x2_run_w4a8) &&
               R(t_mx2, "moe_x2.quant_tok", sizeof(FprMoeX2QuantTokArgs), moe_x2_quant_tok) &&
               R(t_mx2, "moe_x2.gather_q8", sizeof(FprMoeX2GatherQ8Args), moe_x2_gather_q8) &&
               R(t_mx2, "moe_x2.gemm12_w4a8", sizeof(FprMoeX2RunArgs), moe_x2_gemm12_w4a8) &&
               R(t_if8, "idx2f_fcand8.init", sizeof(FprIdx2fFcand8InitArgs), idx_f8_init) &&
               R(t_if8, "idx2f_fcand8.prep", sizeof(FprIdx2fFcand8PrepArgs), idx_f8_prep) &&
               R(t_if8, "idx2f_fcand8.logits", sizeof(FprIdx2fFcand8LogitsArgs), idx_f8_logits) &&
               R(t_if8, "idx2f_fcand8.logits_dense", sizeof(FprIdx2fFcand8LogitsDenseArgs), idx_f8_logits_dense) &&
               R(t_if8, "idx2f_fcand8.remap", sizeof(FprIdx2fFcand8RemapArgs), idx_f8_remap) &&
               R(t_pf4, "idx2f_pf4.init", sizeof(FprIdx2fPf4InitArgs), idx_pf4_init) &&
               R(t_pf4, "idx2f_pf4.logits_prefill", sizeof(FprIdx2fPf4LogitsPrefillArgs), idx_pf4_logits_prefill) &&
               R(t_itk, "idx2f_topk.init", sizeof(FprIdx2fTopkInitArgs), idx_topk_init) &&
               R(t_itk, "idx2f_topk.block_max", sizeof(FprIdx2fTopkBlockMaxArgs), idx_topk_block_max) &&
               R(t_itk, "idx2f_topk.topk", sizeof(FprIdx2fTopkTopkArgs), idx_topk_topk) &&
               R(t_itk, "idx2f_topk.select_blocks", sizeof(FprIdx2fTopkSelectBlocksArgs), idx_topk_select_blocks) &&
               R(t_itk, "idx2f_topk.prep2", sizeof(FprIdx2fTopkPrep2Args), idx_topk_prep2) &&
               R(t_itk4, "idx2f_topk4.init", sizeof(FprIdx2fTopk4InitArgs), idx_topk4_init) &&
               R(t_itk4, "idx2f_topk4.topk4", sizeof(FprIdx2fTopk4Args), idx_topk4_topk4) &&
               R(t_dg, "dg.fp8_gemm_nt", sizeof(FprDgGemmArgs), dg_fp8_gemm_nt) &&
               R(t_dg, "dg.fp8_einsum", sizeof(FprDgEinsumArgs), dg_fp8_einsum) &&
               R(t_fm, "flashmla.sched_meta", sizeof(FprFlashMlaSchedMetaArgs), fmla_sched_meta) &&
               R(t_fm, "flashmla.sparse_decode", sizeof(FprFlashMlaSparseDecodeArgs), fmla_sparse_decode) &&
               R(t_fm, "flashmla.sparse_prefill", sizeof(FprFlashMlaSparsePrefillArgs), fmla_sparse_prefill);
    }
};

struct LayerWeights {
    // mHC
    DevBuf fa_fnf, sa, ba, na;
    DevBuf ff_fnf, sf, bf, nf;
    // MLA Attention (BF16)
    DevBuf wqkv_a, q_norm, kv_norm, wq_b, wo_aT, wo_b, sink;
    // Pre-quantized FP8 E4M3 + FP32 128x128 scales for DeepGemmPure (M >= 64)
    DevBuf wqkv_a_fp8, wqkv_a_sfb;
    DevBuf wq_b_fp8, wq_b_sfb;
    DevBuf wo_a_fp8, wo_a_sfb;
    DevBuf wo_b_fp8, wo_b_sfb;
    DevBuf sw13_fp8, sw13_sfb;
    DevBuf sw2_fp8, sw2_sfb;
    // Packed FP8+UE8M0 weights for w8a16.gemm decode (R <= 128) + monotonic split-K counters
    DevBuf wqkv_a_w8, wq_b_w8, wo_a_w8, wo_b_w8;
    DevBuf w8_cnt_qkv, w8_cnt_woa, w8_cnt_wob;
    // Compressor & DSA Sparse Indexer (BF16, loaded on index / KV-source layers)
    DevBuf idx_wq_b, idx_wp;                    // L in {2,8,14,20,24,28,32,36}
    DevBuf comp_w, comp_norm, idx_wk, idx_k_norm; // L in {2,8,14,20}
    // MoE dense (TP4 sharded shared expert + router + multimodal bias_vl)
    DevBuf sw13, sw2, gate_w, gate_b, bias_vl;
    // MoE routed experts (TP4 sharded FP4 W4A8)
    DevBuf w13, s13, w2, s2;
};

struct EngramLayerWeights {
    DevBuf packed;  // [48, 100, 32896] for w8a16.gemm
    DevBuf q;       // bf16 [4, 5120]
    DevBuf k;       // bf16 [4, 5120]
};

struct RankState {
    int rank = 0;
    int device = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t side_stream = nullptr;
    cudaStream_t ctx_stream = nullptr;
    cudaStream_t eg_stream = nullptr;
    cudaEvent_t ev_frow_done = nullptr;
    cudaEvent_t ev_mhc_done = nullptr;
    cudaEvent_t ev_ag_done = nullptr;
    cudaEvent_t ev_sh_done = nullptr;
    cudaEvent_t ev_qt_done = nullptr;
    cudaEvent_t ev_sh_go = nullptr;
    cudaEvent_t ev_cp_x1a[4] = {};
    cudaEvent_t ev_cp_x2 = nullptr;
    cudaEvent_t ev_ctx_kv_done = nullptr;
    cudaEvent_t ev_noise_done = nullptr;
    cudaEvent_t ev_eg_done = nullptr;
    cudaEvent_t ev_prof_t0 = nullptr;
    cudaEvent_t ev_prof_t1 = nullptr;
    CublasLtPure lt;
    CublasLtPure lt_ctx;

    // Global weights
    DevBuf embed;      // bf16 [129280, 5120]
    DevBuf head;       // bf16 [32320, 5120]
    DevBuf head_fp8;   // e4m3 [32320, 5120] rowwise quantized at load time for 2x FP8 LM Head!
    DevBuf head_scale; // fp32 [32320]
    DevBuf hsd_h_fp8;  // e4m3 [Tmax, 5120]
    DevBuf hsd_h_scale;// fp32 [Tmax]
    DevBuf idx_pf4_gstart2; // int32 [1025] = {0, 2, 4, ..., 2048} (rps=8 decode groups)
    DevBuf idx_pf4_gstart4; // int32 [1025] = {0, 4, 8, ..., 4096} (S=1 prefill groups)
    DevBuf norm_w;     // fp32 [5120]
    DevBuf cos_sin_c0; // fp32 [1048576, 64] (plain theta=10000 RoPE for L0, L1)
    DevBuf cos_sin_c1; // fp32 [1048576, 64]
    DevBuf cos_sin_c2; // fp32 [1048576, 64]
    DevBuf token_map;  // int32 [129280]
    EngramLayerWeights engram_w[2];  // L1, L14
    LayerWeights layers[kNumLayers];
    // DSpark 3-layer speculative drafter + Markov head weights
    DevBuf dspark_main_proj;         // bf16 [5120, 15360]
    DevBuf dspark_main_norm;         // fp32 [5120]
    DevBuf dspark_final_norm;        // fp32 [5120] (mtp.2.norm.weight)
    DevBuf markov_w1;                // bf16 [129280, 256]
    DevBuf markov_w2;                // bf16 [32320, 256] (TP4 vocab shard)
    DevBuf dspark_wkv3;              // bf16 [3 * 512, 5120] concatenated wkv for fused ctx3.norm_insert3
    LayerWeights dspark_blocks[kDSparkBlocks];

    // KV Cache pools:
    //   win_pools[43]: 32-token sliding window per layer (40 target + 3 DSpark, stride 19,008 B)
    //   comp_pools[4]: compressed V4 KV for L2, L8, L14 (stride 19,008 B) and L20 (stride 37,440 B)
    //   idx_pools[4]:  132-B FP8 index keys for L2, L8, L14 (stride 4,608 B) and L20 (stride 8,640 B)
    //   comp_rings[3]: CR2 compressor state rings [state_slots, 8, 1024] fp32 for L2, L8, L14
    DevBuf win_pools[kNumWinLayers];
    DevBuf comp_pools[4];
    DevBuf idx_pools[4];
    DevBuf comp_rings[3];

    // Pre-allocated activation & scratch workspaces (ZERO malloc in hot path!)
    DevBuf token_ids_d;      // int32 [max_R]
    DevBuf pos_d;            // int64 [max_R]
    DevBuf valid_d;          // uint8 [max_R]
    DevBuf seq_of_row_d;     // int32 [max_R]
    DevBuf qsl_d;            // int32 [max_seqs + 1]
    DevBuf bt_d;             // int32 [max_seqs, kMaxBtCols]
    DevBuf bt_row_d;         // int32 [max_R, kMaxBtCols]
    DevBuf comp_slot_cr1_d;  // int64 [max_R]
    DevBuf comp_slot_cr2_d;  // int64 [max_R]
    DevBuf ring_slot_d;      // int64 [max_R]
    DevBuf comp_len_cr1_d;   // int32 [max_R]
    DevBuf comp_len_cr2_d;   // int32 [max_R]
    DevBuf win_slot_map_d;   // int64 [max_R]
    DevBuf win_indices_d;    // int32 [max_R, 128]
    DevBuf win_len_d;        // int32 [max_R]
    DevBuf dec_seq_slab_d;   // contiguous slab backing win_base_seq_d..row0_seq_d (1 DMA instead of 4!)
    size_t dec_seq_off[4] = {};
    size_t dec_seq_total = 0;
    DevBuf win_base_seq_d;   // int64 [max_seqs] (view into dec_seq_slab_d)
    DevBuf win_pages_seq_d;  // int32 [max_seqs, 8] (view into dec_seq_slab_d)
    DevBuf ring_slot_seq_d;  // int32 [max_seqs] (view into dec_seq_slab_d)
    DevBuf row0_seq_d;       // int32 [max_seqs] (view into dec_seq_slab_d)
    DevBuf hsd_meta_slab_d;  // contiguous slab backing ALL 20 HSD metadata tables (1 DMA instead of 20!)
    struct HsdSlabOff {
        size_t cs, ce, req_idx, row_req, row_local;
        size_t pos, tok_slot, tok_j, g_dslot, g_p0;
        size_t wbase, wpages, rstart, lslot, seq_of_d;
        size_t temp, seeds, valid, tpos_g, tslot_g, total;
    } hsd_slab{};
    DevBuf hsd_valid_d;      // uint8 [Rd_max] (view into hsd_meta_slab_d when spec_k > 0)
    PinBuf pin_dec;          // pinned host staging for decode metadata H2D
    PinBuf pin_hsd;          // pinned host staging for HSD metadata H2D
    PinBuf pin_hsd_out;      // pinned host staging for HSD D2H outputs (sampled, num_sampled, drafts)
    DevBuf rs_a, rs_b;       // bf16 [max_R, 4, 5120]
    DevBuf post_a, post_b;   // fp32 [max_R, 4]
    DevBuf comb_a, comb_b;   // fp32 [max_R, 16]
    DevBuf pre_a, pre_b;     // fp32 [max_R, 4]
    DevBuf zero_y;           // bf16 [max_R, 5120]
    DevBuf zero_post;        // fp32 [max_R, 4]
    DevBuf eye_comb;         // fp32 [max_R, 16]
    DevBuf mhc_scratch;      // fp32 [max_R * 4000]
    DevBuf ptok_d;           // int32 [max_R]
    DevBuf x_buf;            // bf16 [max_R, 5120]
    DevBuf y_buf;            // bf16 [max_R, 5120]
    DevBuf qkv_a;            // bf16 [max_R, 1792]
    DevBuf q_normed;         // bf16 [max_R, 1280]
    DevBuf kv_normed;        // bf16 [max_R, 512]
    DevBuf q_buf;            // bf16 [max_R, 64, 512]
    DevBuf o_buf;            // bf16 [max_R, 64, 512]
    DevBuf o_a_buf;          // bf16 [max_R, 8, 1024]

    // DeepGEMM FP8 activation quantization scratch (stream & side_stream disjoint!)
    DevBuf dg_act_fp8;       // uint8 [max_R * 32768]
    DevBuf dg_sfa;           // fp32  [((max_R+3)/4)*4 * 256]
    DevBuf dg_sh_act_fp8;    // uint8 [4 * max_R * 5120]
    DevBuf dg_sh_sfa;        // fp32  [((4*max_R+3)/4)*4 * 40]
    DevBuf sh_h_pad;         // bf16  [4 * max_R, 640] (padded K for sw2 FP8)

    // Compressor & Indexer workspaces + L20 Candidate Pruning
    DevBuf comp_score_f32;   // fp32 [max_R, 1024]
    DevBuf comp_latent;      // bf16 [max_R, 512]
    DevBuf idx_k_pre;        // bf16 [max_R, 128]
    DevBuf idx_w_bf16;       // bf16 [max_R, 32]
    DevBuf idx_q_bf16;       // bf16 [max_R, 4096]
    DevBuf idx_q_fp8;        // fp8  [max_R, 32, 128]
    DevBuf idx_w_out;        // fp32 [max_R, 32]
    DevBuf idx_logits_f32;   // fp32 [32 MiB chunked scoring workspace]
    DevBuf idx_bmax_f32;     // fp32 [128, 32768]
    DevBuf idx_local_topk;   // int32 [max_R, 512]
    DevBuf idx_slow_cnt;     // int32 [4]
    DevBuf idx_cand_l20;     // int32 [max_R, 2048]
    DevBuf idx_nb_lens;      // int32 [max_R]
    DevBuf idx_ublk;         // int32 [128 * 2048]
    DevBuf idx_uslot;        // int32 [128 * 2048]
    DevBuf idx_nunion;       // int32 [128]
    DevBuf idx_cblk;         // int32 [128 * 2048]
    DevBuf idx_clen;         // int32 [128]
    DevBuf fmla_indices;     // int32 [max_R, 512]
    DevBuf fmla_topk_len;    // int32 [max_R]
    DevBuf fmla_lse;         // fp32 [max_R, 64]
    DevBuf fmla_max_logits;  // fp32 [max_R, 64]
    DevBuf fmla_sched_meta[3]; // int32 [132 * 8] cached per ratio (0, 2, 1)
    DevBuf fmla_num_splits[3]; // int32 [max_R + 1] cached per ratio (0, 2, 1)
    DevBuf fmla_lse_accum;   // fp32 [(max_R + 132) * 64]
    DevBuf fmla_o_accum;     // fp32 [(max_R + 132) * 64 * 512]

    // Prefill gatherk + FlashMLA sparse_prefill workspaces
    static constexpr int32_t kPfMaxKvRows = 262144;
    DevBuf pf_kv;            // bf16 [kPfMaxKvRows, 512]
    DevBuf pf_indices;       // int32 [max_R, 640]
    DevBuf pf_clen;          // int32 [max_R]
    DevBuf pf_seq_lens_d;    // int32 [4]
    DevBuf pf_wbt_d;         // int32 [512] (window block table for single prefill chunk)

    // L21 Tail Compaction workspaces
    DevBuf tail_idx_d;       // int32 [max_R]
    DevBuf tail_scratch;     // scratch for compacting metadata / fmla_indices / idx_cand_l20

    // MoE + NVLink P2P comm buffers
    DevBuf gate_logits;      // fp32 [max_R, 384]
    DevBuf moe_ids_d;        // int32 [max_R, 6]
    DevBuf moe_wts_d;        // fp32 [max_R, 6]
    DevBuf route_row;        // u8 [max_R, 64]
    DevBuf route_row_vl;     // u8 [max_R, 64]
    DevBuf ag_x;             // bf16 [4 * max_R, 5120]
    DevBuf ag_route;         // u8 [4 * max_R, 64]
    DevBuf ag_flag, ag_epoch;
    DevBuf rs_recv;          // bf16 [4, max_R, 5120]
    DevBuf rs_flag, rs_epoch;
    // Dedicated comm_c1 + w8a16 + Lamport RS + overlapped AGF decode buffers
    DevBuf ag_c1_flag, ag_c1_epoch, ag_c1_ticket;
    DevBuf ag_c1_flag_d24, ag_c1_epoch_d24;
    DevBuf agf_flag, rt_flag, rt_epoch;
    DevBuf agf_flag_lo, rt_flag_lo, rt_epoch_lo;
    DevBuf agf_flag_mid, rt_flag_mid, rt_epoch_mid;
    DevBuf rs_c1_recv;       // bf16 [4, 640, 5120]
    DevBuf rs_c1_flag, rs_c1_epoch;
    DevBuf rs_lamport;       // bf16 [2, 4, 640, 5120] filled with -0.0 (0x8000)
    DevBuf rs_ltick;         // u32 [396]
    DevBuf w8_ws;            // f32 split-K partials [4,259,840] (~17 MB)
    FlatGraphMap<1024> decode_graphs;
    std::unordered_map<uint64_t, DevBuf> rtop_tickets;
    FlatGraphMap<1024> hsd_graphs;
    DevBuf sh_gu;            // bf16 [4 * max_R, 1152]
    DevBuf sh_h;             // bf16 [4 * max_R, 576]
    DevBuf sh_out;           // bf16 [4 * max_R, 5120]
    DevBuf moe_ecs, moe_t1, moe_t2, moe_counts, moe_slotmap;
    DevBuf moe_img, moe_himg, moe_yout, moe_ctr, moe_ptok, moe_inv;
    DevBuf moe_part;         // bf16 [4 * max_R, 5120]
    DevBuf mpf_ws;           // single-pass W4A8/W4A16 prefill MoE workspace

    // Engram buffers
    DevBuf eg_hash_out;      // int32 [max_R, 2, 24]
    DevBuf eg_keep;          // uint8 [max_R]
    DevBuf eg_err;           // int32 [3]
    DevBuf eg_rows;          // bf16 [max_R, 24, 256]
    DevBuf eg_kv;            // bf16 [max_R, 25600]
    DevBuf eg_ring;          // int32 [max_seqs, 32, 2]
    DevBuf eg_meta_d;        // packed counts/row0/nrows/start/slot/look

    // LM Head & Sampler buffers (k=0 path)
    DevBuf sample_rows_d;    // int32 [max_seqs]
    DevBuf h_sample;         // bf16 [max_seqs, 5120]
    DevBuf logits_f32;       // fp32 [max_seqs, 32320]
    DevBuf bitmask_d;        // int32 [max_seqs, 4040]
    DevBuf argmax_id_d;      // int32 [max_seqs]
    DevBuf argmax_val_d;     // fp32 [max_seqs]

    // DSpark Speculative Verification + 3-Layer Drafter + Markov Sampler buffers (spec_k > 0)
    DevBuf dspark_aux;       // bf16 [max_R, 15360] (aux_37 || aux_38 || aux_39)
    DevBuf hsd_by_slot;      // int64 [MR, 8] persistent [last_tok, d_0..d_{k-1}]
    DevBuf hsd_cache_bf16;   // bf16  [MR, kMaxSpecK, 32320] cached draft logits
    DevBuf hsd_vp_logit;     // fp32  [MR + 1, kMaxSpecK]
    DevBuf hsd_vp_lse;       // fp32  [MR + 1, kMaxSpecK]
    DevBuf hsd_temp;         // fp32  [MR]
    DevBuf hsd_seeds;        // int64 [MR]
    DevBuf hsd_h_own;        // bf16  [S_max, 5120]
    DevBuf hsd_h_all;        // bf16  [4 * S_max, 5120]
    DevBuf hsd_v_logits;     // bf16  [4 * S_max, 32320]
    DevBuf hsd_stats;        // fp32  [4 * S_max, 4]
    DevBuf hsd_g1;           // fp32  [4, 4 * S_max, 4]
    DevBuf hsd_resid;        // fp32  [4 * S_max, 4]
    DevBuf hsd_g2;           // fp32  [4, 4 * S_max, 4]
    DevBuf hsd_out3;         // fp32  [N_max, 4]
    DevBuf hsd_g3;           // fp32  [4, N_max, 4]
    DevBuf hsd_sampled;      // int64 [N_max, 8]
    DevBuf hsd_num_sampled;  // int32 [N_max]
    DevBuf hsd_tau;          // int32 [N_max]
    DevBuf hsd_last;         // int64 [N_max]
    DevBuf hsd_draft_sampled;// int64 [4 * S_max]
    DevBuf hsd_ctx_pos;      // int64 [max_R]
    DevBuf hsd_ctx_slot;     // int64 [max_R]
    DevBuf hsd_mx_raw;       // bf16  [max_R, 5120]
    DevBuf hsd_main_x;       // bf16  [max_R, 5120]
    DevBuf hsd_kvc;          // bf16  [max_R, 512]
    DevBuf hsd_kv_ctx;       // bf16  [max_R, 512]
    DevBuf hsd_dmi;          // int32 [N_max, 8]
    DevBuf hsd_dmp;          // int64 [N_max, 8]
    DevBuf hsd_anc;          // int64 [N_max]
    DevBuf hsd_gns;          // int64 [N_max]
    DevBuf hsd_q_pos;        // int64 [Rd_max]
    DevBuf hsd_q_slot;       // int64 [Rd_max]
    DevBuf hsd_idx;          // int32 [Rd_max, 192]
    DevBuf hsd_lens;         // int32 [Rd_max]
    DevBuf hsd_X0;           // bf16  [Rd_max, 4, 5120]
    DevBuf hsd_hd_own;       // bf16  [Rd_max, 5120]
    DevBuf hsd_hd_all;       // bf16  [4 * Rd_max, 5120]
    DevBuf hsd_d_logits;     // bf16  [4 * Rd_max, 32320]
    DevBuf hsd_noise;        // fp32  [kMaxSpecK, N_max, 32320]
    DevBuf hsd_markov_emb[2];// bf16  [N_max, 256]
    DevBuf hsd_markov_bias;  // bf16  [N_max, 32320]
    DevBuf hsd_d_out;        // fp32  [N_max, 8]
    DevBuf hsd_d_gath[kMaxSpecK]; // fp32 [4, N_max, 8]
    DevBuf hsd_draft_toks;   // int64 [N_max, 8]
    DevBuf hsd_next_ids;     // int64 [kHsdMaxSlotsP1, 8]
    DevBuf hsd_num_emitted;  // int32 [kHsdMaxSlotsP1]
    DevBuf hsd_ag_flag, hsd_ag_epoch;
    DevBuf hsd_d_sched_meta, hsd_d_num_splits;
    DevBuf hsd_tb_cs, hsd_tb_ce, hsd_tb_req_idx, hsd_tb_row_req, hsd_tb_row_local;
    DevBuf hsd_tb_pos, hsd_tb_tok_slot, hsd_tb_tok_j, hsd_tb_g_dslot, hsd_tb_g_p0;
    DevBuf hsd_tb_wbase, hsd_tb_wpages, hsd_tb_rstart, hsd_tb_lslot, hsd_tb_seq_of_d;
    DevBuf hsd_tb_tpos, hsd_tb_tslot;
    DevBuf hsd_tb_tpos_g, hsd_tb_tslot_g;  // views into hsd_meta_slab_d for NT <= 640 (1-DMA decode!)
    DevBuf hsd_tb_bm;        // int32 [4 * S_max, 4040]
    // Single-launch persistent Hopper PTX C1 verify scratch (part [8][132][4], monotonic bar, Lamport xloc [2][3][8][4][8])
    DevBuf c1v_part, c1v_bar, c1v_xloc;
    std::vector<int64_t> h_hsd_sampled;
    std::vector<int32_t> h_hsd_num_sampled;
    std::vector<int64_t> h_hsd_drafts;

    // Reusable per-rank host scratch buffers (zero heap malloc during serving!)
    std::vector<int32_t> h_toks, h_seq_of_row, h_comp_len_cr1, h_comp_len_cr2, h_nb_lens;
    std::vector<int32_t> h_win_idx, h_win_len, h_qsl, h_img_route_rows, h_bt, h_bt_row, h_eg_meta, h_wbt;
    std::vector<int64_t> h_pos, h_comp_slot_cr1, h_comp_slot_cr2, h_ring_slots, h_wslots;
    std::vector<uint8_t> h_valid;
    std::vector<int32_t> h_argmax_ids;
    std::vector<float> h_argmax_vals;

    // C1 Hopper Megakernel per-rank weights, scratch, and pre-packed device Args
    c1m_detail::C1RankData<DevBuf> c1;
};

struct CpPagePair {
    int32_t dst_rank;
    int64_t src_page;
    int64_t dst_page;
};

struct StepCPPlan {
    bool active = false;
    // Per sender rank r: list of (dst_rank, src_page, dst_page) for X1a (paged comp+idx) & X2 (window halo)
    std::vector<CpPagePair> x1a_sends[4];
    std::vector<int32_t> x1a_wait_from[4];  // sender ranks that rank r must wait on before indexer
    std::vector<CpPagePair> x2_sends[4];
    std::vector<int32_t> x2_wait_from[4];   // sender ranks that rank r must wait on before FlashMLA
};

struct SampleItem {
    int owner_rank;
    int row_in_owner;
    fpr::Rid rid;
};

struct HsdReqEntry {
    int owner_rank = 0;
    int seq_idx = 0;
    fpr::Rid rid;
    int32_t gslot = -1;
};

struct HsdStepPlan {
    bool active = false;
    int32_t k = 0;
    int32_t S_pad = 0;
    int32_t D_pad = 0;
    int32_t T = 0;       // W * S_pad
    int32_t n_req = 0;   // W * D_pad
    int32_t Rd = 0;      // D_pad * k
    int32_t NT_b = 0;    // padded context KV row count (identical across ranks for HSD CUDA graphs)
    int32_t n_s[4] = {};
    int32_t n_t[4] = {};
    bool has_bm = false;
    bool has_top_pk = false;
    std::vector<HsdReqEntry> reqs_by_q;  // size n_req (empty rid for pad slots)
    std::vector<int32_t> sample_src_rows[4];  // row index in x_buf (after tail compaction) per rank
    std::vector<int32_t> cs, ce, req_idx, row_req, row_local;
    std::vector<int64_t> pos, tok_slot, tok_j, g_dslot, g_p0;
    std::vector<int64_t> wbase[4], wpages[4], rstart[4], lslot[4], seq_of_d[4];
    std::vector<int64_t> tpos[4], tslot[4];
    std::vector<float> temp_h;
    std::vector<int64_t> seed_h;
    std::vector<int32_t> bm_h;
    std::vector<float> row_top_p;
    std::vector<int32_t> row_top_k;
    std::vector<float> row_temp;
    mutable std::vector<uint16_t> pk_v_logits_h;
    mutable std::vector<int32_t> pk_bm_h;
    // Peer device pointers for GPU-side P2P all-gathers inside HSD
    void* h_all_ptrs[4] = {};
    void* g1_ptrs[4] = {};
    void* g2_ptrs[4] = {};
    void* g3_ptrs[4] = {};
    void* hd_all_ptrs[4] = {};
    void* d_gath_ptrs[kMaxSpecK][4] = {};
    uint32_t* ag_fl_ptrs[4] = {};
};

struct StepExecCtx {
    const fpr::StepInput* in = nullptr;
    int32_t n_real[4] = {};
    int32_t row_off[4] = {};
    int32_t T_total = 0;
    int32_t n_tail[4] = {};
    int32_t tail_off[4] = {};
    int32_t T_total_tail = 0;
    bool need_tail_compact = false;
    void* ag_x_ptrs[FPR_COMM_W] = {};
    void* ag_rt_ptrs[FPR_COMM_W] = {};
    uint32_t* ag_fl_ptrs[FPR_COMM_W] = {};
    void* rs_recv_ptrs[FPR_COMM_W] = {};
    uint32_t* rs_fl_ptrs[FPR_COMM_W] = {};
    uint32_t* ag_c1_fl_ptrs[FPR_COMM_W] = {};
    uint32_t* ag_c1_fl_d24_ptrs[FPR_COMM_W] = {};
    uint32_t* agf_fl_ptrs[FPR_COMM_W] = {};
    uint32_t* rt_fl_ptrs[FPR_COMM_W] = {};
    uint32_t* agf_fl_lo_ptrs[FPR_COMM_W] = {};
    uint32_t* rt_fl_lo_ptrs[FPR_COMM_W] = {};
    uint32_t* agf_fl_mid_ptrs[FPR_COMM_W] = {};
    uint32_t* rt_fl_mid_ptrs[FPR_COMM_W] = {};
    void* rs_c1_recv_ptrs[FPR_COMM_W] = {};
    uint32_t* rs_c1_fl_ptrs[FPR_COMM_W] = {};
    void* rs_lamport_ptrs[FPR_COMM_W] = {};
    bool use_decode_graph = false;
    bool async_decode_hsd = false;
    bool prof_step = false;
    int32_t graph_R = 0;
    int32_t graph_rows_per_seq = 1;
    int32_t graph_ctx = 0;
    int32_t graph_ld_bt = 16;
    int32_t c1_owner = -1;  // >= 0 when single-seq C1 decode uses c1mega_k7 persistent megakernel!
    StepCPPlan cp;
    HsdStepPlan hsd;
    const std::vector<SampleItem>* all_samples = nullptr;
    const std::unordered_map<fpr::Rid, const fpr::GrammarRows*>* gram_by_rid = nullptr;
    int rank_rc[4] = {};
};

struct ActiveReqState {
    fpr::Sampling sampling;
    int64_t rng_seed = 0;
    std::vector<int32_t> history;
    std::vector<int32_t> drafts;
    int32_t ring_slot = -1;
    std::vector<AdmittedImage> images;
    bool vision_encoded = false;
};

struct PureLoraPair {
    int32_t O = 0, I = 0, R = 0;
    std::vector<float> A;  // [R, I]
    std::vector<float> B;  // [O, R]
};

struct PureStepHandle {
    std::vector<fpr::StepResult> results;
};

}  // namespace

struct FprEnginePure::Impl {
    EnginePureConfig cfg;
    std::shared_ptr<MmImageStore> mm_store;

    PureKernelTable kernels;
    std::unordered_map<std::string, WCacheFileIndex> wcache_idx;
    size_t wcache_total_tensors = 0;
    uint64_t wcache_total_bytes = 0;

    std::unique_ptr<SafetensorsReader> sf_idx;
    EngramLayout eg_layout;
    EngramHashParams eg_hp{};
    std::vector<int32_t> token_map_host;
    std::unique_ptr<EngramHostTable> eg_tables[2];
    std::unique_ptr<VisionTower> vision;

    // Vision embedding cache keyed by mm_hash -> device BF16 [n_tokens, 5120] on GPU 0
    std::mutex vision_mu;
    std::unordered_map<std::string, DevBuf> vision_cache;

    std::vector<std::unique_ptr<RankState>> ranks;
    int64_t kv_pages = 0;
    int64_t win_pages = 0;
    int32_t vocab = kVocabSize;
    bool c1m_ready = false;
    bool c1d_ready = false;
    FprC1mInfoArgs c1m_info{};
    FprC1mInfoArgs c1d_info{};
    FprC1ixInfoArgs c1ix_info{};

    // Per-request state tracked across steps
    std::unordered_map<fpr::Rid, ActiveReqState> reqs;
    std::vector<int32_t> free_ring_slots;
    std::atomic<uint64_t> auto_seed_seq{
        static_cast<uint64_t>(std::random_device{}()) ^
        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count())
    };
    // Optional live in-memory LoRA checkpoint overlay (FPR_PURE_LORA_BIN=/path/to/lora.bin)
    float lora_scale = 0.0f;
    std::unordered_map<std::string, PureLoraPair> lora_pairs;

    // Persistent 4-GPU spin-wait worker pool (zero mutex/futex during active decode!)
    enum class JobKind : int { NONE = 0, FORWARD = 1, LM_HEAD = 2, DSPARK_HSD = 3, EXIT = 4 };
    std::vector<std::thread> pool_threads;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> job_kind{0};
    std::atomic<int> job_done{0};
    std::atomic<int> workers_parked{0};
    StepExecCtx step_ctx_;  // reusable across steps (eliminates 24 std::vector heap allocs/step!)
    StepExecCtx* active_ctx = nullptr;
    std::mutex pool_mu;
    std::condition_variable pool_cv;

    // Lightweight 4-thread spinning sense-reversing barrier (used during CP X1a/X2 exchange)
    std::atomic<int> bar_arrived{0};
    std::atomic<uint64_t> bar_sense{0};

    void barrier_wait(uint64_t& local_sense) {
        const int W = cfg.world_size;
        const uint64_t next_s = local_sense + 1;
        if (bar_arrived.fetch_add(1, std::memory_order_acq_rel) == W - 1) {
            bar_arrived.store(0, std::memory_order_relaxed);
            bar_sense.store(next_s, std::memory_order_release);
        } else {
            while (bar_sense.load(std::memory_order_acquire) != next_s) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
        }
        local_sense = next_s;
    }

    void start_worker_pool() {
        const int W = cfg.world_size;
        pool_threads.reserve(W);
        for (int r = 0; r < W; ++r) {
            pool_threads.emplace_back([this, r]() {
                cudaSetDevice(r);
                uint64_t seen_gen = 0;
                uint64_t local_sense = 0;
                while (true) {
                    // Spin briefly (~60 us) for lock-free zero-syscall wakeup during active decode, then park on CV
                    uint64_t g = job_gen.load(std::memory_order_acquire);
                    if (g == seen_gen) {
                        for (int spin = 0; spin < 8000; ++spin) {
                            g = job_gen.load(std::memory_order_acquire);
                            if (g != seen_gen) break;
#if defined(__x86_64__) || defined(_M_X64)
                            __builtin_ia32_pause();
#endif
                        }
                        if (g == seen_gen) {
                            workers_parked.fetch_add(1, std::memory_order_seq_cst);
                            std::unique_lock<std::mutex> lk(pool_mu);
                            pool_cv.wait(lk, [&]() { return job_gen.load(std::memory_order_seq_cst) != seen_gen; });
                            g = job_gen.load(std::memory_order_acquire);
                            workers_parked.fetch_sub(1, std::memory_order_release);
                        }
                    }
                    seen_gen = g;
                    const JobKind jk = static_cast<JobKind>(job_kind.load(std::memory_order_relaxed));
                    if (jk == JobKind::EXIT) break;
                    if (jk == JobKind::FORWARD && active_ctx) {
                        active_ctx->rank_rc[r] = run_rank_forward(r, *active_ctx, local_sense);
                    } else if (jk == JobKind::LM_HEAD && active_ctx) {
                        run_rank_lm_head(r, *active_ctx);
                    } else if (jk == JobKind::DSPARK_HSD && active_ctx) {
                        active_ctx->rank_rc[r] = run_rank_dspark_hsd(r, *active_ctx, local_sense);
                    }
                    job_done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void dispatch_pool_job(JobKind jk, StepExecCtx* ctx) {
        const int W = cfg.world_size;
        active_ctx = ctx;
        job_done.store(0, std::memory_order_relaxed);
        job_kind.store(static_cast<int>(jk), std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_seq_cst);
        if (workers_parked.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(pool_mu);
            pool_cv.notify_all();
        }
        while (job_done.load(std::memory_order_acquire) < W) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
    }

    ~Impl() {
        if (!pool_threads.empty()) {
            job_kind.store(static_cast<int>(JobKind::EXIT), std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                job_gen.fetch_add(1, std::memory_order_release);
            }
            pool_cv.notify_all();
            for (auto& th : pool_threads) {
                if (th.joinable()) th.join();
            }
            pool_threads.clear();
        }
        for (int i = 0; i < 2; ++i) {
            if (eg_tables[i]) eg_tables[i]->cuda_unregister();
        }
        for (auto& rp : ranks) {
            if (!rp) continue;
            auto& r = *rp;
            if (r.device >= 0) {
                cudaSetDevice(r.device);
                r.decode_graphs.destroy_all();
                r.hsd_graphs.destroy_all();
                if (r.ev_frow_done) cudaEventDestroy(r.ev_frow_done);
                if (r.ev_mhc_done) cudaEventDestroy(r.ev_mhc_done);
                if (r.ev_ag_done) cudaEventDestroy(r.ev_ag_done);
                if (r.ev_sh_done) cudaEventDestroy(r.ev_sh_done);
                if (r.ev_qt_done) cudaEventDestroy(r.ev_qt_done);
                if (r.ev_sh_go) cudaEventDestroy(r.ev_sh_go);
                if (r.ev_ctx_kv_done) cudaEventDestroy(r.ev_ctx_kv_done);
                if (r.ev_noise_done) cudaEventDestroy(r.ev_noise_done);
                if (r.ev_eg_done) cudaEventDestroy(r.ev_eg_done);
                if (r.ev_prof_t0) cudaEventDestroy(r.ev_prof_t0);
                if (r.ev_prof_t1) cudaEventDestroy(r.ev_prof_t1);
                for (int p = 0; p < 4; ++p) {
                    if (r.ev_cp_x1a[p]) cudaEventDestroy(r.ev_cp_x1a[p]);
                }
                if (r.ev_cp_x2) cudaEventDestroy(r.ev_cp_x2);
                if (r.stream) cudaStreamDestroy(r.stream);
                if (r.side_stream) cudaStreamDestroy(r.side_stream);
                if (r.ctx_stream) cudaStreamDestroy(r.ctx_stream);
                if (r.eg_stream) cudaStreamDestroy(r.eg_stream);
            }
        }
    }

    bool init(std::string* err) {
        const double t0 = mono_now_s();
        const int W = cfg.world_size;

        // 1. Load all pure C-ABI kernel libraries (ZERO Python, ZERO libtorch!)
        if (!kernels.load_all(cfg.kernel_dir, cfg.dg_cache_dir, err)) {
            return false;
        }
        std::fprintf(stderr, "[FprEnginePure] loaded pure C-ABI kernels from %s (%.2f s)\n",
                     cfg.kernel_dir.c_str(), mono_now_s() - t0);

        // 2. Index wcache_official in pure C++20 (~250 ms)
        if (!cfg.wcache_dir.empty()) {
            if (!WCacheIndexer::index_directory(cfg.wcache_dir, &wcache_idx,
                                                &wcache_total_tensors, &wcache_total_bytes, err)) {
                return false;
            }
            std::fprintf(stderr, "[FprEnginePure] indexed wcache: %zu files, %zu tensors (%.2f GiB) in %.2f s\n",
                         wcache_idx.size(), wcache_total_tensors,
                         static_cast<double>(wcache_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                         mono_now_s() - t0);
        }

        // 2b. Optional live in-memory LoRA overlay (FPR_PURE_LORA_BIN=/path/to/lora.bin, magic=0x41524F4C)
        if (const char* lpath = std::getenv("FPR_PURE_LORA_BIN"); lpath && *lpath) {
            std::FILE* lf = std::fopen(lpath, "rb");
            if (!lf) {
                if (err) *err = std::string("FPR_PURE_LORA_BIN cannot open: ") + lpath;
                return false;
            }
            uint32_t magic = 0, ver = 0, lr = 0, ntens = 0;
            float lalpha = 0.0f;
            if (std::fread(&magic, 4, 1, lf) != 1 || magic != 0x41524F4Cu ||
                std::fread(&ver, 4, 1, lf) != 1 || std::fread(&lr, 4, 1, lf) != 1 ||
                std::fread(&lalpha, 4, 1, lf) != 1 || std::fread(&ntens, 4, 1, lf) != 1 || lr == 0) {
                std::fclose(lf);
                if (err) *err = std::string("FPR_PURE_LORA_BIN invalid header: ") + lpath;
                return false;
            }
            lora_scale = lalpha / static_cast<float>(lr);
            for (uint32_t i = 0; i < ntens; ++i) {
                uint32_t nlen = 0, rows = 0, cols = 0;
                if (std::fread(&nlen, 4, 1, lf) != 1) break;
                std::string tname(nlen, '\0');
                if (std::fread(tname.data(), 1, nlen, lf) != nlen ||
                    std::fread(&rows, 4, 1, lf) != 1 || std::fread(&cols, 4, 1, lf) != 1) break;
                std::vector<float> buf(static_cast<size_t>(rows) * cols);
                if (std::fread(buf.data(), sizeof(float), buf.size(), lf) != buf.size()) break;
                if (tname.size() > 7 && tname.ends_with(".lora_A")) {
                    auto& lp = lora_pairs[tname.substr(0, tname.size() - 7)];
                    lp.R = static_cast<int32_t>(rows); lp.I = static_cast<int32_t>(cols); lp.A = std::move(buf);
                } else if (tname.size() > 7 && tname.ends_with(".lora_B")) {
                    auto& lp = lora_pairs[tname.substr(0, tname.size() - 7)];
                    lp.O = static_cast<int32_t>(rows); lp.R = static_cast<int32_t>(cols); lp.B = std::move(buf);
                }
            }
            std::fclose(lf);
            std::fprintf(stderr, "[FprEnginePure] loaded live LoRA overlay: %zu modules (r=%u, alpha=%.1f, scale=%.3f) from %s (%.2f s)\n",
                         lora_pairs.size(), lr, lalpha, lora_scale, lpath, mono_now_s() - t0);
        }

        // 3. Index safetensors model directory (for norm.weight + VisionTower)
        if (!cfg.model_dir.empty()) {
            try {
                sf_idx = SafetensorsReader::open(cfg.model_dir);
            } catch (const std::exception& e) {
                if (err) *err = std::string("SafetensorsReader failed: ") + e.what();
                return false;
            }
        }

        // 4. Engram layout + token_map.npy + /dev/shm tables
        if (cfg.enable_engram && !cfg.model_dir.empty()) {
            try {
                eg_layout = EngramLayout::from_model_dir(cfg.model_dir, W);
                std::string tmap_path = cfg.engram_token_map;
                if (tmap_path.empty()) {
                    const std::vector<std::string> cands = {
                        cfg.model_dir + "/token_map.npy",
                        cfg.kernel_dir + "/../share/token_map.npy",
                        cfg.wcache_dir + "/token_map.npy",
                        "/data/claude-ds/r8_stage/ds41h/fpr/kernels/engram/cache/token_map.npy",
                    };
                    for (const auto& c : cands) {
                        if (::access(c.c_str(), R_OK) == 0) { tmap_path = c; break; }
                    }
                }
                token_map_host = load_token_map_npy(tmap_path);
                eg_hp = eg_layout.to_hash_params(token_map_host);
                for (int i = 0; i < 2; ++i) {
                    int layer = eg_layout.layer_ids[i];
                    int64_t expected = eg_layout.num_embeddings[i];
                    eg_tables[i] = EngramHostTable::open(layer, "/dev/shm", expected, cfg.dry_run_cpu);
                }
            } catch (const std::exception& e) {
                if (err) *err = std::string("Engram init failed: ") + e.what();
                return false;
            }
        }

        for (int i = cfg.max_seqs - 1; i >= 0; --i) free_ring_slots.push_back(i);

        // If CPU-only validation mode, stop before touching CUDA devices!
        if (cfg.dry_run_cpu) {
            kv_pages = cfg.num_kv_pages_per_rank > 0 ? cfg.num_kv_pages_per_rank : 4096;
            win_pages = cfg.num_win_pages_per_rank > 0 ? cfg.num_win_pages_per_rank : 1024;
            std::fprintf(stderr, "[FprEnginePure] dry_run_cpu validation PASSED in %.2f s (0 GPU touched)\n",
                         mono_now_s() - t0);
            return true;
        }

        // 5. Real 4-GPU initialization
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < W) {
            if (err) *err = "Need " + std::to_string(W) + " GPUs, found " + std::to_string(dev_count);
            return false;
        }

        // Enable full-mesh NVLink P2P access
        for (int i = 0; i < W; ++i) {
            cudaSetDevice(i);
            for (int j = 0; j < W; ++j) {
                if (i == j) continue;
                int can = 0;
                cudaDeviceCanAccessPeer(&can, i, j);
                if (can) {
                    cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
                    if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                }
            }
        }

        ranks.clear();
        for (int r = 0; r < W; ++r) ranks.push_back(std::make_unique<RankState>());
        std::vector<std::string> rank_errs(W);
        std::vector<std::thread> threads;

        // Read final norm.weight + per-layer bias_vl (bf16/f32 -> f32) once on host
        auto read_sf_f32 = [&](const std::string& name, size_t n, std::vector<float>* dst) -> bool {
            if (!sf_idx || !sf_idx->has(name)) return false;
            TensorView tv = sf_idx->get(name);
            dst->resize(n);
            if (tv.dtype == DType::F32 && tv.nbytes == n * 4) {
                std::memcpy(dst->data(), tv.data, tv.nbytes);
                return true;
            }
            if (tv.dtype == DType::BF16 && tv.nbytes == n * 2) {
                const uint16_t* b = reinterpret_cast<const uint16_t*>(tv.data);
                for (size_t i = 0; i < n; ++i) {
                    uint32_t u = static_cast<uint32_t>(b[i]) << 16;
                    std::memcpy(&(*dst)[i], &u, 4);
                }
                return true;
            }
            return false;
        };

        std::vector<float> norm_w_f32(kHidden, 1.0f);
        read_sf_f32("norm.weight", kHidden, &norm_w_f32);
        std::vector<std::vector<float>> bias_vl_host(kNumLayers);
        for (int L = 0; L < kNumLayers; ++L) {
            read_sf_f32("layers." + std::to_string(L) + ".ffn.gate.bias_vl", kNumExperts, &bias_vl_host[L]);
        }
        std::vector<float> dspark_final_norm_f32;
        const void* markov_w1_ptr = nullptr;
        size_t markov_w1_bytes = 0;
        const void* markov_w2_ptr = nullptr;
        size_t markov_w2_bytes = 0;
        if (cfg.spec_k > 0) {
            read_sf_f32("mtp.2.norm.weight", kHidden, &dspark_final_norm_f32);
            if (sf_idx && sf_idx->has("mtp.2.markov_head.embed.weight")) {
                TensorView tv = sf_idx->get("mtp.2.markov_head.embed.weight");
                markov_w1_ptr = tv.data;
                markov_w1_bytes = tv.nbytes;
            }
            if (sf_idx && sf_idx->has("mtp.2.markov_head.head.weight")) {
                TensorView tv = sf_idx->get("mtp.2.markov_head.head.weight");
                markov_w2_ptr = tv.data;
                markov_w2_bytes = tv.nbytes;
            }
            if (dspark_final_norm_f32.size() != kHidden || !markov_w1_ptr || !markov_w2_ptr) {
                if (err) *err = "missing DSpark mtp.2 norm or markov_head weights in safetensors";
                return false;
            }
        }

        for (int r = 0; r < W; ++r) {
            threads.emplace_back([&, r]() {
                rank_errs[r] = init_rank(r, norm_w_f32, bias_vl_host,
                                         dspark_final_norm_f32,
                                         markov_w1_ptr, markov_w1_bytes,
                                         markov_w2_ptr, markov_w2_bytes);
            });
        }
        for (auto& th : threads) th.join();
        for (int r = 0; r < W; ++r) {
            if (!rank_errs[r].empty()) {
                if (err) *err = "rank " + std::to_string(r) + ": " + rank_errs[r];
                return false;
            }
        }

        // Register Engram /dev/shm tables into CUDA mapped address space
        if (cfg.enable_engram) {
            for (int i = 0; i < 2; ++i) {
                if (eg_tables[i]) {
                    double reg_s = eg_tables[i]->cuda_register(8);
                    std::fprintf(stderr, "[FprEnginePure] registered Engram L%d shm (%.2f GiB) in %.2f s\n",
                                 eg_layout.layer_ids[i],
                                 static_cast<double>(eg_tables[i]->file_size()) / (1024.0 * 1024.0 * 1024.0),
                                 reg_s);
                }
            }
        }

        // Load VisionTower on GPU 0 (925.58 MiB BF16, 266 tensors)
        if (cfg.enable_vision && !cfg.model_dir.empty()) {
            try {
                vision = std::make_unique<VisionTower>(cfg.model_dir, 0);
                std::fprintf(stderr, "[FprEnginePure] loaded VisionTower on GPU 0 (%.2f MiB BF16)\n",
                             static_cast<double>(vision->weight_bytes()) / (1024.0 * 1024.0));
            } catch (const std::exception& e) {
                if (err) *err = std::string("VisionTower init failed: ") + e.what();
                return false;
            }
        }

        // Size KV pools across all 4 GPUs symmetrically based on minimum free VRAM
        // Exact geometry.py accounting:
        //   paged page = 116,928 B = 3*(19008+4608) + (37440+8640)
        //   window page (40 layers) = 40 * 19,008 B = 760,320 B
        size_t min_free = std::numeric_limits<size_t>::max();
        for (int r = 0; r < W; ++r) {
            cudaSetDevice(r);
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            min_free = std::min(min_free, free_b);
        }
        // Leave 10 GiB headroom per GPU for CUDA driver/runtime/workspace safety
        const size_t reserve = 10ULL << 30;
        const size_t avail = (min_free > reserve) ? (min_free - reserve) : 0;
        const size_t win_budget = std::min<size_t>(1400ULL << 20, avail * 10 / 100);
        const size_t kv_budget = (avail > win_budget) ? (avail - win_budget) : 0;
        const size_t bytes_per_paged = 116928ULL;
        const size_t bytes_per_win = static_cast<size_t>(kNumWinLayers) * kWinLayerPageBytes;
        int64_t auto_kv_pages = static_cast<int64_t>(kv_budget / bytes_per_paged);
        int64_t auto_win_pages = static_cast<int64_t>(win_budget / bytes_per_win);
        kv_pages = (cfg.num_kv_pages_per_rank > 0) ? cfg.num_kv_pages_per_rank : std::max<int64_t>(256, auto_kv_pages);
        win_pages = (cfg.num_win_pages_per_rank > 0) ? cfg.num_win_pages_per_rank : std::max<int64_t>(128, auto_win_pages);

        for (int r = 0; r < W; ++r) {
            for (int p = 0; p < 4; ++p) {
                if (!ranks[r]->comp_pools[p].alloc(r, static_cast<size_t>(kv_pages) * comp_page_bytes_of_pool(p), false) ||
                    !ranks[r]->idx_pools[p].alloc(r, static_cast<size_t>(kv_pages) * idx_page_bytes_of_pool(p), false)) {
                    if (err) *err = "OOM allocating paged comp/idx pool on rank " + std::to_string(r);
                    return false;
                }
            }
            for (int L = 0; L < kNumWinLayers; ++L) {
                if (!ranks[r]->win_pools[L].alloc(r, static_cast<size_t>(win_pages) * kWinLayerPageBytes, false)) {
                    if (err) *err = "OOM allocating window pool L" + std::to_string(L) + " on rank " + std::to_string(r);
                    return false;
                }
            }
            const size_t state_slots = static_cast<size_t>(std::max<int32_t>(kHsdMaxSlots, cfg.max_seqs * 2));
            for (int p = 0; p < 3; ++p) {
                if (!ranks[r]->comp_rings[p].alloc(r, state_slots * 8 * 1024 * sizeof(float), true)) {
                    if (err) *err = "OOM allocating CR2 compressor ring on rank " + std::to_string(r);
                    return false;
                }
            }
        }

        if (!init_c1_megakernels(err)) {
            std::fprintf(stderr, "[FprEnginePure] WARNING: C1 megakernels disabled: %s\n", err ? err->c_str() : "?");
            if (err) err->clear();
        }

        start_worker_pool();

        std::fprintf(stderr, "[FprEnginePure] 4-GPU DeepSeek-V4.1-Flash READY in %.2f s "
                             "(kv_pages=%lld, win_pages=%lld, c1m=%d c1d=%d, ZERO Python / ZERO libtorch!)\n",
                     mono_now_s() - t0, (long long)kv_pages, (long long)win_pages,
                     c1m_ready ? 1 : 0, c1d_ready ? 1 : 0);
        return true;
    }

    bool init_c1_megakernels(std::string* err) {
        static const bool kEnableC1 = []() {
            const char* e = std::getenv("FPR_PURE_C1_MEGA");
            return !(e && std::atoi(e) == 0);
        }();
        if (!kEnableC1 || cfg.spec_k != 7 || cfg.world_size != 4 || !sf_idx) return true;
        if (!kernels.c1m_info || !kernels.c1m_maps || !kernels.c1m_pack_layer || !kernels.c1m_run ||
            !kernels.c1ix_info || !kernels.c1ix_maps || !kernels.c1ix_pack_ix || !kernels.c1ix_pack_eg ||
            !kernels.c1ix_aux3_mean) {
            if (err) *err = "c1mega_k7 / c1idx_host C-ABI symbols not loaded";
            return false;
        }
        const double t0 = mono_now_s();
        const int W = cfg.world_size;
        if (kernels.c1m_info(&c1m_info) != FPR_OK || kernels.c1ix_info(&c1ix_info) != FPR_OK) {
            if (err) *err = "c1m/c1ix info failed";
            return false;
        }
        const bool have_c1d = (kernels.c1d_info && kernels.c1d_maps && kernels.c1d_pack_layer && kernels.c1d_run &&
                               kernels.c1d_info(&c1d_info) == FPR_OK);

        std::mutex sf_mu;
        auto sf_get = [&](const std::string& name) -> TensorView {
            std::lock_guard<std::mutex> lk(sf_mu);
            return sf_idx->get(name);
        };
        auto upload_bytes = [&](int r, cudaStream_t st, const void* src, size_t nbytes, DevBuf* dst) -> bool {
            (void)st;
            return dst->alloc(r, nbytes) &&
                   cudaMemcpy(dst->ptr, src, nbytes, cudaMemcpyHostToDevice) == cudaSuccess;
        };
        auto read_sf_f32_vec = [&](const std::string& name, size_t n, std::vector<float>* out) -> bool {
            TensorView tv;
            {
                std::lock_guard<std::mutex> lk(sf_mu);
                if (!sf_idx->has(name)) return false;
                tv = sf_idx->get(name);
            }
            out->resize(n);
            if (tv.dtype == DType::F32 && tv.nbytes == n * 4) {
                std::memcpy(out->data(), tv.data, tv.nbytes);
                return true;
            }
            if (tv.dtype == DType::BF16 && tv.nbytes == n * 2) {
                const uint16_t* b = reinterpret_cast<const uint16_t*>(tv.data);
                for (size_t i = 0; i < n; ++i) {
                    uint32_t u = static_cast<uint32_t>(b[i]) << 16;
                    float f; std::memcpy(&f, &u, 4); (*out)[i] = f;
                }
                return true;
            }
            return false;
        };
        auto copy_col_slice = [](const uint8_t* src, size_t rows, size_t src_cols, size_t col0, size_t dst_cols, size_t pad_cols, std::vector<uint8_t>* out) {
            out->assign(rows * pad_cols, 0);
            for (size_t i = 0; i < rows; ++i) {
                std::memcpy(out->data() + i * pad_cols, src + i * src_cols + col0, dst_cols);
            }
        };

        // Step 1: Parallel per-rank raw FP8 weight upload + TMA maps + scratch buffers
        std::vector<std::string> rerrs(W);
        std::vector<std::thread> ths;
        for (int r = 0; r < W; ++r) {
            ths.emplace_back([&, r]() {
                if (cudaSetDevice(r) != cudaSuccess) { rerrs[r] = "cudaSetDevice"; return; }
                RankState& rs = *ranks[r];
                cudaStream_t st = rs.stream;
                if (!rs.c1.c1m_s.alloc_all(r, st, c1m_detail::kC1Nrm, c1m_info, true) ||
                    !rs.c1.c1ix_s.alloc_all(r, st, c1m_detail::kC1Nrm)) {
                    rerrs[r] = "c1m scratch alloc failed";
                    return;
                }
                if (have_c1d && !rs.c1.c1d_s.alloc_all(r, st, c1m_detail::kC1Nrm, c1d_info, false)) {
                    rerrs[r] = "c1d scratch alloc failed";
                    return;
                }
                if (kernels.dtail_run) {
                    if (!rs.c1.dtail_part.alloc(r, 4ULL * 132 * 5 * sizeof(float), true) ||
                        !rs.c1.dtail_bar_v.alloc(r, sizeof(uint64_t), true) ||
                        !rs.c1.dtail_bar_d.alloc(r, sizeof(uint64_t), true) ||
                        !rs.c1.dtail_xloc.alloc(r, 2ULL * 8 * 4 * 4 * 8 * sizeof(float), true) ||
                        !c1m_detail::fill_dev_u32(r, st, rs.c1.dtail_xloc, 0xFFFFFFFFu)) {
                        rerrs[r] = "dtail scratch alloc failed";
                        return;
                    }
                    // Pre-set dtail max dynamic SMEM attribute BEFORE any CUDA Graph capture!
                    FprDtailArgs wda{};
                    wda.c = {st, r, r};
                    wda.hd = rs.zero_y.ptr; wda.R = 1;
                    wda.wq = rs.head_fp8.ptr; wda.ws = static_cast<const float*>(rs.head_scale.ptr);
                    wda.loc = kVocabShard; wda.vstart = r * kVocabShard;
                    wda.base_out = rs.hsd_v_logits.ptr;
                    wda.part = static_cast<float*>(rs.c1.dtail_part.ptr);
                    wda.bar = static_cast<uint64_t*>(rs.c1.dtail_bar_v.ptr);
                    wda.n = 1; wda.k = 1; wda.markov = 0;
                    kernels.dtail_run(&wda);
                    cudaStreamSynchronize(st);
                }
                std::vector<uint8_t> tmp_cat, tmp_sc, tmp_tm(static_cast<size_t>(c1m_info.tm_n) * 128);
                for (int L = 0; L < kNumLayers; ++L) {
                    const std::string p = "layers." + std::to_string(L) + ".";
                    auto& cw = rs.c1.c1m_w[L];
                    const LayerWeights& lw = rs.layers[L];
                    TensorView tv_qa = sf_get(p + "attn.wq_a.weight");
                    TensorView tv_qas = sf_get(p + "attn.wq_a.scale");
                    TensorView tv_kv = sf_get(p + "attn.wkv.weight");
                    TensorView tv_kvs = sf_get(p + "attn.wkv.scale");
                    tmp_cat.resize(tv_qa.nbytes + tv_kv.nbytes);
                    std::memcpy(tmp_cat.data(), tv_qa.data, tv_qa.nbytes);
                    std::memcpy(tmp_cat.data() + tv_qa.nbytes, tv_kv.data, tv_kv.nbytes);
                    tmp_sc.resize(tv_qas.nbytes + tv_kvs.nbytes);
                    std::memcpy(tmp_sc.data(), tv_qas.data, tv_qas.nbytes);
                    std::memcpy(tmp_sc.data() + tv_qas.nbytes, tv_kvs.data, tv_kvs.nbytes);
                    if (!upload_bytes(r, st, tmp_cat.data(), tmp_cat.size(), &cw.wqkv) ||
                        !upload_bytes(r, st, tmp_sc.data(), tmp_sc.size(), &cw.wqkv_s)) { rerrs[r] = "wqkv upload"; return; }

                    TensorView tv_w1 = sf_get(p + "ffn.shared_experts.w1.weight");
                    TensorView tv_w1s = sf_get(p + "ffn.shared_experts.w1.scale");
                    TensorView tv_w3 = sf_get(p + "ffn.shared_experts.w3.weight");
                    TensorView tv_w3s = sf_get(p + "ffn.shared_experts.w3.scale");
                    const size_t w1_rb = 576ULL * 5120;
                    const size_t w1s_rb = 18ULL * 160;
                    tmp_cat.resize(2 * w1_rb);
                    std::memcpy(tmp_cat.data(), static_cast<const uint8_t*>(tv_w1.data) + r * w1_rb, w1_rb);
                    std::memcpy(tmp_cat.data() + w1_rb, static_cast<const uint8_t*>(tv_w3.data) + r * w1_rb, w1_rb);
                    tmp_sc.resize(2 * w1s_rb);
                    std::memcpy(tmp_sc.data(), static_cast<const uint8_t*>(tv_w1s.data) + r * w1s_rb, w1s_rb);
                    std::memcpy(tmp_sc.data() + w1s_rb, static_cast<const uint8_t*>(tv_w3s.data) + r * w1s_rb, w1s_rb);
                    if (!upload_bytes(r, st, tmp_cat.data(), tmp_cat.size(), &cw.sw13) ||
                        !upload_bytes(r, st, tmp_sc.data(), tmp_sc.size(), &cw.sw13_s)) { rerrs[r] = "sw13 upload"; return; }

                    TensorView tv_w2 = sf_get(p + "ffn.shared_experts.w2.weight");
                    TensorView tv_w2s = sf_get(p + "ffn.shared_experts.w2.scale");
                    copy_col_slice(static_cast<const uint8_t*>(tv_w2.data), 5120, 2304, r * 576ULL, 576, 576, &tmp_cat);
                    copy_col_slice(static_cast<const uint8_t*>(tv_w2s.data), 160, 72, r * 18ULL, 18, 32, &tmp_sc);
                    if (!upload_bytes(r, st, tmp_cat.data(), tmp_cat.size(), &cw.sw2) ||
                        !upload_bytes(r, st, tmp_sc.data(), tmp_sc.size(), &cw.sw2_s)) { rerrs[r] = "sw2 upload"; return; }

                    const void* wqb8_v = static_cast<const uint8_t*>(lw.wq_b_w8.ptr) + static_cast<size_t>(32 * r) * W8A16_CHUNK_BYTES;
                    const void* woa8_v = static_cast<const uint8_t*>(lw.wo_a_w8.ptr) + static_cast<size_t>(8 * r) * W8A16_CHUNK_BYTES;
                    const void* wob8_v = static_cast<const uint8_t*>(lw.wo_b_w8.ptr) + static_cast<size_t>(16 * r) * 20 * W8A16_CHUNK_BYTES;
                    FprC1mMapsArgs ma{};
                    ma.device = r;
                    ma.out_maps = tmp_tm.data();
                    ma.out_bytes = static_cast<int64_t>(tmp_tm.size());
                    ma.wqkv = cw.wqkv.ptr;
                    ma.wqb = wqb8_v; ma.wqb_is_packed = 1; ma.wqb_stride0 = 128LL * W8A16_CHUNK_BYTES;
                    ma.sw13 = cw.sw13.ptr;
                    ma.w13 = lw.w13.ptr; ma.s13 = lw.s13.ptr;
                    ma.fn = lw.ff_fnf.ptr; ma.fn_is_frag2 = 1;
                    ma.afn = lw.fa_fnf.ptr; ma.afn_is_frag2 = 1;
                    ma.wqkv16 = lw.wqkv_a.ptr;
                    ma.woa8 = woa8_v; ma.woa8_stride0 = 32LL * W8A16_CHUNK_BYTES;
                    ma.wob8 = wob8_v; ma.wob8_stride0 = 20LL * W8A16_CHUNK_BYTES;
                    if (kernels.c1m_maps(&ma) != FPR_OK || !upload_bytes(r, st, tmp_tm.data(), tmp_tm.size(), &cw.tm)) {
                        rerrs[r] = "c1m maps L" + std::to_string(L); return;
                    }

                    const int islot = c1m_detail::idx_slot_of_layer(L);
                    if (islot >= 0) {
                        auto& iw = rs.c1.c1ix_w[islot];
                        TensorView tv_iq = sf_get(p + "attn.indexer.wq_b.weight");
                        TensorView tv_iqs = sf_get(p + "attn.indexer.wq_b.scale");
                        copy_col_slice(static_cast<const uint8_t*>(tv_iqs.data), 128, 40, 0, 40, 48, &tmp_sc);
                        if (!upload_bytes(r, st, tv_iq.data, tv_iq.nbytes, &iw.wq) ||
                            !upload_bytes(r, st, tmp_sc.data(), tmp_sc.size(), &iw.wq_s)) { rerrs[r] = "c1ix wq upload"; return; }
                        const int kv_pool = kv_pool_of_layer(L);
                        const int ratio = kCompressRatio[L];
                        uint8_t ix_tm_host[5 * 128];
                        FprC1ixMapsArgs ima{};
                        ima.out_maps = ix_tm_host;
                        ima.out_bytes = sizeof(ix_tm_host);
                        ima.comp_w = is_kv_source_layer(L) ? lw.comp_w.ptr : nullptr;
                        ima.comp_rows = is_kv_source_layer(L) ? (512LL * ratio) : 0;
                        ima.wp = lw.idx_wp.ptr;
                        ima.wq = iw.wq.ptr;
                        ima.kpages = rs.idx_pools[kv_pool].ptr;
                        ima.bs = kPageTokens / ratio;
                        ima.kstride = idx_page_bytes_of_pool(kv_pool);
                        ima.npages = kv_pages;
                        if (kernels.c1ix_maps(&ima) != FPR_OK || !upload_bytes(r, st, ix_tm_host, sizeof(ix_tm_host), &iw.tm)) {
                            rerrs[r] = "c1ix maps L" + std::to_string(L); return;
                        }
                    }
                }

                if (have_c1d) {
                    std::vector<uint8_t> dtm(static_cast<size_t>(c1d_info.tm_n) * 128);
                    std::vector<float> raw_fn, sl_fn(132ULL * 96 * 48);
                    for (int bi = 0; bi < kDSparkBlocks; ++bi) {
                        const std::string p = "mtp." + std::to_string(bi) + ".";
                        auto& dw = rs.c1.c1d_w[bi];
                        const LayerWeights& db = rs.dspark_blocks[bi];
                        TensorView tv_oa = sf_get(p + "attn.wo_a.weight");
                        TensorView tv_oas = sf_get(p + "attn.wo_a.scale");
                        TensorView tv_ob = sf_get(p + "attn.wo_b.weight");
                        TensorView tv_obs = sf_get(p + "attn.wo_b.scale");
                        TensorView tv_qa = sf_get(p + "attn.wq_a.weight");
                        TensorView tv_qas = sf_get(p + "attn.wq_a.scale");
                        TensorView tv_kv = sf_get(p + "attn.wkv.weight");
                        TensorView tv_kvs = sf_get(p + "attn.wkv.scale");
                        TensorView tv_qb = sf_get(p + "attn.wq_b.weight");
                        TensorView tv_qbs = sf_get(p + "attn.wq_b.scale");
                        TensorView tv_w1 = sf_get(p + "ffn.shared_experts.w1.weight");
                        TensorView tv_w1s = sf_get(p + "ffn.shared_experts.w1.scale");
                        TensorView tv_w3 = sf_get(p + "ffn.shared_experts.w3.weight");
                        TensorView tv_w3s = sf_get(p + "ffn.shared_experts.w3.scale");
                        TensorView tv_w2 = sf_get(p + "ffn.shared_experts.w2.weight");
                        TensorView tv_w2s = sf_get(p + "ffn.shared_experts.w2.scale");

                        if (!upload_bytes(r, st, static_cast<const uint8_t*>(tv_oa.data) + r * 2048ULL * 4096, 2048ULL * 4096, &dw.woa) ||
                            !upload_bytes(r, st, static_cast<const uint8_t*>(tv_oas.data) + r * 64ULL * 128, 64ULL * 128, &dw.woa_s)) { rerrs[r] = "c1d woa"; return; }
                        copy_col_slice(static_cast<const uint8_t*>(tv_ob.data), 5120, 8192, r * 2048ULL, 2048, 2048, &tmp_cat);
                        copy_col_slice(static_cast<const uint8_t*>(tv_obs.data), 160, 256, r * 64ULL, 64, 64, &tmp_sc);
                        if (!upload_bytes(r, st, tmp_cat.data(), tmp_cat.size(), &dw.wob) ||
                            !upload_bytes(r, st, tmp_sc.data(), tmp_sc.size(), &dw.wob_s)) { rerrs[r] = "c1d wob"; return; }
                        tmp_cat.resize(tv_qa.nbytes + tv_kv.nbytes);
                        std::memcpy(tmp_cat.data(), tv_qa.data, tv_qa.nbytes);
                        std::memcpy(tmp_cat.data() + tv_qa.nbytes, tv_kv.data, tv_kv.nbytes);
                        tmp_sc.resize(tv_qas.nbytes + tv_kvs.nbytes);
                        std::memcpy(tmp_sc.data(), tv_qas.data, tv_qas.nbytes);
                        std::memcpy(tmp_sc.data() + tv_qas.nbytes, tv_kvs.data, tv_kvs.nbytes);
                        if (!upload_bytes(r, st, tmp_cat.data(), tmp_cat.size(), &dw.wqkv) ||
                            !upload_bytes(r, st, tmp_sc.data(), tmp_sc.size(), &dw.wqkv_s)) { rerrs[r] = "c1d wqkv"; return; }
                        copy_col_slice(static_cast<const uint8_t*>(tv_qbs.data) + r * 256ULL * 40, 256, 40, 0, 40, 48, &tmp_sc);
                        if (!upload_bytes(r, st, static_cast<const uint8_t*>(tv_qb.data) + r * 8192ULL * 1280, 8192ULL * 1280, &dw.wqb) ||
                            !upload_bytes(r, st, tmp_sc.data(), tmp_sc.size(), &dw.wqb_s)) { rerrs[r] = "c1d wqb"; return; }
                        const size_t w1_rb = 576ULL * 5120, w1s_rb = 18ULL * 160;
                        tmp_cat.resize(2 * w1_rb);
                        std::memcpy(tmp_cat.data(), static_cast<const uint8_t*>(tv_w1.data) + r * w1_rb, w1_rb);
                        std::memcpy(tmp_cat.data() + w1_rb, static_cast<const uint8_t*>(tv_w3.data) + r * w1_rb, w1_rb);
                        tmp_sc.resize(2 * w1s_rb);
                        std::memcpy(tmp_sc.data(), static_cast<const uint8_t*>(tv_w1s.data) + r * w1s_rb, w1s_rb);
                        std::memcpy(tmp_sc.data() + w1s_rb, static_cast<const uint8_t*>(tv_w3s.data) + r * w1s_rb, w1s_rb);
                        if (!upload_bytes(r, st, tmp_cat.data(), tmp_cat.size(), &dw.sw13) ||
                            !upload_bytes(r, st, tmp_sc.data(), tmp_sc.size(), &dw.sw13_s)) { rerrs[r] = "c1d sw13"; return; }
                        copy_col_slice(static_cast<const uint8_t*>(tv_w2.data), 5120, 2304, r * 576ULL, 576, 576, &tmp_cat);
                        copy_col_slice(static_cast<const uint8_t*>(tv_w2s.data), 160, 72, r * 18ULL, 18, 32, &tmp_sc);
                        if (!upload_bytes(r, st, tmp_cat.data(), tmp_cat.size(), &dw.sw2) ||
                            !upload_bytes(r, st, tmp_sc.data(), tmp_sc.size(), &dw.sw2_s)) { rerrs[r] = "c1d sw2"; return; }
                        if (!read_sf_f32_vec(p + "hc_ffn_fn", 24ULL * 20480, &raw_fn)) { rerrs[r] = "c1d fn"; return; }
                        c1m_detail::fn_slices_cpu(raw_fn.data(), sl_fn.data());
                        if (!upload_bytes(r, st, sl_fn.data(), sl_fn.size() * 4, &dw.fn)) { rerrs[r] = "c1d fn up"; return; }
                        if (!read_sf_f32_vec(p + "hc_attn_fn", 24ULL * 20480, &raw_fn)) { rerrs[r] = "c1d afn"; return; }
                        c1m_detail::fn_slices_cpu(raw_fn.data(), sl_fn.data());
                        if (!upload_bytes(r, st, sl_fn.data(), sl_fn.size() * 4, &dw.afn)) { rerrs[r] = "c1d afn up"; return; }

                        FprC1mMapsArgs dma{};
                        dma.device = r;
                        dma.out_maps = dtm.data();
                        dma.out_bytes = static_cast<int64_t>(dtm.size());
                        dma.woa = dw.woa.ptr;
                        dma.wob = dw.wob.ptr; dma.wob_cols = 2048;
                        dma.wqkv = dw.wqkv.ptr;
                        dma.wqb = dw.wqb.ptr; dma.wqb_is_packed = 0;
                        dma.sw13 = dw.sw13.ptr;
                        dma.w13 = db.w13.ptr; dma.s13 = db.s13.ptr;
                        dma.fn = dw.fn.ptr; dma.fn_is_frag2 = 0;
                        dma.afn = dw.afn.ptr; dma.afn_is_frag2 = 0;
                        if (kernels.c1d_maps(&dma) != FPR_OK || !upload_bytes(r, st, dtm.data(), dtm.size(), &dw.tm)) {
                            rerrs[r] = "c1d maps bi=" + std::to_string(bi); return;
                        }
                    }
                }
                cudaStreamSynchronize(st);
            });
        }
        for (auto& t : ths) t.join();
        for (int r = 0; r < W; ++r) {
            if (!rerrs[r].empty()) {
                if (err) *err = "rank " + std::to_string(r) + ": " + rerrs[r];
                return false;
            }
        }

        // Step 2: Pre-pack device Args for all 4 owners x 4 ranks (all peer pointers ready!)
        for (int owner = 0; owner < W; ++owner) {
            RankState& rso = *ranks[owner];
            // Owner-only IxLayer packs for all 8 index layers
            cudaSetDevice(owner);
            for (int islot = 0; islot < 8; ++islot) {
                const int L = c1m_detail::kC1IdxLayers[islot];
                const int ratio = kCompressRatio[L];
                const int kv_pool = kv_pool_of_layer(L);
                const int rpp = kPageTokens / ratio;
                const int kind = is_kv_source_layer(L) ? 2 : 1;
                const LayerWeights& lwo = rso.layers[L];
                auto& ixs = rso.c1.c1ix_s;
                auto& ixw = rso.c1.c1ix_w[islot];
                auto U = [](const void* p) -> int64_t { return static_cast<int64_t>(reinterpret_cast<uintptr_t>(p)); };
                const void* cs_ptr = (ratio == 2) ? rso.cos_sin_c2.ptr : rso.cos_sin_c1.ptr;
                const void* lens_ptr = (ratio == 2) ? rso.comp_len_cr2_d.ptr : rso.comp_len_cr1_d.ptr;
                const void* cslot_ptr = (ratio == 2) ? rso.comp_slot_cr2_d.ptr : rso.comp_slot_cr1_d.ptr;
                const uint8_t* tm_base = static_cast<const uint8_t*>(ixw.tm.ptr);
                std::vector<uint8_t> ix_buf(static_cast<size_t>(c1ix_info.ix_bytes));
                FprC1ixPackIxArgs pa{};
                pa.out_ix = ix_buf.data();
                pa.out_bytes = static_cast<int64_t>(ix_buf.size());
                pa.n_p = 39; pa.n_v = 14; pa.eps = 1e-20f;
                pa.p[0] = 0; pa.p[1] = 0;
                pa.p[2] = U(lens_ptr);
                pa.p[3] = U(rso.idx_pools[kv_pool].ptr);
                pa.p[4] = U(rso.bt_d.ptr);
                pa.p[5] = U(ixs.logits.ptr);
                pa.p[6] = U(ixs.bmax.ptr);
                pa.p[7] = (L == 20) ? U(ixs.cand.ptr) : 0;
                pa.p[8] = U(ixs.ti[islot].ptr);
                pa.p[9] = U(ixs.tl[islot].ptr);
                pa.p[10] = U(ixs.cnt.ptr);
                pa.p[11] = U(tm_base + 3 * 128);
                pa.p[12] = U(ixs.slow.ptr);
                pa.p[13] = (L == 20) ? U(ixs.cand_n.ptr) : 0;
                pa.p[14] = (kind == 1) ? U(ixs.cand.ptr) : 0;
                pa.p[15] = (kind == 1) ? U(ixs.cand_n.ptr) : 0;
                pa.p[16] = U(tm_base + 4 * 128);
                pa.p[17] = U(ixs.aout.ptr);
                pa.p[18] = U(rso.pos_d.ptr);
                pa.p[19] = U(cs_ptr);
                pa.p[20] = U(ixs.ks.ptr);
                pa.p[21] = U(ixs.wbuf.ptr);
                pa.p[22] = U(ixs.q.ptr);
                pa.p[23] = U(ixw.wq_s.ptr);
                pa.p[24] = (kind == 2) ? U(lwo.idx_wk.ptr) : 0;
                pa.p[25] = (kind == 2) ? U(lwo.comp_norm.ptr) : 0;
                pa.p[26] = (kind == 2) ? U(lwo.idx_k_norm.ptr) : 0;
                pa.p[27] = (kind == 2 && ratio == 2) ? U(rso.comp_rings[kv_pool].ptr) : 0;
                pa.p[28] = U(rso.ring_slot_d.ptr);
                pa.p[29] = U(cslot_ptr);
                pa.p[30] = U(rso.comp_pools[kv_pool].ptr);
                pa.p[31] = U(rso.idx_pools[kv_pool].ptr);
                pa.p[32] = U(tm_base);
                pa.p[33] = U(ixs.itick.ptr);
                pa.p[34] = U(ixs.selflag.ptr);
                pa.p[35] = 0; pa.p[36] = 0; pa.p[37] = 0;
                pa.p[38] = U(ixs.rowsel.ptr);
                pa.v[0] = L; pa.v[1] = ratio; pa.v[2] = rpp;
                pa.v[3] = idx_page_bytes_of_pool(kv_pool);
                pa.v[4] = c1m_detail::kC1Lmax; pa.v[5] = c1m_detail::kC1Lmax / 8;
                pa.v[6] = 512; pa.v[7] = kind; pa.v[8] = c1m_detail::kC1Nrm;
                pa.v[9] = (kind == 2) ? (32LL * ratio) : 0;
                pa.v[10] = (kind == 2 && ratio == 2) ? 8192LL : 0;
                pa.v[11] = comp_page_bytes_of_pool(kv_pool);
                pa.v[12] = 0; pa.v[13] = 0;
                if (kernels.c1ix_pack_ix(&pa) != FPR_OK ||
                    !upload_bytes(owner, rso.stream, ix_buf.data(), ix_buf.size(), &rso.c1.c1ix_pack[owner][islot])) {
                    if (err) *err = "pack_ix failed";
                    return false;
                }
            }

            // Per-rank EngArgs (L1 & L14), 40-layer c1mega_k7 pack, and 3-layer c1d_k7 pack
            for (int r = 0; r < W; ++r) {
                cudaSetDevice(r);
                RankState& rs = *ranks[r];
                auto U = [](const void* p) -> int64_t { return static_cast<int64_t>(reinterpret_cast<uintptr_t>(p)); };
                if (cfg.enable_engram) {
                    const bool use_e0 = (kernels.c1ix_pack_e0 && c1ix_info.e0_bytes > 0 &&
                                         rs.engram_w[0].packed.ptr && rs.engram_w[1].packed.ptr);
                    if (use_e0) {
                        std::vector<uint8_t> e0_buf(static_cast<size_t>(c1ix_info.e0_bytes));
                        FprC1ixPackE0Args e0a{};
                        e0a.out_e0 = e0_buf.data();
                        e0a.out_bytes = static_cast<int64_t>(e0_buf.size());
                        e0a.NR = c1m_detail::kC1Nrm; e0a.owner = owner;
                        e0a.cstride = 100LL * 32896;
                        e0a.p[0] = U(rs.engram_w[0].packed.ptr);
                        e0a.p[1] = U(rs.engram_w[1].packed.ptr);
                        e0a.p[2] = 0;
                        e0a.p[3] = (r == owner) ? U(rso.c1.c1ix_s.e0_xo[0].ptr) : 0;
                        e0a.p[4] = (r == owner) ? U(rso.c1.c1ix_s.e0_xo[1].ptr) : 0;
                        e0a.p[5] = (r == owner) ? U(rso.eg_keep.ptr) : 0;
                        for (int s = 0; s < W; ++s) {
                            e0a.p[6 + 2 * s + 0] = U(ranks[s]->c1.c1ix_s.e0xl[0].ptr);
                            e0a.p[6 + 2 * s + 1] = U(ranks[s]->c1.c1ix_s.e0xl[1].ptr);
                            e0a.p[14 + s] = U(ranks[s]->c1.c1ix_s.e0keep.ptr);
                            e0a.p[18 + s] = U(ranks[s]->c1.c1ix_s.e0xcnt.ptr);
                            e0a.p[22 + 2 * s + 0] = U(ranks[s]->c1.c1ix_s.e0kv[0].ptr);
                            e0a.p[22 + 2 * s + 1] = U(ranks[s]->c1.c1ix_s.e0kv[1].ptr);
                            e0a.p[30 + s] = U(ranks[s]->c1.c1ix_s.e0kvcnt.ptr);
                        }
                        e0a.p[34] = U(rs.c1.c1ix_s.e0tick.ptr);
                        if (kernels.c1ix_pack_e0(&e0a) != FPR_OK ||
                            !upload_bytes(r, rs.stream, e0_buf.data(), e0_buf.size(), &rs.c1.c1e0_pack[owner])) {
                            if (err) *err = "pack_e0 failed";
                            return false;
                        }
                        // Layer 0 EngArgs (li = -1, e0 = c1e0_pack[owner])
                        std::vector<uint8_t> eg0_buf(static_cast<size_t>(c1ix_info.eg_bytes));
                        FprC1ixPackEgArgs ea0{};
                        ea0.out_eg = eg0_buf.data();
                        ea0.out_bytes = static_cast<int64_t>(eg0_buf.size());
                        ea0.n_p = 26; ea0.li = -1; ea0.kv_stride = 0;
                        ea0.eps = kRmsEps; ea0.clampv = 1e-6;
                        ea0.p[14] = U(rs.engram_w[0].q.ptr);
                        ea0.p[15] = U(rs.engram_w[0].k.ptr);
                        ea0.p[16] = U(rs.c1.c1ix_s.part.ptr);
                        ea0.p[17] = U(rs.c1.c1ix_s.x1.ptr);
                        ea0.p[18] = U(rs.c1.c1ix_s.zrow.ptr);
                        ea0.p[19] = U(rs.c1.c1ix_s.ecnt.ptr);
                        ea0.p[20] = U(rs.c1.c1ix_s.etick.ptr);
                        ea0.p[21] = U(rs.c1.c1e0_pack[owner].ptr);
                        if (kernels.c1ix_pack_eg(&ea0) != FPR_OK ||
                            !upload_bytes(r, rs.stream, eg0_buf.data(), eg0_buf.size(), &rs.c1.c1eg0_pack[owner])) {
                            if (err) *err = "pack_eg L0 failed";
                            return false;
                        }
                    }
                    for (int li = 0; li < 2; ++li) {
                        std::vector<uint8_t> eg_buf(static_cast<size_t>(c1ix_info.eg_bytes));
                        FprC1ixPackEgArgs ea{};
                        ea.out_eg = eg_buf.data();
                        ea.out_bytes = static_cast<int64_t>(eg_buf.size());
                        ea.n_p = use_e0 ? 26 : 21; ea.li = li; ea.kv_stride = 25600;
                        ea.eps = kRmsEps; ea.clampv = 1e-6;
                        ea.p[0] = U(rso.c1.c1ix_s.eg_kv[li].ptr);
                        ea.p[1] = U(rso.eg_keep.ptr);
                        for (int s = 0; s < W; ++s) {
                            ea.p[2 + s] = U(ranks[s]->c1.c1ix_s.kvl.ptr);
                            ea.p[6 + s] = U(ranks[s]->c1.c1ix_s.keepl.ptr);
                            ea.p[10 + s] = U(ranks[s]->c1.c1ix_s.kflag.ptr);
                        }
                        ea.p[14] = U(rs.engram_w[li].q.ptr);
                        ea.p[15] = U(rs.engram_w[li].k.ptr);
                        ea.p[16] = U(rs.c1.c1ix_s.part.ptr);
                        ea.p[17] = U(rs.c1.c1ix_s.x1.ptr);
                        ea.p[18] = U(rs.c1.c1ix_s.zrow.ptr);
                        ea.p[19] = U(rs.c1.c1ix_s.ecnt.ptr);
                        ea.p[20] = U(rs.c1.c1ix_s.etick.ptr);
                        if (use_e0) {
                            ea.p[21] = 0;
                            ea.p[22] = U(rs.c1.c1ix_s.e0kv[li].ptr);
                            ea.p[23] = U(rs.c1.c1ix_s.e0keep.ptr);
                            ea.p[24] = U(rs.c1.c1ix_s.e0kvcnt.ptr);
                            ea.p[25] = U(rs.c1.c1ix_s.e0tick.ptr);
                        }
                        if (kernels.c1ix_pack_eg(&ea) != FPR_OK ||
                            !upload_bytes(r, rs.stream, eg_buf.data(), eg_buf.size(), &rs.c1.c1eg_pack[owner][li])) {
                            if (err) *err = "pack_eg failed";
                            return false;
                        }
                    }
                }

                // Pack all 40 layers of c1mega_k7
                std::vector<uint8_t> blobs(static_cast<size_t>(kNumLayers) * c1m_info.args_bytes);
                auto& B = rs.c1.c1m_s;
                for (int L = 0; L < kNumLayers; ++L) {
                    const LayerWeights& lw = rs.layers[L];
                    const auto& cw = rs.c1.c1m_w[L];
                    const int ratio = kCompressRatio[L];
                    const int kv_pool = kv_pool_of_layer(L);
                    const int islot = c1m_detail::idx_slot_of_layer(L);
                    const int src_slot = c1m_detail::idx_src_slot_of_layer(L);
                    const void* cs_ptr = (ratio == 0) ? rs.cos_sin_c0.ptr : ((ratio == 2) ? rs.cos_sin_c2.ptr : rs.cos_sin_c1.ptr);
                    void* Xo_ptr = (L >= 37) ? B.Xo_aux[L - 37].ptr : B.Xo0.ptr;
                    const void* wqb8_v = static_cast<const uint8_t*>(lw.wq_b_w8.ptr) + static_cast<size_t>(32 * r) * W8A16_CHUNK_BYTES;
                    const void* woa8_v = static_cast<const uint8_t*>(lw.wo_a_w8.ptr) + static_cast<size_t>(8 * r) * W8A16_CHUNK_BYTES;
                    const void* wob8_v = static_cast<const uint8_t*>(lw.wo_b_w8.ptr) + static_cast<size_t>(16 * r) * 20 * W8A16_CHUNK_BYTES;

                    FprC1mPackLayerArgs pa{};
                    pa.out_args = blobs.data() + static_cast<size_t>(L) * c1m_info.args_bytes;
                    pa.out_bytes = c1m_info.args_bytes;
                    pa.rank = r; pa.NR = c1m_detail::kC1Nrm; pa.amode = 3; pa.owner = owner;
                    pa.do_insert = (r == owner) ? 1 : 0;
                    pa.wob_is_quarter = 0;
                    pa.norm_eps = kRmsEps; pa.hc_eps = kHcEps; pa.hc_iters = kHcSinkhornIters;
                    pa.route_scale = kRouteScale; pa.attn_eps = kRmsEps; pa.softmax_scale = kSmScale;
                    pa.in_ptrs[0] = B.o.ptr; pa.in_ptrs[1] = Xo_ptr;
                    pa.in_ptrs[2] = B.apost.ptr; pa.in_ptrs[3] = B.acomb.ptr; pa.in_ptrs[4] = B.apre.ptr;
                    pa.wt_ptrs[0] = nullptr; pa.wt_ptrs[1] = nullptr; pa.wt_ptrs[2] = nullptr; pa.wt_ptrs[3] = nullptr;
                    pa.wt_ptrs[4] = lw.ff_fnf.ptr; pa.wt_ptrs[5] = lw.sf.ptr; pa.wt_ptrs[6] = lw.bf.ptr; pa.wt_ptrs[7] = lw.nf.ptr;
                    pa.wt_ptrs[8] = lw.gate_w.ptr; pa.wt_ptrs[9] = lw.gate_b.ptr;
                    pa.wt_ptrs[10] = cw.sw13.ptr; pa.wt_ptrs[11] = cw.sw13_s.ptr;
                    pa.wt_ptrs[12] = cw.sw2.ptr; pa.wt_ptrs[13] = cw.sw2_s.ptr;
                    pa.wt_ptrs[14] = lw.w13.ptr; pa.wt_ptrs[15] = lw.s13.ptr;
                    pa.wt_ptrs[16] = lw.w2.ptr; pa.wt_ptrs[17] = lw.s2.ptr;
                    if (L == kNumLayers - 1 && r == owner) {
                        pa.out_ptrs[0] = B.side[0].ptr; pa.out_ptrs[1] = rso.rs_b.ptr;
                        pa.out_ptrs[2] = B.side[2].ptr; pa.out_ptrs[3] = B.side[3].ptr;
                        pa.out_ptrs[4] = rso.pre_b.ptr; pa.out_ptrs[5] = rso.post_b.ptr;
                        pa.out_ptrs[6] = rso.comb_b.ptr; pa.out_ptrs[7] = B.side[7].ptr;
                        pa.out_ptrs[8] = B.side[8].ptr; pa.out_ptrs[9] = B.side[9].ptr;
                        pa.out_ptrs[10] = rso.y_buf.ptr;
                    } else {
                        for (int j = 0; j < 11; ++j) pa.out_ptrs[j] = B.chain[j].ptr;
                    }
                    for (int j = 0; j < 11; ++j) pa.scr_ptrs[j] = B.scr[j].ptr;
                    pa.scr_ptrs[11] = cw.tm.ptr;
                    for (int s = 0; s < W; ++s) {
                        pa.ar1[s] = ranks[s]->c1.c1m_s.ar1.ptr;
                        pa.ar2[s] = ranks[s]->c1.c1m_s.ar2.ptr;
                        pa.qall[s] = ranks[s]->c1.c1m_s.qall.ptr;
                        pa.ogl[s] = ranks[s]->c1.c1m_s.ogl.ptr;
                        pa.rdy[s] = ranks[s]->c1.c1m_s.rdy.ptr;
                        pa.stg[s] = ranks[s]->c1.c1m_s.stg.ptr;
                    }
                    if (L == 0) {
                        pa.fin_ptrs[0] = rso.zero_y.ptr; pa.fin_ptrs[1] = rso.rs_a.ptr;
                        pa.fin_ptrs[2] = rso.zero_post.ptr; pa.fin_ptrs[3] = rso.eye_comb.ptr;
                        pa.fin_ptrs[4] = rso.pre_a.ptr;
                    } else {
                        pa.fin_ptrs[0] = B.chain[10].ptr; pa.fin_ptrs[1] = B.chain[1].ptr;
                        pa.fin_ptrs[2] = B.chain[5].ptr; pa.fin_ptrs[3] = B.chain[6].ptr;
                        pa.fin_ptrs[4] = B.chain[4].ptr;
                    }
                    pa.fin_ptrs[5] = rso.pos_d.ptr;
                    pa.fin_ptrs[6] = rso.win_slot_map_d.ptr;
                    pa.fin_ptrs[7] = rso.win_indices_d.ptr;
                    pa.fin_ptrs[8] = rso.win_len_d.ptr;
                    pa.fin_ptrs[9] = (src_slot >= 0) ? rso.c1.c1ix_s.ti[src_slot].ptr : rso.c1.c1m_s.ti0.ptr;
                    pa.fin_ptrs[10] = (src_slot >= 0) ? rso.c1.c1ix_s.tl[src_slot].ptr : rso.c1.c1m_s.tl0.ptr;
                    pa.fw_ptrs[0] = lw.fa_fnf.ptr; pa.fw_ptrs[1] = lw.sa.ptr; pa.fw_ptrs[2] = lw.ba.ptr; pa.fw_ptrs[3] = lw.na.ptr;
                    pa.fw_ptrs[4] = cw.wqkv.ptr; pa.fw_ptrs[5] = cw.wqkv_s.ptr;
                    pa.fw_ptrs[6] = lw.q_norm.ptr; pa.fw_ptrs[7] = lw.kv_norm.ptr;
                    pa.fw_ptrs[8] = nullptr; pa.fw_ptrs[9] = nullptr;
                    pa.fw_ptrs[10] = lw.sink.ptr; pa.fw_ptrs[11] = cs_ptr;
                    pa.fo_ptrs[0] = Xo_ptr; pa.fo_ptrs[1] = B.ain.ptr;
                    pa.fo_ptrs[2] = B.apre.ptr; pa.fo_ptrs[3] = B.apost.ptr; pa.fo_ptrs[4] = B.acomb.ptr;
                    pa.fo_ptrs[5] = B.qakv.ptr; pa.fo_ptrs[6] = B.qrout.ptr; pa.fo_ptrs[7] = B.kvout.ptr;
                    pa.fo_ptrs[8] = B.q.ptr; pa.fo_ptrs[9] = B.o.ptr;
                    for (int j = 0; j < 4; ++j) pa.fscr_ptrs[j] = B.fscr[j].ptr;
                    pa.win = rso.win_pools[L].ptr; pa.win_stride = kWinLayerPageBytes; pa.win_bs = kWinPageTokens;
                    pa.comp = (kv_pool >= 0) ? rso.comp_pools[kv_pool].ptr : nullptr;
                    pa.comp_stride = (kv_pool >= 0) ? comp_page_bytes_of_pool(kv_pool) : 0;
                    pa.comp_bs = (kv_pool >= 0) ? (kPageTokens / ratio) : 1;
                    pa.si_rs = 128; pa.ti_rs = 512;
                    pa.wqkv16 = lw.wqkv_a.ptr;
                    pa.wqb8 = wqb8_v; pa.woa8 = woa8_v; pa.wob8 = wob8_v;
                    if (islot >= 0 && r == owner) {
                        pa.ix = rso.c1.c1ix_pack[owner][islot].ptr;
                        pa.aout = rso.c1.c1ix_s.aout.ptr;
                    }
                    if (islot >= 0) pa.push_topk = 1;
                    if (cfg.enable_engram && L == 0 && rs.c1.c1eg0_pack[owner].ptr) {
                        pa.eg = rs.c1.c1eg0_pack[owner].ptr;
                    }
                    if (cfg.enable_engram && is_engram_layer(L)) {
                        pa.eg = rs.c1.c1eg_pack[owner][engram_lidx(L)].ptr;
                    }
                    if (kernels.c1m_pack_layer(&pa) != FPR_OK) {
                        if (err) *err = "c1m pack_layer failed L" + std::to_string(L);
                        return false;
                    }
                }
                if (!upload_bytes(r, rs.stream, blobs.data(), blobs.size(), &rs.c1.c1m_pack[owner])) {
                    if (err) *err = "c1m pack upload failed";
                    return false;
                }

                // Pack all 3 DSpark drafter layers of c1d_k7
                if (have_c1d) {
                    std::vector<uint8_t> dblobs(static_cast<size_t>(kDSparkBlocks) * c1d_info.args_bytes);
                    auto& DB = rs.c1.c1d_s;
                    const int32_t* d_lens_k7 = static_cast<const int32_t*>(rso.hsd_lens.ptr) + static_cast<size_t>(7) * kHsdMaxRdPerRank;
                    for (int bi = 0; bi < kDSparkBlocks; ++bi) {
                        const LayerWeights& db = rs.dspark_blocks[bi];
                        const auto& dw = rs.c1.c1d_w[bi];
                        FprC1mPackLayerArgs pa{};
                        pa.out_args = dblobs.data() + static_cast<size_t>(bi) * c1d_info.args_bytes;
                        pa.out_bytes = c1d_info.args_bytes;
                        pa.rank = r; pa.NR = 7; pa.amode = 3; pa.owner = owner;
                        pa.do_insert = (r == owner) ? 1 : 0;
                        pa.wob_is_quarter = 1;
                        pa.norm_eps = kRmsEps; pa.hc_eps = kHcEps; pa.hc_iters = kHcSinkhornIters;
                        pa.route_scale = kRouteScale; pa.attn_eps = kRmsEps; pa.softmax_scale = kSmScale;
                        pa.in_ptrs[0] = DB.o.ptr; pa.in_ptrs[1] = DB.Xo0.ptr;
                        pa.in_ptrs[2] = DB.apost.ptr; pa.in_ptrs[3] = DB.acomb.ptr; pa.in_ptrs[4] = DB.apre.ptr;
                        pa.wt_ptrs[0] = dw.woa.ptr; pa.wt_ptrs[1] = dw.woa_s.ptr;
                        pa.wt_ptrs[2] = dw.wob.ptr; pa.wt_ptrs[3] = dw.wob_s.ptr;
                        pa.wt_ptrs[4] = dw.fn.ptr; pa.wt_ptrs[5] = db.sf.ptr; pa.wt_ptrs[6] = db.bf.ptr; pa.wt_ptrs[7] = db.nf.ptr;
                        pa.wt_ptrs[8] = db.gate_w.ptr; pa.wt_ptrs[9] = db.gate_b.ptr;
                        pa.wt_ptrs[10] = dw.sw13.ptr; pa.wt_ptrs[11] = dw.sw13_s.ptr;
                        pa.wt_ptrs[12] = dw.sw2.ptr; pa.wt_ptrs[13] = dw.sw2_s.ptr;
                        pa.wt_ptrs[14] = db.w13.ptr; pa.wt_ptrs[15] = db.s13.ptr;
                        pa.wt_ptrs[16] = db.w2.ptr; pa.wt_ptrs[17] = db.s2.ptr;
                        for (int j = 0; j < 11; ++j) pa.out_ptrs[j] = DB.chain[j].ptr;
                        for (int j = 0; j < 11; ++j) pa.scr_ptrs[j] = DB.scr[j].ptr;
                        pa.scr_ptrs[11] = dw.tm.ptr;
                        for (int s = 0; s < W; ++s) {
                            pa.ar1[s] = ranks[s]->c1.c1d_s.ar1.ptr;
                            pa.ar2[s] = ranks[s]->c1.c1d_s.ar2.ptr;
                            pa.qall[s] = ranks[s]->c1.c1d_s.qall.ptr;
                            pa.ogl[s] = ranks[s]->c1.c1d_s.ogl.ptr;
                            pa.rdy[s] = ranks[s]->c1.c1d_s.rdy.ptr;
                            pa.stg[s] = ranks[s]->c1.c1d_s.stg.ptr;
                        }
                        if (bi == 0) {
                            pa.fin_ptrs[0] = rso.zero_y.ptr; pa.fin_ptrs[1] = rso.hsd_X0.ptr;
                            pa.fin_ptrs[2] = rso.zero_post.ptr; pa.fin_ptrs[3] = rso.eye_comb.ptr;
                            pa.fin_ptrs[4] = rso.pre_a.ptr;
                        } else {
                            pa.fin_ptrs[0] = DB.chain[10].ptr; pa.fin_ptrs[1] = DB.chain[1].ptr;
                            pa.fin_ptrs[2] = DB.chain[5].ptr; pa.fin_ptrs[3] = DB.chain[6].ptr;
                            pa.fin_ptrs[4] = DB.chain[4].ptr;
                        }
                        pa.fin_ptrs[5] = rso.hsd_q_pos.ptr;
                        pa.fin_ptrs[6] = rso.hsd_q_slot.ptr;
                        pa.fin_ptrs[7] = rso.hsd_idx.ptr;
                        pa.fin_ptrs[8] = d_lens_k7;
                        pa.fin_ptrs[9] = DB.ti0.ptr;
                        pa.fin_ptrs[10] = DB.tl0.ptr;
                        pa.fw_ptrs[0] = dw.afn.ptr; pa.fw_ptrs[1] = db.sa.ptr; pa.fw_ptrs[2] = db.ba.ptr; pa.fw_ptrs[3] = db.na.ptr;
                        pa.fw_ptrs[4] = dw.wqkv.ptr; pa.fw_ptrs[5] = dw.wqkv_s.ptr;
                        pa.fw_ptrs[6] = db.q_norm.ptr; pa.fw_ptrs[7] = db.kv_norm.ptr;
                        pa.fw_ptrs[8] = dw.wqb.ptr; pa.fw_ptrs[9] = dw.wqb_s.ptr;
                        pa.fw_ptrs[10] = db.sink.ptr; pa.fw_ptrs[11] = rs.cos_sin_c0.ptr;
                        pa.fo_ptrs[0] = DB.Xo0.ptr; pa.fo_ptrs[1] = DB.ain.ptr;
                        pa.fo_ptrs[2] = DB.apre.ptr; pa.fo_ptrs[3] = DB.apost.ptr; pa.fo_ptrs[4] = DB.acomb.ptr;
                        pa.fo_ptrs[5] = DB.qakv.ptr; pa.fo_ptrs[6] = DB.qrout.ptr; pa.fo_ptrs[7] = DB.kvout.ptr;
                        pa.fo_ptrs[8] = DB.q.ptr; pa.fo_ptrs[9] = DB.o.ptr;
                        for (int j = 0; j < 4; ++j) pa.fscr_ptrs[j] = DB.fscr[j].ptr;
                        pa.win = rso.win_pools[kNumLayers + bi].ptr; pa.win_stride = kWinLayerPageBytes; pa.win_bs = kWinPageTokens;
                        pa.comp = nullptr; pa.comp_stride = 0; pa.comp_bs = 1;
                        pa.si_rs = kHsdIdxW; pa.ti_rs = 512;
                        if (kernels.c1d_pack_layer(&pa) != FPR_OK) {
                            if (err) *err = "c1d pack_layer failed";
                            return false;
                        }
                    }
                    if (!upload_bytes(r, rs.stream, dblobs.data(), dblobs.size(), &rs.c1.c1d_pack[owner])) {
                        if (err) *err = "c1d pack upload failed";
                        return false;
                    }
                }
                cudaStreamSynchronize(rs.stream);
            }
        }
        c1m_ready = true;
        c1d_ready = have_c1d;
        std::fprintf(stderr, "[FprEnginePure] C1 Hopper Megakernels READY in %.2f s (c1mega_k7=1 c1d_k7=%d nrm=%lld cls=%d)\n",
                     mono_now_s() - t0, c1d_ready ? 1 : 0, (long long)c1m_info.nrm, c1m_info.cls);
        return true;
    }

    std::string init_rank(int r, const std::vector<float>& norm_w_f32,
                          const std::vector<std::vector<float>>& bias_vl_host,
                          const std::vector<float>& dspark_final_norm_f32,
                          const void* markov_w1_ptr, size_t markov_w1_bytes,
                          const void* markov_w2_ptr, size_t markov_w2_bytes) {
        if (cudaSetDevice(r) != cudaSuccess) return "cudaSetDevice failed";
        RankState& rs = *ranks[r];
        rs.rank = r;
        rs.device = r;
        int prio_lo = 0, prio_hi = 0;
        cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        static const int kMainPrioOff = []() {
            const char* e = std::getenv("FPR_PURE_MAIN_PRIO_OFF");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        const int main_prio = std::min(prio_lo, prio_hi + kMainPrioOff);
        if (cudaStreamCreateWithPriority(&rs.stream, cudaStreamNonBlocking, main_prio) != cudaSuccess) return "stream create failed";
        if (cudaStreamCreateWithPriority(&rs.side_stream, cudaStreamNonBlocking, prio_hi) != cudaSuccess) return "side_stream create failed";
        if (cudaStreamCreateWithPriority(&rs.ctx_stream, cudaStreamNonBlocking, prio_hi) != cudaSuccess) return "ctx_stream create failed";
        if (cudaStreamCreateWithPriority(&rs.eg_stream, cudaStreamNonBlocking, prio_hi) != cudaSuccess) return "eg_stream create failed";
        auto mk_ev = [](cudaEvent_t* ev) { return cudaEventCreateWithFlags(ev, cudaEventDisableTiming) == cudaSuccess; };
        if (!mk_ev(&rs.ev_frow_done) || !mk_ev(&rs.ev_mhc_done) ||
            !mk_ev(&rs.ev_ag_done) || !mk_ev(&rs.ev_sh_done) ||
            !mk_ev(&rs.ev_qt_done) || !mk_ev(&rs.ev_sh_go) || !mk_ev(&rs.ev_cp_x2) ||
            !mk_ev(&rs.ev_ctx_kv_done) || !mk_ev(&rs.ev_noise_done) || !mk_ev(&rs.ev_eg_done) ||
            !mk_ev(&rs.ev_cp_x1a[0]) || !mk_ev(&rs.ev_cp_x1a[1]) ||
            !mk_ev(&rs.ev_cp_x1a[2]) || !mk_ev(&rs.ev_cp_x1a[3])) {
            return "cudaEventCreate failed";
        }
        if (r == 0) {
            if (cudaEventCreate(&rs.ev_prof_t0) != cudaSuccess ||
                cudaEventCreate(&rs.ev_prof_t1) != cudaSuccess) {
                return "cudaEventCreate prof failed";
            }
        }
        if (!rs.lt.init(r, 32ULL << 20)) return "CublasLtPure init failed";
        if (!rs.lt_ctx.init(r, 8ULL << 20)) return "CublasLtPure lt_ctx init failed";

        // Per-device dynamic SMEM opt-ins for all C-ABI kernels
        FprCall call{rs.stream, r, r};
        { FprMhcfInitArgs a{call}; if (kernels.mhcf_init(&a) != FPR_OK) return "mhcf.init failed"; }
        { FprCommC1InitArgs a{call}; if (kernels.comm_c1_init(&a) != FPR_OK) return "comm_c1.init failed"; }
        { FprW8a16InitArgs a{call}; if (kernels.w8a16_init(&a) != FPR_OK) return "w8a16.init failed"; }
        { MoeV4InitArgs a{r, 0}; if (kernels.moe_v4_init(&a) != FPR_OK) return "moe_v4.init failed"; }
        { MoeV4InitArgs a{r, 0}; if (kernels.moe_v4r_init(&a) != FPR_OK) return "moe_v4r.init failed"; }
        { FprMoeX2InitArgs a{r, 0}; if (kernels.moe_x2_init(&a) != FPR_OK) return "moe_x2.init failed"; }
        { FprIdx2fFcand8InitArgs a{call}; if (kernels.idx_f8_init(&a) != FPR_OK) return "idx2f_fcand8.init failed"; }
        { FprIdx2fPf4InitArgs a{call}; if (kernels.idx_pf4_init(&a) != FPR_OK) return "idx2f_pf4.init failed"; }
        { FprIdx2fTopkInitArgs a{call}; if (kernels.idx_topk_init(&a) != FPR_OK) return "idx2f_topk.init failed"; }
        { FprIdx2fTopk4InitArgs a{call}; if (kernels.idx_topk4_init(&a) != FPR_OK) return "idx2f_topk4.init failed"; }

        // Allocate 64 MiB pinned staging buffer for fast parallel weight DMA
        const size_t stage_bytes = 64ULL << 20;
        void* stage = nullptr;
        if (cudaHostAlloc(&stage, stage_bytes, cudaHostAllocDefault) != cudaSuccess) {
            return "cudaHostAlloc staging failed";
        }
        auto free_stage = [&]() { if (stage) { cudaFreeHost(stage); stage = nullptr; } };

        std::string err;
        auto load_one = [&](const std::string& key, const std::string& tname, DevBuf* dst) -> bool {
            auto it = wcache_idx.find(key);
            if (it == wcache_idx.end()) {
                err = "missing wcache key: " + key +
                      " (pass --wcache <wcache_official> and optionally FPR_PURE_LORA_BIN=<lora.bin> for fine-tuned checkpoints)";
                return false;
            }
            const WCacheTensorEntry* te = find_tensor(it->second, tname);
            if (!te) {
                err = "missing tensor '" + tname + "' in " + key;
                return false;
            }
            return load_wcache_tensor_to_gpu(r, rs.stream, cfg.wcache_dir + "/" + it->second.file,
                                             *te, stage, stage_bytes, dst, &err);
        };

        // Load global weights + build cos_sin_c0 (ratio=0 plain theta=10000 RoPE for L0/L1)
        if (!load_one("embed_v1", "", &rs.embed) ||
            !load_one("head_r" + std::to_string(r) + "_v1", "", &rs.head) ||
            !load_one("cos_sin_c1_v1", "", &rs.cos_sin_c1) ||
            !load_one("cos_sin_c2_v1", "", &rs.cos_sin_c2)) {
            free_stage();
            return err;
        }
        if (!rs.cos_sin_c0.alloc(r, (1ULL << 20) * 64 * sizeof(float)) ||
            launch_build_cos_sin_c0(rs.stream, static_cast<float*>(rs.cos_sin_c0.ptr), 1 << 20) != cudaSuccess) {
            free_stage();
            return "cos_sin_c0 build failed";
        }
        if (!rs.norm_w.alloc(r, kHidden * sizeof(float)) ||
            cudaMemcpyAsync(rs.norm_w.ptr, norm_w_f32.data(), kHidden * sizeof(float),
                            cudaMemcpyHostToDevice, rs.stream) != cudaSuccess) {
            free_stage();
            return "norm_w upload failed";
        }
        if (!token_map_host.empty()) {
            if (!rs.token_map.alloc(r, token_map_host.size() * sizeof(int32_t)) ||
                cudaMemcpyAsync(rs.token_map.ptr, token_map_host.data(),
                                token_map_host.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, rs.stream) != cudaSuccess) {
                free_stage();
                return "token_map upload failed";
            }
        }

        // Load Engram projection weights (L1, L14)
        if (cfg.enable_engram) {
            const char* pfx[2] = {"1", "14"};
            for (int i = 0; i < 2; ++i) {
                if (!load_one("engram_weights_v1_model", std::string(pfx[i]) + ".packed", &rs.engram_w[i].packed) ||
                    !load_one("engram_weights_v1_model", std::string(pfx[i]) + ".q", &rs.engram_w[i].q) ||
                    !load_one("engram_weights_v1_model", std::string(pfx[i]) + ".k", &rs.engram_w[i].k)) {
                    free_stage();
                    return err;
                }
            }
        }

        // Load all 40 layers (mHC + MLA Attention + Compressor/Indexer + MoE dense + MoE FP4 routed experts)
        std::vector<float> fa_host(24 * 20480), fnf_host(24 * 20480);
        auto load_mhc_fnf = [&](const std::string& key, const std::string& tname, DevBuf* dst) -> bool {
            auto it = wcache_idx.find(key);
            if (it == wcache_idx.end()) { err = "missing " + key; return false; }
            const WCacheTensorEntry* te = find_tensor(it->second, tname);
            if (!te || te->nbytes != fa_host.size() * sizeof(float)) { err = "bad mhc fn " + key + "." + tname; return false; }
            int fd = ::open((cfg.wcache_dir + "/" + it->second.file).c_str(), O_RDONLY);
            if (fd < 0) { err = "open failed " + key; return false; }
            ssize_t nr = ::pread(fd, fa_host.data(), te->nbytes, static_cast<off_t>(te->offset));
            ::close(fd);
            if (nr != static_cast<ssize_t>(te->nbytes)) { err = "pread failed " + key; return false; }
            prep_mhc_fnf_cpu(fa_host.data(), fnf_host.data());
            if (!dst->alloc(r, fnf_host.size() * sizeof(float))) { err = "alloc fnf failed"; return false; }
            return cudaMemcpyAsync(dst->ptr, fnf_host.data(), fnf_host.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, rs.stream) == cudaSuccess;
        };

        for (int L = 0; L < kNumLayers; ++L) {
            LayerWeights& lw = rs.layers[L];
            const std::string sl = std::to_string(L);
            const std::string sr = std::to_string(r);
            const std::string mhc_k = "mhc_L" + sl + "_v1";
            const std::string attn_k = "attn_L" + sl + "_v1";
            const std::string dens_k = "L" + sl + "_r" + sr + "_dense_v1";
            const std::string exp_k = "L" + sl + "_r" + sr + "_raw_experts_v1";

            if (!load_mhc_fnf(mhc_k, "fa_raw", &lw.fa_fnf) ||
                !load_one(mhc_k, "sa", &lw.sa) ||
                !load_one(mhc_k, "ba", &lw.ba) ||
                !load_one(mhc_k, "na", &lw.na) ||
                !load_mhc_fnf(mhc_k, "ff_raw", &lw.ff_fnf) ||
                !load_one(mhc_k, "sf", &lw.sf) ||
                !load_one(mhc_k, "bf", &lw.bf) ||
                !load_one(mhc_k, "nf", &lw.nf) ||
                !load_one(attn_k, "wqkv_a", &lw.wqkv_a) ||
                !load_one(attn_k, "q_norm", &lw.q_norm) ||
                !load_one(attn_k, "kv_norm", &lw.kv_norm) ||
                !load_one(attn_k, "wq_b", &lw.wq_b) ||
                !load_one(attn_k, "wo_aT", &lw.wo_aT) ||
                !load_one(attn_k, "wo_b", &lw.wo_b) ||
                !load_one(attn_k, "sink", &lw.sink) ||
                !load_one(dens_k, "sw13", &lw.sw13) ||
                !load_one(dens_k, "sw2", &lw.sw2) ||
                !load_one(dens_k, "gate_w", &lw.gate_w) ||
                !load_one(dens_k, "gate_b", &lw.gate_b) ||
                !load_one(exp_k, "[0]", &lw.w13) ||
                !load_one(exp_k, "[1]", &lw.s13) ||
                !load_one(exp_k, "[2]", &lw.w2) ||
                !load_one(exp_k, "[3]", &lw.s2)) {
                free_stage();
                return err;
            }
            // Live in-memory LoRA overlay directly onto BF16 weights BEFORE FP8/w8a16 quantization!
            if (!lora_pairs.empty()) {
                DevBuf dA, dB;
                auto apply_lora = [&](const std::string& mod_name, void* dst_bf16,
                                      int32_t O_sub, int32_t I_sub, int32_t row_off, int32_t col_off) -> bool {
                    auto it = lora_pairs.find(mod_name);
                    if (it == lora_pairs.end()) return true;
                    const PureLoraPair& lp = it->second;
                    if (lp.R <= 0 || lp.A.empty() || lp.B.empty() ||
                        row_off + O_sub > lp.O || col_off + I_sub > lp.I) {
                        err = "LoRA shape mismatch for " + mod_name;
                        return false;
                    }
                    if (!dA.alloc(r, lp.A.size() * sizeof(float)) || !dB.alloc(r, lp.B.size() * sizeof(float))) {
                        err = "LoRA device scratch alloc failed";
                        return false;
                    }
                    cudaMemcpyAsync(dA.ptr, lp.A.data(), lp.A.size() * sizeof(float), cudaMemcpyHostToDevice, rs.stream);
                    cudaMemcpyAsync(dB.ptr, lp.B.data(), lp.B.size() * sizeof(float), cudaMemcpyHostToDevice, rs.stream);
                    if (launch_bf16_add_lora_f32(rs.stream, dst_bf16,
                                                 static_cast<const float*>(dB.ptr),
                                                 static_cast<const float*>(dA.ptr),
                                                 O_sub, I_sub, lp.R, row_off, col_off, lp.I, lora_scale) != cudaSuccess) {
                        err = "LoRA merge kernel failed for " + mod_name;
                        return false;
                    }
                    cudaStreamSynchronize(rs.stream);
                    return true;
                };
                const std::string lpfx = "layers." + sl + ".";
                uint8_t* wqkv_p = static_cast<uint8_t*>(lw.wqkv_a.ptr);
                uint8_t* sw13_p = static_cast<uint8_t*>(lw.sw13.ptr);
                if (!apply_lora(lpfx + "attn.wq_a", wqkv_p, kQLora, kHidden, 0, 0) ||
                    !apply_lora(lpfx + "attn.wkv", wqkv_p + static_cast<size_t>(kQLora) * kHidden * 2, kKvLora, kHidden, 0, 0) ||
                    !apply_lora(lpfx + "attn.wq_b", lw.wq_b.ptr, kNumHeads * kHeadDim, kQLora, 0, 0) ||
                    !apply_lora(lpfx + "attn.wo_b", lw.wo_b.ptr, kHidden, kOGroups * kOLora, 0, 0) ||
                    !apply_lora(lpfx + "ffn.shared_experts.w1", sw13_p, kSharedInterLocal, kHidden, r * kSharedInterLocal, 0) ||
                    !apply_lora(lpfx + "ffn.shared_experts.w3", sw13_p + static_cast<size_t>(kSharedInterLocal) * kHidden * 2,
                                kSharedInterLocal, kHidden, r * kSharedInterLocal, 0) ||
                    !apply_lora(lpfx + "ffn.shared_experts.w2", lw.sw2.ptr, kHidden, kSharedInterLocal, 0, r * kSharedInterLocal) ||
                    !apply_lora(lpfx + "ffn.gate", lw.gate_w.ptr, kNumExperts, kHidden, 0, 0)) {
                    free_stage();
                    return err;
                }
            }
            if (!bias_vl_host[L].empty()) {
                if (!lw.bias_vl.alloc(r, kNumExperts * sizeof(float)) ||
                    cudaMemcpyAsync(lw.bias_vl.ptr, bias_vl_host[L].data(),
                                    kNumExperts * sizeof(float), cudaMemcpyHostToDevice, rs.stream) != cudaSuccess) {
                    free_stage();
                    return "bias_vl upload failed";
                }
            }
            if (is_index_layer(L)) {
                const std::string idx_k = "eng_idxw_L" + sl + "_v1";
                if (!load_one(idx_k, "idx_wq_b", &lw.idx_wq_b) ||
                    !load_one(idx_k, "idx_wp", &lw.idx_wp)) {
                    free_stage();
                    return err;
                }
                if (is_kv_source_layer(L)) {
                    if (!load_one(idx_k, "comp_w", &lw.comp_w) ||
                        !load_one(idx_k, "comp_norm", &lw.comp_norm) ||
                        !load_one(idx_k, "idx_wk", &lw.idx_wk) ||
                        !load_one(idx_k, "idx_k_norm", &lw.idx_k_norm)) {
                        free_stage();
                        return err;
                    }
                }
            }
            // Pre-quantize dense GEMMs to FP8 E4M3 + FP32 128x128 scales for DeepGemmPure
            auto quant_2d = [&](const DevBuf& src, int32_t N, int32_t K_in, int32_t K_pad, DevBuf* dst_q, DevBuf* dst_s) -> bool {
                if (!dst_q->alloc(r, static_cast<size_t>(N) * K_pad) ||
                    !dst_s->alloc(r, static_cast<size_t>(N / 128) * (K_pad / 128) * sizeof(float))) {
                    return false;
                }
                if (K_in == K_pad) {
                    return launch_fp8_weight_quant_128x128(rs.stream, src.ptr, dst_q->ptr,
                                                           static_cast<float*>(dst_s->ptr), N, K_in) == cudaSuccess;
                }
                return launch_fp8_weight_quant_pad_k(rs.stream, src.ptr, dst_q->ptr,
                                                     static_cast<float*>(dst_s->ptr), N, K_in, K_pad) == cudaSuccess;
            };
            if (!quant_2d(lw.wqkv_a, kQLora + kKvLora, kHidden, kHidden, &lw.wqkv_a_fp8, &lw.wqkv_a_sfb) ||
                !quant_2d(lw.wq_b, kNumHeads * kHeadDim, kQLora, kQLora, &lw.wq_b_fp8, &lw.wq_b_sfb) ||
                !quant_2d(lw.wo_b, kHidden, kOGroups * kOLora, kOGroups * kOLora, &lw.wo_b_fp8, &lw.wo_b_sfb) ||
                !quant_2d(lw.sw13, 2 * kSharedInterLocal, kHidden, kHidden, &lw.sw13_fp8, &lw.sw13_sfb) ||
                !quant_2d(lw.sw2, kHidden, kSharedInterLocal, 640, &lw.sw2_fp8, &lw.sw2_sfb) ||
                !lw.wo_a_fp8.alloc(r, static_cast<size_t>(kOGroups) * kOLora * 4096) ||
                !lw.wo_a_sfb.alloc(r, static_cast<size_t>(kOGroups) * (kOLora / 128) * (4096 / 128) * sizeof(float)) ||
                launch_transpose_quant_wo_a(rs.stream, lw.wo_aT.ptr, lw.wo_a_fp8.ptr,
                                            static_cast<float*>(lw.wo_a_sfb.ptr), kOGroups, 4096, kOLora) != cudaSuccess) {
                free_stage();
                return "FP8 weight quantization failed at L" + sl;
            }
            // Pack w8a16 FP8+UE8M0 weights for 2x lower decode HBM traffic + fused RoPE/insert/invRoPE!
            auto pack_w8 = [&](const DevBuf& src, int32_t N, int32_t K, bool woa_t, DevBuf* dst) -> bool {
                const size_t nbytes = static_cast<size_t>(K / 128) * (N / 256) * W8A16_CHUNK_BYTES;
                if (!dst->alloc(r, nbytes)) return false;
                return launch_quant_pack_w8a16(rs.stream, src.ptr, static_cast<uint8_t*>(dst->ptr), N, K, woa_t) == cudaSuccess;
            };
            if (!pack_w8(lw.wqkv_a, kQLora + kKvLora, kHidden, false, &lw.wqkv_a_w8) ||
                !pack_w8(lw.wq_b, kNumHeads * kHeadDim, kQLora, false, &lw.wq_b_w8) ||
                !pack_w8(lw.wo_aT, kOGroups * kOLora, 4096, true, &lw.wo_a_w8) ||
                !pack_w8(lw.wo_b, kHidden, kOGroups * kOLora, false, &lw.wo_b_w8) ||
                !lw.w8_cnt_qkv.alloc(r, 7 * sizeof(int32_t), true) ||
                !lw.w8_cnt_woa.alloc(r, 32 * sizeof(int32_t), true) ||
                !lw.w8_cnt_wob.alloc(r, 20 * sizeof(int32_t), true)) {
                free_stage();
                return "w8a16 packing failed at L" + sl;
            }
        }
        // Load DSpark 3-layer speculative drafter + Markov head weights when spec_k > 0
        if (cfg.spec_k > 0) {
            if (!load_one("dspark_main_proj_bf16_v1", "main_proj", &rs.dspark_main_proj) ||
                !load_one("dspark_main_proj_bf16_v1", "main_norm", &rs.dspark_main_norm)) {
                free_stage();
                return err;
            }
            if (!rs.dspark_final_norm.alloc(r, kHidden * sizeof(float)) ||
                cudaMemcpyAsync(rs.dspark_final_norm.ptr, dspark_final_norm_f32.data(),
                                kHidden * sizeof(float), cudaMemcpyHostToDevice, rs.stream) != cudaSuccess) {
                free_stage();
                return "dspark_final_norm upload failed";
            }
            const size_t mw1_need = static_cast<size_t>(kVocabSize) * kMarkovRank * 2;
            const size_t mw2_need = static_cast<size_t>(kVocabShard) * kMarkovRank * 2;
            if (markov_w1_bytes < mw1_need || markov_w2_bytes < static_cast<size_t>(kVocabSize) * kMarkovRank * 2 ||
                !rs.markov_w1.alloc(r, mw1_need) || !rs.markov_w2.alloc(r, mw2_need) ||
                cudaMemcpyAsync(rs.markov_w1.ptr, markov_w1_ptr, mw1_need, cudaMemcpyHostToDevice, rs.stream) != cudaSuccess ||
                cudaMemcpyAsync(rs.markov_w2.ptr,
                                static_cast<const uint8_t*>(markov_w2_ptr) + static_cast<size_t>(r) * mw2_need,
                                mw2_need, cudaMemcpyHostToDevice, rs.stream) != cudaSuccess) {
                free_stage();
                return "markov_head upload failed";
            }
            for (int bi = 0; bi < kDSparkBlocks; ++bi) {
                LayerWeights& db = rs.dspark_blocks[bi];
                const std::string ak = "dspark_b" + std::to_string(bi) + "_attn_bf16_v1";
                const std::string fk = "dspark_b" + std::to_string(bi) + "_r" + std::to_string(r) + "_tp4_raw_experts_v1";
                DevBuf sh_w1_full, sh_w3_full, sh_w2_full;
                if (!load_one(ak, "wqkv_a", &db.wqkv_a) ||
                    !load_one(ak, "q_norm", &db.q_norm) ||
                    !load_one(ak, "kv_norm", &db.kv_norm) ||
                    !load_one(ak, "wq_b", &db.wq_b) ||
                    !load_one(ak, "wo_aT", &db.wo_aT) ||
                    !load_one(ak, "wo_b", &db.wo_b) ||
                    !load_one(ak, "sink", &db.sink) ||
                    !load_mhc_fnf(ak, "hc_attn_fn", &db.fa_fnf) ||
                    !load_one(ak, "sa", &db.sa) ||
                    !load_one(ak, "ba", &db.ba) ||
                    !load_one(ak, "na", &db.na) ||
                    !load_mhc_fnf(ak, "hc_ffn_fn", &db.ff_fnf) ||
                    !load_one(ak, "sf", &db.sf) ||
                    !load_one(ak, "bff", &db.bf) ||
                    !load_one(ak, "nf", &db.nf) ||
                    !load_one(ak, "gate_wb", &db.gate_w) ||
                    !load_one(ak, "gate_b", &db.gate_b) ||
                    !load_one(ak, "sh_w1", &sh_w1_full) ||
                    !load_one(ak, "sh_w3", &sh_w3_full) ||
                    !load_one(ak, "sh_w2", &sh_w2_full) ||
                    !load_one(fk, "w13", &db.w13) ||
                    !load_one(fk, "s13", &db.s13) ||
                    !load_one(fk, "w2", &db.w2) ||
                    !load_one(fk, "s2", &db.s2)) {
                    free_stage();
                    return err;
                }
                // Slice rank r's TP4 shared expert weights: sw13 [1152, 5120], sw2 [5120, 576]
                const size_t sh_half_bytes = static_cast<size_t>(kSharedInterLocal) * kHidden * 2;
                if (!db.sw13.alloc(r, 2 * sh_half_bytes) ||
                    !db.sw2.alloc(r, static_cast<size_t>(kHidden) * kSharedInterLocal * 2) ||
                    cudaMemcpyAsync(db.sw13.ptr,
                                    static_cast<const uint8_t*>(sh_w1_full.ptr) + static_cast<size_t>(r) * sh_half_bytes,
                                    sh_half_bytes, cudaMemcpyDeviceToDevice, rs.stream) != cudaSuccess ||
                    cudaMemcpyAsync(static_cast<uint8_t*>(db.sw13.ptr) + sh_half_bytes,
                                    static_cast<const uint8_t*>(sh_w3_full.ptr) + static_cast<size_t>(r) * sh_half_bytes,
                                    sh_half_bytes, cudaMemcpyDeviceToDevice, rs.stream) != cudaSuccess ||
                    launch_slice_bf16_cols(rs.stream, sh_w2_full.ptr, db.sw2.ptr,
                                           kHidden, 4 * kSharedInterLocal, r * kSharedInterLocal,
                                           kSharedInterLocal) != cudaSuccess) {
                    free_stage();
                    return "dspark shared expert slice failed";
                }
                // Pre-quantize FP8 + pack w8a16 for all 3 DSpark blocks
                auto quant_2d_d = [&](const DevBuf& src, int32_t N, int32_t K_in, int32_t K_pad, DevBuf* dst_q, DevBuf* dst_s) -> bool {
                    if (!dst_q->alloc(r, static_cast<size_t>(N) * K_pad) ||
                        !dst_s->alloc(r, static_cast<size_t>(N / 128) * (K_pad / 128) * sizeof(float))) return false;
                    if (K_in == K_pad) {
                        return launch_fp8_weight_quant_128x128(rs.stream, src.ptr, dst_q->ptr,
                                                               static_cast<float*>(dst_s->ptr), N, K_in) == cudaSuccess;
                    }
                    return launch_fp8_weight_quant_pad_k(rs.stream, src.ptr, dst_q->ptr,
                                                         static_cast<float*>(dst_s->ptr), N, K_in, K_pad) == cudaSuccess;
                };
                auto pack_w8_d = [&](const DevBuf& src, int32_t N, int32_t K, bool woa_t, DevBuf* dst) -> bool {
                    const size_t nbytes = static_cast<size_t>(K / 128) * (N / 256) * W8A16_CHUNK_BYTES;
                    if (!dst->alloc(r, nbytes)) return false;
                    return launch_quant_pack_w8a16(rs.stream, src.ptr, static_cast<uint8_t*>(dst->ptr), N, K, woa_t) == cudaSuccess;
                };
                if (!quant_2d_d(db.wqkv_a, kQLora + kKvLora, kHidden, kHidden, &db.wqkv_a_fp8, &db.wqkv_a_sfb) ||
                    !quant_2d_d(db.wq_b, kNumHeads * kHeadDim, kQLora, kQLora, &db.wq_b_fp8, &db.wq_b_sfb) ||
                    !quant_2d_d(db.wo_b, kHidden, kOGroups * kOLora, kOGroups * kOLora, &db.wo_b_fp8, &db.wo_b_sfb) ||
                    !quant_2d_d(db.sw13, 2 * kSharedInterLocal, kHidden, kHidden, &db.sw13_fp8, &db.sw13_sfb) ||
                    !quant_2d_d(db.sw2, kHidden, kSharedInterLocal, 640, &db.sw2_fp8, &db.sw2_sfb) ||
                    !db.wo_a_fp8.alloc(r, static_cast<size_t>(kOGroups) * kOLora * 4096) ||
                    !db.wo_a_sfb.alloc(r, static_cast<size_t>(kOGroups) * (kOLora / 128) * (4096 / 128) * sizeof(float)) ||
                    launch_transpose_quant_wo_a(rs.stream, db.wo_aT.ptr, db.wo_a_fp8.ptr,
                                                static_cast<float*>(db.wo_a_sfb.ptr), kOGroups, 4096, kOLora) != cudaSuccess ||
                    !pack_w8_d(db.wqkv_a, kQLora + kKvLora, kHidden, false, &db.wqkv_a_w8) ||
                    !pack_w8_d(db.wq_b, kNumHeads * kHeadDim, kQLora, false, &db.wq_b_w8) ||
                    !pack_w8_d(db.wo_aT, kOGroups * kOLora, 4096, true, &db.wo_a_w8) ||
                    !pack_w8_d(db.wo_b, kHidden, kOGroups * kOLora, false, &db.wo_b_w8) ||
                    !db.w8_cnt_qkv.alloc(r, 7 * sizeof(int32_t), true) ||
                    !db.w8_cnt_woa.alloc(r, 32 * sizeof(int32_t), true) ||
                    !db.w8_cnt_wob.alloc(r, 20 * sizeof(int32_t), true)) {
                    free_stage();
                    return "dspark FP8/w8a16 prep failed";
                }
                cudaStreamSynchronize(rs.stream);
            }
            // Concatenate the 3 drafter blocks' wkv [512, 5120] -> dspark_wkv3 [1536, 5120] for batched ctx3 GEMM!
            {
                const size_t wkv_bytes = static_cast<size_t>(kKvLora) * kHidden * 2;
                if (!rs.dspark_wkv3.alloc(r, static_cast<size_t>(kDSparkBlocks) * wkv_bytes)) {
                    free_stage();
                    return "dspark_wkv3 alloc failed";
                }
                for (int bi = 0; bi < kDSparkBlocks; ++bi) {
                    const void* src = static_cast<const uint8_t*>(rs.dspark_blocks[bi].wqkv_a.ptr) +
                                      static_cast<size_t>(kQLora) * kHidden * 2;
                    void* dst = static_cast<uint8_t*>(rs.dspark_wkv3.ptr) + static_cast<size_t>(bi) * wkv_bytes;
                    cudaMemcpyAsync(dst, src, wkv_bytes, cudaMemcpyDeviceToDevice, rs.stream);
                }
                cudaStreamSynchronize(rs.stream);
            }
            if (r == 0) {
                std::fprintf(stderr, "[FprEnginePure] loaded DSpark 3-layer drafter + Markov head (spec_k=%d, FP8+w8a16+ctx3=%d)\n",
                             cfg.spec_k, kernels.ctx3_norm_insert3 ? 1 : 0);
            }
        }
        cudaStreamSynchronize(rs.stream);
        free_stage();

        // Pre-allocate step workspaces (zero malloc during serving!)
        const int64_t R = cfg.max_rows_per_rank;
        const int64_t W = cfg.world_size;
        const int64_t S = cfg.max_seqs;
        const int64_t WR = W * R;
        // MoE runs in chunks of <= 2560 tokens (route2r supports >1365 via 2-pass; covers C256 k=7 R_b<=640 WR<=2560 in 1 call!)
        constexpr int64_t kMoeChunkMax = 2560;
        const int64_t max_ec = kNumExperts + (kMoeChunkMax * kTopKExperts + 63) / 64 + 64;
        const int64_t sfa_R = ((R + 3) / 4) * 4;
        const int64_t sfa_WR = ((WR + 3) / 4) * 4;

        // Contiguous 1-DMA slab for per-sequence decode metadata (win_base_seq_d..row0_seq_d)
        {
            auto al16 = [](size_t n) -> size_t { return (n + 15ULL) & ~15ULL; };
            size_t off = 0;
            const size_t s0 = static_cast<size_t>(S) * sizeof(int64_t);
            const size_t s1 = static_cast<size_t>(S) * 8 * sizeof(int32_t);
            const size_t s2 = static_cast<size_t>(S) * sizeof(int32_t);
            const size_t s3 = static_cast<size_t>(S) * sizeof(int32_t);
            rs.dec_seq_off[0] = off; off += al16(s0);
            rs.dec_seq_off[1] = off; off += al16(s1);
            rs.dec_seq_off[2] = off; off += al16(s2);
            rs.dec_seq_off[3] = off; off += al16(s3);
            rs.dec_seq_total = off;
            if (!rs.dec_seq_slab_d.alloc(r, off, true)) return "dec_seq_slab_d alloc failed";
            rs.win_base_seq_d.view_of(rs.dec_seq_slab_d, rs.dec_seq_off[0], s0);
            rs.win_pages_seq_d.view_of(rs.dec_seq_slab_d, rs.dec_seq_off[1], s1);
            rs.ring_slot_seq_d.view_of(rs.dec_seq_slab_d, rs.dec_seq_off[2], s2);
            rs.row0_seq_d.view_of(rs.dec_seq_slab_d, rs.dec_seq_off[3], s3);
        }

        bool ok =
            rs.token_ids_d.alloc(r, R * sizeof(int32_t)) &&
            rs.pos_d.alloc(r, R * sizeof(int64_t)) &&
            rs.valid_d.alloc(r, R * sizeof(uint8_t)) &&
            rs.seq_of_row_d.alloc(r, R * sizeof(int32_t)) &&
            rs.qsl_d.alloc(r, (S + 1) * sizeof(int32_t)) &&
            rs.bt_d.alloc(r, S * kMaxBtCols * sizeof(int32_t), true) &&
            rs.bt_row_d.alloc(r, R * kMaxBtCols * sizeof(int32_t), true) &&
            rs.comp_slot_cr1_d.alloc(r, R * sizeof(int64_t)) &&
            rs.comp_slot_cr2_d.alloc(r, R * sizeof(int64_t)) &&
            rs.ring_slot_d.alloc(r, R * sizeof(int64_t)) &&
            rs.comp_len_cr1_d.alloc(r, R * sizeof(int32_t)) &&
            rs.comp_len_cr2_d.alloc(r, R * sizeof(int32_t)) &&
            rs.win_slot_map_d.alloc(r, R * sizeof(int64_t)) &&
            rs.win_indices_d.alloc(r, R * 128 * sizeof(int32_t)) &&
            rs.win_len_d.alloc(r, R * sizeof(int32_t)) &&
            rs.pin_dec.alloc(8ULL << 20) &&
            rs.pin_hsd.alloc(2ULL << 20) &&
            rs.pin_hsd_out.alloc(128ULL << 10) &&
            rs.rs_a.alloc(r, R * kHcMult * kHidden * 2) &&
            rs.rs_b.alloc(r, R * kHcMult * kHidden * 2) &&
            rs.post_a.alloc(r, R * 4 * sizeof(float)) &&
            rs.post_b.alloc(r, R * 4 * sizeof(float)) &&
            rs.comb_a.alloc(r, R * 16 * sizeof(float)) &&
            rs.comb_b.alloc(r, R * 16 * sizeof(float)) &&
            rs.pre_a.alloc(r, R * 4 * sizeof(float)) &&
            rs.pre_b.alloc(r, R * 4 * sizeof(float)) &&
            rs.zero_y.alloc(r, R * kHidden * 2, true) &&
            rs.zero_post.alloc(r, R * 4 * sizeof(float), true) &&
            rs.eye_comb.alloc(r, R * 16 * sizeof(float), true) &&
            rs.mhc_scratch.alloc(r, R * 4000 * sizeof(float)) &&
            rs.ptok_d.alloc(r, R * sizeof(int32_t), true) &&
            rs.x_buf.alloc(r, R * kHidden * 2) &&
            rs.y_buf.alloc(r, R * kHidden * 2) &&
            rs.qkv_a.alloc(r, R * (kQLora + kKvLora) * 2) &&
            rs.q_normed.alloc(r, R * kQLora * 2) &&
            rs.kv_normed.alloc(r, R * kKvLora * 2) &&
            rs.q_buf.alloc(r, R * kNumHeads * kHeadDim * 2) &&
            rs.o_buf.alloc(r, R * kNumHeads * kHeadDim * 2) &&
            rs.o_a_buf.alloc(r, R * kOGroups * kOLora * 2) &&
            rs.dg_act_fp8.alloc(r, static_cast<size_t>(R) * kNumHeads * kHeadDim) &&
            rs.dg_sfa.alloc(r, static_cast<size_t>(sfa_R) * 256 * sizeof(float)) &&
            rs.dg_sh_act_fp8.alloc(r, static_cast<size_t>(WR) * kHidden) &&
            rs.dg_sh_sfa.alloc(r, static_cast<size_t>(sfa_WR) * 40 * sizeof(float)) &&
            rs.sh_h_pad.alloc(r, static_cast<size_t>(WR) * 640 * 2) &&
            rs.comp_score_f32.alloc(r, R * 1024 * sizeof(float)) &&
            rs.comp_latent.alloc(r, R * 512 * 2) &&
            rs.idx_k_pre.alloc(r, R * 128 * 2) &&
            rs.idx_w_bf16.alloc(r, R * 32 * 2) &&
            rs.idx_q_bf16.alloc(r, R * 4096 * 2) &&
            rs.idx_q_fp8.alloc(r, R * 32 * 128) &&
            rs.idx_w_out.alloc(r, R * 32 * sizeof(float)) &&
            rs.idx_logits_f32.alloc(r, 64ULL << 20) &&
            rs.idx_bmax_f32.alloc(r, 128ULL * 32768 * sizeof(float)) &&
            rs.idx_local_topk.alloc(r, R * 512 * sizeof(int32_t)) &&
            rs.idx_slow_cnt.alloc(r, 4 * sizeof(int32_t), true) &&
            rs.idx_cand_l20.alloc(r, R * 2048 * sizeof(int32_t)) &&
            rs.idx_nb_lens.alloc(r, R * sizeof(int32_t)) &&
            rs.idx_ublk.alloc(r, 128ULL * 2048 * sizeof(int32_t)) &&
            rs.idx_uslot.alloc(r, 128ULL * 2048 * sizeof(int32_t)) &&
            rs.idx_nunion.alloc(r, 128ULL * sizeof(int32_t)) &&
            rs.idx_cblk.alloc(r, 128ULL * 2048 * sizeof(int32_t)) &&
            rs.idx_clen.alloc(r, 128ULL * sizeof(int32_t)) &&
            rs.fmla_indices.alloc(r, R * 512 * sizeof(int32_t)) &&
            rs.fmla_topk_len.alloc(r, R * sizeof(int32_t)) &&
            rs.fmla_lse.alloc(r, R * kNumHeads * sizeof(float)) &&
            rs.fmla_max_logits.alloc(r, R * kNumHeads * sizeof(float)) &&
            rs.fmla_sched_meta[0].alloc(r, 132 * FPR_FMLA_SCHED_META_INTS * sizeof(int32_t)) &&
            rs.fmla_sched_meta[1].alloc(r, 132 * FPR_FMLA_SCHED_META_INTS * sizeof(int32_t)) &&
            rs.fmla_sched_meta[2].alloc(r, 132 * FPR_FMLA_SCHED_META_INTS * sizeof(int32_t)) &&
            rs.fmla_num_splits[0].alloc(r, (R + 1) * sizeof(int32_t)) &&
            rs.fmla_num_splits[1].alloc(r, (R + 1) * sizeof(int32_t)) &&
            rs.fmla_num_splits[2].alloc(r, (R + 1) * sizeof(int32_t)) &&
            rs.fmla_lse_accum.alloc(r, (R + 132) * kNumHeads * sizeof(float)) &&
            rs.fmla_o_accum.alloc(r, (R + 132) * kNumHeads * kHeadDim * sizeof(float)) &&
            rs.pf_kv.alloc(r, static_cast<size_t>(RankState::kPfMaxKvRows) * 512 * 2) &&
            rs.pf_indices.alloc(r, R * 640 * sizeof(int32_t)) &&
            rs.pf_clen.alloc(r, R * sizeof(int32_t)) &&
            rs.pf_seq_lens_d.alloc(r, 4 * sizeof(int32_t)) &&
            rs.pf_wbt_d.alloc(r, 512 * sizeof(int32_t)) &&
            rs.tail_idx_d.alloc(r, R * sizeof(int32_t)) &&
            rs.tail_scratch.alloc(r, std::max<size_t>(static_cast<size_t>(R) * 2048 * sizeof(int32_t),
                                                      static_cast<size_t>(R) * kMaxBtCols * sizeof(int32_t))) &&
            rs.gate_logits.alloc(r, R * kNumExperts * sizeof(float)) &&
            rs.moe_ids_d.alloc(r, R * kTopKExperts * sizeof(int32_t)) &&
            rs.moe_wts_d.alloc(r, R * kTopKExperts * sizeof(float)) &&
            rs.route_row.alloc(r, R * 64) &&
            rs.route_row_vl.alloc(r, R * 64) &&
            rs.ag_x.alloc(r, WR * kHidden * 2) &&
            rs.ag_route.alloc(r, WR * 64) &&
            rs.ag_flag.alloc(r, 64, true) &&
            rs.ag_epoch.alloc(r, 64, true) &&
            rs.rs_recv.alloc(r, W * R * kHidden * 2) &&
            rs.rs_flag.alloc(r, 64, true) &&
            rs.rs_epoch.alloc(r, 64, true) &&
            rs.ag_c1_flag.alloc(r, 64, true) &&
            rs.ag_c1_epoch.alloc(r, 64, true) &&
            rs.ag_c1_flag_d24.alloc(r, 64, true) &&
            rs.ag_c1_epoch_d24.alloc(r, 64, true) &&
            rs.ag_c1_ticket.alloc(r, (kNumLayers + 2 * kDSparkBlocks) * sizeof(uint32_t), true) &&
            rs.agf_flag.alloc(r, 64, true) &&
            rs.rt_flag.alloc(r, 64, true) &&
            rs.rt_epoch.alloc(r, 64, true) &&
            rs.agf_flag_lo.alloc(r, 64, true) &&
            rs.rt_flag_lo.alloc(r, 64, true) &&
            rs.rt_epoch_lo.alloc(r, 64, true) &&
            rs.agf_flag_mid.alloc(r, 64, true) &&
            rs.rt_flag_mid.alloc(r, 64, true) &&
            rs.rt_epoch_mid.alloc(r, 64, true) &&
            rs.rs_c1_recv.alloc(r, W * 640ULL * kHidden * 2) &&
            rs.rs_c1_flag.alloc(r, 64, true) &&
            rs.rs_c1_epoch.alloc(r, 64, true) &&
            rs.rs_lamport.alloc(r, 2ULL * W * 640ULL * kHidden * 2) &&
            rs.rs_ltick.alloc(r, 396 * sizeof(uint32_t), true) &&
            rs.w8_ws.alloc(r, 4259840ULL * sizeof(float)) &&
            rs.sh_gu.alloc(r, WR * (2 * kSharedInterLocal) * 2) &&
            rs.sh_h.alloc(r, WR * kSharedInterLocal * 2) &&
            rs.sh_out.alloc(r, WR * kHidden * 2) &&
            rs.moe_ecs.alloc(r, max_ec * 800) &&
            rs.moe_t1.alloc(r, max_ec * 9 * 24) &&
            rs.moe_t2.alloc(r, max_ec * 40 * 24) &&
            rs.moe_counts.alloc(r, 16 * sizeof(int32_t), true) &&
            rs.moe_slotmap.alloc(r, kMoeChunkMax * kTopKExperts * sizeof(int32_t)) &&
            rs.moe_img.alloc(r, max_ec * 64 * 5120 * 2) &&
            rs.moe_himg.alloc(r, max_ec * 64 * 1152) &&
            rs.moe_yout.alloc(r, max_ec * 64 * kHidden * 2) &&
            rs.moe_ctr.alloc(r, 16 * sizeof(int32_t), true) &&
            rs.moe_ptok.alloc(r, kMoeChunkMax * sizeof(int32_t), true) &&
            rs.moe_inv.alloc(r, kMoeChunkMax * sizeof(float), true) &&
            rs.moe_part.alloc(r, WR * kHidden * 2) &&
            (!kernels.moe_prefill_ws_bytes ||
             rs.mpf_ws.alloc(r, static_cast<size_t>(kernels.moe_prefill_ws_bytes(WR, kHidden, kNumExperts, kSharedInterLocal, kTopKExperts)))) &&
            rs.eg_hash_out.alloc(r, R * 2 * 24 * sizeof(int32_t)) &&
            rs.eg_keep.alloc(r, R) &&
            rs.eg_err.alloc(r, 3 * sizeof(int32_t), true) &&
            rs.eg_rows.alloc(r, R * 24 * 256 * 2) &&
            rs.eg_kv.alloc(r, R * 25600 * 2) &&
            rs.eg_ring.alloc(r, S * 32 * 2 * sizeof(int32_t), true) &&
            rs.eg_meta_d.alloc(r, (2 + std::max<int64_t>(640, S) * 7) * sizeof(int32_t), true) &&
            rs.sample_rows_d.alloc(r, S * sizeof(int32_t)) &&
            rs.h_sample.alloc(r, S * kHidden * 2) &&
            rs.logits_f32.alloc(r, S * kVocabShard * sizeof(float)) &&
            rs.bitmask_d.alloc(r, S * ((kVocabSize + 31) / 32) * sizeof(int32_t)) &&
            rs.argmax_id_d.alloc(r, S * sizeof(int32_t)) &&
            rs.argmax_val_d.alloc(r, S * sizeof(float));

        if (ok && cfg.spec_k > 0) {
            constexpr int64_t Smax = kHsdMaxSPerRank;
            constexpr int64_t Tmax = 4 * Smax;
            constexpr int64_t Dmax = kHsdMaxSeqsPerRank;
            constexpr int64_t Nmax = 4 * Dmax;
            constexpr int64_t Rdmax = kHsdMaxRdPerRank;
            constexpr int64_t MR = kHsdMaxMr;
            constexpr int64_t BM_W = (kVocabSize + 31) / 32;
            // Single contiguous 1-DMA device slab backing ALL 20 HSD metadata tables (cuts 20 cudaMemcpyAsync -> 1!)
            {
                auto al16 = [](size_t n) -> size_t { return (n + 15ULL) & ~15ULL; };
                auto& sl = rs.hsd_slab;
                size_t off = 0;
                auto add_f = [&](size_t& dst_off, size_t nbytes) -> size_t {
                    dst_off = off; off += al16(nbytes); return nbytes;
                };
                const size_t b_cs    = add_f(sl.cs,        static_cast<size_t>(Nmax) * sizeof(int32_t));
                const size_t b_ce    = add_f(sl.ce,        static_cast<size_t>(Nmax) * sizeof(int32_t));
                const size_t b_ri    = add_f(sl.req_idx,   static_cast<size_t>(Nmax) * sizeof(int32_t));
                const size_t b_rr    = add_f(sl.row_req,   static_cast<size_t>(Tmax) * sizeof(int32_t));
                const size_t b_rl    = add_f(sl.row_local, static_cast<size_t>(Tmax) * sizeof(int32_t));
                const size_t b_pos   = add_f(sl.pos,       static_cast<size_t>(Tmax) * sizeof(int64_t));
                const size_t b_ts    = add_f(sl.tok_slot,  static_cast<size_t>(Tmax) * sizeof(int64_t));
                const size_t b_tj    = add_f(sl.tok_j,     static_cast<size_t>(Tmax) * sizeof(int64_t));
                const size_t b_gd    = add_f(sl.g_dslot,   static_cast<size_t>(Nmax) * sizeof(int64_t));
                const size_t b_gp    = add_f(sl.g_p0,      static_cast<size_t>(Nmax) * sizeof(int64_t));
                const size_t b_wb    = add_f(sl.wbase,     static_cast<size_t>(Dmax) * sizeof(int64_t));
                const size_t b_wp    = add_f(sl.wpages,    static_cast<size_t>(Dmax) * kHsdNbw * sizeof(int64_t));
                const size_t b_rs    = add_f(sl.rstart,    static_cast<size_t>(Dmax) * sizeof(int64_t));
                const size_t b_ls    = add_f(sl.lslot,     static_cast<size_t>(Dmax) * sizeof(int64_t));
                const size_t b_sd    = add_f(sl.seq_of_d,  static_cast<size_t>(Dmax) * sizeof(int64_t));
                const size_t b_tmp   = add_f(sl.temp,      static_cast<size_t>(MR) * sizeof(float));
                const size_t b_seed  = add_f(sl.seeds,     static_cast<size_t>(MR) * sizeof(int64_t));
                const size_t b_val   = add_f(sl.valid,     static_cast<size_t>(std::max<int64_t>(640, Rdmax)));
                const size_t b_tpg   = add_f(sl.tpos_g,    640ULL * sizeof(int64_t));
                const size_t b_tsg   = add_f(sl.tslot_g,   640ULL * sizeof(int64_t));
                sl.total = off;
                ok = ok && rs.hsd_meta_slab_d.alloc(r, off, true);
                if (ok) {
                    rs.hsd_tb_cs.view_of(rs.hsd_meta_slab_d, sl.cs, b_cs);
                    rs.hsd_tb_ce.view_of(rs.hsd_meta_slab_d, sl.ce, b_ce);
                    rs.hsd_tb_req_idx.view_of(rs.hsd_meta_slab_d, sl.req_idx, b_ri);
                    rs.hsd_tb_row_req.view_of(rs.hsd_meta_slab_d, sl.row_req, b_rr);
                    rs.hsd_tb_row_local.view_of(rs.hsd_meta_slab_d, sl.row_local, b_rl);
                    rs.hsd_tb_pos.view_of(rs.hsd_meta_slab_d, sl.pos, b_pos);
                    rs.hsd_tb_tok_slot.view_of(rs.hsd_meta_slab_d, sl.tok_slot, b_ts);
                    rs.hsd_tb_tok_j.view_of(rs.hsd_meta_slab_d, sl.tok_j, b_tj);
                    rs.hsd_tb_g_dslot.view_of(rs.hsd_meta_slab_d, sl.g_dslot, b_gd);
                    rs.hsd_tb_g_p0.view_of(rs.hsd_meta_slab_d, sl.g_p0, b_gp);
                    rs.hsd_tb_wbase.view_of(rs.hsd_meta_slab_d, sl.wbase, b_wb);
                    rs.hsd_tb_wpages.view_of(rs.hsd_meta_slab_d, sl.wpages, b_wp);
                    rs.hsd_tb_rstart.view_of(rs.hsd_meta_slab_d, sl.rstart, b_rs);
                    rs.hsd_tb_lslot.view_of(rs.hsd_meta_slab_d, sl.lslot, b_ls);
                    rs.hsd_tb_seq_of_d.view_of(rs.hsd_meta_slab_d, sl.seq_of_d, b_sd);
                    rs.hsd_temp.view_of(rs.hsd_meta_slab_d, sl.temp, b_tmp);
                    rs.hsd_seeds.view_of(rs.hsd_meta_slab_d, sl.seeds, b_seed);
                    rs.hsd_valid_d.view_of(rs.hsd_meta_slab_d, sl.valid, b_val);
                    rs.hsd_tb_tpos_g.view_of(rs.hsd_meta_slab_d, sl.tpos_g, b_tpg);
                    rs.hsd_tb_tslot_g.view_of(rs.hsd_meta_slab_d, sl.tslot_g, b_tsg);
                }
            }
            ok = ok &&
                rs.dspark_aux.alloc(r, R * 3 * kHidden * 2) &&
                rs.hsd_by_slot.alloc(r, MR * 8 * sizeof(int64_t), true) &&
                rs.hsd_cache_bf16.alloc(r, MR * kMaxSpecK * kVocabShard * 2, true) &&
                rs.hsd_vp_logit.alloc(r, (MR + 1) * kMaxSpecK * sizeof(float), true) &&
                rs.hsd_vp_lse.alloc(r, (MR + 1) * kMaxSpecK * sizeof(float), true) &&
                rs.hsd_h_own.alloc(r, Smax * kHidden * 2, true) &&
                rs.hsd_h_all.alloc(r, Tmax * kHidden * 2, true) &&
                rs.hsd_v_logits.alloc(r, Tmax * kVocabShard * 2, true) &&
                rs.hsd_stats.alloc(r, Tmax * 4 * sizeof(float)) &&
                rs.hsd_g1.alloc(r, 4 * Tmax * 4 * sizeof(float)) &&
                rs.hsd_resid.alloc(r, Tmax * 4 * sizeof(float)) &&
                rs.hsd_g2.alloc(r, 4 * Tmax * 4 * sizeof(float)) &&
                rs.hsd_out3.alloc(r, Nmax * 4 * sizeof(float)) &&
                rs.hsd_g3.alloc(r, 4 * Nmax * 4 * sizeof(float)) &&
                rs.hsd_sampled.alloc(r, Nmax * 8 * sizeof(int64_t)) &&
                rs.hsd_num_sampled.alloc(r, Nmax * sizeof(int32_t)) &&
                rs.hsd_tau.alloc(r, Nmax * sizeof(int32_t)) &&
                rs.hsd_last.alloc(r, Nmax * sizeof(int64_t)) &&
                rs.hsd_draft_sampled.alloc(r, Tmax * sizeof(int64_t)) &&
                rs.hsd_ctx_pos.alloc(r, R * sizeof(int64_t)) &&
                rs.hsd_ctx_slot.alloc(r, R * sizeof(int64_t)) &&
                rs.hsd_mx_raw.alloc(r, R * kHidden * 2) &&
                rs.hsd_main_x.alloc(r, R * kHidden * 2) &&
                rs.hsd_kvc.alloc(r, R * kDSparkBlocks * kKvLora * 2) &&
                rs.hsd_kv_ctx.alloc(r, R * kDSparkBlocks * kKvLora * 2) &&
                rs.hsd_dmi.alloc(r, Nmax * 8 * sizeof(int32_t)) &&
                rs.hsd_dmp.alloc(r, Nmax * 8 * sizeof(int64_t)) &&
                rs.hsd_anc.alloc(r, Nmax * sizeof(int64_t)) &&
                rs.hsd_gns.alloc(r, Nmax * sizeof(int64_t)) &&
                rs.hsd_q_pos.alloc(r, Rdmax * sizeof(int64_t)) &&
                rs.hsd_q_slot.alloc(r, Rdmax * sizeof(int64_t)) &&
                rs.hsd_idx.alloc(r, Rdmax * kHsdIdxW * sizeof(int32_t)) &&
                rs.hsd_lens.alloc(r, (kMaxSpecK + 1) * Rdmax * sizeof(int32_t)) &&
                rs.hsd_X0.alloc(r, Rdmax * kHcMult * kHidden * 2) &&
                rs.hsd_hd_own.alloc(r, Rdmax * kHidden * 2) &&
                rs.hsd_hd_all.alloc(r, 4 * Rdmax * kHidden * 2) &&
                rs.hsd_d_logits.alloc(r, 4 * Rdmax * kVocabShard * 2) &&
                rs.hsd_noise.alloc(r, kMaxSpecK * Nmax * kVocabShard * sizeof(float), true) &&
                rs.hsd_markov_emb[0].alloc(r, Nmax * kMarkovRank * 2) &&
                rs.hsd_markov_emb[1].alloc(r, Nmax * kMarkovRank * 2) &&
                rs.hsd_markov_bias.alloc(r, Nmax * kVocabShard * 2) &&
                rs.hsd_d_out.alloc(r, Nmax * 8 * sizeof(float)) &&
                rs.hsd_draft_toks.alloc(r, Nmax * 8 * sizeof(int64_t)) &&
                rs.hsd_next_ids.alloc(r, kHsdMaxSlotsP1 * 8 * sizeof(int64_t), true) &&
                rs.hsd_num_emitted.alloc(r, kHsdMaxSlotsP1 * sizeof(int32_t), true) &&
                rs.hsd_ag_flag.alloc(r, 64, true) &&
                rs.hsd_ag_epoch.alloc(r, 64, true) &&
                rs.hsd_d_sched_meta.alloc(r, 132 * FPR_FMLA_SCHED_META_INTS * sizeof(int32_t)) &&
                rs.hsd_d_num_splits.alloc(r, (Rdmax + 1) * sizeof(int32_t)) &&
                rs.hsd_tb_tpos.alloc(r, R * sizeof(int64_t)) &&
                rs.hsd_tb_tslot.alloc(r, R * sizeof(int64_t)) &&
                rs.hsd_tb_bm.alloc(r, Tmax * BM_W * sizeof(int32_t)) &&
                rs.c1v_part.alloc(r, 8 * 132 * 4 * sizeof(float), true) &&
                rs.c1v_bar.alloc(r, sizeof(uint64_t), true) &&
                rs.c1v_xloc.alloc(r, 2 * 3 * 8 * 4 * 8 * sizeof(float));
            if (ok) {
                cudaMemsetAsync(rs.c1v_xloc.ptr, 0xFF, rs.c1v_xloc.bytes, rs.stream);
            }
            for (int c = 0; c < kMaxSpecK && ok; ++c) {
                ok = ok && rs.hsd_d_gath[c].alloc(r, 4 * Nmax * 8 * sizeof(float));
            }
        }

        ok = ok &&
            rs.head_fp8.alloc(r, static_cast<size_t>(kVocabShard) * kHidden) &&
            rs.head_scale.alloc(r, static_cast<size_t>(kVocabShard) * sizeof(float)) &&
            rs.hsd_h_fp8.alloc(r, static_cast<size_t>(std::max<int64_t>(4 * kHsdMaxSPerRank, 4 * kHsdMaxRdPerRank)) * kHidden) &&
            rs.hsd_h_scale.alloc(r, static_cast<size_t>(std::max<int64_t>(4 * kHsdMaxSPerRank, 4 * kHsdMaxRdPerRank)) * sizeof(float)) &&
            rs.idx_pf4_gstart2.alloc(r, 1025 * sizeof(int32_t)) &&
            rs.idx_pf4_gstart4.alloc(r, 1025 * sizeof(int32_t));
        if (!ok) return "workspace cudaMalloc failed";
        // Pre-quantize LM head weights [32320, 5120] BF16 -> FP8 E4M3 + FP32 row scales ONCE at load time!
        {
            FprCommC1QuantRowsArgs qa{call, rs.head.ptr, rs.head_fp8.ptr, static_cast<float*>(rs.head_scale.ptr), kVocabShard, kHidden};
            kernels.comm_c1_quant_rows(&qa);
        }
        // Upload static idx2f_pf4 group start tables (gsz=2 for k=7 decode, gsz=4 for S=1 prefill)
        {
            std::vector<int32_t> gs2(1025), gs4(1025);
            for (int i = 0; i <= 1024; ++i) { gs2[i] = 2 * i; gs4[i] = 4 * i; }
            cudaMemcpyAsync(rs.idx_pf4_gstart2.ptr, gs2.data(), gs2.size() * sizeof(int32_t), cudaMemcpyHostToDevice, rs.stream);
            cudaMemcpyAsync(rs.idx_pf4_gstart4.ptr, gs4.data(), gs4.size() * sizeof(int32_t), cudaMemcpyHostToDevice, rs.stream);
        }
        // Initialize Lamport RS buffer to -0.0 bf16 (0x8000) sentinel!
        launch_fill_u16(rs.stream, rs.rs_lamport.ptr, rs.rs_lamport.bytes / 2, 0x8000u);
        if (cfg.spec_k > 0) {
            cudaMemsetAsync(rs.hsd_idx.ptr, 0xFF, rs.hsd_idx.bytes, rs.stream);
            std::vector<int32_t> init_lens((kMaxSpecK + 1) * kHsdMaxRdPerRank, 128);
            for (int kk = 1; kk <= kMaxSpecK; ++kk) {
                std::fill_n(init_lens.data() + static_cast<size_t>(kk) * kHsdMaxRdPerRank,
                            kHsdMaxRdPerRank, 128 + kk);
            }
            cudaMemcpyAsync(rs.hsd_lens.ptr, init_lens.data(), init_lens.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice, rs.stream);
        }
        // Initialize constant identity comb matrix [R, 4, 4] for Engram identity-mode boundary
        launch_mhc_init_mix(rs.stream, static_cast<float*>(rs.zero_post.ptr),
                            static_cast<float*>(rs.eye_comb.ptr),
                            static_cast<float*>(rs.pre_a.ptr), static_cast<int32_t>(R));
        cudaStreamSynchronize(rs.stream);
        return "";
    }

    // Encode any newly admitted multimodal images on GPU 0 via VisionTower (cached by mm_hash)
    void prepare_vision_for_req(ActiveReqState& st) {
        if (st.vision_encoded || st.images.empty() || !vision) return;
        for (const auto& img : st.images) {
            std::lock_guard<std::mutex> lk(vision_mu);
            if (vision_cache.count(img.mm_hash)) continue;
            DevBuf emb;
            const int n_tok = VisionTower::num_output_tokens(static_cast<int>(img.vit_h), static_cast<int>(img.vit_w));
            if (emb.alloc(0, static_cast<size_t>(n_tok) * kHidden * 2)) {
                cudaSetDevice(0);
                vision->encode_one(img.patches_bf16.data(), /*patches_on_device=*/false,
                                   static_cast<int>(img.vit_h), static_cast<int>(img.vit_w),
                                   emb.ptr, ranks[0]->stream);
                cudaStreamSynchronize(ranks[0]->stream);
                vision_cache.emplace(img.mm_hash, std::move(emb));
            }
        }
        st.vision_encoded = true;
    }

    fpr::Status run_step(const fpr::StepInput& in, std::vector<fpr::StepResult>* out) {
        const int W = cfg.world_size;
        out->clear();
        out->resize(W);
        for (int r = 0; r < W; ++r) {
            (*out)[r].rank = r;
            (*out)[r].step = in.step;
        }

        // 1. Update request lifecycle state (admissions, drops, multimodal payloads)
        for (const auto& nr : in.new_reqs) {
            ActiveReqState st;
            st.sampling = nr.sampling;
            if (nr.sampling.seed >= 0) {
                st.rng_seed = nr.sampling.seed;
            } else {
                uint64_t z = (auto_seed_seq.fetch_add(1, std::memory_order_relaxed) + 1ULL) * 0x9e3779b97f4a7c15ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= (z >> 31);
                st.rng_seed = static_cast<int64_t>(z & 0x7fffffffffffffffULL);
            }
            st.history = nr.prompt;
            if (!free_ring_slots.empty()) {
                st.ring_slot = free_ring_slots.back();
                free_ring_slots.pop_back();
            }
            if (mm_store) {
                mm_store->take_request_images(nr.rid, &st.images);
                if (!cfg.dry_run_cpu) prepare_vision_for_req(st);
            }
            reqs[nr.rid] = std::move(st);
        }
        for (const auto& rid : in.finished) {
            auto it = reqs.find(rid);
            if (it != reqs.end()) {
                if (it->second.ring_slot >= 0) free_ring_slots.push_back(it->second.ring_slot);
                reqs.erase(it);
            }
            if (mm_store) mm_store->erase_request(rid);
        }
        for (const auto& rid : in.preempted) {
            auto it = reqs.find(rid);
            if (it != reqs.end()) {
                if (it->second.ring_slot >= 0) free_ring_slots.push_back(it->second.ring_slot);
                reqs.erase(it);
            }
        }

        if (in.total_rows == 0) {
            return fpr::Status::OK;
        }
        static thread_local std::chrono::steady_clock::time_point s_prev_dispatch_end{};
        static thread_local bool s_has_prev_dispatch = false;
        const auto t_dispatch_enter = std::chrono::steady_clock::now();
        const double gap_ms = s_has_prev_dispatch
            ? std::chrono::duration<double, std::milli>(t_dispatch_enter - s_prev_dispatch_end).count()
            : 0.0;

        // CPU dry-run mode: deterministic synthetic token emission for CI/end-to-end IPC testing
        if (cfg.dry_run_cpu) {
            for (int r = 0; r < W && r < static_cast<int>(in.batches.size()); ++r) {
                const auto& b = in.batches[r];
                for (size_t s = 0; s < b.sample_rows.size(); ++s) {
                    int32_t row = b.sample_rows[s];
                    fpr::Rid rid;
                    for (const auto& se : b.seqs) {
                        if (row >= se.row0 && row < se.row0 + se.n_rows) { rid = se.rid; break; }
                    }
                    if (rid.empty()) continue;
                    int32_t tok = static_cast<int32_t>((in.step + 42) % vocab);
                    (*out)[r].accepted.emplace_back(rid, 1);
                    (*out)[r].tokens.emplace_back(rid, std::vector<int32_t>{tok});
                }
            }
            return fpr::Status::OK;
        }

        // 2. Execute page copies if scheduled (across ranks over NVLink P2P: PAGED, WINDOW, and STATE pools!)
        bool did_copies = false;
        for (int dr = 0; dr < W && dr < static_cast<int>(in.batches.size()); ++dr) {
            for (const auto& cp : in.batches[dr].copies) {
                const int sr = cp.src_rank;
                if (sr < 0 || sr >= W || dr < 0 || dr >= W) continue;
                cudaSetDevice(dr);
                if (cp.pool == fpr::POOL_PAGED) {
                    for (int p = 0; p < 4; ++p) {
                        const size_t cb = comp_page_bytes_of_pool(p);
                        void* dst_c = static_cast<uint8_t*>(ranks[dr]->comp_pools[p].ptr) +
                                      static_cast<size_t>(cp.dst_page) * cb;
                        const void* src_c = static_cast<const uint8_t*>(ranks[sr]->comp_pools[p].ptr) +
                                            static_cast<size_t>(cp.src_page) * cb;
                        cudaMemcpyAsync(dst_c, src_c, cb, cudaMemcpyDeviceToDevice, ranks[dr]->stream);

                        const size_t ib = idx_page_bytes_of_pool(p);
                        void* dst_i = static_cast<uint8_t*>(ranks[dr]->idx_pools[p].ptr) +
                                      static_cast<size_t>(cp.dst_page) * ib;
                        const void* src_i = static_cast<const uint8_t*>(ranks[sr]->idx_pools[p].ptr) +
                                            static_cast<size_t>(cp.src_page) * ib;
                        cudaMemcpyAsync(dst_i, src_i, ib, cudaMemcpyDeviceToDevice, ranks[dr]->stream);
                    }
                } else if (cp.pool == fpr::POOL_WINDOW) {
                    for (int L = 0; L < kNumWinLayers; ++L) {
                        void* dst_w = static_cast<uint8_t*>(ranks[dr]->win_pools[L].ptr) +
                                      static_cast<size_t>(cp.dst_page) * kWinLayerPageBytes;
                        const void* src_w = static_cast<const uint8_t*>(ranks[sr]->win_pools[L].ptr) +
                                            static_cast<size_t>(cp.src_page) * kWinLayerPageBytes;
                        cudaMemcpyAsync(dst_w, src_w, kWinLayerPageBytes, cudaMemcpyDeviceToDevice, ranks[dr]->stream);
                    }
                } else if (cp.pool == fpr::POOL_STATE) {
                    const size_t sb = 8ULL * 1024 * sizeof(float);
                    for (int p = 0; p < 3; ++p) {
                        void* dst_s = static_cast<uint8_t*>(ranks[dr]->comp_rings[p].ptr) +
                                      static_cast<size_t>(cp.dst_page) * sb;
                        const void* src_s = static_cast<const uint8_t*>(ranks[sr]->comp_rings[p].ptr) +
                                            static_cast<size_t>(cp.src_page) * sb;
                        cudaMemcpyAsync(dst_s, src_s, sb, cudaMemcpyDeviceToDevice, ranks[dr]->stream);
                    }
                }
                did_copies = true;
            }
        }
        if (did_copies) {
            for (int r = 0; r < W; ++r) {
                cudaSetDevice(r);
                cudaStreamSynchronize(ranks[r]->stream);
            }
        }

        // 3. Build compact variable-length row layout (zero padding!), tail compaction plan, and CP exchange plan
        StepExecCtx& ctx = step_ctx_;
        ctx.in = &in;
        ctx.T_total = 0;
        ctx.T_total_tail = 0;
        ctx.need_tail_compact = false;
        ctx.use_decode_graph = false;
        ctx.async_decode_hsd = false;
        ctx.prof_step = false;
        ctx.graph_R = 0;
        ctx.graph_rows_per_seq = 1;
        ctx.graph_ctx = 0;
        ctx.graph_ld_bt = 16;
        ctx.c1_owner = -1;
        ctx.cp.active = false;
        for (int r = 0; r < W; ++r) {
            ctx.cp.x1a_sends[r].clear();
            ctx.cp.x1a_wait_from[r].clear();
            ctx.cp.x2_sends[r].clear();
            ctx.cp.x2_wait_from[r].clear();
        }
        ctx.hsd.active = false;
        ctx.hsd.has_bm = false;
        for (int r = 0; r < W; ++r) {
            ctx.hsd.sample_src_rows[r].clear();
            ctx.hsd.n_s[r] = 0;
            ctx.hsd.n_t[r] = 0;
        }
        ctx.all_samples = nullptr;
        ctx.gram_by_rid = nullptr;
        for (int r = 0; r < W; ++r) {
            const int32_t nr = (r < static_cast<int>(in.batches.size()))
                                   ? std::min<int32_t>(cfg.max_rows_per_rank, static_cast<int32_t>(in.batches[r].n_rows))
                                   : 0;
            const int32_t nt = (r < static_cast<int>(in.batches.size()))
                                   ? std::min<int32_t>(nr, static_cast<int32_t>(in.batches[r].tail_rows.size()))
                                   : 0;
            ctx.row_off[r] = ctx.T_total;
            ctx.n_real[r] = nr;
            ctx.T_total += nr;
            ctx.tail_off[r] = ctx.T_total_tail;
            ctx.n_tail[r] = nt;
            ctx.T_total_tail += nt;
            if (nt != nr) {
                ctx.need_tail_compact = true;
            } else if (nt > 0 && r < static_cast<int>(in.batches.size())) {
                const auto& tr = in.batches[r].tail_rows;
                for (int32_t i = 0; i < nt; ++i) {
                    if (tr[i] != i) { ctx.need_tail_compact = true; break; }
                }
            }
            ctx.ag_x_ptrs[r] = ranks[r]->ag_x.ptr;
            ctx.ag_rt_ptrs[r] = ranks[r]->ag_route.ptr;
            ctx.ag_fl_ptrs[r] = static_cast<uint32_t*>(ranks[r]->ag_flag.ptr);
            ctx.rs_recv_ptrs[r] = ranks[r]->rs_recv.ptr;
            ctx.rs_fl_ptrs[r] = static_cast<uint32_t*>(ranks[r]->rs_flag.ptr);
            ctx.ag_c1_fl_ptrs[r] = static_cast<uint32_t*>(ranks[r]->ag_c1_flag.ptr);
            ctx.ag_c1_fl_d24_ptrs[r] = static_cast<uint32_t*>(ranks[r]->ag_c1_flag_d24.ptr);
            ctx.agf_fl_ptrs[r] = static_cast<uint32_t*>(ranks[r]->agf_flag.ptr);
            ctx.rt_fl_ptrs[r] = static_cast<uint32_t*>(ranks[r]->rt_flag.ptr);
            ctx.agf_fl_lo_ptrs[r] = static_cast<uint32_t*>(ranks[r]->agf_flag_lo.ptr);
            ctx.rt_fl_lo_ptrs[r] = static_cast<uint32_t*>(ranks[r]->rt_flag_lo.ptr);
            ctx.agf_fl_mid_ptrs[r] = static_cast<uint32_t*>(ranks[r]->agf_flag_mid.ptr);
            ctx.rt_fl_mid_ptrs[r] = static_cast<uint32_t*>(ranks[r]->rt_flag_mid.ptr);
            ctx.rs_c1_recv_ptrs[r] = ranks[r]->rs_c1_recv.ptr;
            ctx.rs_c1_fl_ptrs[r] = static_cast<uint32_t*>(ranks[r]->rs_c1_flag.ptr);
            ctx.rs_lamport_ptrs[r] = ranks[r]->rs_lamport.ptr;
            ctx.rank_rc[r] = FPR_OK;
        }
        if (ctx.T_total == 0) {
            return fpr::Status::OK;
        }

        // Build CP NVLink P2P exchange plan if any sequence carries a CPRole
        {
            struct CpGrp {
                std::vector<std::tuple<int32_t, int64_t, int64_t>> subs;
                const fpr::SeqEntry* ent[4] = {};
            };
            std::unordered_map<int64_t, CpGrp> grps;
            for (int r = 0; r < W && r < static_cast<int>(in.batches.size()); ++r) {
                for (const auto& se : in.batches[r].seqs) {
                    if (!se.has_cp) continue;
                    auto& g = grps[se.cp.group];
                    if (g.subs.empty()) g.subs = se.cp.subs;
                    g.ent[r] = &se;
                }
            }
            auto push_unique = [](std::vector<int32_t>& v, int32_t x) {
                for (int32_t e : v) if (e == x) return;
                v.push_back(x);
            };
            for (const auto& kv : grps) {
                const auto& g = kv.second;
                if (g.subs.size() < 2) continue;
                ctx.cp.active = true;
                for (size_t i = 0; i < g.subs.size(); ++i) {
                    const int32_t rk = std::get<0>(g.subs[i]);
                    const int64_t st = std::get<1>(g.subs[i]);
                    const int64_t n = std::get<2>(g.subs[i]);
                    if (rk < 0 || rk >= W || !g.ent[rk] || !g.ent[rk]->block_table) continue;
                    const int64_t b0 = st / kPageTokens;
                    const int64_t b1 = (st + n + kPageTokens - 1) / kPageTokens;
                    for (size_t j = i + 1; j < g.subs.size(); ++j) {
                        const int32_t q = std::get<0>(g.subs[j]);
                        if (q < 0 || q >= W || !g.ent[q] || !g.ent[q]->block_table) continue;
                        const auto& bt_s = *g.ent[rk]->block_table;
                        const auto& bt_d = *g.ent[q]->block_table;
                        for (int64_t b = b0; b < b1; ++b) {
                            if (b >= 0 && b < static_cast<int64_t>(bt_s.size()) && b < static_cast<int64_t>(bt_d.size())) {
                                ctx.cp.x1a_sends[rk].push_back({q, bt_s[b], bt_d[b]});
                            }
                        }
                        push_unique(ctx.cp.x1a_wait_from[q], rk);
                    }
                    if (i + 1 < g.subs.size()) {
                        const int32_t q = std::get<0>(g.subs[i + 1]);
                        const int64_t next_st = std::get<1>(g.subs[i + 1]);
                        if (q >= 0 && q < W && g.ent[rk]->window_table && g.ent[q] && g.ent[q]->window_table) {
                            const int64_t hb0 = std::max<int64_t>(0, (next_st - 128) / kWinPageTokens);
                            const int64_t hb1 = next_st / kWinPageTokens;
                            for (int64_t hb = hb0; hb < hb1; ++hb) {
                                const int64_t sp = g.ent[rk]->window_table->get(hb, -1);
                                const int64_t dp = g.ent[q]->window_table->get(hb, -1);
                                if (sp >= 0 && dp >= 0) {
                                    ctx.cp.x2_sends[rk].push_back({q, sp, dp});
                                }
                            }
                            push_unique(ctx.cp.x2_wait_from[q], rk);
                        }
                    }
                }
            }
        }

        // Gather total sample requests across all 4 ranks (mapped through L21 tail compaction if active!)
        std::vector<SampleItem> all_samples;
        for (int r = 0; r < W && r < static_cast<int>(in.batches.size()); ++r) {
            const auto& b = in.batches[r];
            for (int32_t row : b.sample_rows) {
                fpr::Rid rid;
                for (const auto& se : b.seqs) {
                    if (row >= se.row0 && row < se.row0 + se.n_rows) { rid = se.rid; break; }
                }
                if (rid.empty()) continue;
                int32_t final_row = row;
                if (ctx.need_tail_compact) {
                    int32_t mapped = -1;
                    for (int32_t ti = 0; ti < static_cast<int32_t>(b.tail_rows.size()); ++ti) {
                        if (b.tail_rows[ti] == row) { mapped = ti; break; }
                    }
                    if (mapped < 0) continue;
                    final_row = mapped;
                }
                all_samples.push_back({r, final_row, rid});
            }
        }
        const int32_t n_total_samples = static_cast<int32_t>(all_samples.size());

        // Check eligibility for zero-overhead Bucketed CUDA Graph + w8a16/FP8 + comm_c1 + frow_rs decode path!
        {
            static const bool kEnableGraphs = []() {
                const char* e = std::getenv("FPR_PURE_GRAPHS");
                return !(e && e[0] == '0');
            }();
            const int32_t expected_rps = cfg.spec_k + 1;
            bool dec_ok = kEnableGraphs && !ctx.cp.active && !ctx.need_tail_compact;
            int32_t max_nr = 0;
            int32_t max_pos_all = 0;
            for (int r = 0; r < W && dec_ok; ++r) {
                max_nr = std::max(max_nr, ctx.n_real[r]);
                if (max_nr > 640) { dec_ok = false; break; }
                if (r < static_cast<int>(in.batches.size())) {
                    const auto& b = in.batches[r];
                    for (const auto& se : b.seqs) {
                        if (se.n_rows != expected_rps || se.has_cp || se.kind != "decode") {
                            dec_ok = false;
                            break;
                        }
                    }
                    for (int i = 0; i < ctx.n_real[r]; ++i) {
                        if (i < static_cast<int>(b.positions.size())) {
                            max_pos_all = std::max<int32_t>(max_pos_all, static_cast<int32_t>(b.positions[i]));
                        }
                        if (r < static_cast<int>(in.row_tokens.size()) && i < static_cast<int>(in.row_tokens[r].size())) {
                            int32_t t = in.row_tokens[r][i];
                            if (t >= kImageRouteLo && t <= kImageRouteHi) { dec_ok = false; break; }
                        }
                    }
                }
            }
            const int32_t max_clen = max_pos_all + 1;
            if (dec_ok && max_nr >= 1 && max_clen <= 131072) {
                static constexpr int32_t kRBuckets[] = {1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 512, 576, 640};
                int32_t Rb = 640;
                for (int32_t b : kRBuckets) {
                    if (b >= max_nr && (b % expected_rps == 0)) { Rb = b; break; }
                }
                int32_t ctx_b = 0;
                if (max_clen > 512) {
                    static constexpr int32_t kCtxBuckets[] = {4096, 8192, 10240, 12288, 16384, 24576, 32768, 65536, 131072};
                    ctx_b = 131072;
                    for (int32_t cb : kCtxBuckets) { if (cb >= max_clen) { ctx_b = cb; break; } }
                }
                ctx.use_decode_graph = true;
                ctx.graph_R = Rb;
                ctx.graph_rows_per_seq = expected_rps;
                ctx.graph_ctx = ctx_b;
                ctx.graph_ld_bt = (ctx_b == 0) ? 16 : std::min<int32_t>(kMaxBtCols, ctx_b / kPageTokens + 16);
                if (c1m_ready && Rb == 8 && expected_rps == 8 && max_clen <= c1m_detail::kC1Lmax) {
                    int n_act = 0, own = -1;
                    for (int rr = 0; rr < W; ++rr) {
                        if (ctx.n_real[rr] > 0) { ++n_act; own = rr; }
                    }
                    if (n_act == 1 && ctx.n_real[own] == 8) ctx.c1_owner = own;
                }
            }
        }

        static const int kProf = []() {
            const char* e = std::getenv("FPR_PURE_PROFILE");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const int kBrkGlobal = []() {
            const char* e = std::getenv("FPR_PURE_BREAKDOWN");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        ctx.prof_step = (kProf > 0 && (in.step <= 5 || (in.step % 20 == 0) || !ctx.use_decode_graph));
        // Zero-gap DECODE_GRAPH -> HSD_GRAPH pipelining: skip intermediate stream sync so CPU builds HSD plan
        // while GPUs run all 40 layers, and HSD queues directly behind DECODE_GRAPH on the same stream!
        ctx.async_decode_hsd = (ctx.use_decode_graph && cfg.spec_k > 0 && n_total_samples > 0 && kBrkGlobal == 0);
        const auto t_step0 = std::chrono::steady_clock::now();

        // 4. Dispatch 40-layer forward pass across persistent 4-GPU worker pool (zero thread spawn!)
        dispatch_pool_job(JobKind::FORWARD, &ctx);
        const auto t_fwd1 = std::chrono::steady_clock::now();
        for (int r = 0; r < W; ++r) {
            if (ctx.rank_rc[r] != FPR_OK) {
                std::fprintf(stderr, "[FprEnginePure] step %lld rank %d failed rc=%d\n",
                             (long long)in.step, r, ctx.rank_rc[r]);
                return fpr::Status::INTERNAL;
            }
        }

        // 5. DSpark Speculative Verification + 3-Layer Drafter + Markov Sampler (when spec_k > 0)
        //    OR standard TP4 LM Head + Sampling (when spec_k == 0)
        int64_t step_acc_sum = 0;
        int32_t step_acc_cnt = 0;
        if (cfg.spec_k > 0 && n_total_samples > 0) {
            const int32_t k = cfg.spec_k;
            HsdStepPlan& hp = ctx.hsd;
            hp.active = true;
            hp.k = k;

            std::unordered_map<fpr::Rid, const fpr::GrammarRows*> gram_by_rid;
            for (const auto& gr : in.grammar) gram_by_rid[gr.rid] = &gr;

            // Identify sampled sequences per rank + map original sample_rows -> compacted x_buf rows (0-alloc stack fast path!)
            struct DSeqSpan { int32_t seq_idx; int32_t s_start; int32_t s_cnt; };
            DSeqSpan dseqs_fast[4][kHsdMaxSeqsPerRank];
            int32_t dseqs_n[4] = {};
            int32_t dseqs_srows_buf[4][kHsdMaxSPerRank];
            int32_t dseqs_srows_top[4] = {};
            int32_t max_ns = 1, max_nd = 1;
            for (int r = 0; r < W && r < static_cast<int>(in.batches.size()); ++r) {
                const auto& b = in.batches[r];
                const int32_t nr_r = ctx.n_real[r];
                const bool fast_map = (!ctx.need_tail_compact && nr_r <= kHsdMaxSPerRank);
                int32_t orig_to_sidx_arr[kHsdMaxSPerRank];
                std::unordered_map<int32_t, int32_t> orig_to_final_slow, orig_to_sidx_slow;
                if (fast_map) {
                    std::memset(orig_to_sidx_arr, 0xFF, static_cast<size_t>(nr_r) * sizeof(int32_t));
                    for (int32_t si = 0; si < static_cast<int32_t>(b.sample_rows.size()); ++si) {
                        const int32_t orig_r = b.sample_rows[si];
                        if (orig_r >= 0 && orig_r < nr_r) {
                            orig_to_sidx_arr[orig_r] = static_cast<int32_t>(hp.sample_src_rows[r].size());
                            hp.sample_src_rows[r].push_back(orig_r);
                        }
                    }
                } else {
                    if (ctx.need_tail_compact) {
                        for (int32_t ti = 0; ti < static_cast<int32_t>(b.tail_rows.size()); ++ti) {
                            orig_to_final_slow[b.tail_rows[ti]] = ti;
                        }
                    }
                    for (int32_t si = 0; si < static_cast<int32_t>(b.sample_rows.size()); ++si) {
                        const int32_t orig_r = b.sample_rows[si];
                        const int32_t fin_r = ctx.need_tail_compact
                            ? (orig_to_final_slow.count(orig_r) ? orig_to_final_slow[orig_r] : -1) : orig_r;
                        if (fin_r >= 0) {
                            orig_to_sidx_slow[orig_r] = static_cast<int32_t>(hp.sample_src_rows[r].size());
                            hp.sample_src_rows[r].push_back(fin_r);
                        }
                    }
                }
                hp.n_s[r] = static_cast<int32_t>(hp.sample_src_rows[r].size());
                max_ns = std::max(max_ns, hp.n_s[r]);

                for (int32_t s = 0; s < static_cast<int32_t>(b.seqs.size()); ++s) {
                    const auto& se = b.seqs[s];
                    const int32_t s0 = dseqs_srows_top[r];
                    int32_t cnt = 0;
                    for (int32_t x = se.row0; x < se.row0 + se.n_rows; ++x) {
                        int32_t sidx = -1;
                        if (fast_map) {
                            if (x >= 0 && x < nr_r) sidx = orig_to_sidx_arr[x];
                        } else {
                            auto it = orig_to_sidx_slow.find(x);
                            if (it != orig_to_sidx_slow.end()) sidx = it->second;
                        }
                        if (sidx >= 0 && dseqs_srows_top[r] < kHsdMaxSPerRank) {
                            dseqs_srows_buf[r][dseqs_srows_top[r]++] = sidx;
                            ++cnt;
                        }
                    }
                    if (cnt > 0 && dseqs_n[r] < kHsdMaxSeqsPerRank) {
                        dseqs_fast[r][dseqs_n[r]++] = {s, s0, cnt};
                    }
                }
                max_nd = std::max<int32_t>(max_nd, dseqs_n[r]);

                // Tail rows for Context KV (matches dspark_aux layout 1:1!)
                const int32_t nt = ctx.need_tail_compact ? static_cast<int32_t>(b.tail_rows.size()) : ctx.n_real[r];
                hp.n_t[r] = nt;
                hp.tpos[r].resize(nt, 0);
                hp.tslot[r].resize(nt, -1);
                for (int32_t ti = 0; ti < nt; ++ti) {
                    const int32_t orig_r = ctx.need_tail_compact ? b.tail_rows[ti] : ti;
                    if (orig_r >= 0 && orig_r < static_cast<int32_t>(b.positions.size())) hp.tpos[r][ti] = b.positions[orig_r];
                    if (orig_r >= 0 && orig_r < static_cast<int32_t>(b.window_slot.size())) hp.tslot[r][ti] = b.window_slot[orig_r];
                }
            }

            static constexpr int32_t kDBuckets[] = {1, 2, 4, 8, 16, 24, 32, 48, 64, 80};
            hp.D_pad = kHsdMaxSeqsPerRank;
            for (int32_t db : kDBuckets) { if (db >= max_nd) { hp.D_pad = db; break; } }
            static constexpr int32_t kSBuckets[] = {4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 512, 640};
            hp.S_pad = kHsdMaxSPerRank;
            for (int32_t sb : kSBuckets) { if (sb >= max_ns) { hp.S_pad = sb; break; } }
            hp.T = W * hp.S_pad;
            hp.n_req = W * hp.D_pad;
            hp.Rd = hp.D_pad * k;

            int32_t max_nt = 0;
            for (int r = 0; r < W; ++r) max_nt = std::max(max_nt, hp.n_t[r]);
            static constexpr int32_t kNtBuckets[] = {0, 4, 8, 16, 32, 64, 128, 256, 320, 384, 512, 576, 640};
            hp.NT_b = max_nt;
            for (int32_t nb : kNtBuckets) { if (nb >= max_nt) { hp.NT_b = nb; break; } }
            if (hp.NT_b <= 640) {
                for (int r = 0; r < W; ++r) {
                    if (hp.NT_b > hp.n_t[r]) {
                        hp.tpos[r].resize(hp.NT_b, 0);
                        hp.tslot[r].resize(hp.NT_b, -1);
                    }
                }
            }

            hp.reqs_by_q.assign(hp.n_req, HsdReqEntry{});
            hp.cs.assign(hp.n_req, 0);
            hp.ce.assign(hp.n_req, 1);
            hp.req_idx.assign(hp.n_req, 0);
            hp.row_req.assign(hp.T, 0);
            hp.row_local.assign(hp.T, 0);
            hp.pos.assign(hp.T, 0);
            hp.tok_slot.assign(hp.T, 0);
            hp.tok_j.assign(hp.T, -1);
            hp.g_dslot.assign(hp.n_req, -1);
            hp.g_p0.assign(hp.n_req, 0);
            hp.temp_h.assign(kHsdMaxMr, 0.0f);
            hp.seed_h.assign(kHsdMaxMr, 0);
            hp.has_top_pk = false;
            hp.row_top_p.assign(hp.T, 1.0f);
            hp.row_top_k.assign(hp.T, kVocabSize);
            hp.row_temp.assign(hp.T, 0.0f);

            // Default pad entries -> rank's sink slot (temp=0.0f, tok_j=-1)
            for (int r = 0; r < W; ++r) {
                const int32_t sink = r * kHsdMaxSlotsP1 + kHsdMaxSlots;
                for (int32_t j = 0; j < hp.D_pad; ++j) {
                    const int32_t q = r * hp.D_pad + j;
                    hp.cs[q] = r * hp.S_pad;
                    hp.ce[q] = r * hp.S_pad + 1;
                    hp.req_idx[q] = sink;
                }
                for (int32_t i = 0; i < hp.S_pad; ++i) {
                    const int32_t row = r * hp.S_pad + i;
                    hp.row_req[row] = sink;
                    hp.tok_slot[row] = sink;
                }
                hp.wbase[r].assign(hp.D_pad, 0);
                hp.wpages[r].assign(static_cast<size_t>(hp.D_pad) * kHsdNbw, -1);
                hp.rstart[r].assign(hp.D_pad, 0);
                hp.lslot[r].assign(hp.D_pad, kHsdMaxSlots);
                hp.seq_of_d[r].assign(hp.D_pad, kHsdMaxSlots);
            }

            // Fill real sampled sequences
            for (int r = 0; r < W && r < static_cast<int>(in.batches.size()); ++r) {
                const auto& b = in.batches[r];
                for (int32_t j = 0; j < dseqs_n[r]; ++j) {
                    const int32_t q = r * hp.D_pad + j;
                    const int32_t si = dseqs_fast[r][j].seq_idx;
                    const int32_t* srows = dseqs_srows_buf[r] + dseqs_fast[r][j].s_start;
                    const int32_t n_srows = dseqs_fast[r][j].s_cnt;
                    const auto& se = b.seqs[si];
                    int32_t lsl = se.state_slot;
                    auto rit = reqs.find(se.rid);
                    if (lsl < 0 && rit != reqs.end()) lsl = rit->second.ring_slot;
                    if (lsl < 0 || lsl >= kHsdMaxSlots) lsl = 0;
                    const int32_t gslot = r * kHsdMaxSlotsP1 + lsl;

                    hp.reqs_by_q[q] = {r, si, se.rid, gslot};
                    const int32_t r_first = r * hp.S_pad + srows[0];
                    const int32_t r_last = r * hp.S_pad + srows[n_srows - 1];
                    hp.cs[q] = r_first;
                    hp.ce[q] = r_last + 1;
                    hp.req_idx[q] = gslot;
                    hp.g_dslot[q] = gslot;

                    const int32_t orig_r0 = b.sample_rows[srows[0]];
                    const int64_t p0 = (orig_r0 >= 0 && orig_r0 < static_cast<int32_t>(b.positions.size()))
                                           ? b.positions[orig_r0] : 0;
                    hp.g_p0[q] = p0;

                    const bool is_dec = (se.kind == "decode" && n_srows > 1);
                    for (int32_t jj = 0; jj < n_srows; ++jj) {
                        const int32_t row = r * hp.S_pad + srows[jj];
                        const int32_t orig_r = b.sample_rows[srows[jj]];
                        hp.row_req[row] = gslot;
                        hp.row_local[row] = static_cast<int32_t>(jj);
                        hp.tok_slot[row] = gslot;
                        hp.tok_j[row] = is_dec ? static_cast<int64_t>(jj) : -1;
                        hp.pos[row] = (orig_r >= 0 && orig_r < static_cast<int32_t>(b.positions.size()))
                                          ? b.positions[orig_r] : (p0 + static_cast<int64_t>(jj));
                    }
                    if (rit != reqs.end()) {
                        const float t_req = static_cast<float>(rit->second.sampling.temperature);
                        const float t_eff = (t_req > 1e-6f) ? t_req : 0.0f;
                        hp.temp_h[gslot] = t_eff;
                        hp.seed_h[gslot] = rit->second.rng_seed;
                        const float tp_req = (rit->second.sampling.top_p > 0.0 && rit->second.sampling.top_p < 1.0)
                                                 ? static_cast<float>(rit->second.sampling.top_p) : 1.0f;
                        const int32_t tk_req = (rit->second.sampling.top_k > 0 && rit->second.sampling.top_k < kVocabSize)
                                                   ? static_cast<int32_t>(rit->second.sampling.top_k) : kVocabSize;
                        if (t_eff > 0.0f && (tp_req < 1.0f || tk_req < kVocabSize)) {
                            hp.has_top_pk = true;
                            for (int32_t jj = 0; jj < n_srows; ++jj) {
                                const int32_t row = r * hp.S_pad + srows[jj];
                                hp.row_top_p[row] = tp_req;
                                hp.row_top_k[row] = tk_req;
                                hp.row_temp[row] = t_eff;
                            }
                        }
                    }
                    // Drafting window table (NBW=6 pages covering [Q-128, Q+k))
                    const int64_t qmin = p0 + 1;
                    const int64_t wb = std::max<int64_t>(0, qmin - 128) / kWinPageTokens;
                    hp.wbase[r][j] = wb;
                    hp.rstart[r][j] = se.replay_start;
                    hp.lslot[r][j] = lsl;
                    hp.seq_of_d[r][j] = si;
                    if (se.window_table) {
                        for (int t = 0; t < kHsdNbw; ++t) {
                            hp.wpages[r][static_cast<size_t>(j) * kHsdNbw + t] = se.window_table->get(wb + t, -1);
                        }
                    }
                }
            }

            // Peer device pointers for GPU-side P2P all-gathers inside HSD
            for (int r = 0; r < W; ++r) {
                hp.h_all_ptrs[r] = ranks[r]->hsd_h_all.ptr;
                hp.g1_ptrs[r] = ranks[r]->hsd_g1.ptr;
                hp.g2_ptrs[r] = ranks[r]->hsd_g2.ptr;
                hp.g3_ptrs[r] = ranks[r]->hsd_g3.ptr;
                hp.hd_all_ptrs[r] = ranks[r]->hsd_hd_all.ptr;
                hp.ag_fl_ptrs[r] = static_cast<uint32_t*>(ranks[r]->hsd_ag_flag.ptr);
                for (int c = 0; c < k; ++c) hp.d_gath_ptrs[c][r] = ranks[r]->hsd_d_gath[c].ptr;
                ctx.rank_rc[r] = FPR_OK;
            }

            dispatch_pool_job(JobKind::DSPARK_HSD, &ctx);
            for (int r = 0; r < W; ++r) {
                if (ctx.rank_rc[r] != FPR_OK) {
                    std::fprintf(stderr, "[FprEnginePure] step %lld HSD rank %d failed rc=%d\n",
                                 (long long)in.step, r, ctx.rank_rc[r]);
                    return fpr::Status::INTERNAL;
                }
            }

            // Unpack verified tokens + drafted tokens from rank 0's pinned host copy (identical across all 4 GPUs!)
            const int64_t* smp = static_cast<const int64_t*>(ranks[0]->pin_hsd_out.ptr);
            const int64_t* drf = smp + static_cast<size_t>(hp.n_req) * 8;
            const int32_t* nsmp = reinterpret_cast<const int32_t*>(drf + static_cast<size_t>(hp.n_req) * 8);
            for (int32_t q = 0; q < hp.n_req; ++q) {
                const auto& re = hp.reqs_by_q[q];
                if (re.rid.empty()) continue;
                const int32_t ns = std::max<int32_t>(1, std::min<int32_t>(k + 1, nsmp[q]));
                step_acc_sum += ns;
                step_acc_cnt += 1;
                std::vector<int32_t> toks(ns);
                for (int32_t j = 0; j < ns; ++j) {
                    toks[j] = static_cast<int32_t>(smp[static_cast<size_t>(q) * 8 + j]);
                }
                std::vector<int32_t> ndr(k);
                for (int32_t j = 0; j < k; ++j) {
                    ndr[j] = static_cast<int32_t>(drf[static_cast<size_t>(q) * 8 + j]);
                }
                (*out)[re.owner_rank].accepted.emplace_back(re.rid, ns);
                (*out)[re.owner_rank].tokens.emplace_back(re.rid, toks);
                (*out)[re.owner_rank].drafts.emplace_back(re.rid, ndr);
                auto rit = reqs.find(re.rid);
                if (rit != reqs.end()) {
                    for (int32_t tk : toks) rit->second.history.push_back(tk);
                    rit->second.drafts = std::move(ndr);
                }
            }
        } else if (n_total_samples > 0) {
            std::unordered_map<fpr::Rid, const fpr::GrammarRows*> gram_by_rid;
            for (const auto& gr : in.grammar) gram_by_rid[gr.rid] = &gr;

            bool any_stochastic = false;
            for (int s = 0; s < n_total_samples; ++s) {
                auto it = reqs.find(all_samples[s].rid);
                if (it != reqs.end() && it->second.sampling.temperature > 1e-6f) any_stochastic = true;
            }

            ctx.all_samples = &all_samples;
            ctx.gram_by_rid = &gram_by_rid;
            dispatch_pool_job(JobKind::LM_HEAD, &ctx);

            // Reduce global argmax (or run exact Philox4x32-10 temp/top-p/top-k sampling when temp > 0)
            std::vector<float> full_logits;
            if (any_stochastic) full_logits.resize(kVocabSize);

            for (int s = 0; s < n_total_samples; ++s) {
                const auto& item = all_samples[s];
                auto rit = reqs.find(item.rid);
                const float temp = (rit != reqs.end()) ? static_cast<float>(rit->second.sampling.temperature) : 0.0f;
                int32_t chosen_id = 0;

                if (temp <= 1e-6f) {
                    float best_v = -std::numeric_limits<float>::infinity();
                    for (int r = 0; r < W; ++r) {
                        const float v = ranks[r]->h_argmax_vals[s];
                        const int32_t id = ranks[r]->h_argmax_ids[s];
                        if (v > best_v || (v == best_v && id < chosen_id)) {
                            best_v = v;
                            chosen_id = id;
                        }
                    }
                } else {
                    for (int r = 0; r < W; ++r) {
                        cudaSetDevice(r);
                        const float* src_l = static_cast<const float*>(ranks[r]->logits_f32.ptr) +
                                             static_cast<size_t>(s) * kVocabShard;
                        cudaMemcpy(full_logits.data() + r * kVocabShard, src_l,
                                   kVocabShard * sizeof(float), cudaMemcpyDeviceToHost);
                    }
                    const float inv_t = 1.0f / temp;
                    const float top_p = (rit != reqs.end() && rit->second.sampling.top_p > 0.0)
                                            ? static_cast<float>(rit->second.sampling.top_p) : 1.0f;
                    const int32_t top_k = (rit != reqs.end() && rit->second.sampling.top_k > 0)
                                              ? static_cast<int32_t>(rit->second.sampling.top_k) : kVocabSize;
                    float max_l = -std::numeric_limits<float>::infinity();
                    for (int v = 0; v < kVocabSize; ++v) max_l = std::max(max_l, full_logits[v]);
                    std::vector<std::pair<float, int32_t>> probs;
                    probs.reserve(256);
                    double sum_p = 0.0;
                    for (int v = 0; v < kVocabSize; ++v) {
                        float x = full_logits[v];
                        if (!std::isfinite(x)) continue;
                        float p = std::exp((x - max_l) * inv_t);
                        if (p > 1e-12f) {
                            probs.emplace_back(p, v);
                            sum_p += p;
                        }
                    }
                    if (probs.empty()) {
                        chosen_id = ranks[0]->h_argmax_ids[s];
                    } else {
                        std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) {
                            return a.first > b.first || (a.first == b.first && a.second < b.second);
                        });
                        if (static_cast<int32_t>(probs.size()) > top_k) probs.resize(top_k);
                        double kept = 0.0;
                        size_t cut = probs.size();
                        if (top_p < 1.0f) {
                            double thresh = top_p * sum_p;
                            for (size_t i = 0; i < probs.size(); ++i) {
                                kept += probs[i].first;
                                if (kept >= thresh) { cut = i + 1; break; }
                            }
                            probs.resize(cut);
                        } else {
                            for (const auto& kv : probs) kept += kv.first;
                        }
                        uint64_t seed = (rit != reqs.end())
                                            ? static_cast<uint64_t>(rit->second.rng_seed)
                                            : static_cast<uint64_t>(in.step * 1315423911ULL + s);
                        int64_t pos_step = (rit != reqs.end()) ? static_cast<int64_t>(rit->second.history.size()) : in.step;
                        uint32_t u32 = tl_rand32(static_cast<uint32_t>(seed ^ (seed >> 32)),
                                                 static_cast<uint32_t>(pos_step));
                        double u = (static_cast<double>(u32) + 0.5) / 4294967296.0;
                        double target = u * kept;
                        double acc = 0.0;
                        chosen_id = probs.back().second;
                        for (const auto& kv : probs) {
                            acc += kv.first;
                            if (acc >= target) { chosen_id = kv.second; break; }
                        }
                    }
                }
                (*out)[item.owner_rank].accepted.emplace_back(item.rid, 1);
                (*out)[item.owner_rank].tokens.emplace_back(item.rid, std::vector<int32_t>{chosen_id});
                if (rit != reqs.end()) rit->second.history.push_back(chosen_id);
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        s_prev_dispatch_end = t_end;
        s_has_prev_dispatch = true;
        if (ctx.prof_step) {
            const double prep_ms = std::chrono::duration<double, std::milli>(t_step0 - t_dispatch_enter).count();
            const double tot_ms = std::chrono::duration<double, std::milli>(t_end - t_step0).count();
            double fwd_ms = std::chrono::duration<double, std::milli>(t_fwd1 - t_step0).count();
            double lm_ms = std::chrono::duration<double, std::milli>(t_end - t_fwd1).count();
            if (ctx.async_decode_hsd && ranks[0]->ev_prof_t0 && ranks[0]->ev_prof_t1) {
                float gpu_fwd = 0.0f;
                if (cudaEventElapsedTime(&gpu_fwd, ranks[0]->ev_prof_t0, ranks[0]->ev_prof_t1) == cudaSuccess) {
                    fwd_ms = static_cast<double>(gpu_fwd);
                    lm_ms = std::max(0.0, tot_ms - fwd_ms);
                }
            }
            const double avg_acc = (step_acc_cnt > 0) ? (static_cast<double>(step_acc_sum) / step_acc_cnt) : 0.0;
            std::fprintf(stderr, "[PROF] step=%lld mode=%s R_b=%d T_tot=%d samples=%d acc=%.2f gap=%.2fms prep=%.2fms fwd=%.3fms lm=%.3fms tot=%.3fms\n",
                         (long long)in.step, ctx.use_decode_graph ? "GRAPH" : "EAGER",
                         ctx.graph_R, ctx.T_total, n_total_samples, avg_acc, gap_ms, prep_ms, fwd_ms, lm_ms, tot_ms);
        }
        return fpr::Status::OK;
    }

    void run_rank_lm_head(int r, const StepExecCtx& ctx) {
        RankState& rs = *ranks[r];
        const auto& all_samples = *ctx.all_samples;
        const auto& gram_by_rid = *ctx.gram_by_rid;
        const int32_t n_total_samples = static_cast<int32_t>(all_samples.size());
        cudaStream_t st = rs.stream;

        // Coalesce contiguous (owner_rank, row_in_owner) runs (e.g. 4 P2P copies instead of 256 at C=256!)
        for (int s = 0; s < n_total_samples; ) {
            const int own = all_samples[s].owner_rank;
            const int row0 = all_samples[s].row_in_owner;
            int run = 1;
            while (s + run < n_total_samples &&
                   all_samples[s + run].owner_rank == own &&
                   all_samples[s + run].row_in_owner == row0 + run) {
                ++run;
            }
            const void* src_h = static_cast<const uint8_t*>(ranks[own]->x_buf.ptr) +
                                static_cast<size_t>(row0) * kHidden * 2;
            void* dst_h = static_cast<uint8_t*>(rs.h_sample.ptr) +
                          static_cast<size_t>(s) * kHidden * 2;
            cudaMemcpyAsync(dst_h, src_h, static_cast<size_t>(run) * kHidden * 2, cudaMemcpyDeviceToDevice, st);
            s += run;
        }
        rs.lt.gemm_bf16_tn_f32out(
            st, n_total_samples, kVocabShard, kHidden,
            rs.h_sample.ptr, kHidden, rs.head.ptr, kHidden,
            static_cast<float*>(rs.logits_f32.ptr), kVocabShard);

        if (!gram_by_rid.empty()) {
            const int32_t shard_words = (kVocabShard + 31) / 32;
            for (int s = 0; s < n_total_samples; ++s) {
                auto git = gram_by_rid.find(all_samples[s].rid);
                if (git == gram_by_rid.end() || git->second->rows.empty()) continue;
                const auto* gr = git->second;
                if (gr->words >= (r + 1) * shard_words) {
                    int32_t* bm_dst = static_cast<int32_t*>(rs.bitmask_d.ptr) +
                                      static_cast<size_t>(s) * shard_words;
                    cudaMemcpyAsync(bm_dst, gr->rows.data() + r * shard_words,
                                    shard_words * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                    launch_apply_bitmask_f32(
                        st,
                        static_cast<float*>(rs.logits_f32.ptr) + static_cast<size_t>(s) * kVocabShard,
                        bm_dst, 1, kVocabShard, shard_words);
                }
            }
        }

        launch_argmax_val_f32(
            st, static_cast<const float*>(rs.logits_f32.ptr),
            static_cast<int32_t*>(rs.argmax_id_d.ptr),
            static_cast<float*>(rs.argmax_val_d.ptr),
            n_total_samples, kVocabShard, r * kVocabShard);

        rs.h_argmax_ids.resize(n_total_samples);
        rs.h_argmax_vals.resize(n_total_samples);
        cudaMemcpyAsync(rs.h_argmax_ids.data(), rs.argmax_id_d.ptr,
                        n_total_samples * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(rs.h_argmax_vals.data(), rs.argmax_val_d.ptr,
                        n_total_samples * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
    }

    int run_rank_dspark_hsd(int r, const StepExecCtx& ctx, uint64_t& local_sense) {
        static const bool kUseHsdGraph = []() {
            const char* e = std::getenv("FPR_PURE_HSD_GRAPH");
            return !(e && std::atoi(e) == 0);
        }();
        const HsdStepPlan& hp = ctx.hsd;
        RankState& rs = *ranks[r];
        cudaStream_t st = rs.stream;
        cudaStream_t side = rs.side_stream;
        cudaStream_t ctx_st = rs.ctx_stream;
        FprCall call{st, r, r};
        FprCall side_call{side, r, r};
        FprCall ctx_call{ctx_st, r, r};
        const int W = cfg.world_size;
        const int32_t k = hp.k;
        const int32_t S_pad = hp.S_pad;
        const int32_t D_pad = hp.D_pad;
        const int32_t T = hp.T;
        const int32_t n_req = hp.n_req;
        const int32_t Rd = hp.Rd;
        const int32_t Tall = W * Rd;
        const bool use_graph = (kUseHsdGraph && !hp.has_bm && !hp.has_top_pk && hp.NT_b <= 640);
        const int32_t NT = use_graph ? hp.NT_b : hp.n_t[r];
        const int32_t n_s = hp.n_s[r];
        const float* cs0 = static_cast<const float*>(rs.cos_sin_c0.ptr);
        int c1d_own = -1;
        if (c1d_ready && D_pad == 1 && k == 7) {
            int n_act_d = 0;
            for (int rr = 0; rr < W; ++rr) {
                if (hp.g_dslot[rr] >= 0) { ++n_act_d; c1d_own = rr; }
            }
            if (n_act_d != 1) c1d_own = -1;
        }
        const bool use_c1d = (c1d_own >= 0);
        const bool use_c1_dtail = (use_c1d && kernels.dtail_run && rs.c1.dtail_xloc.ptr);
        const bool use_c1_vdtail = (use_c1_dtail && S_pad == 8 && hp.n_s[c1d_own] > 0 &&
                                    (hp.n_s[0] + hp.n_s[1] + hp.n_s[2] + hp.n_s[3] == hp.n_s[c1d_own]));

        const auto t_hsd_0 = std::chrono::steady_clock::now();
        // 0. Pack ALL 20 HSD metadata tables into pinned host slab -> ONE single PCIe DMA (20 -> 1 cudaMemcpyAsync!)
        const auto& ssrc = hp.sample_src_rows[r];
        for (int32_t i = 0; i < n_s; ) {
            const int32_t row0 = ssrc[i];
            int32_t run = 1;
            while (i + run < n_s && ssrc[i + run] == row0 + run) ++run;
            cudaMemcpyAsync(static_cast<uint8_t*>(rs.hsd_h_own.ptr) + static_cast<size_t>(i) * kHidden * 2,
                            static_cast<const uint8_t*>(rs.x_buf.ptr) + static_cast<size_t>(row0) * kHidden * 2,
                            static_cast<size_t>(run) * kHidden * 2, cudaMemcpyDeviceToDevice, st);
            i += run;
        }
        uint8_t* pslab = static_cast<uint8_t*>(rs.pin_hsd.ptr);
        const auto& sl = rs.hsd_slab;
        auto pack_slab = [&](size_t off, const void* src_host, size_t nbytes) {
            if (nbytes > 0) std::memcpy(pslab + off, src_host, nbytes);
        };
        pack_slab(sl.cs,        hp.cs.data(),          static_cast<size_t>(n_req) * sizeof(int32_t));
        pack_slab(sl.ce,        hp.ce.data(),          static_cast<size_t>(n_req) * sizeof(int32_t));
        pack_slab(sl.req_idx,   hp.req_idx.data(),     static_cast<size_t>(n_req) * sizeof(int32_t));
        pack_slab(sl.row_req,   hp.row_req.data(),     static_cast<size_t>(T) * sizeof(int32_t));
        pack_slab(sl.row_local, hp.row_local.data(),   static_cast<size_t>(T) * sizeof(int32_t));
        pack_slab(sl.pos,       hp.pos.data(),         static_cast<size_t>(T) * sizeof(int64_t));
        pack_slab(sl.tok_slot,  hp.tok_slot.data(),    static_cast<size_t>(T) * sizeof(int64_t));
        pack_slab(sl.tok_j,     hp.tok_j.data(),       static_cast<size_t>(T) * sizeof(int64_t));
        pack_slab(sl.g_dslot,   hp.g_dslot.data(),     static_cast<size_t>(n_req) * sizeof(int64_t));
        pack_slab(sl.g_p0,      hp.g_p0.data(),        static_cast<size_t>(n_req) * sizeof(int64_t));
        pack_slab(sl.wbase,     hp.wbase[r].data(),    static_cast<size_t>(D_pad) * sizeof(int64_t));
        pack_slab(sl.wpages,    hp.wpages[r].data(),   static_cast<size_t>(D_pad) * kHsdNbw * sizeof(int64_t));
        pack_slab(sl.rstart,    hp.rstart[r].data(),   static_cast<size_t>(D_pad) * sizeof(int64_t));
        pack_slab(sl.lslot,     hp.lslot[r].data(),    static_cast<size_t>(D_pad) * sizeof(int64_t));
        pack_slab(sl.seq_of_d,  hp.seq_of_d[r].data(), static_cast<size_t>(D_pad) * sizeof(int64_t));
        pack_slab(sl.temp,      hp.temp_h.data(),      static_cast<size_t>(kHsdMaxMr) * sizeof(float));
        pack_slab(sl.seeds,     hp.seed_h.data(),      static_cast<size_t>(kHsdMaxMr) * sizeof(int64_t));
        uint8_t* p_valid = pslab + sl.valid;
        std::memset(p_valid, 0, static_cast<size_t>(Rd));
        for (int32_t j = 0; j < D_pad; ++j) {
            if (hp.g_dslot[r * D_pad + j] >= 0) std::memset(p_valid + j * k, 1, static_cast<size_t>(k));
        }
        const bool t_in_slab = (NT <= 640);
        if (NT > 0 && t_in_slab) {
            pack_slab(sl.tpos_g,  hp.tpos[r].data(),  static_cast<size_t>(NT) * sizeof(int64_t));
            pack_slab(sl.tslot_g, hp.tslot[r].data(), static_cast<size_t>(NT) * sizeof(int64_t));
        }
        const size_t dma_bytes = (NT > 0 && t_in_slab) ? (sl.tslot_g + static_cast<size_t>(NT) * sizeof(int64_t)) : sl.tpos_g;
        cudaMemcpyAsync(rs.hsd_meta_slab_d.ptr, pslab, dma_bytes, cudaMemcpyHostToDevice, st);
        if (NT > 0 && !t_in_slab) {
            cudaMemcpyAsync(rs.hsd_tb_tpos.ptr, hp.tpos[r].data(), static_cast<size_t>(NT) * sizeof(int64_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.hsd_tb_tslot.ptr, hp.tslot[r].data(), static_cast<size_t>(NT) * sizeof(int64_t), cudaMemcpyHostToDevice, st);
        }

        cudaEvent_t h_ev[8] = {};
        double h_acc[7] = {};
        auto record_hsd_body = [&](bool timed) {
        auto hmark = [&](int idx) { if (timed && r == 0) cudaEventRecord(h_ev[idx], st); };
        auto hadd = [&](int b, int a0, int a1) {
            if (timed && r == 0) {
                cudaEventSynchronize(h_ev[a1]);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, h_ev[a0], h_ev[a1]);
                h_acc[b] += ms;
            }
        };
        hmark(0);
        hsd_pre_glue(static_cast<int64_t*>(rs.hsd_draft_sampled.ptr),
                     static_cast<const int64_t*>(rs.hsd_by_slot.ptr), 8,
                     static_cast<const int64_t*>(rs.hsd_tb_tok_slot.ptr),
                     static_cast<const int64_t*>(rs.hsd_tb_tok_j.ptr), T,
                     static_cast<int64_t*>(rs.hsd_ctx_pos.ptr),
                     static_cast<int64_t*>(rs.hsd_ctx_slot.ptr),
                     static_cast<const int64_t*>(t_in_slab ? rs.hsd_tb_tpos_g.ptr : rs.hsd_tb_tpos.ptr),
                     static_cast<const int64_t*>(t_in_slab ? rs.hsd_tb_tslot_g.ptr : rs.hsd_tb_tslot.ptr), NT, st);

        // H1. Fork Context KV insertion onto ctx_stream (overlaps 100% with Stage H2 Verify!)
        cudaEventRecord(rs.ev_ag_done, st);
        cudaStreamWaitEvent(ctx_st, rs.ev_ag_done, 0);
        if (NT > 0) {
            rs.lt_ctx.gemm_bf16_tn(ctx_st, NT, kHidden, 3 * kHidden,
                                   rs.dspark_aux.ptr, 3 * kHidden, rs.dspark_main_proj.ptr, 3 * kHidden,
                                   rs.hsd_mx_raw.ptr, kHidden);
            FprAttnDenseNormRopeArgs mn{ctx_call, rs.hsd_mx_raw.ptr, kHidden,
                                        static_cast<const float*>(rs.dspark_main_norm.ptr),
                                        rs.hsd_main_x.ptr, kHidden, kHidden, NT, kRmsEps, nullptr, nullptr};
            kernels.attn_norm_rope(&mn);
            if (kernels.ctx3_norm_insert3 && rs.dspark_wkv3.ptr) {
                // Fused ctx3: 1 batched GEMM [NT, 1536] + 1 ctx3.norm_insert3 launch (replaces 9 launches!)
                rs.lt_ctx.gemm_bf16_tn(ctx_st, NT, kDSparkBlocks * kKvLora, kHidden,
                                       rs.hsd_main_x.ptr, kHidden, rs.dspark_wkv3.ptr, kHidden,
                                       rs.hsd_kvc.ptr, kDSparkBlocks * kKvLora);
                FprCtx3NormInsert3Args c3{};
                c3.c = ctx_call;
                c3.kv3 = rs.hsd_kvc.ptr;
                c3.ld = kDSparkBlocks * kKvLora;
                c3.R = NT;
                c3.shift = 5;  // log2(32)
                for (int bi = 0; bi < kDSparkBlocks; ++bi) {
                    c3.w[bi] = static_cast<const float*>(rs.dspark_blocks[bi].kv_norm.ptr);
                    c3.out[bi] = static_cast<uint8_t*>(rs.hsd_kv_ctx.ptr) + static_cast<size_t>(bi) * NT * kKvLora * 2;
                    c3.cache[bi] = rs.win_pools[kNumLayers + bi].ptr;
                }
                c3.pos = static_cast<const int64_t*>(rs.hsd_ctx_pos.ptr);
                c3.cos_sin = cs0;
                c3.slot = static_cast<const int64_t*>(rs.hsd_ctx_slot.ptr);
                c3.page_stride = kWinLayerPageBytes;
                c3.eps = kRmsEps;
                kernels.ctx3_norm_insert3(&c3);
            } else {
                for (int bi = 0; bi < kDSparkBlocks; ++bi) {
                    const LayerWeights& db = rs.dspark_blocks[bi];
                    const void* wkv_ptr = static_cast<const uint8_t*>(db.wqkv_a.ptr) + static_cast<size_t>(kQLora) * kHidden * 2;
                    rs.lt_ctx.gemm_bf16_tn(ctx_st, NT, kKvLora, kHidden,
                                           rs.hsd_main_x.ptr, kHidden, wkv_ptr, kHidden,
                                           rs.hsd_kvc.ptr, kKvLora);
                    FprAttnDenseNormRopeArgs kn{ctx_call, rs.hsd_kvc.ptr, kKvLora,
                                                static_cast<const float*>(db.kv_norm.ptr),
                                                rs.hsd_kv_ctx.ptr, kKvLora, kKvLora, NT, kRmsEps, nullptr, nullptr};
                    kernels.attn_norm_rope(&kn);
                    launch_rope_quant_insert_v4(ctx_st, rs.hsd_kv_ctx.ptr,
                                                static_cast<const int64_t*>(rs.hsd_ctx_pos.ptr),
                                                cs0, static_cast<uint8_t*>(rs.win_pools[kNumLayers + bi].ptr),
                                                static_cast<const int64_t*>(rs.hsd_ctx_slot.ptr),
                                                NT, kWinLayerPageBytes, kWinPageTokens, 1);
                }
            }
        }
        cudaEventRecord(rs.ev_ctx_kv_done, ctx_st);

        // H2. TP4 Target Verify LM Head (FP8 rowwise when T >= 64 -> 2x Tensor Core throughput!) + Exact Speculative Rejection Sampling
        launch_p2p_allgather_bytes(st, r, W, rs.hsd_h_own.ptr, hp.h_all_ptrs, hp.ag_fl_ptrs,
                                   static_cast<uint32_t*>(rs.hsd_ag_epoch.ptr),
                                   static_cast<size_t>(S_pad) * kHidden * 2);
        {
            bool v_fp8_ok = false;
            if (use_c1_vdtail) {
                FprDtailArgs vda{};
                vda.c = call;
                vda.hd = static_cast<const uint8_t*>(rs.hsd_h_all.ptr) + static_cast<size_t>(c1d_own) * S_pad * kHidden * 2;
                vda.R = S_pad;
                vda.wq = rs.head_fp8.ptr;
                vda.ws = static_cast<const float*>(rs.head_scale.ptr);
                vda.loc = kVocabShard; vda.vstart = r * kVocabShard;
                vda.base_out = static_cast<uint8_t*>(rs.hsd_v_logits.ptr) + static_cast<size_t>(c1d_own) * S_pad * kVocabShard * 2;
                vda.part = static_cast<float*>(rs.c1.dtail_part.ptr);
                vda.bar = static_cast<uint64_t*>(rs.c1.dtail_bar_v.ptr);
                vda.n = 1; vda.k = S_pad; vda.markov = 0;
                if (kernels.dtail_run(&vda) == FPR_OK) v_fp8_ok = true;
            }
            if (!v_fp8_ok && T >= 64 && kernels.comm_c1_quant_rows && rs.head_fp8.ptr) {
                FprCommC1QuantRowsArgs qa{call, rs.hsd_h_all.ptr, rs.hsd_h_fp8.ptr, static_cast<float*>(rs.hsd_h_scale.ptr), T, kHidden};
                if (kernels.comm_c1_quant_rows(&qa) == FPR_OK &&
                    rs.lt.gemm_fp8_rowwise_tn(st, T, kVocabShard, kHidden,
                                              rs.hsd_h_fp8.ptr, kHidden, static_cast<const float*>(rs.hsd_h_scale.ptr),
                                              rs.head_fp8.ptr, kHidden, static_cast<const float*>(rs.head_scale.ptr),
                                              rs.hsd_v_logits.ptr, kVocabShard)) {
                    v_fp8_ok = true;
                }
            }
            if (!v_fp8_ok) {
                rs.lt.gemm_bf16_tn(st, T, kVocabShard, kHidden,
                                   rs.hsd_h_all.ptr, kHidden, rs.head.ptr, kHidden,
                                   rs.hsd_v_logits.ptr, kVocabShard);
            }
        }
        hmark(1); hadd(0, 0, 1);

        const int64_t bm_stride = (kVocabSize + 31) / 32;
        bool effective_has_bm = hp.has_bm;
        if (hp.has_top_pk) {
            if (r == 0) {
                hp.pk_v_logits_h.resize(static_cast<size_t>(T) * kVocabSize);
                hp.pk_bm_h.resize(static_cast<size_t>(T) * bm_stride);
            }
            barrier_wait(local_sense);
            for (int32_t row = 0; row < T; ++row) {
                if (hp.row_temp[row] > 0.0f && (hp.row_top_p[row] < 1.0f || hp.row_top_k[row] < kVocabSize)) {
                    cudaMemcpyAsync(hp.pk_v_logits_h.data() + static_cast<size_t>(row) * kVocabSize + r * kVocabShard,
                                    static_cast<const uint8_t*>(rs.hsd_v_logits.ptr) + static_cast<size_t>(row) * kVocabShard * 2,
                                    static_cast<size_t>(kVocabShard) * 2, cudaMemcpyDeviceToHost, st);
                }
            }
            cudaStreamSynchronize(st);
            barrier_wait(local_sense);
            if (r == 0) {
                std::vector<std::pair<float, int32_t>> probs;
                probs.reserve(2048);
                for (int32_t row = 0; row < T; ++row) {
                    int32_t* dst_bm = hp.pk_bm_h.data() + static_cast<size_t>(row) * bm_stride;
                    const int32_t* src_bm = hp.has_bm ? (hp.bm_h.data() + static_cast<size_t>(row) * bm_stride) : nullptr;
                    const bool need_pk = (hp.row_temp[row] > 0.0f && (hp.row_top_p[row] < 1.0f || hp.row_top_k[row] < kVocabSize));
                    if (!need_pk) {
                        if (src_bm) std::memcpy(dst_bm, src_bm, static_cast<size_t>(bm_stride) * sizeof(int32_t));
                        else std::memset(dst_bm, 0xFF, static_cast<size_t>(bm_stride) * sizeof(int32_t));
                        continue;
                    }
                    std::memset(dst_bm, 0, static_cast<size_t>(bm_stride) * sizeof(int32_t));
                    const uint16_t* row_l = hp.pk_v_logits_h.data() + static_cast<size_t>(row) * kVocabSize;
                    const float inv_t = 1.0f / hp.row_temp[row];
                    float max_l = -std::numeric_limits<float>::infinity();
                    int32_t best_v = 0;
                    for (int32_t v = 0; v < kVocabSize; ++v) {
                        if (src_bm && !((src_bm[v >> 5] >> (v & 31)) & 1)) continue;
                        uint32_t bits = static_cast<uint32_t>(row_l[v]) << 16;
                        float x; std::memcpy(&x, &bits, 4);
                        if (std::isfinite(x) && x > max_l) { max_l = x; best_v = v; }
                    }
                    probs.clear();
                    double sum_p = 0.0;
                    for (int32_t v = 0; v < kVocabSize; ++v) {
                        if (src_bm && !((src_bm[v >> 5] >> (v & 31)) & 1)) continue;
                        uint32_t bits = static_cast<uint32_t>(row_l[v]) << 16;
                        float x; std::memcpy(&x, &bits, 4);
                        if (!std::isfinite(x)) continue;
                        float p = std::exp((x - max_l) * inv_t);
                        if (p > 1e-12f) { probs.emplace_back(p, v); sum_p += p; }
                    }
                    if (probs.empty()) {
                        dst_bm[best_v >> 5] |= (1 << (best_v & 31));
                    } else {
                        std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) {
                            return a.first > b.first || (a.first == b.first && a.second < b.second);
                        });
                        const int32_t tk = hp.row_top_k[row];
                        if (static_cast<int32_t>(probs.size()) > tk) {
                            probs.resize(tk);
                            sum_p = 0.0;
                            for (const auto& kv : probs) sum_p += kv.first;
                        }
                        double kept = 0.0;
                        const double thresh = static_cast<double>(hp.row_top_p[row]) * sum_p;
                        for (size_t i = 0; i < probs.size(); ++i) {
                            const int32_t vid = probs[i].second;
                            dst_bm[vid >> 5] |= (1 << (vid & 31));
                            kept += probs[i].first;
                            if (hp.row_top_p[row] < 1.0f && kept >= thresh) break;
                        }
                    }
                }
            }
            barrier_wait(local_sense);
            cudaMemcpyAsync(rs.hsd_tb_bm.ptr, hp.pk_bm_h.data(),
                            static_cast<size_t>(T) * bm_stride * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            effective_has_bm = true;
        }
        const int32_t* bm_ptr = effective_has_bm ? static_cast<const int32_t*>(rs.hsd_tb_bm.ptr) : nullptr;
        static const bool kPtxC1Verify = []() {
            const char* e = std::getenv("FPR_PURE_PTX_C1_VERIFY");
            return (e && std::atoi(e) != 0);
        }();
        if (kPtxC1Verify && use_c1_vdtail && !effective_has_bm && T <= 8 && n_req <= 4 && rs.c1v_xloc.ptr) {
            PtxC1VerifyArgs va{};
            va.logits_bf16 = rs.hsd_v_logits.ptr;
            va.logits_stride = kVocabShard;
            va.cache_bf16 = rs.hsd_cache_bf16.ptr;
            va.cache_stride_0 = static_cast<int64_t>(kMaxSpecK) * kVocabShard;
            va.cache_stride_1 = kVocabShard;
            va.vp_logit = static_cast<const float*>(rs.hsd_vp_logit.ptr);
            va.vp_lse = static_cast<const float*>(rs.hsd_vp_lse.ptr);
            va.vp_stride = kMaxSpecK;
            va.draft_tok = static_cast<const int64_t*>(rs.hsd_draft_sampled.ptr);
            va.cs = static_cast<const int32_t*>(rs.hsd_tb_cs.ptr);
            va.ce = static_cast<const int32_t*>(rs.hsd_tb_ce.ptr);
            va.req_idx = static_cast<const int32_t*>(rs.hsd_tb_req_idx.ptr);
            va.row_req = static_cast<const int32_t*>(rs.hsd_tb_row_req.ptr);
            va.row_local = static_cast<const int32_t*>(rs.hsd_tb_row_local.ptr);
            va.pos = static_cast<const int64_t*>(rs.hsd_tb_pos.ptr);
            va.temp = static_cast<const float*>(rs.hsd_temp.ptr);
            va.seeds = static_cast<const int64_t*>(rs.hsd_seeds.ptr);
            va.sampled_out = static_cast<int64_t*>(rs.hsd_sampled.ptr);
            va.num_sampled_out = static_cast<int32_t*>(rs.hsd_num_sampled.ptr);
            va.last_out = static_cast<int64_t*>(rs.hsd_last.ptr);
            va.part_f32 = static_cast<float*>(rs.c1v_part.ptr);
            va.bar_u64 = static_cast<uint64_t*>(rs.c1v_bar.ptr);
            for (int j = 0; j < W; ++j) va.xpeers[j] = static_cast<float*>(ranks[j]->c1v_xloc.ptr);
            va.rank = r;
            va.world_size = W;
            va.T = T;
            va.n_req = n_req;
            va.n_spec = kMaxSpecK;
            va.local_vocab = kVocabShard;
            va.vocab_start = r * kVocabShard;
            launch_ptx_c1_verify_all(st, va);
        } else {
        sampler_verify_stats_bf16(static_cast<float*>(rs.hsd_stats.ptr), rs.hsd_v_logits.ptr, kVocabShard,
                                  static_cast<const int64_t*>(rs.hsd_draft_sampled.ptr), T,
                                  static_cast<const int32_t*>(rs.hsd_tb_row_req.ptr),
                                  static_cast<const float*>(rs.hsd_temp.ptr),
                                  bm_ptr, bm_stride, kVocabShard, r * kVocabShard, st);
        launch_p2p_allgather_bytes(st, r, W, rs.hsd_stats.ptr, hp.g1_ptrs, hp.ag_fl_ptrs,
                                   static_cast<uint32_t*>(rs.hsd_ag_epoch.ptr),
                                   static_cast<size_t>(T) * 4 * sizeof(float));
        sampler_verify_mass_bf16(static_cast<float*>(rs.hsd_resid.ptr), static_cast<const float*>(rs.hsd_g1.ptr),
                                 rs.hsd_v_logits.ptr, kVocabShard, rs.hsd_cache_bf16.ptr,
                                 static_cast<int64_t>(kMaxSpecK) * kVocabShard, kVocabShard,
                                 static_cast<const float*>(rs.hsd_vp_logit.ptr),
                                 static_cast<const float*>(rs.hsd_vp_lse.ptr), kMaxSpecK,
                                 static_cast<const int64_t*>(rs.hsd_draft_sampled.ptr), T,
                                 static_cast<const int32_t*>(rs.hsd_tb_row_req.ptr),
                                 static_cast<const int32_t*>(rs.hsd_tb_row_local.ptr),
                                 static_cast<const float*>(rs.hsd_temp.ptr),
                                 bm_ptr, bm_stride, kVocabShard, r * kVocabShard, kMaxSpecK, W, st);
        launch_p2p_allgather_bytes(st, r, W, rs.hsd_resid.ptr, hp.g2_ptrs, hp.ag_fl_ptrs,
                                   static_cast<uint32_t*>(rs.hsd_ag_epoch.ptr),
                                   static_cast<size_t>(T) * 4 * sizeof(float));
        sampler_verify_decide(static_cast<int64_t*>(rs.hsd_sampled.ptr), 8,
                              static_cast<int32_t*>(rs.hsd_num_sampled.ptr),
                              static_cast<int32_t*>(rs.hsd_tau.ptr),
                              static_cast<const float*>(rs.hsd_g1.ptr),
                              static_cast<const float*>(rs.hsd_g2.ptr),
                              static_cast<const float*>(rs.hsd_vp_logit.ptr),
                              static_cast<const float*>(rs.hsd_vp_lse.ptr), kMaxSpecK,
                              static_cast<const int64_t*>(rs.hsd_draft_sampled.ptr), T,
                              static_cast<const int32_t*>(rs.hsd_tb_cs.ptr),
                              static_cast<const int32_t*>(rs.hsd_tb_ce.ptr),
                              static_cast<const int32_t*>(rs.hsd_tb_req_idx.ptr),
                              static_cast<const int64_t*>(rs.hsd_tb_pos.ptr),
                              static_cast<const float*>(rs.hsd_temp.ptr),
                              static_cast<const int64_t*>(rs.hsd_seeds.ptr), n_req, W, st);
        sampler_verify_resample_bf16(static_cast<float*>(rs.hsd_out3.ptr),
                                     static_cast<const int32_t*>(rs.hsd_tau.ptr),
                                     static_cast<const float*>(rs.hsd_g1.ptr),
                                     rs.hsd_v_logits.ptr, kVocabShard, rs.hsd_cache_bf16.ptr,
                                     static_cast<int64_t>(kMaxSpecK) * kVocabShard, kVocabShard,
                                     static_cast<const float*>(rs.hsd_vp_logit.ptr),
                                     static_cast<const float*>(rs.hsd_vp_lse.ptr), kMaxSpecK,
                                     static_cast<const int64_t*>(rs.hsd_draft_sampled.ptr), T,
                                     static_cast<const int32_t*>(rs.hsd_tb_row_req.ptr),
                                     static_cast<const int32_t*>(rs.hsd_tb_row_local.ptr),
                                     static_cast<const int64_t*>(rs.hsd_tb_pos.ptr),
                                     static_cast<const float*>(rs.hsd_temp.ptr),
                                     static_cast<const int64_t*>(rs.hsd_seeds.ptr),
                                     bm_ptr, bm_stride, n_req, kVocabShard, r * kVocabShard, W, st);
        launch_p2p_allgather_bytes(st, r, W, rs.hsd_out3.ptr, hp.g3_ptrs, hp.ag_fl_ptrs,
                                   static_cast<uint32_t*>(rs.hsd_ag_epoch.ptr),
                                   static_cast<size_t>(n_req) * 4 * sizeof(float));
        sampler_verify_finish(static_cast<int64_t*>(rs.hsd_sampled.ptr), 8,
                              static_cast<const int32_t*>(rs.hsd_num_sampled.ptr),
                              static_cast<int64_t*>(rs.hsd_last.ptr),
                              static_cast<const float*>(rs.hsd_g3.ptr), n_req,
                              static_cast<const int32_t*>(rs.hsd_tb_req_idx.ptr),
                              static_cast<const float*>(rs.hsd_temp.ptr), W, st);
        }
        hmark(2); hadd(1, 1, 2);

        // H3. Post-glue (block positions, window slots, FlashMLA indices) + X0 embed + overlapped draft noise/embed
        hsd_post_glue(static_cast<const int32_t*>(rs.hsd_num_sampled.ptr),
                      static_cast<const int64_t*>(rs.hsd_last.ptr),
                      static_cast<const int64_t*>(rs.hsd_tb_g_dslot.ptr),
                      static_cast<const int64_t*>(rs.hsd_tb_g_p0.ptr), n_req,
                      static_cast<int32_t*>(rs.hsd_dmi.ptr),
                      static_cast<int64_t*>(rs.hsd_dmp.ptr),
                      static_cast<int64_t*>(rs.hsd_anc.ptr),
                      r * D_pad, D_pad,
                      static_cast<const int64_t*>(rs.hsd_tb_wbase.ptr),
                      static_cast<const int64_t*>(rs.hsd_tb_wpages.ptr),
                      static_cast<const int64_t*>(rs.hsd_tb_rstart.ptr),
                      static_cast<const int64_t*>(rs.hsd_tb_lslot.ptr),
                      static_cast<int64_t*>(rs.hsd_q_pos.ptr),
                      static_cast<int64_t*>(rs.hsd_q_slot.ptr),
                      static_cast<int32_t*>(rs.hsd_idx.ptr), kHsdIdxW,
                      static_cast<int64_t*>(rs.hsd_gns.ptr),
                      k, kHsdNbw, 128, true, 160, kHsdMaxSlots, st);
        hsd_x0_glue(rs.hsd_X0.ptr, rs.embed.ptr, static_cast<const int64_t*>(rs.hsd_anc.ptr),
                    r * D_pad, kNoiseId, D_pad, k, kHcMult, kHidden, st);

        // Wait for Context KV (H1) to finish on ctx_st, then run anchor Markov lookup on ctx_st in parallel with H4!
        // (Gumbel draft noise is now generated in registers inside sampler_draft3_local_fused_bf16 -> 0 HBM traffic!)
        cudaStreamWaitEvent(st, rs.ev_ctx_kv_done, 0);
        hmark(3); hadd(2, 2, 3);
        cudaEventRecord(rs.ev_frow_done, st);
        cudaStreamWaitEvent(ctx_st, rs.ev_frow_done, 0);
        if (use_c1_dtail) {
            // Prepare slot-0 Markov bias [1, 32320] + 7-slot draft noise [7, 32320] on ctx_st IN PARALLEL with c1d_k7!
            launch_gather_bf16_rows_i64(ctx_st, rs.markov_w1.ptr,
                                        static_cast<const int64_t*>(rs.hsd_anc.ptr) + c1d_own,
                                        rs.hsd_markov_emb[0].ptr, 1, kMarkovRank, kVocabSize);
            rs.lt_ctx.gemm_bf16_tn(ctx_st, 1, kVocabShard, kMarkovRank,
                                   rs.hsd_markov_emb[0].ptr, kMarkovRank,
                                   rs.markov_w2.ptr, kMarkovRank,
                                   rs.hsd_markov_bias.ptr, kVocabShard);
            sampler_draft_noise(static_cast<float*>(rs.hsd_noise.ptr), kVocabShard, kVocabShard,
                                static_cast<const int32_t*>(rs.hsd_dmi.ptr) + static_cast<size_t>(c1d_own) * k, k, 1,
                                static_cast<const int64_t*>(rs.hsd_dmp.ptr) + static_cast<size_t>(c1d_own) * k, k, 1,
                                static_cast<const int64_t*>(rs.hsd_seeds.ptr),
                                static_cast<const float*>(rs.hsd_temp.ptr),
                                1, k, kVocabShard, r * kVocabShard, ctx_st);
        } else {
            launch_gather_bf16_rows_i64(ctx_st, rs.markov_w1.ptr,
                                        static_cast<const int64_t*>(rs.hsd_anc.ptr),
                                        rs.hsd_markov_emb[0].ptr, n_req, kMarkovRank, kVocabSize);
        }
        cudaEventRecord(rs.ev_noise_done, ctx_st);

        // H4. 3-Layer DSpark Transformer (mtp.0..2) — Hopper C1 megakernel (c1d_k7) or standard TP4 path!
        if (use_c1d) {
            if (r == c1d_own) {
                launch_mhc_init_mix(st, static_cast<float*>(rs.post_a.ptr),
                                    static_cast<float*>(rs.comb_a.ptr),
                                    static_cast<float*>(rs.pre_a.ptr), Rd);
            }
            FprC1mRunArgs dra{call, rs.c1.c1d_pack[c1d_own].ptr, kDSparkBlocks, 1};
            kernels.c1d_run(&dra);
            auto& DB = rs.c1.c1d_s;
            FprMhcfFrowArgs fr{call, DB.chain[10].ptr, DB.chain[1].ptr,
                               static_cast<float*>(DB.chain[5].ptr),
                               static_cast<float*>(DB.chain[6].ptr),
                               static_cast<float*>(DB.chain[4].ptr),
                               static_cast<const float*>(rs.dspark_final_norm.ptr), kRmsEps,
                               rs.rs_a.ptr,
                               static_cast<uint8_t*>(rs.hsd_hd_all.ptr) + static_cast<size_t>(c1d_own) * Rd * kHidden * 2,
                               nullptr, Rd};
            kernels.mhcf_frow(&fr);
        } else {
        constexpr int32_t kC1Ncta = 16;
        constexpr int32_t kRslGrid = 396;
        const uint32_t c1_sigs = static_cast<uint32_t>(W * kC1Ncta);
        const bool d_use_rsl = (Tall <= 2048);
        launch_mhc_init_mix(st, static_cast<float*>(rs.post_a.ptr),
                            static_cast<float*>(rs.comb_a.ptr),
                            static_cast<float*>(rs.pre_a.ptr), Rd);
        void* cur_rs = rs.hsd_X0.ptr;
        void* nxt_rs = rs.rs_a.ptr;
        float* cur_post = static_cast<float*>(rs.post_a.ptr);
        float* nxt_post = static_cast<float*>(rs.post_b.ptr);
        float* cur_comb = static_cast<float*>(rs.comb_a.ptr);
        float* nxt_comb = static_cast<float*>(rs.comb_b.ptr);
        float* cur_pre = static_cast<float*>(rs.pre_a.ptr);
        float* nxt_pre = static_cast<float*>(rs.pre_b.ptr);
        bool mhc_pending = false;
        auto sync_dmhc = [&]() {
            if (mhc_pending) { cudaStreamWaitEvent(st, rs.ev_mhc_done, 0); mhc_pending = false; }
        };
        auto finish_dmhc_on_side = [&](const DevBuf& fnf, const DevBuf& sc, const DevBuf& bs, void* out_rs) {
            FprMhcfFmixArgs fm{side_call, out_rs, static_cast<const float*>(fnf.ptr),
                               static_cast<float*>(rs.mhc_scratch.ptr), Rd, 0};
            kernels.mhcf_fmix(&fm);
            FprMhcfFbMixArgs fbm{side_call, static_cast<float*>(rs.mhc_scratch.ptr),
                                 static_cast<const float*>(sc.ptr), static_cast<const float*>(bs.ptr),
                                 kRmsEps, kHcEps, kHcSinkhornIters, nxt_pre, nxt_post, nxt_comb, Rd};
            kernels.mhcf_fb_mix(&fbm);
            cudaEventRecord(rs.ev_mhc_done, side);
            mhc_pending = true;
            std::swap(cur_post, nxt_post);
            std::swap(cur_comb, nxt_comb);
            std::swap(cur_pre, nxt_pre);
        };
        auto finish_dmhc = [&](const DevBuf& fnf, const DevBuf& sc, const DevBuf& bs, void* out_rs) {
            cudaEventRecord(rs.ev_frow_done, st);
            cudaStreamWaitEvent(side, rs.ev_frow_done, 0);
            cur_rs = out_rs;
            nxt_rs = (cur_rs == rs.rs_a.ptr) ? rs.rs_b.ptr : rs.rs_a.ptr;
            finish_dmhc_on_side(fnf, sc, bs, out_rs);
        };

        for (int bi = 0; bi < kDSparkBlocks; ++bi) {
            const LayerWeights& db = rs.dspark_blocks[bi];
            // A. Pre-Attention mHC (bi==0: identity on X0; bi>0: fused mhcf.frow_rs from previous block's MoE!)
            sync_dmhc();
            if (bi == 0) {
                FprMhcfFrowArgs fr{call, rs.zero_y.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                                   static_cast<const float*>(db.na.ptr), kRmsEps, nxt_rs, rs.x_buf.ptr, nullptr, Rd};
                kernels.mhcf_frow(&fr);
            } else if (d_use_rsl) {
                FprMhcfFrowRslArgs frl{};
                frl.c = call; frl.Y = rs.moe_yout.ptr;
                frl.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
                frl.sh = rs.sh_out.ptr; frl.lbuf = rs.rs_lamport.ptr;
                frl.tick = static_cast<const uint32_t*>(rs.rs_ltick.ptr);
                frl.gr = rs.ag_route.ptr; frl.rs = cur_rs;
                frl.post = cur_post; frl.comb = cur_comb; frl.lag = cur_pre;
                frl.normw = static_cast<const float*>(db.na.ptr); frl.norm_eps = kRmsEps;
                frl.R = Rd; frl.xn = nxt_rs; frl.out = rs.x_buf.ptr; frl.ptok_o = nullptr;
                kernels.mhcf_frow_rsl(&frl);
            } else {
                FprMhcfFrowRsArgs frs{};
                frs.c = call; frs.slots = rs.rs_c1_recv.ptr; frs.slots_f32 = 0; frs.R = Rd;
                frs.flag = ctx.rs_c1_fl_ptrs[r]; frs.epoch = static_cast<const uint32_t*>(rs.rs_c1_epoch.ptr);
                frs.signals = c1_sigs; frs.rs = cur_rs; frs.post = cur_post; frs.comb = cur_comb; frs.lag = cur_pre;
                frs.normw = static_cast<const float*>(db.na.ptr); frs.norm_eps = kRmsEps;
                frs.xn = nxt_rs; frs.out = rs.x_buf.ptr; frs.ptok_o = nullptr;
                kernels.mhcf_frow_rs(&frs);
            }
            cur_rs = nxt_rs;
            nxt_rs = (cur_rs == rs.rs_a.ptr) ? rs.rs_b.ptr : rs.rs_a.ptr;

            // B. DSpark Attention (R12 HSD_DENSE_FP8_MINR=192: FP8 DeepGEMM >=192, BF16 [128,192), w8a16 <128)
            if (Rd >= 192 && db.wqkv_a_fp8.ptr && db.wqkv_a_sfb.ptr && kernels.dg_fp8_gemm_nt) {
                mm_fp8_or_bf16(rs, st, Rd, kQLora + kKvLora, kHidden,
                               rs.x_buf.ptr, db.wqkv_a, db.wqkv_a_fp8, db.wqkv_a_sfb,
                               rs.qkv_a.ptr, rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr), 64);
            } else if (Rd >= 128) {
                rs.lt.gemm_bf16_tn(st, Rd, kQLora + kKvLora, kHidden,
                                   rs.x_buf.ptr, kHidden, db.wqkv_a.ptr, kHidden,
                                   rs.qkv_a.ptr, kQLora + kKvLora);
            } else {
                FprW8a16GemmArgs wg{};
                wg.call = call; wg.x = rs.x_buf.ptr; wg.ntok = Rd; wg.kx = kHidden; wg.x_ld = kHidden;
                wg.packed = static_cast<const uint8_t*>(db.wqkv_a_w8.ptr); wg.nchunk = 40; wg.tiles = 7;
                wg.y = rs.qkv_a.ptr; wg.ldy = 1792; wg.y_cols = 1792; wg.splits = 8;
                wg.ws = static_cast<float*>(rs.w8_ws.ptr); wg.ws_floats = 4259840;
                wg.cnt = static_cast<int32_t*>(db.w8_cnt_qkv.ptr); wg.cnt_n = 7;
                kernels.w8a16_gemm(&wg);
            }
            finish_dmhc(db.fa_fnf, db.sa, db.ba, cur_rs);
            {
                FprAttnDenseNormRope2Args a{};
                a.call = call;
                a.xq = rs.qkv_a.ptr; a.ldxq = 1792; a.wq = static_cast<const float*>(db.q_norm.ptr);
                a.oq = rs.q_normed.ptr; a.ldoq = kQLora; a.dq = kQLora;
                a.xk = static_cast<const uint8_t*>(rs.qkv_a.ptr) + kQLora * 2; a.ldxk = 1792;
                a.wk = static_cast<const float*>(db.kv_norm.ptr);
                a.ok = rs.kv_normed.ptr; a.ldok = kKvLora; a.dk = kKvLora;
                a.rows = Rd; a.eps = kRmsEps;
                a.pos = static_cast<const int64_t*>(rs.hsd_q_pos.ptr); a.cos_sin = cs0;
                kernels.attn_norm_rope2(&a);
            }
            if (Rd >= 128 && db.wq_b_fp8.ptr && db.wq_b_sfb.ptr && kernels.dg_fp8_gemm_nt) {
                mm_fp8_or_bf16(rs, st, Rd, kNumHeads * kHeadDim, kQLora,
                               rs.q_normed.ptr, db.wq_b, db.wq_b_fp8, db.wq_b_sfb,
                               rs.q_buf.ptr, rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr), 64);
                FprAttnDenseRopeQInsertArgs ra{};
                ra.call = call; ra.q = rs.q_buf.ptr; ra.kv = rs.kv_normed.ptr;
                ra.pos = static_cast<const int64_t*>(rs.hsd_q_pos.ptr); ra.cos_sin = cs0;
                ra.slot_mapping = static_cast<const int64_t*>(rs.hsd_q_slot.ptr);
                ra.cache = static_cast<uint8_t*>(rs.win_pools[kNumLayers + bi].ptr);
                ra.t = Rd; ra.nh = kNumHeads; ra.page_stride = kWinLayerPageBytes; ra.shift = 5; ra.do_insert = 1;
                kernels.attn_rope_q_insert(&ra);
            } else {
                FprW8a16GemmArgs wg{};
                wg.call = call; wg.x = rs.q_normed.ptr; wg.ntok = Rd; wg.kx = kQLora; wg.x_ld = kQLora;
                wg.packed = static_cast<const uint8_t*>(db.wq_b_w8.ptr); wg.nchunk = 10; wg.tiles = 128;
                wg.y = rs.q_buf.ptr; wg.ldy = 32768; wg.y_cols = 32768; wg.splits = 1;
                wg.pos = static_cast<const int64_t*>(rs.hsd_q_pos.ptr); wg.cs = cs0;
                wg.kv = rs.kv_normed.ptr; wg.slot = static_cast<const int64_t*>(rs.hsd_q_slot.ptr);
                wg.cache = static_cast<uint8_t*>(rs.win_pools[kNumLayers + bi].ptr);
                wg.page_stride = kWinLayerPageBytes; wg.shift = 5;
                kernels.w8a16_gemm(&wg);
            }
            {
                const int32_t n_parts = fpr_flashmla_sm90_num_sm_parts(132, 1, kNumHeads);
                FprFlashMlaSparseDecodeArgs fa{};
                fa.call = call; fa.b = Rd; fa.s_q = 1; fa.h_q = kNumHeads; fa.d_qk = kHeadDim; fa.d_v = kHeadDim;
                fa.kv_format = FPR_FMLA_FMT_V4; fa.num_blocks = static_cast<int32_t>(win_pages);
                fa.page_block_size = kWinPageTokens; fa.topk = kHsdIdxW; fa.num_sms = 132; fa.sm_scale = kSmScale;
                fa.q = rs.q_buf.ptr; fa.kv = rs.win_pools[kNumLayers + bi].ptr;
                fa.indices = static_cast<const int32_t*>(rs.hsd_idx.ptr);
                fa.topk_length = static_cast<const int32_t*>(rs.hsd_lens.ptr) + static_cast<size_t>(k) * kHsdMaxRdPerRank;
                fa.attn_sink = static_cast<const float*>(db.sink.ptr);
                fa.stride_q_b = 32768; fa.stride_q_s_q = 32768; fa.stride_q_h_q = 512;
                fa.stride_kv_block = kWinLayerPageBytes; fa.stride_kv_row = kKvBytesPerTokV4;
                fa.stride_indices_b = kHsdIdxW; fa.stride_indices_s_q = kHsdIdxW;
                fa.out = rs.o_buf.ptr; fa.stride_o_b = 32768; fa.stride_o_s_q = 32768; fa.stride_o_h_q = 512;
                fa.lse = static_cast<float*>(rs.fmla_lse.ptr);
                fa.compute_sched_meta = (bi == 0) ? 1 : 0;
                fa.num_sm_parts = n_parts;
                fa.tile_scheduler_metadata = static_cast<int32_t*>(rs.hsd_d_sched_meta.ptr);
                fa.num_splits = static_cast<int32_t*>(rs.hsd_d_num_splits.ptr);
                fa.lse_accum = static_cast<float*>(rs.fmla_lse_accum.ptr);
                fa.o_accum = static_cast<float*>(rs.fmla_o_accum.ptr);
                kernels.fmla_sparse_decode(&fa);
            }
            if (Rd >= 64 && db.wo_a_fp8.ptr && db.wo_a_sfb.ptr && kernels.dg_fp8_einsum &&
                db.wo_b_fp8.ptr && db.wo_b_sfb.ptr && kernels.dg_fp8_gemm_nt) {
                const int32_t sfa_stride = ((Rd + 3) / 4) * 4;
                if (kernels.ropeq64_inv_rope_fp8_quant) {
                    FprRopeq64InvRopeFp8QuantArgs rq{call, rs.o_buf.ptr, 32768, 512,
                                                     static_cast<const int64_t*>(rs.hsd_q_pos.ptr), cs0, 64,
                                                     Rd, kOGroups, static_cast<uint8_t*>(rs.dg_act_fp8.ptr),
                                                     static_cast<float*>(rs.dg_sfa.ptr)};
                    kernels.ropeq64_inv_rope_fp8_quant(&rq);
                } else {
                    launch_inv_rope_fp8_quant_128_bghk(st, rs.o_buf.ptr, static_cast<const int64_t*>(rs.hsd_q_pos.ptr), cs0,
                                                       rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr),
                                                       Rd, kOGroups, 4096, sfa_stride);
                }
                FprDgEinsumArgs ea{};
                ea.call = call;
                ea.a = {rs.dg_act_fp8.ptr, {Rd, kOGroups, 4096, 0}, {4096, Rd * 4096, 1, 0}, 3, FPR_DG_E4M3};
                ea.sfa = {rs.dg_sfa.ptr, {Rd, kOGroups, 32, 0}, {1, 32 * sfa_stride, sfa_stride, 0}, 3, FPR_DG_F32};
                ea.b = {db.wo_a_fp8.ptr, {kOGroups, kOLora, 4096, 0}, {kOLora * 4096, 4096, 1, 0}, 3, FPR_DG_E4M3};
                ea.sfb = {db.wo_a_sfb.ptr, {kOGroups, kOLora / 128, 32, 0}, {(kOLora / 128) * 32, 32, 1, 0}, 3, FPR_DG_F32};
                ea.d = {rs.o_a_buf.ptr, {Rd, kOGroups, kOLora, 0}, {kOGroups * kOLora, kOLora, 1, 0}, 3, FPR_DG_BF16};
                ea.num_sms = dg_opt_sms(Rd, kOLora, 4096);
                kernels.dg_fp8_einsum(&ea);
                mm_fp8_or_bf16(rs, st, Rd, kHidden, kOGroups * kOLora,
                               rs.o_a_buf.ptr, db.wo_b, db.wo_b_fp8, db.wo_b_sfb,
                               rs.y_buf.ptr, rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr), 64);
            } else {
                FprW8a16GemmArgs wga{};
                wga.call = call; wga.x = rs.o_buf.ptr; wga.ntok = Rd; wga.kx = 32768; wga.x_ld = 32768;
                wga.packed = static_cast<const uint8_t*>(db.wo_a_w8.ptr); wga.nchunk = 32; wga.tiles = 32;
                wga.y = rs.o_a_buf.ptr; wga.ldy = 8192; wga.y_cols = 8192;
                wga.rows_per_group = 1024; wga.kx_per_group = 4096; wga.splits = 4;
                wga.inv_pos = static_cast<const int64_t*>(rs.hsd_q_pos.ptr); wga.cs = cs0;
                wga.ws = static_cast<float*>(rs.w8_ws.ptr); wga.ws_floats = 4259840;
                wga.cnt = static_cast<int32_t*>(db.w8_cnt_woa.ptr); wga.cnt_n = 32;
                kernels.w8a16_gemm(&wga);

                FprW8a16GemmArgs wgb{};
                wgb.call = call; wgb.x = rs.o_a_buf.ptr; wgb.ntok = Rd; wgb.kx = 8192; wgb.x_ld = 8192;
                wgb.packed = static_cast<const uint8_t*>(db.wo_b_w8.ptr); wgb.nchunk = 64; wgb.tiles = 20;
                wgb.y = rs.y_buf.ptr; wgb.ldy = kHidden; wgb.y_cols = kHidden; wgb.splits = 6;
                wgb.ws = static_cast<float*>(rs.w8_ws.ptr); wgb.ws_floats = 4259840;
                wgb.cnt = static_cast<int32_t*>(db.w8_cnt_wob.ptr); wgb.cnt_n = 20;
                kernels.w8a16_gemm(&wgb);
            }

            // C. Pre-FFN mHC (defer fmix+fb_mix onto side_stream after sh2!)
            sync_dmhc();
            {
                FprMhcfFrowArgs fr{call, rs.y_buf.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                                   static_cast<const float*>(db.nf.ptr), kRmsEps, nxt_rs, rs.x_buf.ptr, nullptr, Rd};
                kernels.mhcf_frow(&fr);
                cur_rs = nxt_rs;
                nxt_rs = (cur_rs == rs.rs_a.ptr) ? rs.rs_b.ptr : rs.rs_a.ptr;
            }

            // D. 128-Expert Top-3 Router + High-CTA NVLink AG (comm_c1.ag_push2v_wait)
            rs.lt.gemm_bf16_tn_f32out(st, Rd, kDSparkExperts, kHidden,
                                      rs.x_buf.ptr, kHidden, db.gate_w.ptr, kHidden,
                                      static_cast<float*>(rs.gate_logits.ptr), kDSparkExperts);
            launch_router_top3_128(st, static_cast<const float*>(rs.gate_logits.ptr),
                                   static_cast<const float*>(db.gate_b.ptr),
                                   static_cast<uint8_t*>(rs.route_row.ptr), Rd, kRouteScale,
                                   static_cast<const uint8_t*>(rs.hsd_valid_d.ptr));
            {
                const bool use_d24 = (Rd >= 120);
                const int32_t kDAgNcta = use_d24 ? 24 : 16;
                uint32_t* const* d_fl = use_d24 ? ctx.ag_c1_fl_d24_ptrs : ctx.ag_c1_fl_ptrs;
                uint32_t* d_ep = static_cast<uint32_t*>(use_d24 ? rs.ag_c1_epoch_d24.ptr : rs.ag_c1_epoch.ptr);
                uint32_t* d_tk = static_cast<uint32_t*>(rs.ag_c1_ticket.ptr) + kNumLayers + (use_d24 ? kDSparkBlocks : 0) + bi;
                FprCommC1AgPush2vWaitArgs ag{};
                ag.c = call;
                ag.src = rs.x_buf.ptr; ag.src2 = rs.route_row.ptr;
                ag.R = Rd; ag.RB = kHidden * 2; ag.RB2 = 64; ag.ncta = kDAgNcta;
                for (int j = 0; j < W; ++j) {
                    ag.bufs[j] = ctx.ag_x_ptrs[j];
                    ag.bufs2[j] = ctx.ag_rt_ptrs[j];
                    ag.flags[j] = d_fl[j];
                }
                ag.epoch = d_ep;
                ag.myflag = d_fl[r];
                ag.ticket = d_tk;
                ag.signals = static_cast<uint32_t>(W * kDAgNcta);
                kernels.comm_c1_ag_push2v_wait(&ag);
            }

            // E. Overlapped quant_tok + Pre-FFN fmix || route2r, gather_q8, then Shared Expert (side) || 128-Expert FP4 MoE (st)
            auto launch_dspark_shared = [&]() {
                static const int32_t kDShFp8MinT = []() {
                    const char* e = std::getenv("FPR_PURE_SH_FP8_MIN_T");
                    return (e && *e) ? std::atoi(e) : 1536;
                }();
                mm_fp8_or_bf16(rs, side, Tall, 2 * kSharedInterLocal, kHidden,
                               rs.ag_x.ptr, db.sw13, db.sw13_fp8, db.sw13_sfb,
                               rs.sh_gu.ptr, rs.dg_sh_act_fp8.ptr, static_cast<float*>(rs.dg_sh_sfa.ptr), kDShFp8MinT);
                bool sw2_ok = false;
                if (Tall >= kDShFp8MinT && db.sw2_fp8.ptr && db.sw2_sfb.ptr && kernels.dg_fp8_gemm_nt) {
                    const int32_t sfa_s = ((Tall + 3) / 4) * 4;
                    FprCommC1SwigluAqArgs saq{side_call, rs.sh_gu.ptr, rs.dg_sh_act_fp8.ptr,
                                              static_cast<float*>(rs.dg_sh_sfa.ptr), Tall, 0};
                    kernels.comm_c1_swiglu_aq128_576(&saq);
                    FprDgGemmArgs a{};
                    a.call = side_call;
                    a.a = {rs.dg_sh_act_fp8.ptr, {Tall, 640, 0, 0}, {640, 1, 0, 0}, 2, FPR_DG_E4M3};
                    a.sfa = {rs.dg_sh_sfa.ptr, {Tall, 5, 0, 0}, {1, sfa_s, 0, 0}, 2, FPR_DG_F32};
                    a.b = {db.sw2_fp8.ptr, {kHidden, 640, 0, 0}, {640, 1, 0, 0}, 2, FPR_DG_E4M3};
                    a.sfb = {db.sw2_sfb.ptr, {kHidden / 128, 5, 0, 0}, {5, 1, 0, 0}, 2, FPR_DG_F32};
                    a.d = {rs.sh_out.ptr, {Tall, kHidden, 0, 0}, {kHidden, 1, 0, 0}, 2, FPR_DG_BF16};
                    a.num_sms = dg_opt_sms(Tall, kHidden, 640);
                    if (kernels.dg_fp8_gemm_nt(&a) == FPR_OK) sw2_ok = true;
                }
                if (!sw2_ok) {
                    MoeV4SwigluArgs swa{side_call, rs.sh_gu.ptr, rs.sh_h.ptr, Tall, kSharedInterLocal};
                    kernels.moe_v4_swiglu(&swa);
                    rs.lt.gemm_bf16_tn(side, Tall, kHidden, kSharedInterLocal,
                                       rs.sh_h.ptr, kSharedInterLocal, db.sw2.ptr, kSharedInterLocal,
                                       rs.sh_out.ptr, kHidden);
                }
                cudaEventRecord(rs.ev_sh_done, side);
            };
            cudaEventRecord(rs.ev_ag_done, st);
            cudaStreamWaitEvent(side, rs.ev_ag_done, 0);
            if (d_use_rsl) {
                static const int kDShDefer = []() {
                    const char* e = std::getenv("FPR_PURE_SH_DEFER");
                    return (e && *e) ? std::atoi(e) : 1;
                }();
                FprMoeX2QuantTokArgs qta{side_call, rs.ag_x.ptr, Tall, rs.moe_img.ptr, static_cast<int64_t>(rs.moe_img.bytes)};
                kernels.moe_x2_quant_tok(&qta);
                cudaEventRecord(rs.ev_qt_done, side);
                // Run Pre-FFN fmix+fb_mix BEFORE sh13/sh2 so ev_mhc_done finishes during route2r+gather_q8 (0 sync_dmhc stall!)
                finish_dmhc_on_side(db.ff_fnf, db.sf, db.bf, cur_rs);
                if (kDShDefer == 0) launch_dspark_shared();

                MoeV4Route2rArgs r2{};
                r2.call = call; r2.rows = rs.ag_route.ptr; r2.T = Tall;
                r2.ecs = rs.moe_ecs.ptr; r2.t1 = rs.moe_t1.ptr; r2.t2 = rs.moe_t2.ptr;
                r2.counts = static_cast<int32_t*>(rs.moe_counts.ptr);
                r2.slotmap = static_cast<int32_t*>(rs.moe_slotmap.ptr);
                r2.ecs_bytes = static_cast<int64_t>(rs.moe_ecs.bytes);
                r2.t1_bytes = static_cast<int64_t>(rs.moe_t1.bytes);
                r2.t2_bytes = static_cast<int64_t>(rs.moe_t2.bytes);
                r2.counts_n = 16; r2.slotmap_n = static_cast<int64_t>(Tall) * kTopKExperts;
                r2.grid = 0; r2.pdl = 3; r2.one_max_t = 2048;
                kernels.moe_v4r_route2r(&r2);

                cudaStreamWaitEvent(st, rs.ev_qt_done, 0);
                FprMoeX2GatherQ8Args gq8{call, rs.moe_ecs.ptr, static_cast<const int32_t*>(rs.moe_counts.ptr),
                                        rs.moe_img.ptr, static_cast<int64_t>(rs.moe_img.bytes), Tall, 0, 0};
                kernels.moe_x2_gather_q8(&gq8);
                if (kDShDefer != 0) {
                    cudaEventRecord(rs.ev_sh_go, st);
                    cudaStreamWaitEvent(side, rs.ev_sh_go, 0);
                    launch_dspark_shared();
                }

                FprMoeX2RunArgs x2{};
                x2.call = call;
                x2.w13 = static_cast<const uint8_t*>(db.w13.ptr); x2.s13 = static_cast<const uint8_t*>(db.s13.ptr);
                x2.w2 = static_cast<const uint8_t*>(db.w2.ptr); x2.s2 = static_cast<const uint8_t*>(db.s2.ptr);
                x2.E = kDSparkExperts; x2.x = rs.ag_x.ptr; x2.T = Tall;
                x2.ecs = rs.moe_ecs.ptr; x2.counts = static_cast<const int32_t*>(rs.moe_counts.ptr);
                x2.img = rs.moe_img.ptr; x2.img_bytes = static_cast<int64_t>(rs.moe_img.bytes);
                x2.himg = rs.moe_himg.ptr; x2.himg_bytes = static_cast<int64_t>(rs.moe_himg.bytes);
                x2.yout = rs.moe_yout.ptr; x2.ctr = static_cast<int32_t*>(rs.moe_ctr.ptr);
                kernels.moe_x2_gemm12_w4a8(&x2);

                cudaStreamWaitEvent(st, rs.ev_sh_done, 0);
                FprCommC1RsCpushlArgs rlp{};
                rlp.c = call; rlp.Y = rs.moe_yout.ptr;
                rlp.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
                rlp.sh = rs.sh_out.ptr; rlp.out = nullptr; rlp.gr = rs.ag_route.ptr;
                rlp.tick = static_cast<uint32_t*>(rs.rs_ltick.ptr);
                rlp.R = Rd; rlp.H = kHidden; rlp.grid = kRslGrid;
                for (int j = 0; j < W; ++j) rlp.lbufs[j] = ctx.rs_lamport_ptrs[j];
                kernels.comm_c1_rs_cpushl_push(&rlp);
            } else {
                finish_dmhc_on_side(db.ff_fnf, db.sf, db.bf, cur_rs);
                launch_dspark_shared();
                // Tall > 2048 (e.g. D_pad=80 k=7 -> Rd=560, Tall=2240): 2 chunks of <= 1280 + moe_v4.combine + rs_pushv!
                constexpr int32_t kDChunk = 1280;
                bool waited_sh = false;
                for (int32_t t0 = 0; t0 < Tall; t0 += kDChunk) {
                    const int32_t ct = std::min(kDChunk, Tall - t0);
                    const void* x_c = static_cast<const uint8_t*>(rs.ag_x.ptr) + static_cast<size_t>(t0) * kHidden * 2;
                    const void* rt_c = static_cast<const uint8_t*>(rs.ag_route.ptr) + static_cast<size_t>(t0) * 64;
                    const void* sh_c = static_cast<const uint8_t*>(rs.sh_out.ptr) + static_cast<size_t>(t0) * kHidden * 2;
                    void* part_c = static_cast<uint8_t*>(rs.moe_part.ptr) + static_cast<size_t>(t0) * kHidden * 2;

                    MoeV4Route2rArgs r2{};
                    r2.call = call; r2.rows = rt_c; r2.T = ct;
                    r2.ecs = rs.moe_ecs.ptr; r2.t1 = rs.moe_t1.ptr; r2.t2 = rs.moe_t2.ptr;
                    r2.counts = static_cast<int32_t*>(rs.moe_counts.ptr);
                    r2.slotmap = static_cast<int32_t*>(rs.moe_slotmap.ptr);
                    r2.ecs_bytes = static_cast<int64_t>(rs.moe_ecs.bytes);
                    r2.t1_bytes = static_cast<int64_t>(rs.moe_t1.bytes);
                    r2.t2_bytes = static_cast<int64_t>(rs.moe_t2.bytes);
                    r2.counts_n = 16; r2.slotmap_n = static_cast<int64_t>(ct) * kTopKExperts;
                    r2.grid = 0; r2.pdl = 3; r2.one_max_t = 2048;
                    kernels.moe_v4r_route2r(&r2);

                    FprMoeX2RunArgs x2{};
                    x2.call = call;
                    x2.w13 = static_cast<const uint8_t*>(db.w13.ptr); x2.s13 = static_cast<const uint8_t*>(db.s13.ptr);
                    x2.w2 = static_cast<const uint8_t*>(db.w2.ptr); x2.s2 = static_cast<const uint8_t*>(db.s2.ptr);
                    x2.E = kDSparkExperts; x2.x = x_c; x2.T = ct;
                    x2.ecs = rs.moe_ecs.ptr; x2.counts = static_cast<const int32_t*>(rs.moe_counts.ptr);
                    x2.img = rs.moe_img.ptr; x2.img_bytes = static_cast<int64_t>(rs.moe_img.bytes);
                    x2.himg = rs.moe_himg.ptr; x2.himg_bytes = static_cast<int64_t>(rs.moe_himg.bytes);
                    x2.yout = rs.moe_yout.ptr; x2.ctr = static_cast<int32_t*>(rs.moe_ctr.ptr);
                    kernels.moe_x2_run_w4a8(&x2);

                    if (!waited_sh) {
                        cudaStreamWaitEvent(st, rs.ev_sh_done, 0);
                        waited_sh = true;
                    }
                    MoeV4CombineArgs cb{};
                    cb.call = call; cb.Y = rs.moe_yout.ptr;
                    cb.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
                    cb.sh = sh_c; cb.out = part_c; cb.T = ct;
                    kernels.moe_v4_combine(&cb);
                }
                FprCommC1RsPushvArgs rsp{};
                rsp.c = call; rsp.part = rs.moe_part.ptr; rsp.gr = rs.ag_route.ptr;
                rsp.R = Rd; rsp.H = kHidden; rsp.ncta = kC1Ncta;
                for (int j = 0; j < W; ++j) {
                    rsp.bufs[j] = ctx.rs_c1_recv_ptrs[j];
                    rsp.flags[j] = ctx.rs_c1_fl_ptrs[j];
                }
                rsp.epoch = static_cast<uint32_t*>(rs.rs_c1_epoch.ptr);
                kernels.comm_c1_rs_pushv(&rsp);
            }
        }

        // Final DSpark mHC collapse + mtp.2.norm.weight fused with bi=2 RS -> rs.hsd_hd_own [Rd, 5120]
        sync_dmhc();
        if (d_use_rsl) {
            FprMhcfFrowRslArgs frl{};
            frl.c = call; frl.Y = rs.moe_yout.ptr;
            frl.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
            frl.sh = rs.sh_out.ptr; frl.lbuf = rs.rs_lamport.ptr;
            frl.tick = static_cast<const uint32_t*>(rs.rs_ltick.ptr);
            frl.gr = rs.ag_route.ptr; frl.rs = cur_rs;
            frl.post = cur_post; frl.comb = cur_comb; frl.lag = cur_pre;
            frl.normw = static_cast<const float*>(rs.dspark_final_norm.ptr); frl.norm_eps = kRmsEps;
            frl.R = Rd; frl.xn = nxt_rs; frl.out = rs.hsd_hd_own.ptr; frl.ptok_o = nullptr;
            kernels.mhcf_frow_rsl(&frl);
        } else {
            FprMhcfFrowRsArgs frs{};
            frs.c = call; frs.slots = rs.rs_c1_recv.ptr; frs.slots_f32 = 0; frs.R = Rd;
            frs.flag = ctx.rs_c1_fl_ptrs[r]; frs.epoch = static_cast<const uint32_t*>(rs.rs_c1_epoch.ptr);
            frs.signals = c1_sigs; frs.rs = cur_rs; frs.post = cur_post; frs.comb = cur_comb; frs.lag = cur_pre;
            frs.normw = static_cast<const float*>(rs.dspark_final_norm.ptr); frs.norm_eps = kRmsEps;
            frs.xn = nxt_rs; frs.out = rs.hsd_hd_own.ptr; frs.ptok_o = nullptr;
            kernels.mhcf_frow_rs(&frs);
        }
        }  // end !use_c1d
        hmark(4); hadd(3, 3, 4);

        // H5. TP4 Draft LM Head + k-Step Sequential Markov Sampling (fused 1-kernel dtail for C1, else FP8/BF16 + sampler!)
        const int32_t sink_slot = r * kHsdMaxSlotsP1 + kHsdMaxSlots;
        if (use_c1_dtail) {
            cudaStreamWaitEvent(st, rs.ev_noise_done, 0);
            hmark(5); hadd(4, 4, 5);
            FprDtailArgs da{};
            da.c = call;
            da.hd = static_cast<const uint8_t*>(rs.hsd_hd_all.ptr) + static_cast<size_t>(c1d_own) * Rd * kHidden * 2;
            da.R = Rd;
            da.wq = rs.head_fp8.ptr;
            da.ws = static_cast<const float*>(rs.head_scale.ptr);
            da.loc = kVocabShard; da.vstart = r * kVocabShard;
            da.w2 = rs.markov_w2.ptr; da.w1 = rs.markov_w1.ptr;
            da.bias0 = rs.hsd_markov_bias.ptr; da.bias0_rs = kVocabShard;
            da.noise = static_cast<const float*>(rs.hsd_noise.ptr);
            da.nz_s0 = kVocabShard; da.nz_s1 = kVocabShard;
            da.idx = static_cast<const int32_t*>(rs.hsd_dmi.ptr) + static_cast<size_t>(c1d_own) * k;
            da.idx_s0 = k; da.idx_s1 = 1;
            da.temp = static_cast<const float*>(rs.hsd_temp.ptr);
            da.cache = rs.hsd_cache_bf16.ptr;
            da.c_s0 = static_cast<int64_t>(kMaxSpecK) * kVocabShard; da.c_s1 = kVocabShard;
            da.tokens = static_cast<int64_t*>(rs.hsd_draft_toks.ptr) + static_cast<size_t>(c1d_own) * 8;
            da.tok_s0 = 8;
            da.tlogit = static_cast<float*>(rs.hsd_vp_logit.ptr);
            da.lse = static_cast<float*>(rs.hsd_vp_lse.ptr);
            da.vp_s0 = kMaxSpecK; da.sink = sink_slot;
            da.base_out = nullptr;
            da.part = static_cast<float*>(rs.c1.dtail_part.ptr);
            da.bar = static_cast<uint64_t*>(rs.c1.dtail_bar_d.ptr);
            da.xloc = static_cast<float*>(rs.c1.dtail_xloc.ptr);
            for (int j = 0; j < W; ++j) da.xpeers[j] = static_cast<float*>(ranks[j]->c1.dtail_xloc.ptr);
            da.n = 1; da.k = k; da.markov = 1;
            kernels.dtail_run(&da);
            hmark(6); hadd(5, 5, 6);
        } else {
        if (!use_c1d) {
            launch_p2p_allgather_bytes(st, r, W, rs.hsd_hd_own.ptr, hp.hd_all_ptrs, hp.ag_fl_ptrs,
                                       static_cast<uint32_t*>(rs.hsd_ag_epoch.ptr),
                                       static_cast<size_t>(Rd) * kHidden * 2);
        }
        {
            const int32_t Td = n_req * k;
            bool d_fp8_ok = false;
            if (Td >= 64 && kernels.comm_c1_quant_rows && rs.head_fp8.ptr) {
                FprCommC1QuantRowsArgs qa{call, rs.hsd_hd_all.ptr, rs.hsd_h_fp8.ptr, static_cast<float*>(rs.hsd_h_scale.ptr), Td, kHidden};
                if (kernels.comm_c1_quant_rows(&qa) == FPR_OK &&
                    rs.lt.gemm_fp8_rowwise_tn(st, Td, kVocabShard, kHidden,
                                              rs.hsd_h_fp8.ptr, kHidden, static_cast<const float*>(rs.hsd_h_scale.ptr),
                                              rs.head_fp8.ptr, kHidden, static_cast<const float*>(rs.head_scale.ptr),
                                              rs.hsd_d_logits.ptr, kVocabShard)) {
                    d_fp8_ok = true;
                }
            }
            if (!d_fp8_ok) {
                rs.lt.gemm_bf16_tn(st, Td, kVocabShard, kHidden,
                                   rs.hsd_hd_all.ptr, kHidden, rs.head.ptr, kHidden,
                                   rs.hsd_d_logits.ptr, kVocabShard);
            }
        }
        cudaStreamWaitEvent(st, rs.ev_noise_done, 0);
        hmark(5); hadd(4, 4, 5);

        for (int col = 0; col < k; ++col) {
            rs.lt.gemm_bf16_tn(st, n_req, kVocabShard, kMarkovRank,
                               rs.hsd_markov_emb[col & 1].ptr, kMarkovRank,
                               rs.markov_w2.ptr, kMarkovRank,
                               rs.hsd_markov_bias.ptr, kVocabShard);
            const void* base_col = static_cast<const uint8_t*>(rs.hsd_d_logits.ptr) +
                                   static_cast<size_t>(col) * kVocabShard * 2;
            sampler_draft3_local_fused_bf16(static_cast<float*>(rs.hsd_d_out.ptr),
                                            base_col, static_cast<int64_t>(k) * kVocabShard,
                                            rs.hsd_markov_bias.ptr, kVocabShard,
                                            rs.hsd_cache_bf16.ptr, static_cast<int64_t>(kMaxSpecK) * kVocabShard, kVocabShard,
                                            col, static_cast<const int32_t*>(rs.hsd_dmi.ptr) + col, k,
                                            static_cast<const int64_t*>(rs.hsd_dmp.ptr) + col, k,
                                            static_cast<const int64_t*>(rs.hsd_seeds.ptr),
                                            static_cast<const float*>(rs.hsd_temp.ptr),
                                            n_req, kVocabShard, r * kVocabShard, st);
            launch_p2p_allgather_bytes(st, r, W, rs.hsd_d_out.ptr, hp.d_gath_ptrs[col], hp.ag_fl_ptrs,
                                       static_cast<uint32_t*>(rs.hsd_ag_epoch.ptr),
                                       static_cast<size_t>(n_req) * 8 * sizeof(float));
            sampler_draft_combine_bf16(static_cast<const float*>(rs.hsd_d_gath[col].ptr), n_req,
                                       static_cast<int64_t*>(rs.hsd_draft_toks.ptr), 8, col,
                                       rs.hsd_markov_emb[(col + 1) & 1].ptr, kMarkovRank,
                                       rs.markov_w1.ptr,
                                       static_cast<const int32_t*>(rs.hsd_dmi.ptr) + col, k,
                                       static_cast<float*>(rs.hsd_vp_logit.ptr),
                                       static_cast<float*>(rs.hsd_vp_lse.ptr), kMaxSpecK,
                                       sink_slot, W, kMarkovRank, st);
        }
        hmark(6); hadd(5, 5, 6);
        }  // end !use_c1_dtail

        // H6. Update persistent per-slot [last, d_0..d_{k-1}] on ALL 4 GPUs
        cudaMemsetAsync(rs.hsd_num_emitted.ptr, 0, kHsdMaxSlotsP1 * sizeof(int32_t), st);
        hsd_out_glue(static_cast<int64_t*>(rs.hsd_by_slot.ptr), 8,
                     static_cast<const int64_t*>(rs.hsd_last.ptr),
                     static_cast<const int64_t*>(rs.hsd_draft_toks.ptr), 8,
                     static_cast<const int64_t*>(rs.hsd_tb_g_dslot.ptr),
                     static_cast<const int64_t*>(rs.hsd_gns.ptr),
                     n_req, r * D_pad, D_pad,
                     static_cast<const int64_t*>(rs.hsd_tb_seq_of_d.ptr),
                     static_cast<int64_t*>(rs.hsd_next_ids.ptr), 8,
                     static_cast<int32_t*>(rs.hsd_num_emitted.ptr),
                     kHsdMaxSlotsP1, k, st);
        hmark(7); hadd(6, 6, 7);
        };  // end record_hsd_body

        const auto t_hsd_h2d = std::chrono::steady_clock::now();
        static const int kHsdBrk = []() {
            const char* e = std::getenv("FPR_PURE_BREAKDOWN");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        if (kHsdBrk > 0 && (ctx.in->step % kHsdBrk == 0)) {
            if (r == 0) for (int i = 0; i < 8; ++i) cudaEventCreate(&h_ev[i]);
            record_hsd_body(true);
            cudaStreamSynchronize(st);
            if (r == 0) {
                for (int i = 0; i < 8; ++i) cudaEventDestroy(h_ev[i]);
                std::fprintf(stderr, "[HSD_BRK] S_pad=%d D_pad=%d NT=%d | vhead=%.2f verify=%.2f post+h1=%.2f dspark3=%.2f dhead=%.2f markov7=%.2f glue=%.2f | sum=%.2fms\n",
                             S_pad, D_pad, NT, h_acc[0], h_acc[1], h_acc[2], h_acc[3], h_acc[4], h_acc[5], h_acc[6],
                             h_acc[0]+h_acc[1]+h_acc[2]+h_acc[3]+h_acc[4]+h_acc[5]+h_acc[6]);
            }
        } else if (use_graph) {
            const uint64_t hkey = (use_c1d ? (static_cast<uint64_t>(c1d_own + 1) << 56) : 0ULL) |
                                  (static_cast<uint64_t>(k) << 48) |
                                  (static_cast<uint64_t>(S_pad) << 32) |
                                  (static_cast<uint64_t>(D_pad) << 16) |
                                  static_cast<uint64_t>(NT);
            cudaGraphExec_t hexec = rs.hsd_graphs.find(hkey);
            if (!hexec) {
                cudaStreamSynchronize(st);
                cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
                if (ce != cudaSuccess) {
                    std::fprintf(stderr, "[FprEnginePure] HSD graph begin capture failed rank=%d ce=%d\n", r, (int)ce);
                    return FPR_E_CUDA;
                }
                record_hsd_body(false);
                cudaGraph_t g = nullptr;
                ce = cudaStreamEndCapture(st, &g);
                if (ce != cudaSuccess || !g) {
                    std::fprintf(stderr, "[FprEnginePure] HSD graph end capture failed rank=%d ce=%d\n", r, (int)ce);
                    return FPR_E_CUDA;
                }
                ce = cudaGraphInstantiate(&hexec, g, nullptr, nullptr, 0);
                cudaGraphDestroy(g);
                if (ce != cudaSuccess || !hexec) {
                    std::fprintf(stderr, "[FprEnginePure] HSD graph instantiate failed rank=%d ce=%d\n", r, (int)ce);
                    return FPR_E_CUDA;
                }
                rs.hsd_graphs.insert(hkey, hexec);
                if (r == 0) {
                    std::fprintf(stderr, "[FprEnginePure] captured HSD CUDA Graph (k=%d S_pad=%d D_pad=%d NT_b=%d c1d=%d)\n",
                                 k, S_pad, D_pad, NT, use_c1d ? 1 : 0);
                }
                barrier_wait(local_sense);
            }
            cudaError_t ce = cudaGraphLaunch(hexec, st);
            if (ce != cudaSuccess) {
                std::fprintf(stderr, "[FprEnginePure] HSD graph launch failed rank=%d ce=%d\n", r, (int)ce);
                return FPR_E_CUDA;
            }
        } else {
            record_hsd_body(false);
        }

        if (r == 0) {
            int64_t* dst_smp = static_cast<int64_t*>(rs.pin_hsd_out.ptr);
            int64_t* dst_drf = dst_smp + static_cast<size_t>(n_req) * 8;
            int32_t* dst_ns = reinterpret_cast<int32_t*>(dst_drf + static_cast<size_t>(n_req) * 8);
            cudaMemcpyAsync(dst_smp, rs.hsd_sampled.ptr,
                            static_cast<size_t>(n_req) * 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(dst_drf, rs.hsd_draft_toks.ptr,
                            static_cast<size_t>(n_req) * 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(dst_ns, rs.hsd_num_sampled.ptr,
                            static_cast<size_t>(n_req) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        }
        cudaError_t ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[FprEnginePure] HSD sync failed rank=%d ce=%d(%s)\n",
                         r, (int)ce, cudaGetErrorString(ce));
            return FPR_E_CUDA;
        }
        static const int kProf2 = []() { const char* e = std::getenv("FPR_PURE_PROFILE"); return (e && *e) ? std::atoi(e) : 0; }();
        if (kProf2 >= 2 && r == 0 && (ctx.in->step % 20 == 0)) {
            const auto t_hsd_end = std::chrono::steady_clock::now();
            double h2d_ms = std::chrono::duration<double, std::milli>(t_hsd_h2d - t_hsd_0).count();
            double gpu_ms = std::chrono::duration<double, std::milli>(t_hsd_end - t_hsd_h2d).count();
            std::fprintf(stderr, "[HSD_T] step=%lld S_pad=%d D_pad=%d NT=%d | h2d=%.3fms gpu+d2h=%.3fms\n",
                         (long long)ctx.in->step, S_pad, D_pad, NT, h2d_ms, gpu_ms);
        }
        return FPR_OK;
    }

    // R12 DeepGEMM SM-cliff sweet-spot overrides (from attn_act8.py, using 132 H200 SMs by default!)
    static int32_t dg_opt_sms(int32_t M, int32_t N, int32_t K) {
        if (N == 1024 && K == 4096) {  // wo_a einsum
            if (M == 320 || M == 384) return 116;
            return 132;
        }
        if (N == 5120 && K == 8192) {  // wo_b
            if (M == 128) return 114;
            if (M == 256 || M == 320) return 124;
            return 132;
        }
        if (N == 1792 && K == 5120) {  // qkv
            if (M == 256 || M == 512) return 124;
            return 132;
        }
        if (N == 1152 && K == 5120) {  // sh13
            if (M == 2048) return 108;
            if (M == 512 || M == 1024) return 116;
            if (M == 1280 || M == 1536) return 124;
            return 132;
        }
        if (N == 5120 && (K == 640 || K == 576)) {  // sh2
            if (M == 2048 || M == 1280) return 108;
            if (M == 512) return 116;
            if (M == 1024) return 120;
            if (M == 1536) return 112;
            return 132;
        }
        return 132;
    }

    // Helper: dispatch FP8 DeepGemmPure when M >= min_m (default 64), else cached BF16 cuBLASLt
    bool mm_fp8_or_bf16(RankState& rs, cudaStream_t st, int32_t M, int32_t N, int32_t K,
                        const void* x_bf16, const DevBuf& w_bf16,
                        const DevBuf& w_fp8, const DevBuf& w_sfb,
                        void* out_bf16, void* act_fp8, float* act_sfa,
                        int32_t dg_min_m) {
        if (M >= dg_min_m && w_fp8.ptr && w_sfb.ptr && kernels.dg_fp8_gemm_nt) {
            const int32_t sfa_stride = ((M + 3) / 4) * 4;
            if (launch_fp8_act_quant_128(st, x_bf16, act_fp8, act_sfa, M, K, sfa_stride) == cudaSuccess) {
                FprDgGemmArgs a{};
                a.call = {st, rs.device, rs.rank};
                a.a = {act_fp8, {M, K, 0, 0}, {K, 1, 0, 0}, 2, FPR_DG_E4M3};
                a.sfa = {act_sfa, {M, K / 128, 0, 0}, {1, sfa_stride, 0, 0}, 2, FPR_DG_F32};
                a.b = {w_fp8.ptr, {N, K, 0, 0}, {K, 1, 0, 0}, 2, FPR_DG_E4M3};
                a.sfb = {w_sfb.ptr, {N / 128, K / 128, 0, 0}, {K / 128, 1, 0, 0}, 2, FPR_DG_F32};
                a.d = {out_bf16, {M, N, 0, 0}, {N, 1, 0, 0}, 2, FPR_DG_BF16};
                a.num_sms = dg_opt_sms(M, N, K);
                if (kernels.dg_fp8_gemm_nt(&a) == FPR_OK) return true;
            }
        }
        return rs.lt.gemm_bf16_tn(st, M, N, K, x_bf16, K, w_bf16.ptr, K, out_bf16, N);
    }

    int run_rank_decode_graph(int r, const StepExecCtx& ctx, uint64_t& local_sense) {
        const fpr::StepInput& in = *ctx.in;
        RankState& rs = *ranks[r];
        cudaStream_t st = rs.stream;
        cudaStream_t side = rs.side_stream;
        cudaStream_t idx_st = rs.ctx_stream;
        cudaStream_t eg_st = rs.eg_stream;
        FprCall call{st, r, r};
        FprCall side_call{side, r, r};
        FprCall idx_call{idx_st, r, r};
        FprCall eg_call{eg_st, r, r};
        const int W = cfg.world_size;
        const int32_t R_b = ctx.graph_R;
        const int32_t rps = ctx.graph_rows_per_seq;
        const int32_t S_b = R_b / rps;
        const int32_t WR = W * R_b;
        const int32_t ctx_b = ctx.graph_ctx;
        const int32_t ld_bt = ctx.graph_ld_bt;
        const int32_t n_real = ctx.n_real[r];

        const auto t_dg_0 = std::chrono::steady_clock::now();
        const bool use_c1m = (ctx.c1_owner >= 0);
        // 1. Pack compact dynamic metadata into pinned host staging buffer -> pinned PCIe DMA + 1 tiny GPU expand kernel!
        //    In c1mega_k7 mode only the owner rank holds the C1 sequence metadata; peers skip host packing & DMA!
        if (!use_c1m || r == ctx.c1_owner) {
        const bool need_bt_row = !use_c1m && (ctx_b > 16384 || rps > 4);
        uint8_t* pcur = static_cast<uint8_t*>(rs.pin_dec.ptr);
        auto alloc_pin = [&](size_t nbytes) -> void* {
            void* p = pcur;
            pcur += (nbytes + 15ULL) & ~15ULL;
            return p;
        };
        int32_t* p_toks   = static_cast<int32_t*>(alloc_pin(static_cast<size_t>(R_b) * sizeof(int32_t)));
        int64_t* p_pos    = static_cast<int64_t*>(alloc_pin(static_cast<size_t>(R_b) * sizeof(int64_t)));
        uint8_t* p_valid  = static_cast<uint8_t*>(alloc_pin(static_cast<size_t>(R_b) * sizeof(uint8_t)));
        int64_t* p_cslot1 = static_cast<int64_t*>(alloc_pin(static_cast<size_t>(R_b) * sizeof(int64_t)));
        int64_t* p_wslots = static_cast<int64_t*>(alloc_pin(static_cast<size_t>(R_b) * sizeof(int64_t)));
        int32_t* p_bt     = static_cast<int32_t*>(alloc_pin(static_cast<size_t>(S_b) * ld_bt * sizeof(int32_t)));
        uint8_t* p_dseq   = static_cast<uint8_t*>(alloc_pin(rs.dec_seq_total));
        int64_t* p_wbase  = reinterpret_cast<int64_t*>(p_dseq + rs.dec_seq_off[0]);
        int32_t* p_wpages = reinterpret_cast<int32_t*>(p_dseq + rs.dec_seq_off[1]);
        int32_t* p_rslot  = reinterpret_cast<int32_t*>(p_dseq + rs.dec_seq_off[2]);
        int32_t* p_row0   = reinterpret_cast<int32_t*>(p_dseq + rs.dec_seq_off[3]);

        std::memset(p_toks, 0, static_cast<size_t>(R_b) * sizeof(int32_t));
        std::memset(p_pos, 0, static_cast<size_t>(R_b) * sizeof(int64_t));
        std::memset(p_valid, 0, static_cast<size_t>(R_b));
        for (int32_t i = 0; i < R_b; ++i) { p_cslot1[i] = -1; p_wslots[i] = -1; }
        std::memset(p_bt, 0, static_cast<size_t>(S_b) * ld_bt * sizeof(int32_t));
        std::memset(p_wbase, 0, static_cast<size_t>(S_b) * sizeof(int64_t));
        for (int32_t i = 0; i < S_b * 8; ++i) p_wpages[i] = -1;
        for (int32_t s = 0; s < S_b; ++s) { p_rslot[s] = -1; p_row0[s] = s * rps; }

        int32_t S_cur = 0;
        if (n_real > 0 && r < static_cast<int>(in.batches.size())) {
            const auto& b = in.batches[r];
            S_cur = std::min<int32_t>(S_b, static_cast<int32_t>(b.seqs.size()));
            if (r < static_cast<int>(in.row_tokens.size())) {
                const auto& rtok = in.row_tokens[r];
                const int32_t nrt = std::min<int32_t>(n_real, static_cast<int32_t>(rtok.size()));
                for (int32_t i = 0; i < nrt; ++i) {
                    const int32_t t = rtok[i];
                    p_toks[i] = (t >= 0 && t < vocab) ? t : 0;
                }
                if (cfg.spec_k > 0) {
                    for (int32_t s = 0; s < S_cur; ++s) {
                        const auto& se = b.seqs[s];
                        auto rit = reqs.find(se.rid);
                        if (rit == reqs.end()) continue;
                        const auto& dr = rit->second.drafts;
                        const int32_t ndr = static_cast<int32_t>(dr.size());
                        for (int32_t j = 1; j < se.n_rows; ++j) {
                            const int32_t row = se.row0 + j;
                            if (row >= n_real) break;
                            if (row < nrt && rtok[row] < 0) {
                                const int32_t dt = (j - 1 < ndr) ? dr[j - 1] : 0;
                                p_toks[row] = (dt >= 0 && dt < vocab) ? dt : 0;
                            }
                        }
                    }
                }
            }
            std::memset(p_valid, 1, static_cast<size_t>(n_real));
            const int32_t npos = std::min<int32_t>(n_real, static_cast<int32_t>(b.positions.size()));
            if (npos > 0) std::memcpy(p_pos, b.positions.data(), static_cast<size_t>(npos) * sizeof(int64_t));
            const int32_t nps = std::min<int32_t>(n_real, static_cast<int32_t>(b.paged_slot.size()));
            if (nps > 0) std::memcpy(p_cslot1, b.paged_slot.data(), static_cast<size_t>(nps) * sizeof(int64_t));
            const int32_t nws = std::min<int32_t>(n_real, static_cast<int32_t>(b.window_slot.size()));
            if (nws > 0) std::memcpy(p_wslots, b.window_slot.data(), static_cast<size_t>(nws) * sizeof(int64_t));

            for (int32_t s = 0; s < S_cur; ++s) {
                const auto& se = b.seqs[s];
                p_row0[s] = se.row0;
                if (se.block_table) {
                    const size_t nb = std::min<size_t>(se.block_table->size(), static_cast<size_t>(ld_bt));
                    int32_t* bdst = p_bt + static_cast<size_t>(s) * ld_bt;
                    const int64_t* bsrc = se.block_table->data();
                    for (size_t j = 0; j < nb; ++j) bdst[j] = static_cast<int32_t>(bsrc[j]);
                }
                int32_t rslot = se.state_slot;
                if (rslot < 0) {
                    auto rit = reqs.find(se.rid);
                    if (rit != reqs.end()) rslot = rit->second.ring_slot;
                }
                p_rslot[s] = rslot;
                const int64_t p0 = (se.row0 >= 0 && se.row0 < R_b) ? p_pos[se.row0] : 0;
                const int64_t wbase = std::max<int64_t>(0, p0 - 127) / kWinPageTokens;
                p_wbase[s] = wbase;
                if (se.window_table) {
                    int32_t* wpdst = p_wpages + static_cast<size_t>(s) * 8;
                    for (int t = 0; t < 8; ++t) {
                        wpdst[t] = static_cast<int32_t>(se.window_table->get(wbase + t, -1));
                    }
                }
            }
        }
        cudaMemcpyAsync(rs.token_ids_d.ptr, p_toks, static_cast<size_t>(R_b) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.pos_d.ptr, p_pos, static_cast<size_t>(R_b) * sizeof(int64_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.valid_d.ptr, p_valid, static_cast<size_t>(R_b) * sizeof(uint8_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.comp_slot_cr1_d.ptr, p_cslot1, static_cast<size_t>(R_b) * sizeof(int64_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.win_slot_map_d.ptr, p_wslots, static_cast<size_t>(R_b) * sizeof(int64_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.bt_d.ptr, p_bt, static_cast<size_t>(S_b) * ld_bt * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.dec_seq_slab_d.ptr, p_dseq, rs.dec_seq_off[3] + static_cast<size_t>(S_b) * sizeof(int32_t), cudaMemcpyHostToDevice, st);

        launch_expand_decode_meta(st, R_b, S_b, S_cur, rps, ld_bt, need_bt_row ? 1 : 0,
                                  static_cast<const int64_t*>(rs.pos_d.ptr),
                                  static_cast<const int64_t*>(rs.comp_slot_cr1_d.ptr),
                                  static_cast<const int32_t*>(rs.bt_d.ptr),
                                  static_cast<const int64_t*>(rs.win_base_seq_d.ptr),
                                  static_cast<const int32_t*>(rs.win_pages_seq_d.ptr),
                                  static_cast<const int32_t*>(rs.ring_slot_seq_d.ptr),
                                  static_cast<const int32_t*>(rs.row0_seq_d.ptr),
                                  static_cast<int32_t*>(rs.seq_of_row_d.ptr),
                                  static_cast<int32_t*>(rs.qsl_d.ptr),
                                  static_cast<int32_t*>(rs.bt_row_d.ptr),
                                  static_cast<int64_t*>(rs.comp_slot_cr2_d.ptr),
                                  static_cast<int64_t*>(rs.ring_slot_d.ptr),
                                  static_cast<int32_t*>(rs.comp_len_cr1_d.ptr),
                                  static_cast<int32_t*>(rs.comp_len_cr2_d.ptr),
                                  static_cast<int32_t*>(rs.idx_nb_lens.ptr),
                                  static_cast<int32_t*>(rs.win_indices_d.ptr),
                                  static_cast<int32_t*>(rs.win_len_d.ptr));

        // Upload fixed-stride Engram metadata via pinned buffer (zero per-step unordered_map!)
        if (cfg.enable_engram && eg_tables[0] && eg_tables[1]) {
            const size_t eg_cnt = static_cast<size_t>(2 + R_b * 7);
            int32_t* p_eg = static_cast<int32_t*>(alloc_pin(eg_cnt * sizeof(int32_t)));
            for (size_t i = 0; i < eg_cnt; ++i) p_eg[i] = -1;
            p_eg[0] = S_cur;
            p_eg[1] = n_real;
            int32_t* m_row0 = p_eg + 2;
            int32_t* m_nrows = m_row0 + R_b;
            int32_t* m_start = m_nrows + R_b;
            int32_t* m_slot = m_start + R_b;
            int32_t* m_look = m_slot + R_b;
            if (S_cur > 0 && r < static_cast<int>(in.batches.size())) {
                const auto& b = in.batches[r];
                for (int32_t s = 0; s < S_cur; ++s) {
                    const auto& se = b.seqs[s];
                    m_row0[s] = se.row0;
                    m_nrows[s] = se.n_rows;
                    m_start[s] = static_cast<int32_t>(se.start);
                    auto rit = reqs.find(se.rid);
                    m_slot[s] = (rit != reqs.end()) ? rit->second.ring_slot : -1;
                    if (rit != reqs.end() && se.start <= static_cast<int64_t>(rit->second.history.size())) {
                        const auto& h = rit->second.history;
                        for (int j = 0; j < 3; ++j) {
                            const int64_t idx = se.start - 1 - j;
                            m_look[s * 3 + j] = (idx >= 0) ? h[static_cast<size_t>(idx)] : -1;
                        }
                    } else {
                        for (const auto& pt_kv : in.prev_tokens) {
                            if (pt_kv.first == se.rid && !pt_kv.second.empty()) {
                                const auto& pt = pt_kv.second;
                                const int psz = static_cast<int>(pt.size());
                                for (int j = 0; j < 3; ++j) {
                                    m_look[s * 3 + j] = (j < psz) ? pt[static_cast<size_t>(psz - 1 - j)] : -1;
                                }
                                break;
                            }
                        }
                    }
                }
            }
            cudaMemcpyAsync(rs.eg_meta_d.ptr, p_eg, eg_cnt * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        }
        }  // end metadata H2D (!use_c1m || r == ctx.c1_owner)

        // 2. Look up or capture the 40-layer CUDA Graph for (rps, R_b, ctx_b) or C1 megakernel (owner)!
        static const int kBrk = []() {
            const char* e = std::getenv("FPR_PURE_BREAKDOWN");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const bool kIdxSync = []() {
            const char* e = std::getenv("FPR_PURE_IDX_SYNC");
            return (e && *e && std::atoi(e) != 0);
        }();
        const uint64_t gkey = use_c1m
            ? ((1ULL << 60) | static_cast<uint64_t>(ctx.c1_owner))
            : ((static_cast<uint64_t>(rps) << 40) | (static_cast<uint64_t>(R_b) << 24) | static_cast<uint64_t>(ctx_b));
        cudaGraphExec_t gexec = rs.decode_graphs.find(gkey);
        const bool need_capture = (gexec == nullptr);
        const bool do_brk = (!use_c1m && kBrk > 0 && !need_capture && (ctx.in->step % kBrk == 0));

        if (need_capture || do_brk) {
            static const int32_t kDecMpfMinT = []() {
                const char* e = std::getenv("FPR_PURE_DEC_MPF_MIN_T");
                return (e && *e) ? std::atoi(e) : 0;
            }();
            const bool use_dec_mpf = (kDecMpfMinT > 0 && WR >= kDecMpfMinT && kernels.moe_prefill_run && rs.mpf_ws.ptr);
            const bool use_rsl = !use_dec_mpf && (WR <= 2048) && kernels.comm_c1_rs_cpushl && kernels.comm_c1_rs_cpushl_push && kernels.mhcf_frow_rsl;
            constexpr int32_t kRslGrid = 396;
            const bool use_agf = (R_b >= 32) && kernels.comm_c1_ag_push_noep && kernels.comm_c1_rtop_agw;
            // Match R12 adaptive AGF_NCTA: 16 (R_b<=128), 28 (128<R_b<512), 28 (R_b>=512, configurable via FPR_PURE_AGF_NCTA_512)
            static const int32_t kAgfNcta512 = []() {
                const char* e = std::getenv("FPR_PURE_AGF_NCTA_512");
                return (e && *e) ? std::atoi(e) : 28;
            }();
            const int agf_tier = (R_b <= 128) ? 0 : (R_b < 512 ? 1 : 2);
            const int32_t kAgfNcta = (agf_tier == 0) ? 16 : (agf_tier == 1 ? 28 : kAgfNcta512);
            const uint32_t agf_sigs = static_cast<uint32_t>(W * kAgfNcta);
            uint32_t* const* agf_fl_arr = (agf_tier == 0) ? ctx.agf_fl_lo_ptrs : (agf_tier == 1 ? ctx.agf_fl_mid_ptrs : ctx.agf_fl_ptrs);
            uint32_t* const* rt_fl_arr = (agf_tier == 0) ? ctx.rt_fl_lo_ptrs : (agf_tier == 1 ? ctx.rt_fl_mid_ptrs : ctx.rt_fl_ptrs);
            uint32_t* rt_ep_ptr = static_cast<uint32_t*>((agf_tier == 0) ? rs.rt_epoch_lo.ptr : (agf_tier == 1 ? rs.rt_epoch_mid.ptr : rs.rt_epoch.ptr));
            uint32_t* rtop_ticket_base = nullptr;
            if (use_agf) {
                DevBuf& tk = rs.rtop_tickets[gkey];
                if (!tk.ptr) {
                    if (!tk.alloc(r, static_cast<size_t>(kNumLayers) * sizeof(uint32_t), true)) return FPR_E_CUDA;
                }
                rtop_ticket_base = static_cast<uint32_t*>(tk.ptr);
            }

            cudaEvent_t ev[16] = {};
            double acc[15] = {};
            if (do_brk && r == 0) {
                for (int i = 0; i < 16; ++i) cudaEventCreate(&ev[i]);
            }
            auto record_decode_body = [&](bool timed) {
            if (use_c1m) {
                if (r == ctx.c1_owner) {
                    const bool do_eg = (cfg.enable_engram && eg_tables[0] && eg_tables[1]);
                    if (do_eg) {
                        cudaEventRecord(rs.ev_eg_done, st);
                        cudaStreamWaitEvent(eg_st, rs.ev_eg_done, 0);
                        const int32_t* d_counts = static_cast<const int32_t*>(rs.eg_meta_d.ptr);
                        const int32_t* d_row0 = d_counts + 2;
                        const int32_t* d_nrows = d_row0 + R_b;
                        const int32_t* d_start = d_nrows + R_b;
                        const int32_t* d_slot = d_start + R_b;
                        const int32_t* d_look = d_slot + R_b;
                        FprEngramHashParams c_hp{};
                        std::memcpy(&c_hp, &eg_hp, sizeof(c_hp));
                        FprEngramHashArgs ha{};
                        ha.c = eg_call; ha.hp = &c_hp;
                        ha.ids = static_cast<const int32_t*>(rs.token_ids_d.ptr);
                        ha.counts = d_counts; ha.s_row0 = d_row0; ha.s_nrows = d_nrows;
                        ha.s_start = d_start; ha.s_slot = d_slot; ha.s_look = d_look;
                        ha.tmap = static_cast<const int32_t*>(rs.token_map.ptr);
                        ha.ring = static_cast<int32_t*>(rs.eg_ring.ptr);
                        ha.T = R_b;
                        ha.out = static_cast<int32_t*>(rs.eg_hash_out.ptr);
                        ha.keep = static_cast<uint8_t*>(rs.eg_keep.ptr);
                        ha.err = static_cast<int32_t*>(rs.eg_err.ptr);
                        kernels.engram_hash(&ha);
                        const bool use_e0 = (rs.c1.c1eg0_pack[ctx.c1_owner].ptr != nullptr);
                        for (int li = 0; li < 2; ++li) {
                            FprEngramGatherArgs ga{};
                            ga.c = eg_call;
                            ga.hash = static_cast<const int32_t*>(rs.eg_hash_out.ptr);
                            ga.T = R_b; ga.nl = 1;
                            ga.tabs[0] = eg_tables[li]->rec0_device();
                            ga.lidx[0] = li;
                            ga.outs[0] = use_e0 ? rs.c1.c1ix_s.e0_xo[li].ptr : rs.eg_rows.ptr;
                            for (int c = 0; c < kEngramNC; ++c) {
                                ga.lo[0][c] = eg_layout.lo[li][c];
                                ga.hi[0][c] = eg_layout.hi[li][c];
                            }
                            ga.ctas = 8; ga.threads = 512; ga.unroll = 4;
                            kernels.engram_gather(&ga);
                            if (!use_e0) {
                                FprW8a16GemmArgs wg{};
                                wg.call = eg_call; wg.x = rs.eg_rows.ptr;
                                wg.ntok = R_b; wg.kx = 6144; wg.x_ld = 6144;
                                wg.packed = static_cast<const uint8_t*>(rs.engram_w[li].packed.ptr);
                                wg.nchunk = 48; wg.tiles = 100;
                                wg.y = rs.c1.c1ix_s.eg_kv[li].ptr;
                                wg.ldy = 25600; wg.y_cols = 25600; wg.splits = 1;
                                kernels.w8a16_gemm(&wg);
                            }
                        }
                        cudaEventRecord(rs.ev_eg_done, eg_st);
                    }
                    launch_embed_lookup_bf16(st, static_cast<const int32_t*>(rs.token_ids_d.ptr),
                                             rs.embed.ptr, rs.rs_a.ptr, R_b, kHidden, kHcMult, vocab);
                    launch_mhc_init_mix(st, static_cast<float*>(rs.post_a.ptr),
                                        static_cast<float*>(rs.comb_a.ptr),
                                        static_cast<float*>(rs.pre_a.ptr), R_b);
                    if (do_eg) cudaStreamWaitEvent(st, rs.ev_eg_done, 0);
                }
                FprC1mRunArgs cra{call, rs.c1.c1m_pack[ctx.c1_owner].ptr, kNumLayers, 1};
                kernels.c1m_run(&cra);
                if (r == ctx.c1_owner) {
                    if (cfg.spec_k > 0) {
                        FprC1ixAux3MeanArgs aa{call,
                                               rs.c1.c1m_s.Xo_aux[0].ptr,
                                               rs.c1.c1m_s.Xo_aux[1].ptr,
                                               rs.c1.c1m_s.Xo_aux[2].ptr,
                                               rs.dspark_aux.ptr,
                                               R_b, 3 * kHidden, kHidden};
                        kernels.c1ix_aux3_mean(&aa);
                    }
                    FprMhcfFrowArgs fr{call, rs.y_buf.ptr, rs.rs_b.ptr,
                                       static_cast<float*>(rs.post_b.ptr),
                                       static_cast<float*>(rs.comb_b.ptr),
                                       static_cast<float*>(rs.pre_b.ptr),
                                       static_cast<const float*>(rs.norm_w.ptr), kRmsEps,
                                       rs.rs_a.ptr, rs.x_buf.ptr, nullptr, R_b};
                    kernels.mhcf_frow(&fr);
                }
                return;
            }
            auto mark = [&](int idx) { if (timed && r == 0) cudaEventRecord(ev[idx], st); };
            auto add_ms = [&](int b, int a0, int a1) {
                if (timed && r == 0) {
                    cudaEventSynchronize(ev[a1]);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev[a0], ev[a1]);
                    acc[b] += ms;
                }
            };
            constexpr int32_t ncta = 16;
            const uint32_t c1_sigs = static_cast<uint32_t>(W * ncta);
            mark(0);

            auto launch_engram_async = [&](int li) {
                cudaEventRecord(rs.ev_eg_done, st);
                cudaStreamWaitEvent(eg_st, rs.ev_eg_done, 0);
                FprEngramGatherArgs ga{};
                ga.c = eg_call;
                ga.hash = static_cast<const int32_t*>(rs.eg_hash_out.ptr);
                ga.T = R_b;
                ga.nl = 1;
                ga.tabs[0] = eg_tables[li]->rec0_device();
                ga.lidx[0] = li;
                ga.outs[0] = rs.eg_rows.ptr;
                for (int c = 0; c < kEngramNC; ++c) {
                    ga.lo[0][c] = eg_layout.lo[li][c];
                    ga.hi[0][c] = eg_layout.hi[li][c];
                }
                ga.ctas = 8; ga.threads = 512; ga.unroll = 4;
                kernels.engram_gather(&ga);

                FprW8a16GemmArgs wg{};
                wg.call = eg_call;
                wg.x = rs.eg_rows.ptr;
                wg.ntok = R_b;
                wg.kx = 6144; wg.x_ld = 6144;
                wg.packed = static_cast<const uint8_t*>(rs.engram_w[li].packed.ptr);
                wg.nchunk = 48; wg.tiles = 100;
                wg.y = rs.eg_kv.ptr;
                wg.ldy = 25600; wg.y_cols = 25600;
                wg.splits = 1;
                kernels.w8a16_gemm(&wg);
                cudaEventRecord(rs.ev_eg_done, eg_st);
            };
            bool eg_l1_inflight = false;
            bool eg_l14_inflight = false;
            if (cfg.enable_engram && eg_tables[0] && eg_tables[1]) {
                // Run engram_hash + Layer 1 PCIe gather + w8a16_gemm asynchronously on prio_hi eg_stream (overlaps emb + ALL of L0!)
                cudaEventRecord(rs.ev_eg_done, st);
                cudaStreamWaitEvent(eg_st, rs.ev_eg_done, 0);
                const int32_t* d_counts = static_cast<const int32_t*>(rs.eg_meta_d.ptr);
                const int32_t* d_row0 = d_counts + 2;
                const int32_t* d_nrows = d_row0 + R_b;
                const int32_t* d_start = d_nrows + R_b;
                const int32_t* d_slot = d_start + R_b;
                const int32_t* d_look = d_slot + R_b;
                FprEngramHashParams c_hp{};
                std::memcpy(&c_hp, &eg_hp, sizeof(c_hp));
                FprEngramHashArgs ha{};
                ha.c = eg_call;
                ha.hp = &c_hp;
                ha.ids = static_cast<const int32_t*>(rs.token_ids_d.ptr);
                ha.counts = d_counts;
                ha.s_row0 = d_row0;
                ha.s_nrows = d_nrows;
                ha.s_start = d_start;
                ha.s_slot = d_slot;
                ha.s_look = d_look;
                ha.tmap = static_cast<const int32_t*>(rs.token_map.ptr);
                ha.ring = static_cast<int32_t*>(rs.eg_ring.ptr);
                ha.T = R_b;
                ha.out = static_cast<int32_t*>(rs.eg_hash_out.ptr);
                ha.keep = static_cast<uint8_t*>(rs.eg_keep.ptr);
                ha.err = static_cast<int32_t*>(rs.eg_err.ptr);
                kernels.engram_hash(&ha);

                FprEngramGatherArgs ga{};
                ga.c = eg_call;
                ga.hash = static_cast<const int32_t*>(rs.eg_hash_out.ptr);
                ga.T = R_b;
                ga.nl = 1;
                ga.tabs[0] = eg_tables[0]->rec0_device();
                ga.lidx[0] = 0;
                ga.outs[0] = rs.eg_rows.ptr;
                for (int c = 0; c < kEngramNC; ++c) {
                    ga.lo[0][c] = eg_layout.lo[0][c];
                    ga.hi[0][c] = eg_layout.hi[0][c];
                }
                ga.ctas = 8; ga.threads = 512; ga.unroll = 4;
                kernels.engram_gather(&ga);

                FprW8a16GemmArgs wg{};
                wg.call = eg_call;
                wg.x = rs.eg_rows.ptr;
                wg.ntok = R_b;
                wg.kx = 6144; wg.x_ld = 6144;
                wg.packed = static_cast<const uint8_t*>(rs.engram_w[0].packed.ptr);
                wg.nchunk = 48; wg.tiles = 100;
                wg.y = rs.eg_kv.ptr;
                wg.ldy = 25600; wg.y_cols = 25600;
                wg.splits = 1;
                kernels.w8a16_gemm(&wg);
                cudaEventRecord(rs.ev_eg_done, eg_st);
                eg_l1_inflight = true;
            }

            launch_embed_lookup_bf16(st, static_cast<const int32_t*>(rs.token_ids_d.ptr),
                                     rs.embed.ptr, rs.rs_a.ptr, R_b, kHidden, kHcMult, vocab);
            cudaMemsetAsync(rs.y_buf.ptr, 0, static_cast<size_t>(R_b) * kHidden * 2, st);
            launch_mhc_init_mix(st, static_cast<float*>(rs.post_a.ptr),
                                static_cast<float*>(rs.comb_a.ptr),
                                static_cast<float*>(rs.pre_a.ptr), R_b);
            mark(1); add_ms(0, 0, 1);

            void* cur_rs = rs.rs_a.ptr;
            void* nxt_rs = rs.rs_b.ptr;
            float* cur_post = static_cast<float*>(rs.post_a.ptr);
            float* nxt_post = static_cast<float*>(rs.post_b.ptr);
            float* cur_comb = static_cast<float*>(rs.comb_a.ptr);
            float* nxt_comb = static_cast<float*>(rs.comb_b.ptr);
            float* cur_pre = static_cast<float*>(rs.pre_a.ptr);
            float* nxt_pre = static_cast<float*>(rs.pre_b.ptr);
            bool mhc_mix_pending = false;
            bool rs_fused_pending = false;  // true after rs_cpushv when next layer is non-Engram!

            auto sync_mhc = [&]() {
                if (mhc_mix_pending) {
                    cudaStreamWaitEvent(st, rs.ev_mhc_done, 0);
                    mhc_mix_pending = false;
                }
            };
            auto finish_mhc_side_on_current_side = [&](const DevBuf& fnf, const DevBuf& sc, const DevBuf& bs, void* out_rs) {
                FprMhcfFmixArgs fm{side_call, out_rs, static_cast<const float*>(fnf.ptr),
                                   static_cast<float*>(rs.mhc_scratch.ptr), R_b, 0};
                kernels.mhcf_fmix(&fm);
                FprMhcfFbMixArgs fbm{side_call, static_cast<float*>(rs.mhc_scratch.ptr),
                                     static_cast<const float*>(sc.ptr), static_cast<const float*>(bs.ptr),
                                     kRmsEps, kHcEps, kHcSinkhornIters, nxt_pre, nxt_post, nxt_comb, R_b};
                kernels.mhcf_fb_mix(&fbm);
                cudaEventRecord(rs.ev_mhc_done, side);
                mhc_mix_pending = true;
                std::swap(cur_post, nxt_post);
                std::swap(cur_comb, nxt_comb);
                std::swap(cur_pre, nxt_pre);
            };
            auto finish_mhc_side = [&](const DevBuf& fnf, const DevBuf& sc, const DevBuf& bs, void* out_rs) {
                cudaEventRecord(rs.ev_frow_done, st);
                cudaStreamWaitEvent(side, rs.ev_frow_done, 0);
                cur_rs = out_rs;
                nxt_rs = (cur_rs == rs.rs_a.ptr) ? rs.rs_b.ptr : rs.rs_a.ptr;
                finish_mhc_side_on_current_side(fnf, sc, bs, out_rs);
            };

            bool sched_valid[3] = {false, false, false};

            for (int L = 0; L < kNumLayers; ++L) {
                const LayerWeights& lw = rs.layers[L];
                const int ratio = kCompressRatio[L];
                const int kv_pool = kv_pool_of_layer(L);
                const float* cs_ptr = (ratio == 0) ? static_cast<const float*>(rs.cos_sin_c0.ptr)
                                    : (ratio == 2) ? static_cast<const float*>(rs.cos_sin_c2.ptr)
                                                   : static_cast<const float*>(rs.cos_sin_c1.ptr);

                // A. Pre-Attention mHC (+ Engram on L1, L14; FUSED mhcf.frow_rs on all other L > 0!)
                mark(0);
                sync_mhc();
                if (cfg.enable_engram && is_engram_layer(L) && eg_tables[engram_lidx(L)]) {
                    const int li = engram_lidx(L);
                    const bool pre_launched = (li == 0 && eg_l1_inflight) || (li == 1 && eg_l14_inflight);
                    if (pre_launched) {
                        cudaStreamWaitEvent(st, rs.ev_eg_done, 0);
                    } else {
                        FprEngramGatherArgs ga{};
                        ga.c = call;
                        ga.hash = static_cast<const int32_t*>(rs.eg_hash_out.ptr);
                        ga.T = R_b;
                        ga.nl = 1;
                        ga.tabs[0] = eg_tables[li]->rec0_device();
                        ga.lidx[0] = li;
                        ga.outs[0] = rs.eg_rows.ptr;
                        for (int c = 0; c < kEngramNC; ++c) {
                            ga.lo[0][c] = eg_layout.lo[li][c];
                            ga.hi[0][c] = eg_layout.hi[li][c];
                        }
                        ga.ctas = 8; ga.threads = 512; ga.unroll = 4;
                        kernels.engram_gather(&ga);

                        FprW8a16GemmArgs wg{};
                        wg.call = call;
                        wg.x = rs.eg_rows.ptr;
                        wg.ntok = R_b;
                        wg.kx = 6144; wg.x_ld = 6144;
                        wg.packed = static_cast<const uint8_t*>(rs.engram_w[li].packed.ptr);
                        wg.nchunk = 48; wg.tiles = 100;
                        wg.y = rs.eg_kv.ptr;
                        wg.ldy = 25600; wg.y_cols = 25600;
                        wg.splits = 1;
                        kernels.w8a16_gemm(&wg);
                    }

                    FprEngramInjectArgs ia{};
                    ia.c = call; ia.T = R_b; ia.x_in = nullptr;
                    ia.y = rs.y_buf.ptr; ia.rs = cur_rs;
                    ia.post = cur_post; ia.comb = cur_comb;
                    ia.kv = rs.eg_kv.ptr; ia.kv_stride = 25600;
                    ia.qw = rs.engram_w[li].q.ptr; ia.kw = rs.engram_w[li].k.ptr;
                    ia.keep = static_cast<const uint8_t*>(rs.eg_keep.ptr);
                    ia.eps = kRmsEps; ia.clampv = 1e-6; ia.out = nxt_rs;
                    kernels.engram_inject(&ia);

                    if (li == 0 && eg_tables[1]) {
                        // Overlap Engram L14 PCIe gather + w8a16_gemm on eg_stream across Layers 1..13!
                        launch_engram_async(1);
                        eg_l14_inflight = true;
                    }

                    FprMhcfFrowArgs fr{call, rs.zero_y.ptr, nxt_rs,
                                       static_cast<float*>(rs.zero_post.ptr),
                                       static_cast<float*>(rs.eye_comb.ptr),
                                       cur_pre, static_cast<const float*>(lw.na.ptr),
                                       kRmsEps, cur_rs, rs.x_buf.ptr, nullptr, R_b};
                    kernels.mhcf_frow(&fr);
                    // cur_rs already holds updated residual; defer fmix+fb_mix past qkv (ENG_C128_ATTN_MIX_DEFER)!
                } else if (rs_fused_pending) {
                    if (use_rsl) {
                        FprMhcfFrowRslArgs frl{};
                        frl.c = call;
                        frl.Y = rs.moe_yout.ptr;
                        frl.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
                        frl.sh = rs.sh_out.ptr;
                        frl.lbuf = rs.rs_lamport.ptr;
                        frl.tick = static_cast<const uint32_t*>(rs.rs_ltick.ptr);
                        frl.gr = rs.ag_route.ptr;
                        frl.rs = cur_rs;
                        frl.post = cur_post;
                        frl.comb = cur_comb;
                        frl.lag = cur_pre;
                        frl.normw = static_cast<const float*>(lw.na.ptr);
                        frl.norm_eps = kRmsEps;
                        frl.R = R_b;
                        frl.xn = nxt_rs;
                        frl.out = rs.x_buf.ptr;
                        frl.ptok_o = nullptr;
                        kernels.mhcf_frow_rsl(&frl);
                    } else {
                        FprMhcfFrowRsArgs frs{};
                        frs.c = call;
                        frs.slots = rs.rs_c1_recv.ptr;
                        frs.slots_f32 = 0;
                        frs.R = R_b;
                        frs.flag = ctx.rs_c1_fl_ptrs[r];
                        frs.epoch = static_cast<const uint32_t*>(rs.rs_c1_epoch.ptr);
                        frs.signals = c1_sigs;
                        frs.rs = cur_rs;
                        frs.post = cur_post;
                        frs.comb = cur_comb;
                        frs.lag = cur_pre;
                        frs.normw = static_cast<const float*>(lw.na.ptr);
                        frs.norm_eps = kRmsEps;
                        frs.xn = nxt_rs;
                        frs.out = rs.x_buf.ptr;
                        frs.ptok_o = nullptr;
                        kernels.mhcf_frow_rs(&frs);
                    }
                    rs_fused_pending = false;
                    cur_rs = nxt_rs;
                    nxt_rs = (cur_rs == rs.rs_a.ptr) ? rs.rs_b.ptr : rs.rs_a.ptr;
                } else {
                    FprMhcfFrowArgs fr{call, rs.y_buf.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                                       static_cast<const float*>(lw.na.ptr), kRmsEps, nxt_rs, rs.x_buf.ptr, nullptr, R_b};
                    kernels.mhcf_frow(&fr);
                    cur_rs = nxt_rs;
                    nxt_rs = (cur_rs == rs.rs_a.ptr) ? rs.rs_b.ptr : rs.rs_a.ptr;
                }

                if (cfg.spec_k > 0 && L >= 37 && L <= 39) {
                    launch_aux_mean_slot(st, cur_rs, rs.dspark_aux.ptr, R_b, L - 37);
                }
                mark(1);

                // Overlap idx_wp (x_buf -> idx_w_bf16) on idx_st BEFORE qkv on non-KV-source index layers!
                const bool early_idx_wp = (!kIdxSync && is_index_layer(L) && !is_kv_source_layer(L) &&
                                           ((ratio == 2) ? (ctx_b / 2) : ctx_b) > 512);
                if (early_idx_wp) {
                    cudaEventRecord(rs.ev_ag_done, st);
                    cudaStreamWaitEvent(idx_st, rs.ev_ag_done, 0);
                    rs.lt_ctx.gemm_bf16_tn(idx_st, R_b, 32, kHidden, rs.x_buf.ptr, kHidden, lw.idx_wp.ptr, kHidden, rs.idx_w_bf16.ptr, 32);
                }

                // B. MLA Attention (R12 ENG_A8_DEC_QKV_MINR=128: DeepGEMM FP8 for R_b>=128, w8a16 <128!)
                if (R_b >= 128 && lw.wqkv_a_fp8.ptr && lw.wqkv_a_sfb.ptr && kernels.dg_fp8_gemm_nt) {
                    mm_fp8_or_bf16(rs, st, R_b, kQLora + kKvLora, kHidden,
                                   rs.x_buf.ptr, lw.wqkv_a, lw.wqkv_a_fp8, lw.wqkv_a_sfb,
                                   rs.qkv_a.ptr, rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr), 64);
                } else {
                    FprW8a16GemmArgs wg{};
                    wg.call = call;
                    wg.x = rs.x_buf.ptr; wg.ntok = R_b; wg.kx = kHidden; wg.x_ld = kHidden;
                    wg.packed = static_cast<const uint8_t*>(lw.wqkv_a_w8.ptr);
                    wg.nchunk = 40; wg.tiles = 7;
                    wg.y = rs.qkv_a.ptr; wg.ldy = 1792; wg.y_cols = 1792;
                    wg.splits = 8;
                    wg.ws = static_cast<float*>(rs.w8_ws.ptr); wg.ws_floats = 4259840;
                    wg.cnt = static_cast<int32_t*>(lw.w8_cnt_qkv.ptr); wg.cnt_n = 7;
                    kernels.w8a16_gemm(&wg);
                }
                // Deferred Pre-Attn fmix+fb_mix on side_stream (overlaps wq_b+fmla, zero contention with qkv!)
                finish_mhc_side(lw.fa_fnf, lw.sa, lw.ba, cur_rs);
                {
                    FprAttnDenseNormRope2Args a{};
                    a.call = call;
                    a.xq = rs.qkv_a.ptr; a.ldxq = 1792; a.wq = static_cast<const float*>(lw.q_norm.ptr);
                    a.oq = rs.q_normed.ptr; a.ldoq = kQLora; a.dq = kQLora;
                    a.xk = static_cast<const uint8_t*>(rs.qkv_a.ptr) + kQLora * 2; a.ldxk = 1792;
                    a.wk = static_cast<const float*>(lw.kv_norm.ptr);
                    a.ok = rs.kv_normed.ptr; a.ldok = kKvLora; a.dk = kKvLora;
                    a.rows = R_b; a.eps = kRmsEps;
                    a.pos = static_cast<const int64_t*>(rs.pos_d.ptr); a.cos_sin = cs_ptr;
                    kernels.attn_norm_rope2(&a);
                }
                mark(2);

                // B2. Compressor (L2, L8, L14, L20) + Early Indexer Q-prep overlap on idx_st!
                const bool early_idx_q = (!kIdxSync && is_kv_source_layer(L) && is_index_layer(L) &&
                                          ((ratio == 2) ? (ctx_b / 2) : ctx_b) > 512);
                if (early_idx_q) {
                    cudaEventRecord(rs.ev_ag_done, st);
                    cudaStreamWaitEvent(idx_st, rs.ev_ag_done, 0);
                    rs.lt_ctx.gemm_bf16_tn(idx_st, R_b, 32, kHidden, rs.x_buf.ptr, kHidden, lw.idx_wp.ptr, kHidden, rs.idx_w_bf16.ptr, 32);
                    rs.lt_ctx.gemm_bf16_tn(idx_st, R_b, 4096, kQLora, rs.q_normed.ptr, kQLora, lw.idx_wq_b.ptr, kQLora, rs.idx_q_bf16.ptr, 4096);
                    launch_indexer_q_rope_quant(idx_st, static_cast<const int64_t*>(rs.pos_d.ptr),
                                                rs.idx_q_bf16.ptr, cs_ptr, rs.idx_w_bf16.ptr,
                                                rs.idx_q_fp8.ptr, static_cast<float*>(rs.idx_w_out.ptr),
                                                R_b, 1.0f / std::sqrt(128.0f), 1.0f / std::sqrt(32.0f));
                }
                if (is_kv_source_layer(L)) {
                    const int32_t rpp = kPageTokens / ratio;
                    const int64_t cstride = comp_page_bytes_of_pool(kv_pool);
                    const int64_t istride = idx_page_bytes_of_pool(kv_pool);
                    const int64_t* cslot_d = (ratio == 2) ? static_cast<const int64_t*>(rs.comp_slot_cr2_d.ptr)
                                                          : static_cast<const int64_t*>(rs.comp_slot_cr1_d.ptr);
                    const int64_t* sslot_d = (ratio == 2) ? static_cast<const int64_t*>(rs.ring_slot_d.ptr)
                                                          : static_cast<const int64_t*>(rs.comp_slot_cr1_d.ptr);
                    float* ring_d = (ratio == 2) ? static_cast<float*>(rs.comp_rings[kv_pool].ptr) : nullptr;

                    rs.lt.gemm_bf16_tn_f32out(st, R_b, 512 * ratio, kHidden,
                                              rs.x_buf.ptr, kHidden, lw.comp_w.ptr, kHidden,
                                              static_cast<float*>(rs.comp_score_f32.ptr), 512 * ratio);
                    launch_compress_norm(st, static_cast<const float*>(rs.comp_score_f32.ptr),
                                         static_cast<const int64_t*>(rs.pos_d.ptr),
                                         ring_d, sslot_d,
                                         static_cast<const int32_t*>(rs.qsl_d.ptr),
                                         static_cast<const int32_t*>(rs.seq_of_row_d.ptr),
                                         lw.comp_norm.ptr, rs.comp_latent.ptr,
                                         R_b, S_b, 8, ratio, kRmsEps);
                    launch_rope_quant_insert_v4(st, rs.comp_latent.ptr,
                                                static_cast<const int64_t*>(rs.pos_d.ptr),
                                                cs_ptr,
                                                static_cast<uint8_t*>(rs.comp_pools[kv_pool].ptr),
                                                cslot_d, R_b, cstride, rpp, ratio);
                    rs.lt.gemm_bf16_tn(st, R_b, 128, 512,
                                       rs.comp_latent.ptr, 512, lw.idx_wk.ptr, 512,
                                       rs.idx_k_pre.ptr, 128);
                    launch_indexer_k_norm_rope_store(st, rs.idx_k_pre.ptr,
                                                     static_cast<const int64_t*>(rs.pos_d.ptr),
                                                     cs_ptr, lw.idx_k_norm.ptr,
                                                     static_cast<uint8_t*>(rs.idx_pools[kv_pool].ptr),
                                                     cslot_d, R_b, istride, rpp, ratio, kRmsEps);
                }
                mark(3);

                // B3. DSA Sparse Indexer launched on idx_st (or st when FPR_PURE_IDX_SYNC=1)
                bool idx_async = false;
                if (is_index_layer(L)) {
                    const int32_t rpp = kPageTokens / ratio;
                    const int32_t* clen_d = (ratio == 2) ? static_cast<const int32_t*>(rs.comp_len_cr2_d.ptr)
                                                         : static_cast<const int32_t*>(rs.comp_len_cr1_d.ptr);
                    const int32_t eff_ctx = (ratio == 2) ? (ctx_b / 2) : ctx_b;
                    cudaStream_t ist = kIdxSync ? st : idx_st;
                    FprCall icall = kIdxSync ? call : idx_call;
                    CublasLtPure& ilt = kIdxSync ? rs.lt : rs.lt_ctx;
                    if (!kIdxSync) {
                        cudaEventRecord(rs.ev_ag_done, st);
                        cudaStreamWaitEvent(idx_st, rs.ev_ag_done, 0);
                        idx_async = true;
                    }
                    if (eff_ctx <= 512) {
                        launch_local_to_global_topk(ist, nullptr,
                                                    static_cast<const int32_t*>(rs.bt_d.ptr), ld_bt,
                                                    static_cast<const int32_t*>(rs.seq_of_row_d.ptr),
                                                    clen_d,
                                                    static_cast<int32_t*>(rs.fmla_indices.ptr),
                                                    static_cast<int32_t*>(rs.fmla_topk_len.ptr),
                                                    R_b, 512, rpp);
                    } else {
                        if (!early_idx_q) {
                            if (!early_idx_wp) {
                                ilt.gemm_bf16_tn(ist, R_b, 32, kHidden, rs.x_buf.ptr, kHidden, lw.idx_wp.ptr, kHidden, rs.idx_w_bf16.ptr, 32);
                            }
                            ilt.gemm_bf16_tn(ist, R_b, 4096, kQLora, rs.q_normed.ptr, kQLora, lw.idx_wq_b.ptr, kQLora, rs.idx_q_bf16.ptr, 4096);
                            launch_indexer_q_rope_quant(ist, static_cast<const int64_t*>(rs.pos_d.ptr),
                                                        rs.idx_q_bf16.ptr, cs_ptr, rs.idx_w_bf16.ptr,
                                                        rs.idx_q_fp8.ptr, static_cast<float*>(rs.idx_w_out.ptr),
                                                        R_b, 1.0f / std::sqrt(128.0f), 1.0f / std::sqrt(32.0f));
                        }
                        const int64_t istride = idx_page_bytes_of_pool(kv_pool);
                        const bool use_cand = (L > 20 && ctx_b > 16384);
                        const int32_t idx_chunk = (128 / rps) * rps;
                        if (use_cand) {
                            const int64_t nwords = std::max<int64_t>(1, std::min<int64_t>(8192, (eff_ctx + 255) / 256));
                            for (int32_t r0 = 0; r0 < R_b; r0 += idx_chunk) {
                                const int32_t nr = std::min(idx_chunk, R_b - r0);
                                FprIdx2fFcand8PrepArgs pa{icall, static_cast<const int32_t*>(rs.idx_cand_l20.ptr) + static_cast<size_t>(r0) * 2048,
                                                          2048, nr, 2048,
                                                          clen_d + r0, 1, nwords,
                                                          static_cast<int32_t*>(rs.idx_ublk.ptr),
                                                          static_cast<int32_t*>(rs.idx_uslot.ptr),
                                                          static_cast<int32_t*>(rs.idx_nunion.ptr),
                                                          static_cast<int32_t*>(rs.idx_cblk.ptr), 2048,
                                                          static_cast<int32_t*>(rs.idx_clen.ptr)};
                                kernels.idx_f8_prep(&pa);
                                FprIdx2fFcand8LogitsArgs la{icall, static_cast<const uint8_t*>(rs.idx_q_fp8.ptr) + static_cast<size_t>(r0) * 4096,
                                                            nr, 1,
                                                            static_cast<const uint8_t*>(rs.idx_pools[kv_pool].ptr), kv_pages, istride,
                                                            static_cast<const float*>(rs.idx_w_out.ptr) + static_cast<size_t>(r0) * 32,
                                                            clen_d + r0,
                                                            static_cast<const int32_t*>(rs.bt_row_d.ptr) + static_cast<size_t>(r0) * ld_bt, ld_bt,
                                                            static_cast<const int32_t*>(rs.idx_ublk.ptr),
                                                            static_cast<const int32_t*>(rs.idx_uslot.ptr),
                                                            static_cast<const int32_t*>(rs.idx_nunion.ptr), 2048,
                                                            static_cast<float*>(rs.idx_logits_f32.ptr), 16384, 16384, nullptr};
                                kernels.idx_f8_logits(&la);
                                FprIdx2fTopkBlockMaxArgs bma{icall, static_cast<const float*>(rs.idx_logits_f32.ptr), 16384,
                                                             static_cast<const int32_t*>(rs.idx_clen.ptr), nr,
                                                             static_cast<float*>(rs.idx_bmax_f32.ptr), 2048, 16384};
                                kernels.idx_topk_block_max(&bma);
                                FprIdx2fTopk4Args tk4{icall, static_cast<const float*>(rs.idx_logits_f32.ptr), 16384,
                                                      static_cast<const int32_t*>(rs.idx_clen.ptr),
                                                      static_cast<const float*>(rs.idx_bmax_f32.ptr), 2048, 2048,
                                                      static_cast<int32_t*>(rs.fmla_indices.ptr) + static_cast<size_t>(r0) * 512, 512,
                                                      static_cast<const int32_t*>(rs.idx_cblk.ptr), 2048, 512,
                                                      static_cast<int32_t*>(rs.idx_slow_cnt.ptr), 256, nr,
                                                      static_cast<const int32_t*>(rs.bt_d.ptr), ld_bt,
                                                      static_cast<const int32_t*>(rs.seq_of_row_d.ptr) + r0,
                                                      static_cast<int32_t*>(rs.fmla_topk_len.ptr) + r0, rpp};
                                kernels.idx_topk4_topk4(&tk4);
                            }
                        } else {
                            const int64_t ld_out = ((eff_ctx + 7) / 8) * 8;
                            const int64_t nblocks = ld_out / 8;
                            const int32_t idx_nn = (rps % 4 == 0) ? 4 : ((rps % 2 == 0) ? 2 : 1);
                            const int64_t max_by_logits = static_cast<int64_t>(rs.idx_logits_f32.bytes) / (ld_out * sizeof(float));
                            const int64_t max_by_bmax = static_cast<int64_t>(rs.idx_bmax_f32.bytes) / (nblocks * sizeof(float));
                            int32_t dense_chunk = static_cast<int32_t>(std::min<int64_t>({1024LL, static_cast<int64_t>(R_b), max_by_logits, max_by_bmax}));
                            dense_chunk = std::max<int32_t>(rps, (dense_chunk / rps) * rps);
                            for (int32_t r0 = 0; r0 < R_b; r0 += dense_chunk) {
                                const int32_t nr = std::min(dense_chunk, R_b - r0);
                                if (rps == 8 && (nr % 8) == 0 && (nr / 8) <= 1024 && kernels.idx_pf4_logits_prefill) {
                                    // idx2f_pf4: 2 pseudo-requests of 4 rows (= 8 rows per seq) share ONE index-K TMA stream -> 2x less HBM!
                                    FprIdx2fPf4LogitsPrefillArgs pfa{};
                                    pfa.call = icall;
                                    pfa.q = static_cast<const uint8_t*>(rs.idx_q_fp8.ptr) + static_cast<size_t>(r0) * 4096;
                                    pfa.b = nr / 4;
                                    pfa.kv = static_cast<const uint8_t*>(rs.idx_pools[kv_pool].ptr);
                                    pfa.num_pages = kv_pages;
                                    pfa.page_stride = istride;
                                    pfa.page_tok = rpp;
                                    pfa.weights = static_cast<const float*>(rs.idx_w_out.ptr) + static_cast<size_t>(r0) * 32;
                                    pfa.ctx = clen_d + r0;
                                    pfa.block_table = static_cast<const int32_t*>(rs.bt_row_d.ptr) + static_cast<size_t>(r0) * ld_bt;
                                    pfa.ld_bt = static_cast<int64_t>(4) * ld_bt;
                                    pfa.bt_cols = ld_bt;
                                    pfa.gstart = static_cast<const int32_t*>(rs.idx_pf4_gstart2.ptr);
                                    pfa.g = nr / 8;
                                    pfa.out = static_cast<float*>(rs.idx_logits_f32.ptr);
                                    pfa.ld_out = ld_out;
                                    pfa.abl = 0;
                                    kernels.idx_pf4_logits_prefill(&pfa);
                                } else {
                                    const int32_t nb = nr / idx_nn;
                                    const int32_t* bt_ptr = (idx_nn == rps)
                                        ? (static_cast<const int32_t*>(rs.bt_d.ptr) + static_cast<size_t>(r0 / rps) * ld_bt)
                                        : (static_cast<const int32_t*>(rs.bt_row_d.ptr) + static_cast<size_t>(r0) * ld_bt);
                                    const int64_t bt_stride = (idx_nn == rps) ? ld_bt : static_cast<int64_t>(idx_nn) * ld_bt;
                                    FprIdx2fFcand8LogitsDenseArgs da{icall, static_cast<const uint8_t*>(rs.idx_q_fp8.ptr) + static_cast<size_t>(r0) * 4096,
                                                                     nb, idx_nn,
                                                                     static_cast<const uint8_t*>(rs.idx_pools[kv_pool].ptr), kv_pages, istride, rpp,
                                                                     static_cast<const float*>(rs.idx_w_out.ptr) + static_cast<size_t>(r0) * 32,
                                                                     clen_d + r0,
                                                                     bt_ptr, bt_stride, ld_bt,
                                                                     static_cast<float*>(rs.idx_logits_f32.ptr), ld_out};
                                    kernels.idx_f8_logits_dense(&da);
                                }
                                FprIdx2fTopkBlockMaxArgs bma{icall, static_cast<const float*>(rs.idx_logits_f32.ptr), ld_out,
                                                             clen_d + r0, nr, static_cast<float*>(rs.idx_bmax_f32.ptr), nblocks, eff_ctx};
                                kernels.idx_topk_block_max(&bma);
                                if (L == 20 && ctx_b > 16384) {
                                    FprIdx2fTopkSelectBlocksArgs sba{icall, static_cast<const float*>(rs.idx_bmax_f32.ptr), nblocks, nblocks,
                                                                     static_cast<const int32_t*>(rs.idx_nb_lens.ptr) + r0,
                                                                     static_cast<int32_t*>(rs.idx_cand_l20.ptr) + static_cast<size_t>(r0) * 2048,
                                                                     2048, 2048, nr};
                                    kernels.idx_topk_select_blocks(&sba);
                                }
                                FprIdx2fTopk4Args tk4{icall, static_cast<const float*>(rs.idx_logits_f32.ptr), ld_out,
                                                      clen_d + r0, static_cast<const float*>(rs.idx_bmax_f32.ptr), nblocks, nblocks,
                                                      static_cast<int32_t*>(rs.fmla_indices.ptr) + static_cast<size_t>(r0) * 512, 512,
                                                      nullptr, 0, 512, static_cast<int32_t*>(rs.idx_slow_cnt.ptr), 256, nr,
                                                      static_cast<const int32_t*>(rs.bt_d.ptr), ld_bt,
                                                      static_cast<const int32_t*>(rs.seq_of_row_d.ptr) + r0,
                                                      static_cast<int32_t*>(rs.fmla_topk_len.ptr) + r0, rpp};
                                kernels.idx_topk4_topk4(&tk4);
                            }
                        }
                    }
                    if (!kIdxSync) cudaEventRecord(rs.ev_ctx_kv_done, idx_st);
                }
                mark(4);

                // wq_b: DeepGEMM FP8 + rope_q_insert for R_b >= 128, else fused w8a16.gemm (RoPE + window KV insert)!
                if (R_b >= 128 && lw.wq_b_fp8.ptr && lw.wq_b_sfb.ptr && kernels.dg_fp8_gemm_nt) {
                    mm_fp8_or_bf16(rs, st, R_b, kNumHeads * kHeadDim, kQLora,
                                   rs.q_normed.ptr, lw.wq_b, lw.wq_b_fp8, lw.wq_b_sfb,
                                   rs.q_buf.ptr, rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr), 64);
                    FprAttnDenseRopeQInsertArgs ra{};
                    ra.call = call;
                    ra.q = rs.q_buf.ptr; ra.kv = rs.kv_normed.ptr;
                    ra.pos = static_cast<const int64_t*>(rs.pos_d.ptr); ra.cos_sin = cs_ptr;
                    ra.slot_mapping = static_cast<const int64_t*>(rs.win_slot_map_d.ptr);
                    ra.cache = static_cast<uint8_t*>(rs.win_pools[L].ptr);
                    ra.t = R_b; ra.nh = kNumHeads;
                    ra.page_stride = kWinLayerPageBytes; ra.shift = 5; ra.do_insert = 1;
                    kernels.attn_rope_q_insert(&ra);
                } else {
                    FprW8a16GemmArgs wg{};
                    wg.call = call;
                    wg.x = rs.q_normed.ptr; wg.ntok = R_b; wg.kx = kQLora; wg.x_ld = kQLora;
                    wg.packed = static_cast<const uint8_t*>(lw.wq_b_w8.ptr);
                    wg.nchunk = 10; wg.tiles = 128;
                    wg.y = rs.q_buf.ptr; wg.ldy = 32768; wg.y_cols = 32768;
                    wg.splits = 1;
                    wg.pos = static_cast<const int64_t*>(rs.pos_d.ptr);
                    wg.cs = cs_ptr;
                    wg.kv = rs.kv_normed.ptr;
                    wg.slot = static_cast<const int64_t*>(rs.win_slot_map_d.ptr);
                    wg.cache = static_cast<uint8_t*>(rs.win_pools[L].ptr);
                    wg.page_stride = kWinLayerPageBytes;
                    wg.shift = 5;
                    kernels.w8a16_gemm(&wg);
                }

                // Join overlapped indexer (idx_st) before FlashMLA reads fmla_indices/fmla_topk_len
                mark(10);
                if (idx_async) cudaStreamWaitEvent(st, rs.ev_ctx_kv_done, 0);
                mark(5);

                // FlashMLA Sparse Decode (reuses sched_meta across layers of same ratio!)
                {
                    const bool has_comp = (kv_pool >= 0);
                    const int sched_slot = (ratio == 0) ? 0 : (ratio == 2 ? 1 : 2);
                    const int32_t n_parts = fpr_flashmla_sm90_num_sm_parts(132, 1, kNumHeads);
                    FprFlashMlaSparseDecodeArgs fa{};
                    fa.call = call;
                    fa.b = R_b; fa.s_q = 1; fa.h_q = kNumHeads; fa.d_qk = kHeadDim; fa.d_v = kHeadDim;
                    fa.kv_format = FPR_FMLA_FMT_V4;
                    fa.num_blocks = static_cast<int32_t>(win_pages);
                    fa.page_block_size = kWinPageTokens; fa.topk = 128; fa.num_sms = 132; fa.sm_scale = kSmScale;
                    fa.q = rs.q_buf.ptr; fa.kv = rs.win_pools[L].ptr;
                    fa.indices = static_cast<const int32_t*>(rs.win_indices_d.ptr);
                    fa.topk_length = static_cast<const int32_t*>(rs.win_len_d.ptr);
                    fa.attn_sink = static_cast<const float*>(lw.sink.ptr);
                    fa.stride_q_b = 32768; fa.stride_q_s_q = 32768; fa.stride_q_h_q = 512;
                    fa.stride_kv_block = kWinLayerPageBytes; fa.stride_kv_row = kKvBytesPerTokV4;
                    fa.stride_indices_b = 128; fa.stride_indices_s_q = 128;
                    if (has_comp) {
                        fa.extra_num_blocks = static_cast<int32_t>(kv_pages);
                        fa.extra_page_block_size = kPageTokens / ratio;
                        fa.extra_topk = 512;
                        fa.extra_kv = rs.comp_pools[kv_pool].ptr;
                        fa.extra_indices = static_cast<const int32_t*>(rs.fmla_indices.ptr);
                        fa.extra_topk_length = static_cast<const int32_t*>(rs.fmla_topk_len.ptr);
                        fa.stride_extra_kv_block = comp_page_bytes_of_pool(kv_pool);
                        fa.stride_extra_kv_row = kKvBytesPerTokV4;
                        fa.stride_extra_indices_b = 512; fa.stride_extra_indices_s_q = 512;
                    }
                    fa.out = rs.o_buf.ptr;
                    fa.stride_o_b = 32768; fa.stride_o_s_q = 32768; fa.stride_o_h_q = 512;
                    fa.lse = static_cast<float*>(rs.fmla_lse.ptr);
                    fa.compute_sched_meta = sched_valid[sched_slot] ? 0 : 1;
                    fa.num_sm_parts = n_parts;
                    fa.tile_scheduler_metadata = static_cast<int32_t*>(rs.fmla_sched_meta[sched_slot].ptr);
                    fa.num_splits = static_cast<int32_t*>(rs.fmla_num_splits[sched_slot].ptr);
                    fa.lse_accum = static_cast<float*>(rs.fmla_lse_accum.ptr);
                    fa.o_accum = static_cast<float*>(rs.fmla_o_accum.ptr);
                    kernels.fmla_sparse_decode(&fa);
                    sched_valid[sched_slot] = true;
                }
                mark(6);

                // Output projection: Fused ropeq64 inv_rope+FP8 quant + DeepGEMM for R_b >= 64, else fused w8a16!
                if (R_b >= 64 && lw.wo_a_fp8.ptr && lw.wo_a_sfb.ptr && kernels.dg_fp8_einsum &&
                    lw.wo_b_fp8.ptr && lw.wo_b_sfb.ptr && kernels.dg_fp8_gemm_nt) {
                    const int32_t sfa_stride = ((R_b + 3) / 4) * 4;
                    if (kernels.ropeq64_inv_rope_fp8_quant) {
                        FprRopeq64InvRopeFp8QuantArgs rq{call, rs.o_buf.ptr, 32768, 512,
                                                         static_cast<const int64_t*>(rs.pos_d.ptr), cs_ptr, 64,
                                                         R_b, kOGroups, static_cast<uint8_t*>(rs.dg_act_fp8.ptr),
                                                         static_cast<float*>(rs.dg_sfa.ptr)};
                        kernels.ropeq64_inv_rope_fp8_quant(&rq);
                    } else {
                        launch_inv_rope_fp8_quant_128_bghk(st, rs.o_buf.ptr, static_cast<const int64_t*>(rs.pos_d.ptr),
                                                           cs_ptr, rs.dg_act_fp8.ptr,
                                                           static_cast<float*>(rs.dg_sfa.ptr),
                                                           R_b, kOGroups, 4096, sfa_stride);
                    }
                    FprDgEinsumArgs ea{};
                    ea.call = call;
                    ea.a = {rs.dg_act_fp8.ptr, {R_b, kOGroups, 4096, 0}, {4096, R_b * 4096, 1, 0}, 3, FPR_DG_E4M3};
                    ea.sfa = {rs.dg_sfa.ptr, {R_b, kOGroups, 32, 0}, {1, 32 * sfa_stride, sfa_stride, 0}, 3, FPR_DG_F32};
                    ea.b = {lw.wo_a_fp8.ptr, {kOGroups, kOLora, 4096, 0}, {kOLora * 4096, 4096, 1, 0}, 3, FPR_DG_E4M3};
                    ea.sfb = {lw.wo_a_sfb.ptr, {kOGroups, kOLora / 128, 32, 0}, {(kOLora / 128) * 32, 32, 1, 0}, 3, FPR_DG_F32};
                    ea.d = {rs.o_a_buf.ptr, {R_b, kOGroups, kOLora, 0}, {kOGroups * kOLora, kOLora, 1, 0}, 3, FPR_DG_BF16};
                    ea.num_sms = dg_opt_sms(R_b, kOLora, 4096);
                    kernels.dg_fp8_einsum(&ea);

                    mm_fp8_or_bf16(rs, st, R_b, kHidden, kOGroups * kOLora,
                                   rs.o_a_buf.ptr, lw.wo_b, lw.wo_b_fp8, lw.wo_b_sfb,
                                   rs.y_buf.ptr, rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr), 64);
                } else {
                    // Fused inv_rope + grouped wo_a in ONE w8a16.gemm launch (splits=4)!
                    {
                        FprW8a16GemmArgs wg{};
                        wg.call = call;
                        wg.x = rs.o_buf.ptr; wg.ntok = R_b; wg.kx = 32768; wg.x_ld = 32768;
                        wg.packed = static_cast<const uint8_t*>(lw.wo_a_w8.ptr);
                        wg.nchunk = 32; wg.tiles = 32;
                        wg.y = rs.o_a_buf.ptr; wg.ldy = 8192; wg.y_cols = 8192;
                        wg.rows_per_group = 1024; wg.kx_per_group = 4096;
                        wg.splits = 4;
                        wg.inv_pos = static_cast<const int64_t*>(rs.pos_d.ptr);
                        wg.cs = cs_ptr;
                        wg.ws = static_cast<float*>(rs.w8_ws.ptr); wg.ws_floats = 4259840;
                        wg.cnt = static_cast<int32_t*>(lw.w8_cnt_woa.ptr); wg.cnt_n = 32;
                        kernels.w8a16_gemm(&wg);
                    }
                    // wo_b in ONE w8a16.gemm launch (splits=6)!
                    {
                        FprW8a16GemmArgs wg{};
                        wg.call = call;
                        wg.x = rs.o_a_buf.ptr; wg.ntok = R_b; wg.kx = 8192; wg.x_ld = 8192;
                        wg.packed = static_cast<const uint8_t*>(lw.wo_b_w8.ptr);
                        wg.nchunk = 64; wg.tiles = 20;
                        wg.y = rs.y_buf.ptr; wg.ldy = kHidden; wg.y_cols = kHidden;
                        wg.splits = 6;
                        wg.ws = static_cast<float*>(rs.w8_ws.ptr); wg.ws_floats = 4259840;
                        wg.cnt = static_cast<int32_t*>(lw.w8_cnt_wob.ptr); wg.cnt_n = 20;
                        kernels.w8a16_gemm(&wg);
                    }
                }

                // C. Pre-FFN mHC boundary (fmix+fb_mix deferred into MoE on side_stream: ENG_C128_FFN_MIX_IN_MOE=1!)
                mark(7);
                sync_mhc();
                {
                    FprMhcfFrowArgs fr{call, rs.y_buf.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                                       static_cast<const float*>(lw.nf.ptr), kRmsEps, nxt_rs, rs.x_buf.ptr,
                                       static_cast<int32_t*>(rs.ptok_d.ptr), R_b};
                    kernels.mhcf_frow(&fr);
                    cur_rs = nxt_rs;
                    nxt_rs = (cur_rs == rs.rs_a.ptr) ? rs.rs_b.ptr : rs.rs_a.ptr;
                }

                // D. Router GEMM + AG:
                //    R_b >= 32: overlapped ag_push_noep (on idx_st || Router GEMM!) + rtop_agw (on st)
                //    R_b <  32: fused comm_c1.ag_rt
                if (use_agf) {
                    cudaEventRecord(rs.ev_ag_done, st);
                    cudaStreamWaitEvent(idx_st, rs.ev_ag_done, 0);
                    FprCommC1AgPushNoepArgs ap{};
                    ap.c = idx_call;
                    ap.src = rs.x_buf.ptr;
                    ap.R = R_b; ap.RB = kHidden * 2; ap.ncta = kAgfNcta;
                    for (int j = 0; j < W; ++j) {
                        ap.bufs[j] = ctx.ag_x_ptrs[j];
                        ap.flags[j] = agf_fl_arr[j];
                    }
                    kernels.comm_c1_ag_push_noep(&ap);
                    cudaEventRecord(rs.ev_ctx_kv_done, idx_st);

                    rs.lt.gemm_bf16_tn_f32out(st, R_b, kNumExperts, kHidden,
                                              rs.x_buf.ptr, kHidden, lw.gate_w.ptr, kHidden,
                                              static_cast<float*>(rs.gate_logits.ptr), kNumExperts);
                    FprCommC1RtopAgwArgs rw{};
                    rw.c = call;
                    rw.logits = static_cast<const float*>(rs.gate_logits.ptr);
                    rw.bias = static_cast<const float*>(lw.gate_b.ptr);
                    rw.valid = static_cast<const uint8_t*>(rs.valid_d.ptr);
                    rw.ptok = static_cast<const int32_t*>(rs.ptok_d.ptr);
                    rw.ids = static_cast<int32_t*>(rs.moe_ids_d.ptr);
                    rw.wts = static_cast<float*>(rs.moe_wts_d.ptr);
                    rw.rrow = rs.route_row.ptr;
                    rw.route_scale = kRouteScale;
                    rw.R = R_b;
                    for (int j = 0; j < W; ++j) {
                        rw.bufs2[j] = ctx.ag_rt_ptrs[j];
                        rw.rt_flags[j] = rt_fl_arr[j];
                    }
                    rw.my_agf_fl = agf_fl_arr[r];
                    rw.my_rt_fl = rt_fl_arr[r];
                    rw.rt_ep = rt_ep_ptr;
                    rw.ticket = rtop_ticket_base + L;
                    rw.agf_signals = agf_sigs;
                    kernels.comm_c1_rtop_agw(&rw);
                } else {
                    rs.lt.gemm_bf16_tn_f32out(st, R_b, kNumExperts, kHidden,
                                              rs.x_buf.ptr, kHidden, lw.gate_w.ptr, kHidden,
                                              static_cast<float*>(rs.gate_logits.ptr), kNumExperts);
                    FprCommC1AgRtArgs ag{};
                    ag.c = call;
                    ag.src = rs.x_buf.ptr;
                    ag.logits = static_cast<const float*>(rs.gate_logits.ptr);
                    ag.bias = static_cast<const float*>(lw.gate_b.ptr);
                    ag.valid = static_cast<const uint8_t*>(rs.valid_d.ptr);
                    ag.ptok = static_cast<const int32_t*>(rs.ptok_d.ptr);
                    ag.ids = static_cast<int32_t*>(rs.moe_ids_d.ptr);
                    ag.wts = static_cast<float*>(rs.moe_wts_d.ptr);
                    ag.rrow = rs.route_row.ptr;
                    ag.route_scale = kRouteScale;
                    ag.R = R_b; ag.RB = kHidden * 2; ag.ncta = ncta;
                    for (int j = 0; j < W; ++j) {
                        ag.bufs[j] = ctx.ag_x_ptrs[j];
                        ag.bufs2[j] = ctx.ag_rt_ptrs[j];
                        ag.flags[j] = ctx.ag_c1_fl_ptrs[j];
                    }
                    ag.epoch = static_cast<uint32_t*>(rs.ag_c1_epoch.ptr);
                    ag.myflag = ctx.ag_c1_fl_ptrs[r];
                    ag.ticket = static_cast<uint32_t*>(rs.ag_c1_ticket.ptr) + L;
                    ag.signals = c1_sigs;
                    kernels.comm_c1_ag_rt(&ag);
                }

                // E. Overlapped quant_tok || route2r -> gather_q8 -> deferred Shared Expert + Pre-FFN fmix (side) || gemm12 (st)!
                mark(8);
                auto launch_shared_and_ffn_mhc = [&]() {
                    static const bool kPtxFusedSh = []() {
                        const char* e = std::getenv("FPR_PURE_PTX_FUSED_SH");
                        return (e && std::atoi(e) != 0);
                    }();
                    if (kPtxFusedSh && lw.sw13_fp8.ptr && lw.sw13_sfb.ptr && lw.sw2_fp8.ptr && lw.sw2_sfb.ptr) {
                        launch_ptx_shared_expert_fused(side, rs.ag_x.ptr,
                                                       lw.sw13_fp8.ptr, static_cast<const float*>(lw.sw13_sfb.ptr),
                                                       lw.sw2_fp8.ptr, static_cast<const float*>(lw.sw2_sfb.ptr),
                                                       rs.sh_out.ptr, WR);
                        cudaEventRecord(rs.ev_sh_done, side);
                        return;
                    }
                    static const int32_t kShFp8MinT = []() {
                        const char* e = std::getenv("FPR_PURE_SH_FP8_MIN_T");
                        return (e && *e) ? std::atoi(e) : 1536;
                    }();
                    static const int32_t kSh2Fp8MinT = []() {
                        const char* e = std::getenv("FPR_PURE_SH2_FP8_MIN_T");
                        return (e && *e) ? std::atoi(e) : 1536;
                    }();
                    mm_fp8_or_bf16(rs, side, WR, 2 * kSharedInterLocal, kHidden,
                                   rs.ag_x.ptr, lw.sw13, lw.sw13_fp8, lw.sw13_sfb,
                                   rs.sh_gu.ptr, rs.dg_sh_act_fp8.ptr, static_cast<float*>(rs.dg_sh_sfa.ptr), kShFp8MinT);
                    bool sw2_done = false;
                    if (WR >= kSh2Fp8MinT && lw.sw2_fp8.ptr && lw.sw2_sfb.ptr && kernels.dg_fp8_gemm_nt) {
                        const int32_t sfa_stride = ((WR + 3) / 4) * 4;
                        if (kernels.comm_c1_swiglu_aq128_576) {
                            FprCommC1SwigluAqArgs sqa{side_call, rs.sh_gu.ptr, rs.dg_sh_act_fp8.ptr,
                                                      static_cast<float*>(rs.dg_sh_sfa.ptr), WR, 0};
                            kernels.comm_c1_swiglu_aq128_576(&sqa);
                        } else {
                            MoeV4SwigluArgs swa{side_call, rs.sh_gu.ptr, rs.sh_h.ptr, WR, kSharedInterLocal};
                            kernels.moe_v4_swiglu(&swa);
                            launch_pad_bf16_k(side, rs.sh_h.ptr, rs.sh_h_pad.ptr, WR, kSharedInterLocal, 640);
                            launch_fp8_act_quant_128(side, rs.sh_h_pad.ptr, rs.dg_sh_act_fp8.ptr,
                                                     static_cast<float*>(rs.dg_sh_sfa.ptr), WR, 640, sfa_stride);
                        }
                        FprDgGemmArgs a{};
                        a.call = side_call;
                        a.a = {rs.dg_sh_act_fp8.ptr, {WR, 640, 0, 0}, {640, 1, 0, 0}, 2, FPR_DG_E4M3};
                        a.sfa = {rs.dg_sh_sfa.ptr, {WR, 5, 0, 0}, {1, sfa_stride, 0, 0}, 2, FPR_DG_F32};
                        a.b = {lw.sw2_fp8.ptr, {kHidden, 640, 0, 0}, {640, 1, 0, 0}, 2, FPR_DG_E4M3};
                        a.sfb = {lw.sw2_sfb.ptr, {kHidden / 128, 5, 0, 0}, {5, 1, 0, 0}, 2, FPR_DG_F32};
                        a.d = {rs.sh_out.ptr, {WR, kHidden, 0, 0}, {kHidden, 1, 0, 0}, 2, FPR_DG_BF16};
                        a.num_sms = dg_opt_sms(WR, kHidden, 640);
                        if (kernels.dg_fp8_gemm_nt(&a) == FPR_OK) sw2_done = true;
                    }
                    if (!sw2_done) {
                        MoeV4SwigluArgs swa{side_call, rs.sh_gu.ptr, rs.sh_h.ptr, WR, kSharedInterLocal};
                        kernels.moe_v4_swiglu(&swa);
                        rs.lt.gemm_bf16_tn(side, WR, kHidden, kSharedInterLocal,
                                           rs.sh_h.ptr, kSharedInterLocal, lw.sw2.ptr, kSharedInterLocal,
                                           rs.sh_out.ptr, kHidden);
                    }
                    cudaEventRecord(rs.ev_sh_done, side);
                };

                cudaEventRecord(rs.ev_ag_done, st);
                cudaStreamWaitEvent(side, rs.ev_ag_done, 0);

                // Routed FP4 MoE + FUSED RS push:
                if (use_dec_mpf) {
                    // TMA direct-reduce W4A8 moe_prefill (0x95): fused combine+sh_out -> rs.moe_part -> comm_c1.rs_pushv!
                    finish_mhc_side_on_current_side(lw.ff_fnf, lw.sf, lw.bf, cur_rs);
                    launch_shared_and_ffn_mhc();
                    mark(11);
                    FprMoePrefillRunArgs ma{};
                    ma.call = call;
                    ma.x = rs.ag_x.ptr;
                    ma.routes = static_cast<const uint8_t*>(rs.ag_route.ptr);
                    ma.sh_addend = rs.sh_out.ptr;
                    ma.out = rs.moe_part.ptr;
                    ma.w13 = static_cast<const uint8_t*>(lw.w13.ptr);
                    ma.s13 = static_cast<const uint8_t*>(lw.s13.ptr);
                    ma.w2 = static_cast<const uint8_t*>(lw.w2.ptr);
                    ma.s2 = static_cast<const uint8_t*>(lw.s2.ptr);
                    ma.T = WR; ma.H = kHidden; ma.E = kNumExperts; ma.I = kSharedInterLocal; ma.K = kTopKExperts;
                    ma.variant = 0x95LL; ma.limit = kSwigluLimit;
                    ma.ws = rs.mpf_ws.ptr; ma.ws_bytes = static_cast<int64_t>(rs.mpf_ws.bytes);
                    ma.sh_ready_event = rs.ev_sh_done;
                    kernels.moe_prefill_run(&ma);
                    mark(12);
                    mark(13);
                    FprCommC1RsPushvArgs rsp{};
                    rsp.c = call;
                    rsp.part = rs.moe_part.ptr;
                    rsp.gr = rs.ag_route.ptr;
                    rsp.R = R_b; rsp.H = kHidden; rsp.ncta = ncta;
                    for (int j = 0; j < W; ++j) {
                        rsp.bufs[j] = ctx.rs_c1_recv_ptrs[j];
                        rsp.flags[j] = ctx.rs_c1_fl_ptrs[j];
                    }
                    rsp.epoch = static_cast<uint32_t*>(rs.rs_c1_epoch.ptr);
                    kernels.comm_c1_rs_pushv(&rsp);
                    if (cfg.enable_engram && (L == 0 || L == 13) && eg_tables[engram_lidx(L + 1)]) {
                        FprCommC1RsSumvArgs rsv{};
                        rsv.c = call;
                        rsv.recv = rs.rs_c1_recv.ptr;
                        rsv.flag = ctx.rs_c1_fl_ptrs[r];
                        rsv.epoch = static_cast<const uint32_t*>(rs.rs_c1_epoch.ptr);
                        rsv.out = rs.y_buf.ptr;
                        rsv.gr = rs.ag_route.ptr;
                        rsv.R = R_b; rsv.H = kHidden;
                        rsv.signals = c1_sigs; rsv.ncta = 64;
                        kernels.comm_c1_rs_sumv(&rsv);
                        rs_fused_pending = false;
                    } else {
                        rs_fused_pending = true;
                    }
                } else if (WR <= 2048) {
                    static const int kShDefer = []() {
                        const char* e = std::getenv("FPR_PURE_SH_DEFER");
                        return (e && *e) ? std::atoi(e) : 1;
                    }();
                    // Overlap k_quant_tok + Pre-FFN fmix (side) with route2r (st) -> fmix finishes BEFORE moe_x2 (0 sync_mhc stall!)
                    FprMoeX2QuantTokArgs qta{side_call, rs.ag_x.ptr, WR, rs.moe_img.ptr, static_cast<int64_t>(rs.moe_img.bytes)};
                    kernels.moe_x2_quant_tok(&qta);
                    cudaEventRecord(rs.ev_qt_done, side);
                    finish_mhc_side_on_current_side(lw.ff_fnf, lw.sf, lw.bf, cur_rs);
                    if (kShDefer == 0) launch_shared_and_ffn_mhc();

                    MoeV4Route2rArgs r2{};
                    r2.call = call;
                    r2.rows = rs.ag_route.ptr; r2.T = WR;
                    r2.ecs = rs.moe_ecs.ptr; r2.t1 = rs.moe_t1.ptr; r2.t2 = rs.moe_t2.ptr;
                    r2.counts = static_cast<int32_t*>(rs.moe_counts.ptr);
                    r2.slotmap = static_cast<int32_t*>(rs.moe_slotmap.ptr);
                    r2.ecs_bytes = static_cast<int64_t>(rs.moe_ecs.bytes);
                    r2.t1_bytes = static_cast<int64_t>(rs.moe_t1.bytes);
                    r2.t2_bytes = static_cast<int64_t>(rs.moe_t2.bytes);
                    r2.counts_n = 16; r2.slotmap_n = static_cast<int64_t>(WR) * kTopKExperts;
                    r2.grid = 0; r2.pdl = 3; r2.one_max_t = 2048;
                    if (kernels.moe_v4r_route2r(&r2) != FPR_OK) {
                        std::fprintf(stderr, "[FprEnginePure] FATAL route2r failed WR=%d\n", WR);
                    }

                    cudaStreamWaitEvent(st, rs.ev_qt_done, 0);
                    FprMoeX2GatherQ8Args gq8{call, rs.moe_ecs.ptr, static_cast<const int32_t*>(rs.moe_counts.ptr),
                                            rs.moe_img.ptr, static_cast<int64_t>(rs.moe_img.bytes), WR, 0, 0};
                    kernels.moe_x2_gather_q8(&gq8);
                    if (kShDefer != 0) {
                        cudaEventRecord(rs.ev_sh_go, st);
                        cudaStreamWaitEvent(side, rs.ev_sh_go, 0);
                        launch_shared_and_ffn_mhc();
                    }
                    mark(11);

                    // moe_x2 atomically resets rs.moe_ctr to 0 upon completion; no per-layer memset needed!
                    FprMoeX2RunArgs x2{};
                    x2.call = call;
                    x2.w13 = static_cast<const uint8_t*>(lw.w13.ptr);
                    x2.s13 = static_cast<const uint8_t*>(lw.s13.ptr);
                    x2.w2 = static_cast<const uint8_t*>(lw.w2.ptr);
                    x2.s2 = static_cast<const uint8_t*>(lw.s2.ptr);
                    x2.E = kNumExperts; x2.x = rs.ag_x.ptr; x2.T = WR;
                    x2.ecs = rs.moe_ecs.ptr; x2.counts = static_cast<const int32_t*>(rs.moe_counts.ptr);
                    x2.img = rs.moe_img.ptr; x2.img_bytes = static_cast<int64_t>(rs.moe_img.bytes);
                    x2.himg = rs.moe_himg.ptr; x2.himg_bytes = static_cast<int64_t>(rs.moe_himg.bytes);
                    x2.yout = rs.moe_yout.ptr; x2.ctr = static_cast<int32_t*>(rs.moe_ctr.ptr);
                    if (kernels.moe_x2_gemm12_w4a8(&x2) != FPR_OK) {
                        std::fprintf(stderr, "[FprEnginePure] FATAL moe_x2 gemm12 failed WR=%d\n", WR);
                    }
                    mark(12);

                    // F. FUSED combine + Shared Expert add + NVLink Lamport RS push (396 CTAs = 132/peer!)
                    cudaStreamWaitEvent(st, rs.ev_sh_done, 0);
                    mark(13);
                    const bool next_is_engram = cfg.enable_engram && (L == 0 || L == 13) && eg_tables[engram_lidx(L + 1)];
                    if (use_rsl) {
                        FprCommC1RsCpushlArgs rcl{};
                        rcl.c = call;
                        rcl.Y = rs.moe_yout.ptr;
                        rcl.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
                        rcl.sh = rs.sh_out.ptr;
                        rcl.out = rs.y_buf.ptr;
                        rcl.gr = rs.ag_route.ptr;
                        rcl.tick = static_cast<uint32_t*>(rs.rs_ltick.ptr);
                        rcl.R = R_b; rcl.H = kHidden; rcl.grid = kRslGrid;
                        for (int j = 0; j < W; ++j) rcl.lbufs[j] = ctx.rs_lamport_ptrs[j];
                        if (next_is_engram) {
                            kernels.comm_c1_rs_cpushl(&rcl);
                            rs_fused_pending = false;
                        } else {
                            kernels.comm_c1_rs_cpushl_push(&rcl);
                            rs_fused_pending = true;
                        }
                    } else {
                        FprCommC1RsCpushvArgs rcp{};
                        rcp.c = call;
                        rcp.Y = rs.moe_yout.ptr;
                        rcp.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
                        rcp.sh = rs.sh_out.ptr;
                        rcp.gr = rs.ag_route.ptr;
                        rcp.R = R_b; rcp.H = kHidden; rcp.ncta = ncta;
                        for (int j = 0; j < W; ++j) {
                            rcp.bufs[j] = ctx.rs_c1_recv_ptrs[j];
                            rcp.flags[j] = ctx.rs_c1_fl_ptrs[j];
                        }
                        rcp.epoch = static_cast<uint32_t*>(rs.rs_c1_epoch.ptr);
                        kernels.comm_c1_rs_cpushv(&rcp);
                        if (next_is_engram) {
                            FprCommC1RsSumvArgs rsv{};
                            rsv.c = call;
                            rsv.recv = rs.rs_c1_recv.ptr;
                            rsv.flag = ctx.rs_c1_fl_ptrs[r];
                            rsv.epoch = static_cast<const uint32_t*>(rs.rs_c1_epoch.ptr);
                            rsv.out = rs.y_buf.ptr;
                            rsv.gr = rs.ag_route.ptr;
                            rsv.R = R_b; rsv.H = kHidden;
                            rsv.signals = c1_sigs; rsv.ncta = 64;
                            kernels.comm_c1_rs_sumv(&rsv);
                            rs_fused_pending = false;
                        } else {
                            rs_fused_pending = true;
                        }
                    }
                } else {
                    finish_mhc_side_on_current_side(lw.ff_fnf, lw.sf, lw.bf, cur_rs);
                    launch_shared_and_ffn_mhc();
                    // WR > 2048 (R_b=576 -> WR=2304, R_b=640 -> WR=2560): 2 chunks of <= 1280 with moe_x2 + combine + rs_pushv!
                    constexpr int32_t kChunk = 1280;
                    bool waited_sh = false;
                    for (int32_t t0 = 0; t0 < WR; t0 += kChunk) {
                        const int32_t ct = std::min(kChunk, WR - t0);
                        const void* x_c = static_cast<const uint8_t*>(rs.ag_x.ptr) + static_cast<size_t>(t0) * kHidden * 2;
                        const void* rt_c = static_cast<const uint8_t*>(rs.ag_route.ptr) + static_cast<size_t>(t0) * 64;
                        const void* sh_c = static_cast<const uint8_t*>(rs.sh_out.ptr) + static_cast<size_t>(t0) * kHidden * 2;
                        void* part_c = static_cast<uint8_t*>(rs.moe_part.ptr) + static_cast<size_t>(t0) * kHidden * 2;

                        MoeV4Route2rArgs r2{};
                        r2.call = call;
                        r2.rows = rt_c; r2.T = ct;
                        r2.ecs = rs.moe_ecs.ptr; r2.t1 = rs.moe_t1.ptr; r2.t2 = rs.moe_t2.ptr;
                        r2.counts = static_cast<int32_t*>(rs.moe_counts.ptr);
                        r2.slotmap = static_cast<int32_t*>(rs.moe_slotmap.ptr);
                        r2.ecs_bytes = static_cast<int64_t>(rs.moe_ecs.bytes);
                        r2.t1_bytes = static_cast<int64_t>(rs.moe_t1.bytes);
                        r2.t2_bytes = static_cast<int64_t>(rs.moe_t2.bytes);
                        r2.counts_n = 16; r2.slotmap_n = static_cast<int64_t>(ct) * kTopKExperts;
                        r2.grid = 0; r2.pdl = 3; r2.one_max_t = 2048;
                        kernels.moe_v4r_route2r(&r2);

                        FprMoeX2RunArgs x2{};
                        x2.call = call;
                        x2.w13 = static_cast<const uint8_t*>(lw.w13.ptr);
                        x2.s13 = static_cast<const uint8_t*>(lw.s13.ptr);
                        x2.w2 = static_cast<const uint8_t*>(lw.w2.ptr);
                        x2.s2 = static_cast<const uint8_t*>(lw.s2.ptr);
                        x2.E = kNumExperts; x2.x = x_c; x2.T = ct;
                        x2.ecs = rs.moe_ecs.ptr; x2.counts = static_cast<const int32_t*>(rs.moe_counts.ptr);
                        x2.img = rs.moe_img.ptr; x2.img_bytes = static_cast<int64_t>(rs.moe_img.bytes);
                        x2.himg = rs.moe_himg.ptr; x2.himg_bytes = static_cast<int64_t>(rs.moe_himg.bytes);
                        x2.yout = rs.moe_yout.ptr; x2.ctr = static_cast<int32_t*>(rs.moe_ctr.ptr);
                        kernels.moe_x2_run_w4a8(&x2);

                        if (!waited_sh) {
                            cudaStreamWaitEvent(st, rs.ev_sh_done, 0);
                            waited_sh = true;
                        }
                        MoeV4CombineArgs cb{};
                        cb.call = call; cb.Y = rs.moe_yout.ptr;
                        cb.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
                        cb.sh = sh_c; cb.out = part_c; cb.T = ct;
                        kernels.moe_v4_combine(&cb);
                    }
                    FprCommC1RsPushvArgs rsp{};
                    rsp.c = call;
                    rsp.part = rs.moe_part.ptr;
                    rsp.gr = rs.ag_route.ptr;
                    rsp.R = R_b; rsp.H = kHidden; rsp.ncta = ncta;
                    for (int j = 0; j < W; ++j) {
                        rsp.bufs[j] = ctx.rs_c1_recv_ptrs[j];
                        rsp.flags[j] = ctx.rs_c1_fl_ptrs[j];
                    }
                    rsp.epoch = static_cast<uint32_t*>(rs.rs_c1_epoch.ptr);
                    kernels.comm_c1_rs_pushv(&rsp);
                    if (cfg.enable_engram && (L == 0 || L == 13) && eg_tables[engram_lidx(L + 1)]) {
                        FprCommC1RsSumvArgs rsv{};
                        rsv.c = call;
                        rsv.recv = rs.rs_c1_recv.ptr;
                        rsv.flag = ctx.rs_c1_fl_ptrs[r];
                        rsv.epoch = static_cast<const uint32_t*>(rs.rs_c1_epoch.ptr);
                        rsv.out = rs.y_buf.ptr;
                        rsv.gr = rs.ag_route.ptr;
                        rsv.R = R_b; rsv.H = kHidden;
                        rsv.signals = c1_sigs; rsv.ncta = 64;
                        kernels.comm_c1_rs_sumv(&rsv);
                        rs_fused_pending = false;
                    } else {
                        rs_fused_pending = true;
                    }
                }
                // Join overlapped ag_push_noep (idx_st) cleanly into CUDA Graph before next layer touches x_buf/idx_st
                if (use_agf) cudaStreamWaitEvent(st, rs.ev_ctx_kv_done, 0);
                mark(9);
                add_ms(1, 0, 1); add_ms(2, 1, 2); add_ms(3, 2, 3); add_ms(4, 3, 4); add_ms(5, 4, 10);
                add_ms(10, 10, 5);
                add_ms(6, 5, 6); add_ms(7, 6, 7); add_ms(8, 7, 8);
                if (WR <= 2048) {
                    add_ms(11, 8, 11); add_ms(12, 11, 12); add_ms(13, 12, 13); add_ms(14, 13, 9);
                } else {
                    add_ms(9, 8, 9);
                }
            }

            // 4. Final mHC fold + final RMSNorm fused with L39 RS-wait & RS-sum!
            sync_mhc();
            if (use_rsl) {
                FprMhcfFrowRslArgs frl{};
                frl.c = call;
                frl.Y = rs.moe_yout.ptr;
                frl.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
                frl.sh = rs.sh_out.ptr;
                frl.lbuf = rs.rs_lamport.ptr;
                frl.tick = static_cast<const uint32_t*>(rs.rs_ltick.ptr);
                frl.gr = rs.ag_route.ptr;
                frl.rs = cur_rs;
                frl.post = cur_post;
                frl.comb = cur_comb;
                frl.lag = cur_pre;
                frl.normw = static_cast<const float*>(rs.norm_w.ptr);
                frl.norm_eps = kRmsEps;
                frl.R = R_b;
                frl.xn = nxt_rs;
                frl.out = rs.x_buf.ptr;
                frl.ptok_o = nullptr;
                kernels.mhcf_frow_rsl(&frl);
            } else {
                FprMhcfFrowRsArgs frs{};
                frs.c = call;
                frs.slots = rs.rs_c1_recv.ptr;
                frs.slots_f32 = 0;
                frs.R = R_b;
                frs.flag = ctx.rs_c1_fl_ptrs[r];
                frs.epoch = static_cast<const uint32_t*>(rs.rs_c1_epoch.ptr);
                frs.signals = c1_sigs;
                frs.rs = cur_rs;
                frs.post = cur_post;
                frs.comb = cur_comb;
                frs.lag = cur_pre;
                frs.normw = static_cast<const float*>(rs.norm_w.ptr);
                frs.norm_eps = kRmsEps;
                frs.xn = nxt_rs;
                frs.out = rs.x_buf.ptr;
                frs.ptok_o = nullptr;
                kernels.mhcf_frow_rs(&frs);
            }
            };  // end record_decode_body

            if (do_brk) {
                record_decode_body(true);
                cudaStreamSynchronize(st);
                if (r == 0) {
                    for (int i = 0; i < 16; ++i) cudaEventDestroy(ev[i]);
                    double moe_tot = (WR <= 2048) ? (acc[11]+acc[12]+acc[13]+acc[14]) : acc[9];
                    std::fprintf(stderr, "[BRK] R_b=%d ctx_b=%d | emb=%.2f mhc+eg=%.2f qkv=%.2f comp=%.2f idx=%.2f wqb=%.2f idxw=%.2f fmla=%.2f wo=%.2f rt+ag=%.2f | r2+gq8=%.2f x2=%.2f shw=%.2f rs=%.2f (moe=%.2f) | sum=%.2fms\n",
                                 R_b, ctx_b, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[10], acc[6], acc[7], acc[8],
                                 acc[11], acc[12], acc[13], acc[14], moe_tot,
                                 acc[0]+acc[1]+acc[2]+acc[3]+acc[4]+acc[5]+acc[10]+acc[6]+acc[7]+acc[8]+moe_tot);
                }
                return FPR_OK;
            }

            cudaStreamSynchronize(st);
            cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
            if (ce != cudaSuccess) {
                std::fprintf(stderr, "[FprEnginePure] graph begin capture failed rank=%d ce=%d\n", r, (int)ce);
                return FPR_E_CUDA;
            }
            record_decode_body(false);

            cudaGraph_t graph = nullptr;
            ce = cudaStreamEndCapture(st, &graph);
            if (ce != cudaSuccess || !graph) {
                std::fprintf(stderr, "[FprEnginePure] graph end capture failed rank=%d R_b=%d ctx_b=%d ce=%d(%s)\n",
                             r, R_b, ctx_b, (int)ce, cudaGetErrorString(ce));
                return FPR_E_CUDA;
            }
            ce = cudaGraphInstantiate(&gexec, graph, 0);
            cudaGraphDestroy(graph);
            if (ce != cudaSuccess || !gexec) {
                std::fprintf(stderr, "[FprEnginePure] graph instantiate failed rank=%d ce=%d(%s)\n",
                             r, (int)ce, cudaGetErrorString(ce));
                return FPR_E_CUDA;
            }
            rs.decode_graphs.insert(gkey, gexec);
            if (r == 0) {
                std::fprintf(stderr, "[FprEnginePure] captured 40-layer CUDA Graph (R_b=%d, ctx_b=%d, %s)\n",
                             R_b, ctx_b, use_c1m ? "c1mega_k7" : "w8a16+comm_c1+frow_rs");
            }
            // Wait until all 4 ranks finish capture & instantiation before anyone launches the NVLink graph!
            barrier_wait(local_sense);
        }

        const auto t_dg_prep = std::chrono::steady_clock::now();
        if (ctx.async_decode_hsd && ctx.prof_step && r == 0 && rs.ev_prof_t0) {
            cudaEventRecord(rs.ev_prof_t0, st);
        }
        cudaError_t ce = cudaGraphLaunch(gexec, st);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[FprEnginePure] cudaGraphLaunch failed rank=%d ce=%d(%s)\n",
                         r, (int)ce, cudaGetErrorString(ce));
            return FPR_E_CUDA;
        }
        if (ctx.async_decode_hsd) {
            if (ctx.prof_step && r == 0 && rs.ev_prof_t1) {
                cudaEventRecord(rs.ev_prof_t1, st);
            }
            return FPR_OK;
        }
        ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[FprEnginePure] decode graph sync failed rank=%d ce=%d(%s)\n",
                         r, (int)ce, cudaGetErrorString(ce));
            return FPR_E_CUDA;
        }
        static const int kProf2 = []() { const char* e = std::getenv("FPR_PURE_PROFILE"); return (e && *e) ? std::atoi(e) : 0; }();
        if (kProf2 >= 2 && r == 0 && (ctx.in->step % 20 == 0)) {
            const auto t_dg_end = std::chrono::steady_clock::now();
            double prep_ms = std::chrono::duration<double, std::milli>(t_dg_prep - t_dg_0).count();
            double gpu_ms = std::chrono::duration<double, std::milli>(t_dg_end - t_dg_prep).count();
            std::fprintf(stderr, "[DEC_T] step=%lld R_b=%d ctx_b=%d | cpu+h2d=%.3fms gpu=%.3fms\n",
                         (long long)ctx.in->step, R_b, ctx_b, prep_ms, gpu_ms);
        }
        return FPR_OK;
    }

    int run_rank_forward(int r, const StepExecCtx& ctx, uint64_t& local_sense) {
        if (ctx.use_decode_graph) {
            return run_rank_decode_graph(r, ctx, local_sense);
        }
        static const int32_t kDgMinM = []() {
            const char* e = std::getenv("FPR_PURE_DG_MIN_M");
            return (e && *e) ? std::atoi(e) : 64;
        }();
        static const bool kEnablePfAttn = []() {
            const char* e = std::getenv("FPR_PURE_PF_ATTN");
            return !(e && e[0] == '0');
        }();
        static const bool kUseV4Moe = (std::getenv("FPR_PURE_MOE_V4") != nullptr &&
                                       std::getenv("FPR_PURE_MOE_V4")[0] == '1');

        const fpr::StepInput& in = *ctx.in;
        RankState& rs = *ranks[r];
        cudaStream_t st = rs.stream;
        cudaStream_t side = rs.side_stream;
        FprCall call{st, r, r};
        FprCall side_call{side, r, r};
        const int W = cfg.world_size;

        int32_t R_loc = ctx.n_real[r];
        int32_t cur_row_off[4] = {ctx.row_off[0], ctx.row_off[1], ctx.row_off[2], ctx.row_off[3]};
        int32_t cur_row_cnt[4] = {ctx.n_real[0], ctx.n_real[1], ctx.n_real[2], ctx.n_real[3]};
        int32_t cur_T_total = ctx.T_total;

        // 1. Active-rank host metadata prep + async H2D uploads (reusing pre-allocated host vectors!)
        int32_t S_cur = 0;
        int32_t max_bt_cols = 1;
        int32_t ld_bt = 1;
        int32_t max_comp_len_cr1 = 0;
        int32_t max_comp_len_cr2 = 0;
        bool has_bt_row = false;
        bool has_l20_cand = false;
        bool all_seqs_pf_eligible = false;
        int32_t pf_cached_pool = -1;
        int32_t pf_cached_seq_idx = -1;
        bool sched_valid[3] = {false, false, false};

        rs.h_img_route_rows.clear();
        if (R_loc > 0 && r < static_cast<int>(in.batches.size())) {
            const auto& b = in.batches[r];
            S_cur = static_cast<int32_t>(b.seqs.size());
            rs.h_toks.assign(R_loc, 0);
            rs.h_pos.assign(R_loc, 0);
            rs.h_valid.assign(R_loc, 1);
            rs.h_seq_of_row.assign(R_loc, -1);
            rs.h_comp_slot_cr1.assign(R_loc, -1);
            rs.h_comp_slot_cr2.assign(R_loc, -1);
            rs.h_ring_slots.assign(R_loc, -1);
            rs.h_comp_len_cr1.assign(R_loc, 0);
            rs.h_comp_len_cr2.assign(R_loc, 0);
            rs.h_nb_lens.assign(R_loc, 0);
            rs.h_wslots.assign(R_loc, -1);
            rs.h_win_idx.assign(static_cast<size_t>(R_loc) * 128, -1);
            rs.h_win_len.assign(R_loc, 1);

            if (r < static_cast<int>(in.row_tokens.size())) {
                const auto& rtok = in.row_tokens[r];
                const int lim = std::min<int>(R_loc, static_cast<int>(rtok.size()));
                for (int i = 0; i < lim; ++i) {
                    int32_t t = rtok[i];
                    rs.h_toks[i] = (t >= 0 && t < vocab) ? t : 0;
                    if (t >= kImageRouteLo && t <= kImageRouteHi) rs.h_img_route_rows.push_back(i);
                }
                if (cfg.spec_k > 0) {
                    for (int32_t s = 0; s < S_cur; ++s) {
                        const auto& se = b.seqs[s];
                        if (se.kind != "decode" || se.n_rows <= 1) continue;
                        auto rit = reqs.find(se.rid);
                        if (rit == reqs.end()) continue;
                        const auto& dr = rit->second.drafts;
                        for (int32_t j = 1; j < se.n_rows; ++j) {
                            const int32_t row = se.row0 + j;
                            if (row >= R_loc) break;
                            if (row < lim && rtok[row] < 0) {
                                int32_t dt = (j - 1 < static_cast<int32_t>(dr.size())) ? dr[j - 1] : 0;
                                rs.h_toks[row] = (dt >= 0 && dt < vocab) ? dt : 0;
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < R_loc; ++i) {
                if (i < static_cast<int>(b.positions.size())) rs.h_pos[i] = b.positions[i];
                if (i < static_cast<int>(b.paged_slot.size()) && b.paged_slot[i] >= 0) {
                    const int64_t ps = b.paged_slot[i];
                    rs.h_comp_slot_cr1[i] = ps;
                    rs.h_comp_slot_cr2[i] = (ps / kPageTokens) * (kPageTokens / 2) + (ps % kPageTokens) / 2;
                }
                if (i < static_cast<int>(b.window_slot.size())) rs.h_wslots[i] = b.window_slot[i];
                rs.h_comp_len_cr1[i] = static_cast<int32_t>(rs.h_pos[i] + 1);
                rs.h_comp_len_cr2[i] = static_cast<int32_t>((rs.h_pos[i] + 1) / 2);
                rs.h_nb_lens[i] = (rs.h_comp_len_cr1[i] + 7) / 8;
                max_comp_len_cr1 = std::max(max_comp_len_cr1, rs.h_comp_len_cr1[i]);
                max_comp_len_cr2 = std::max(max_comp_len_cr2, rs.h_comp_len_cr2[i]);
            }

            rs.h_qsl.assign(S_cur + 1, R_loc);
            all_seqs_pf_eligible = kEnablePfAttn && (S_cur > 0) && (R_loc >= 32);
            for (int32_t s = 0; s < S_cur; ++s) {
                const auto& se = b.seqs[s];
                rs.h_qsl[s] = se.row0;
                if (se.block_table) {
                    max_bt_cols = std::max<int32_t>(max_bt_cols, static_cast<int32_t>(se.block_table->size()));
                }
                int32_t rslot = se.state_slot;
                if (rslot < 0) {
                    const fpr::Rid& look_rid = (se.has_cp && !se.cp.rid.empty()) ? se.cp.rid : se.rid;
                    auto rit = reqs.find(look_rid);
                    if (rit != reqs.end()) rslot = rit->second.ring_slot;
                }
                if (se.n_rows < 32 || !se.block_table || !se.window_table || se.row0 + se.n_rows > R_loc) {
                    all_seqs_pf_eligible = false;
                } else {
                    const int64_t p_lo = rs.h_pos[se.row0];
                    const int64_t p_hi = rs.h_pos[se.row0 + se.n_rows - 1];
                    const int64_t w_lo_al = (std::max<int64_t>(0, p_lo - 127) / kWinPageTokens) * kWinPageTokens;
                    const int64_t w_cnt = (p_hi + 1) - w_lo_al;
                    if (p_hi + 1 + w_cnt > RankState::kPfMaxKvRows || (w_cnt + kWinPageTokens - 1) / kWinPageTokens > 512) {
                        all_seqs_pf_eligible = false;
                    }
                }
                for (int32_t k = 0; k < se.n_rows; ++k) {
                    const int32_t row = se.row0 + k;
                    if (row < 0 || row >= R_loc) continue;
                    rs.h_seq_of_row[row] = s;
                    const int64_t p = rs.h_pos[row];
                    if (rslot >= 0) rs.h_ring_slots[row] = static_cast<int64_t>(rslot) * 8 + (p % 8);
                    const int64_t w_lo = std::max<int64_t>(0, p - 127);
                    const int32_t w_cnt = static_cast<int32_t>(p - w_lo + 1);
                    rs.h_win_len[row] = w_cnt;
                }
            }
            // Build sliding-window indices only for rows that will run sparse_decode (skip bulk prefill rows!)
            // Cache (blk -> pg) per row so we do <= 5 lookups/row instead of 128.
            auto fill_win_idx_row = [&](int32_t row, const fpr::SeqEntry& se) {
                const int64_t p = rs.h_pos[row];
                const int64_t w_lo = std::max<int64_t>(0, p - 127);
                const int32_t w_cnt = static_cast<int32_t>(p - w_lo + 1);
                int32_t* wdst = rs.h_win_idx.data() + static_cast<size_t>(row) * 128;
                int64_t cached_blk = -1, cached_pg = -1;
                for (int32_t j = 0; j < w_cnt; ++j) {
                    const int64_t kv_pos = w_lo + j;
                    const int64_t blk = kv_pos / kWinPageTokens;
                    const int64_t off = kv_pos % kWinPageTokens;
                    if (blk != cached_blk) {
                        cached_blk = blk;
                        cached_pg = se.window_table ? se.window_table->get(blk, -1) : -1;
                    }
                    wdst[j] = (cached_pg >= 0) ? static_cast<int32_t>(cached_pg * kWinPageTokens + off) : -1;
                }
            };
            bool need_upload_win_idx = false;
            if (!all_seqs_pf_eligible) {
                need_upload_win_idx = true;
                for (int32_t s = 0; s < S_cur; ++s) {
                    const auto& se = b.seqs[s];
                    for (int32_t k = 0; k < se.n_rows; ++k) {
                        const int32_t row = se.row0 + k;
                        if (row >= 0 && row < R_loc) fill_win_idx_row(row, se);
                    }
                }
            } else if (ctx.n_tail[r] > 0) {
                // Prefill on L0..20 uses sparse_prefill (doesn't read win_indices_d),
                // but L21..39 tail rows use sparse_decode: populate only the <= 128 tail rows!
                need_upload_win_idx = true;
                for (int32_t row : b.tail_rows) {
                    if (row >= 0 && row < R_loc) {
                        int32_t s = rs.h_seq_of_row[row];
                        if (s >= 0 && s < S_cur) fill_win_idx_row(row, b.seqs[s]);
                    }
                }
            }
            ld_bt = std::min(kMaxBtCols, max_bt_cols);
            if (S_cur > 0) {
                rs.h_bt.assign(static_cast<size_t>(S_cur) * ld_bt, 0);
                for (int32_t s = 0; s < S_cur; ++s) {
                    const auto& se = b.seqs[s];
                    if (!se.block_table) continue;
                    const size_t nb = std::min<size_t>(se.block_table->size(), static_cast<size_t>(ld_bt));
                    for (size_t j = 0; j < nb; ++j) rs.h_bt[static_cast<size_t>(s) * ld_bt + j] = (*se.block_table)[j];
                }
                cudaMemcpyAsync(rs.bt_d.ptr, rs.h_bt.data(), rs.h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                if (max_comp_len_cr1 > 512 || max_comp_len_cr2 > 512) {
                    has_bt_row = true;
                    // For single-sequence prefill, chunks are <= 128 rows and every row shares bt[0]:
                    // only upload min(R_loc, 128) rows (unless tail compaction needs specific rows, which also share bt[0]!).
                    const int32_t bt_rows_up = (S_cur == 1) ? std::min<int32_t>(R_loc, 128) : R_loc;
                    rs.h_bt_row.assign(static_cast<size_t>(bt_rows_up) * ld_bt, 0);
                    for (int32_t i = 0; i < bt_rows_up; ++i) {
                        int32_t s = (S_cur == 1) ? 0 : rs.h_seq_of_row[i];
                        if (s >= 0 && s < S_cur) {
                            std::memcpy(rs.h_bt_row.data() + static_cast<size_t>(i) * ld_bt,
                                        rs.h_bt.data() + static_cast<size_t>(s) * ld_bt,
                                        static_cast<size_t>(ld_bt) * sizeof(int32_t));
                        }
                    }
                    cudaMemcpyAsync(rs.bt_row_d.ptr, rs.h_bt_row.data(),
                                    rs.h_bt_row.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                }
            }
            cudaMemcpyAsync(rs.token_ids_d.ptr, rs.h_toks.data(), R_loc * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.pos_d.ptr, rs.h_pos.data(), R_loc * sizeof(int64_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.valid_d.ptr, rs.h_valid.data(), R_loc * sizeof(uint8_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.seq_of_row_d.ptr, rs.h_seq_of_row.data(), R_loc * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (!rs.h_qsl.empty()) {
                cudaMemcpyAsync(rs.qsl_d.ptr, rs.h_qsl.data(), rs.h_qsl.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            }
            cudaMemcpyAsync(rs.comp_slot_cr1_d.ptr, rs.h_comp_slot_cr1.data(), R_loc * sizeof(int64_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.comp_slot_cr2_d.ptr, rs.h_comp_slot_cr2.data(), R_loc * sizeof(int64_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.ring_slot_d.ptr, rs.h_ring_slots.data(), R_loc * sizeof(int64_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.comp_len_cr1_d.ptr, rs.h_comp_len_cr1.data(), R_loc * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.comp_len_cr2_d.ptr, rs.h_comp_len_cr2.data(), R_loc * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.idx_nb_lens.ptr, rs.h_nb_lens.data(), R_loc * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(rs.win_slot_map_d.ptr, rs.h_wslots.data(), R_loc * sizeof(int64_t), cudaMemcpyHostToDevice, st);
            if (need_upload_win_idx) {
                cudaMemcpyAsync(rs.win_indices_d.ptr, rs.h_win_idx.data(), rs.h_win_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            }
            cudaMemcpyAsync(rs.win_len_d.ptr, rs.h_win_len.data(), R_loc * sizeof(int32_t), cudaMemcpyHostToDevice, st);

            // Prepare Engram hash ahead of L1 & L14
            if (cfg.enable_engram && eg_tables[0] && eg_tables[1]) {
                rs.h_eg_meta.assign(2 + std::max(1, S_cur) * 7, -1);
                rs.h_eg_meta[0] = S_cur;
                rs.h_eg_meta[1] = R_loc;
                int32_t* m_row0 = rs.h_eg_meta.data() + 2;
                int32_t* m_nrows = m_row0 + S_cur;
                int32_t* m_start = m_nrows + S_cur;
                int32_t* m_slot = m_start + S_cur;
                int32_t* m_look = m_slot + S_cur;
                std::unordered_map<fpr::Rid, const std::vector<int32_t>*> prev_by_rid;
                for (const auto& pt : in.prev_tokens) prev_by_rid[pt.first] = &pt.second;
                for (int32_t s = 0; s < S_cur; ++s) {
                    const auto& se = b.seqs[s];
                    m_row0[s] = se.row0;
                    m_nrows[s] = se.n_rows;
                    m_start[s] = static_cast<int32_t>(se.start);
                    const fpr::Rid& hist_rid = (se.has_cp && !se.cp.rid.empty()) ? se.cp.rid : se.rid;
                    auto rit = reqs.find(hist_rid);
                    m_slot[s] = (rit != reqs.end()) ? rit->second.ring_slot : -1;
                    auto pit = prev_by_rid.find(hist_rid);
                    if (rit != reqs.end() && se.start <= static_cast<int64_t>(rit->second.history.size())) {
                        const auto& h = rit->second.history;
                        for (int j = 0; j < 3; ++j) {
                            const int64_t idx = se.start - 1 - j;
                            m_look[s * 3 + j] = (idx >= 0) ? h[static_cast<size_t>(idx)] : -1;
                        }
                    } else if (pit != prev_by_rid.end() && !pit->second->empty()) {
                        const auto& pt = *pit->second;
                        const int psz = static_cast<int>(pt.size());
                        for (int j = 0; j < 3; ++j) {
                            m_look[s * 3 + j] = (j < psz) ? pt[static_cast<size_t>(psz - 1 - j)] : -1;
                        }
                    } else {
                        for (int j = 0; j < 3; ++j) m_look[s * 3 + j] = -1;
                    }
                }
                cudaMemcpyAsync(rs.eg_meta_d.ptr, rs.h_eg_meta.data(), rs.h_eg_meta.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                const int32_t* d_counts = static_cast<const int32_t*>(rs.eg_meta_d.ptr);
                const int32_t* d_row0 = d_counts + 2;
                const int32_t* d_nrows = d_row0 + S_cur;
                const int32_t* d_start = d_nrows + S_cur;
                const int32_t* d_slot = d_start + S_cur;
                const int32_t* d_look = d_slot + S_cur;

                FprEngramHashParams c_hp{};
                std::memcpy(&c_hp, &eg_hp, sizeof(c_hp));
                FprEngramHashArgs ha{};
                ha.c = call;
                ha.hp = &c_hp;
                ha.ids = static_cast<const int32_t*>(rs.token_ids_d.ptr);
                ha.counts = d_counts;
                ha.s_row0 = d_row0;
                ha.s_nrows = d_nrows;
                ha.s_start = d_start;
                ha.s_slot = d_slot;
                ha.s_look = d_look;
                ha.tmap = static_cast<const int32_t*>(rs.token_map.ptr);
                ha.ring = static_cast<int32_t*>(rs.eg_ring.ptr);
                ha.T = R_loc;
                ha.out = static_cast<int32_t*>(rs.eg_hash_out.ptr);
                ha.keep = static_cast<uint8_t*>(rs.eg_keep.ptr);
                ha.err = static_cast<int32_t*>(rs.eg_err.ptr);
                kernels.engram_hash(&ha);
            }

            // 2. Embed lookup + scatter any multimodal VisionTower embeddings
            launch_embed_lookup_bf16(st, static_cast<const int32_t*>(rs.token_ids_d.ptr),
                                     rs.embed.ptr, rs.rs_a.ptr, R_loc, kHidden, kHcMult, vocab);
            if (vision) {
                for (const auto& se : b.seqs) {
                    const fpr::Rid& vrid = (se.has_cp && !se.cp.rid.empty()) ? se.cp.rid : se.rid;
                    auto it = reqs.find(vrid);
                    if (it == reqs.end() || it->second.images.empty()) continue;
                    const int32_t row0 = se.row0;
                    const int32_t nrows = se.n_rows;
                    for (const auto& img : it->second.images) {
                        std::lock_guard<std::mutex> lk(vision_mu);
                        auto vit = vision_cache.find(img.mm_hash);
                        if (vit == vision_cache.end()) continue;
                        for (int32_t k = 0; k < nrows; ++k) {
                            const int32_t row = row0 + k;
                            if (row >= R_loc) break;
                            const int64_t p = rs.h_pos[row];
                            if (p >= img.offset && p < img.offset + img.length) {
                                const int64_t idx = p - img.offset;
                                const void* src_e = static_cast<const uint8_t*>(vit->second.ptr) + idx * kHidden * 2;
                                for (int c = 0; c < kHcMult; ++c) {
                                    void* dst_e = static_cast<uint8_t*>(rs.rs_a.ptr) +
                                                  (static_cast<size_t>(row) * kHcMult + c) * kHidden * 2;
                                    cudaMemcpyAsync(dst_e, src_e, kHidden * 2, cudaMemcpyDeviceToDevice, st);
                                }
                            }
                        }
                    }
                }
            }

            cudaMemsetAsync(rs.y_buf.ptr, 0, static_cast<size_t>(R_loc) * kHidden * 2, st);
            launch_mhc_init_mix(st, static_cast<float*>(rs.post_a.ptr),
                                static_cast<float*>(rs.comb_a.ptr),
                                static_cast<float*>(rs.pre_a.ptr), R_loc);
        }

        void* cur_rs = rs.rs_a.ptr;
        void* nxt_rs = rs.rs_b.ptr;
        float* cur_post = static_cast<float*>(rs.post_a.ptr);
        float* nxt_post = static_cast<float*>(rs.post_b.ptr);
        float* cur_comb = static_cast<float*>(rs.comb_a.ptr);
        float* nxt_comb = static_cast<float*>(rs.comb_b.ptr);
        float* cur_pre = static_cast<float*>(rs.pre_a.ptr);
        float* nxt_pre = static_cast<float*>(rs.pre_b.ptr);
        bool mhc_mix_pending = false;

        auto fail_op = [&](int L, const char* op, int rc) -> int {
            cudaError_t ce = cudaGetLastError();
            std::fprintf(stderr, "[FprEnginePure] FAIL rank=%d L=%d R_loc=%d T_tot=%d op=%s rc=%d cuda=%d(%s)\n",
                         r, L, R_loc, cur_T_total, op, rc, (int)ce, cudaGetErrorString(ce));
            return FPR_E_CUDA;
        };

        auto sync_mhc_mix = [&]() {
            if (mhc_mix_pending) {
                cudaStreamWaitEvent(st, rs.ev_mhc_done, 0);
                mhc_mix_pending = false;
            }
        };

        auto run_mhc_boundary_ex = [&](int L_dbg, const void* in_y, const void* in_rs,
                                       float* in_post, float* in_comb,
                                       float* in_lag,
                                       const DevBuf& fnf, const DevBuf& sc, const DevBuf& bs, const DevBuf& nw,
                                       int32_t* ptok_out, void* out_rs, bool allow_overlap) -> int {
            sync_mhc_mix();
            if (R_loc <= 512) {
                FprMhcfFrowArgs fr{call, in_y, in_rs, in_post, in_comb, in_lag,
                                   static_cast<const float*>(nw.ptr), kRmsEps, out_rs, rs.x_buf.ptr, ptok_out, R_loc};
                int rc = kernels.mhcf_frow(&fr);
                if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.frow", rc);
                if (allow_overlap) {
                    cudaEventRecord(rs.ev_frow_done, st);
                    cudaStreamWaitEvent(side, rs.ev_frow_done, 0);
                    FprMhcfFmixArgs fm{side_call, out_rs, static_cast<const float*>(fnf.ptr),
                                       static_cast<float*>(rs.mhc_scratch.ptr), R_loc, 0};
                    rc = kernels.mhcf_fmix(&fm);
                    if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fmix_side", rc);
                    FprMhcfFbMixArgs fbm{side_call, static_cast<float*>(rs.mhc_scratch.ptr),
                                         static_cast<const float*>(sc.ptr), static_cast<const float*>(bs.ptr),
                                         kRmsEps, kHcEps, kHcSinkhornIters, nxt_pre, nxt_post, nxt_comb, R_loc};
                    rc = kernels.mhcf_fb_mix(&fbm);
                    if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fb_mix_side", rc);
                    cudaEventRecord(rs.ev_mhc_done, side);
                    mhc_mix_pending = true;
                } else {
                    FprMhcfFmixArgs fm{call, out_rs, static_cast<const float*>(fnf.ptr),
                                       static_cast<float*>(rs.mhc_scratch.ptr), R_loc, 0};
                    rc = kernels.mhcf_fmix(&fm);
                    if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fmix", rc);
                    FprMhcfFbMixArgs fbm{call, static_cast<float*>(rs.mhc_scratch.ptr),
                                         static_cast<const float*>(sc.ptr), static_cast<const float*>(bs.ptr),
                                         kRmsEps, kHcEps, kHcSinkhornIters, nxt_pre, nxt_post, nxt_comb, R_loc};
                    rc = kernels.mhcf_fb_mix(&fbm);
                    if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fb_mix", rc);
                }
            } else {
                // Single-launch unchunked mhcf.fa + mhcf.fb_out on main stream + overlapped mhcf.fb_mix on side stream!
                float* part = static_cast<float*>(rs.mhc_scratch.ptr);
                FprMhcfFaArgs fa{call, in_y, in_rs, in_post, in_comb, in_lag,
                                 static_cast<const float*>(fnf.ptr), out_rs, part, R_loc, 0};
                int rc = kernels.mhcf_fa(&fa);
                if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fa", rc);
                FprMhcfFbOutArgs fbo{call, part, static_cast<const float*>(nw.ptr), kRmsEps, rs.x_buf.ptr, ptok_out, R_loc};
                rc = kernels.mhcf_fb_out(&fbo);
                if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fb_out", rc);
                if (allow_overlap) {
                    cudaEventRecord(rs.ev_frow_done, st);
                    cudaStreamWaitEvent(side, rs.ev_frow_done, 0);
                    FprMhcfFbMixArgs fbm{side_call, part, static_cast<const float*>(sc.ptr), static_cast<const float*>(bs.ptr),
                                         kRmsEps, kHcEps, kHcSinkhornIters, nxt_pre, nxt_post, nxt_comb, R_loc};
                    rc = kernels.mhcf_fb_mix(&fbm);
                    if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fb_mix_c_side", rc);
                    cudaEventRecord(rs.ev_mhc_done, side);
                    mhc_mix_pending = true;
                } else {
                    FprMhcfFbMixArgs fbm{call, part, static_cast<const float*>(sc.ptr), static_cast<const float*>(bs.ptr),
                                         kRmsEps, kHcEps, kHcSinkhornIters, nxt_pre, nxt_post, nxt_comb, R_loc};
                    rc = kernels.mhcf_fb_mix(&fbm);
                    if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fb_mix_c", rc);
                }
            }
            cur_rs = out_rs;
            nxt_rs = (cur_rs == rs.rs_a.ptr) ? rs.rs_b.ptr : rs.rs_a.ptr;
            std::swap(cur_post, nxt_post);
            std::swap(cur_comb, nxt_comb);
            std::swap(cur_pre, nxt_pre);
            return FPR_OK;
        };

        // 3. 40 Transformer Layers (L=0..20 full rows; L=21..39 tail rows only, skipped if T_total_tail == 0!)
        bool ran_layers_21_39 = true;
        for (int L = 0; L < kNumLayers; ++L) {
            if (L == 21) {
                if (ctx.T_total_tail == 0) {
                    sync_mhc_mix();
                    ran_layers_21_39 = false;
                    break;
                }
                if (ctx.need_tail_compact) {
                    sync_mhc_mix();
                    const int32_t nt = ctx.n_tail[r];
                    if (nt > 0 && r < static_cast<int>(in.batches.size())) {
                        const auto& tr = in.batches[r].tail_rows;
                        cudaMemcpyAsync(rs.tail_idx_d.ptr, tr.data(), nt * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                        const int32_t* tidx = static_cast<const int32_t*>(rs.tail_idx_d.ptr);

                        launch_gather_rows_bytes(st, cur_rs, tidx, nxt_rs, nt, kHcMult * kHidden * 2);
                        std::swap(cur_rs, nxt_rs);
                        launch_gather_rows_bytes(st, rs.y_buf.ptr, tidx, rs.x_buf.ptr, nt, kHidden * 2);
                        cudaMemcpyAsync(rs.y_buf.ptr, rs.x_buf.ptr, static_cast<size_t>(nt) * kHidden * 2, cudaMemcpyDeviceToDevice, st);
                        launch_gather_rows_bytes(st, cur_post, tidx, nxt_post, nt, 4 * sizeof(float));
                        std::swap(cur_post, nxt_post);
                        launch_gather_rows_bytes(st, cur_comb, tidx, nxt_comb, nt, 16 * sizeof(float));
                        std::swap(cur_comb, nxt_comb);
                        launch_gather_rows_bytes(st, cur_pre, tidx, nxt_pre, nt, 4 * sizeof(float));
                        std::swap(cur_pre, nxt_pre);

                        auto compact_inplace = [&](DevBuf& buf, int64_t rb) {
                            launch_gather_rows_bytes(st, buf.ptr, tidx, rs.tail_scratch.ptr, nt, rb);
                            cudaMemcpyAsync(buf.ptr, rs.tail_scratch.ptr, static_cast<size_t>(nt) * rb, cudaMemcpyDeviceToDevice, st);
                        };
                        compact_inplace(rs.pos_d, sizeof(int64_t));
                        compact_inplace(rs.valid_d, sizeof(uint8_t));
                        compact_inplace(rs.seq_of_row_d, sizeof(int32_t));
                        compact_inplace(rs.win_slot_map_d, sizeof(int64_t));
                        compact_inplace(rs.win_indices_d, 128 * sizeof(int32_t));
                        compact_inplace(rs.win_len_d, sizeof(int32_t));
                        compact_inplace(rs.comp_len_cr1_d, sizeof(int32_t));
                        compact_inplace(rs.idx_nb_lens, sizeof(int32_t));
                        compact_inplace(rs.fmla_indices, 512 * sizeof(int32_t));
                        compact_inplace(rs.fmla_topk_len, sizeof(int32_t));
                        if (has_l20_cand) compact_inplace(rs.idx_cand_l20, 2048 * sizeof(int32_t));
                        if (has_bt_row && S_cur > 1) compact_inplace(rs.bt_row_d, static_cast<int64_t>(ld_bt) * sizeof(int32_t));

                        // Remap max_comp_len_cr1 & multimodal image rows for the compacted tail
                        int32_t new_max_cr1 = 0;
                        std::vector<int32_t> new_img;
                        for (int32_t ti = 0; ti < nt; ++ti) {
                            const int32_t orig = tr[ti];
                            if (orig >= 0 && orig < static_cast<int32_t>(rs.h_comp_len_cr1.size())) {
                                new_max_cr1 = std::max(new_max_cr1, rs.h_comp_len_cr1[orig]);
                            }
                            for (int32_t ir : rs.h_img_route_rows) {
                                if (ir == orig) { new_img.push_back(ti); break; }
                            }
                        }
                        max_comp_len_cr1 = new_max_cr1;
                        rs.h_img_route_rows.swap(new_img);
                    }
                    R_loc = nt;
                    for (int j = 0; j < W; ++j) {
                        cur_row_off[j] = ctx.tail_off[j];
                        cur_row_cnt[j] = ctx.n_tail[j];
                    }
                    cur_T_total = ctx.T_total_tail;
                    all_seqs_pf_eligible = false;
                    sched_valid[0] = sched_valid[1] = sched_valid[2] = false;
                }
            }

            const LayerWeights& lw = rs.layers[L];
            const int ratio = kCompressRatio[L];
            const int kv_pool = kv_pool_of_layer(L);

            if (R_loc > 0) {
                // A. Pre-Attention mHC (+ Engram on L1, L14)
                if (cfg.enable_engram && is_engram_layer(L) && eg_tables[engram_lidx(L)]) {
                    sync_mhc_mix();
                    const int li = engram_lidx(L);
                    FprEngramGatherArgs ga{};
                    ga.c = call;
                    ga.hash = static_cast<const int32_t*>(rs.eg_hash_out.ptr);
                    ga.T = R_loc;
                    ga.nl = 1;
                    ga.tabs[0] = eg_tables[li]->rec0_device();
                    ga.lidx[0] = li;
                    ga.outs[0] = rs.eg_rows.ptr;
                    for (int c = 0; c < kEngramNC; ++c) {
                        ga.lo[0][c] = eg_layout.lo[li][c];
                        ga.hi[0][c] = eg_layout.hi[li][c];
                    }
                    ga.ctas = 8;
                    ga.threads = 512;
                    ga.unroll = 4;
                    if (kernels.engram_gather(&ga) != FPR_OK) return fail_op(L, "engram.gather", -1);

                    for (int32_t r0 = 0; r0 < R_loc; r0 += 128) {
                        const int32_t rc = std::min(128, R_loc - r0);
                        FprW8a16GemmArgs wg{};
                        wg.call = call;
                        wg.x = static_cast<const uint8_t*>(rs.eg_rows.ptr) + static_cast<size_t>(r0) * 6144 * 2;
                        wg.ntok = rc;
                        wg.kx = 6144;
                        wg.x_ld = 6144;
                        wg.packed = static_cast<const uint8_t*>(rs.engram_w[li].packed.ptr);
                        wg.nchunk = 48;
                        wg.tiles = 100;
                        wg.y = static_cast<uint8_t*>(rs.eg_kv.ptr) + static_cast<size_t>(r0) * 25600 * 2;
                        wg.ldy = 25600;
                        wg.y_cols = 25600;
                        wg.splits = 1;
                        if (kernels.w8a16_gemm(&wg) != FPR_OK) return fail_op(L, "engram.w8a16", -1);
                    }

                    FprEngramInjectArgs ia{};
                    ia.c = call;
                    ia.T = R_loc;
                    ia.x_in = nullptr;
                    ia.y = rs.y_buf.ptr;
                    ia.rs = cur_rs;
                    ia.post = cur_post;
                    ia.comb = cur_comb;
                    ia.kv = rs.eg_kv.ptr;
                    ia.kv_stride = 25600;
                    ia.qw = rs.engram_w[li].q.ptr;
                    ia.kw = rs.engram_w[li].k.ptr;
                    ia.keep = static_cast<const uint8_t*>(rs.eg_keep.ptr);
                    ia.eps = kRmsEps;
                    ia.clampv = 1e-6;
                    ia.out = nxt_rs;
                    if (kernels.engram_inject(&ia) != FPR_OK) return fail_op(L, "engram.inject", -1);

                    if (run_mhc_boundary_ex(L, rs.zero_y.ptr, nxt_rs,
                                            static_cast<float*>(rs.zero_post.ptr),
                                            static_cast<float*>(rs.eye_comb.ptr),
                                            cur_pre, lw.fa_fnf, lw.sa, lw.ba, lw.na, nullptr, cur_rs, true) != FPR_OK) {
                        return fail_op(L, "mhc_pre_attn_eg", -1);
                    }
                } else {
                    if (run_mhc_boundary_ex(L, rs.y_buf.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                                            lw.fa_fnf, lw.sa, lw.ba, lw.na, nullptr, nxt_rs, true) != FPR_OK) {
                        return fail_op(L, "mhc_pre_attn", -1);
                    }
                }

                if (cfg.spec_k > 0 && L >= 37 && L <= 39) {
                    launch_aux_mean_slot(st, cur_rs, rs.dspark_aux.ptr, R_loc, L - 37);
                }

                // B. MLA Attention
                const float* cs_ptr = (ratio == 0) ? static_cast<const float*>(rs.cos_sin_c0.ptr)
                                    : (ratio == 2) ? static_cast<const float*>(rs.cos_sin_c2.ptr)
                                                   : static_cast<const float*>(rs.cos_sin_c1.ptr);

                if (!mm_fp8_or_bf16(rs, st, R_loc, kQLora + kKvLora, kHidden,
                                    rs.x_buf.ptr, lw.wqkv_a, lw.wqkv_a_fp8, lw.wqkv_a_sfb,
                                    rs.qkv_a.ptr, rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr), kDgMinM)) {
                    return fail_op(L, "wqkv_a", -1);
                }
                {
                    FprAttnDenseNormRope2Args a{};
                    a.call = call;
                    a.xq = rs.qkv_a.ptr;
                    a.ldxq = kQLora + kKvLora;
                    a.wq = static_cast<const float*>(lw.q_norm.ptr);
                    a.oq = rs.q_normed.ptr;
                    a.ldoq = kQLora;
                    a.dq = kQLora;
                    a.xk = static_cast<const uint8_t*>(rs.qkv_a.ptr) + kQLora * 2;
                    a.ldxk = kQLora + kKvLora;
                    a.wk = static_cast<const float*>(lw.kv_norm.ptr);
                    a.ok = rs.kv_normed.ptr;
                    a.ldok = kKvLora;
                    a.dk = kKvLora;
                    a.rows = R_loc;
                    a.eps = kRmsEps;
                    a.pos = static_cast<const int64_t*>(rs.pos_d.ptr);
                    a.cos_sin = cs_ptr;
                    if (kernels.attn_norm_rope2(&a) != FPR_OK) return fail_op(L, "attn_norm_rope2", -1);
                }

                // B2. Compressor (KV-source layers 2, 8, 14, 20)
                if (is_kv_source_layer(L)) {
                    const int32_t rpp = kPageTokens / ratio;
                    const int64_t cstride = comp_page_bytes_of_pool(kv_pool);
                    const int64_t istride = idx_page_bytes_of_pool(kv_pool);
                    const int64_t* cslot_d = (ratio == 2) ? static_cast<const int64_t*>(rs.comp_slot_cr2_d.ptr)
                                                          : static_cast<const int64_t*>(rs.comp_slot_cr1_d.ptr);
                    const int64_t* sslot_d = (ratio == 2) ? static_cast<const int64_t*>(rs.ring_slot_d.ptr)
                                                          : static_cast<const int64_t*>(rs.comp_slot_cr1_d.ptr);
                    float* ring_d = (ratio == 2) ? static_cast<float*>(rs.comp_rings[kv_pool].ptr) : nullptr;

                    if (!rs.lt.gemm_bf16_tn_f32out(st, R_loc, 512 * ratio, kHidden,
                                                   rs.x_buf.ptr, kHidden, lw.comp_w.ptr, kHidden,
                                                   static_cast<float*>(rs.comp_score_f32.ptr), 512 * ratio)) {
                        return fail_op(L, "comp_w", -1);
                    }
                    if (launch_compress_norm(st, static_cast<const float*>(rs.comp_score_f32.ptr),
                                             static_cast<const int64_t*>(rs.pos_d.ptr),
                                             ring_d, sslot_d,
                                             static_cast<const int32_t*>(rs.qsl_d.ptr),
                                             static_cast<const int32_t*>(rs.seq_of_row_d.ptr),
                                             lw.comp_norm.ptr, rs.comp_latent.ptr,
                                             R_loc, S_cur, 8, ratio, kRmsEps) != cudaSuccess) {
                        return fail_op(L, "compress_norm", -1);
                    }
                    if (launch_rope_quant_insert_v4(st, rs.comp_latent.ptr,
                                                    static_cast<const int64_t*>(rs.pos_d.ptr),
                                                    cs_ptr,
                                                    static_cast<uint8_t*>(rs.comp_pools[kv_pool].ptr),
                                                    cslot_d, R_loc, cstride, rpp, ratio) != cudaSuccess) {
                        return fail_op(L, "rope_quant_insert_v4", -1);
                    }
                    if (!rs.lt.gemm_bf16_tn(st, R_loc, 128, 512,
                                            rs.comp_latent.ptr, 512, lw.idx_wk.ptr, 512,
                                            rs.idx_k_pre.ptr, 128)) {
                        return fail_op(L, "idx_wk", -1);
                    }
                    if (launch_indexer_k_norm_rope_store(st, rs.idx_k_pre.ptr,
                                                         static_cast<const int64_t*>(rs.pos_d.ptr),
                                                         cs_ptr, lw.idx_k_norm.ptr,
                                                         static_cast<uint8_t*>(rs.idx_pools[kv_pool].ptr),
                                                         cslot_d, R_loc, istride, rpp, ratio, kRmsEps) != cudaSuccess) {
                        return fail_op(L, "indexer_k_store", -1);
                    }
                }
            }

            // CP X1a Exchange after KV-source compression (coalesced contiguous page runs!)
            if (ctx.cp.active && is_kv_source_layer(L)) {
                const size_t cb = comp_page_bytes_of_pool(kv_pool);
                const size_t ib = idx_page_bytes_of_pool(kv_pool);
                const auto& sends = ctx.cp.x1a_sends[r];
                for (size_t i = 0; i < sends.size(); ) {
                    const int32_t dr = sends[i].dst_rank;
                    const int64_t sp0 = sends[i].src_page;
                    const int64_t dp0 = sends[i].dst_page;
                    size_t run = 1;
                    while (i + run < sends.size() &&
                           sends[i + run].dst_rank == dr &&
                           sends[i + run].src_page == sp0 + static_cast<int64_t>(run) &&
                           sends[i + run].dst_page == dp0 + static_cast<int64_t>(run)) {
                        ++run;
                    }
                    const void* sc = static_cast<const uint8_t*>(rs.comp_pools[kv_pool].ptr) + static_cast<size_t>(sp0) * cb;
                    void* dc = static_cast<uint8_t*>(ranks[dr]->comp_pools[kv_pool].ptr) + static_cast<size_t>(dp0) * cb;
                    cudaMemcpyAsync(dc, sc, run * cb, cudaMemcpyDeviceToDevice, st);
                    const void* si = static_cast<const uint8_t*>(rs.idx_pools[kv_pool].ptr) + static_cast<size_t>(sp0) * ib;
                    void* di = static_cast<uint8_t*>(ranks[dr]->idx_pools[kv_pool].ptr) + static_cast<size_t>(dp0) * ib;
                    cudaMemcpyAsync(di, si, run * ib, cudaMemcpyDeviceToDevice, st);
                    i += run;
                }
                cudaEventRecord(rs.ev_cp_x1a[kv_pool], st);
                barrier_wait(local_sense);
                for (int32_t src_r : ctx.cp.x1a_wait_from[r]) {
                    cudaStreamWaitEvent(st, ranks[src_r]->ev_cp_x1a[kv_pool], 0);
                }
            }

            if (R_loc > 0) {
                const float* cs_ptr = (ratio == 0) ? static_cast<const float*>(rs.cos_sin_c0.ptr)
                                    : (ratio == 2) ? static_cast<const float*>(rs.cos_sin_c2.ptr)
                                                   : static_cast<const float*>(rs.cos_sin_c1.ptr);

                // B3. DSA Sparse Indexer (with L20 candidate-block pruning on L=24, 28, 32, 36!)
                if (is_index_layer(L)) {
                    const int32_t rpp = kPageTokens / ratio;
                    const int32_t max_clen = (ratio == 2) ? max_comp_len_cr2 : max_comp_len_cr1;
                    const int32_t* clen_d = (ratio == 2) ? static_cast<const int32_t*>(rs.comp_len_cr2_d.ptr)
                                                         : static_cast<const int32_t*>(rs.comp_len_cr1_d.ptr);
                    if (max_clen <= 512) {
                        if (launch_local_to_global_topk(st, nullptr,
                                                        static_cast<const int32_t*>(rs.bt_d.ptr), ld_bt,
                                                        static_cast<const int32_t*>(rs.seq_of_row_d.ptr),
                                                        clen_d,
                                                        static_cast<int32_t*>(rs.fmla_indices.ptr),
                                                        static_cast<int32_t*>(rs.fmla_topk_len.ptr),
                                                        R_loc, 512, rpp) != cudaSuccess) {
                            return fail_op(L, "local_to_global_dense", -1);
                        }
                    } else {
                        if (!rs.lt.gemm_bf16_tn(st, R_loc, 32, kHidden,
                                                rs.x_buf.ptr, kHidden, lw.idx_wp.ptr, kHidden,
                                                rs.idx_w_bf16.ptr, 32) ||
                            !rs.lt.gemm_bf16_tn(st, R_loc, 4096, kQLora,
                                                rs.q_normed.ptr, kQLora, lw.idx_wq_b.ptr, kQLora,
                                                rs.idx_q_bf16.ptr, 4096)) {
                            return fail_op(L, "idx_q_proj", -1);
                        }
                        const float sm_s = 1.0f / std::sqrt(128.0f);
                        const float hd_s = 1.0f / std::sqrt(32.0f);
                        if (launch_indexer_q_rope_quant(st, static_cast<const int64_t*>(rs.pos_d.ptr),
                                                        rs.idx_q_bf16.ptr, cs_ptr, rs.idx_w_bf16.ptr,
                                                        rs.idx_q_fp8.ptr, static_cast<float*>(rs.idx_w_out.ptr),
                                                        R_loc, sm_s, hd_s) != cudaSuccess) {
                            return fail_op(L, "idx_q_rope_quant", -1);
                        }
                        const int64_t istride = idx_page_bytes_of_pool(kv_pool);
                        const bool use_l20_cand = (L > 20 && has_l20_cand && max_clen > 16384);

                        if (use_l20_cand) {
                            const int64_t nwords = std::max<int64_t>(1, std::min<int64_t>(8192, (max_clen + 255) / 256));
                            for (int32_t row0 = 0; row0 < R_loc; row0 += 128) {
                                const int32_t rc = std::min<int32_t>(128, R_loc - row0);
                                FprIdx2fFcand8PrepArgs pa{};
                                pa.call = call;
                                pa.cand = static_cast<const int32_t*>(rs.idx_cand_l20.ptr) + static_cast<size_t>(row0) * 2048;
                                pa.ld_cand = 2048;
                                pa.rows = rc;
                                pa.k = 2048;
                                pa.ctx = clen_d + row0;
                                pa.next_n = 1;
                                pa.nwords_max = nwords;
                                pa.ublk = static_cast<int32_t*>(rs.idx_ublk.ptr);
                                pa.uslot = static_cast<int32_t*>(rs.idx_uslot.ptr);
                                pa.nunion = static_cast<int32_t*>(rs.idx_nunion.ptr);
                                pa.cblk = static_cast<int32_t*>(rs.idx_cblk.ptr);
                                pa.ld_cblk = 2048;
                                pa.clen = static_cast<int32_t*>(rs.idx_clen.ptr);
                                if (kernels.idx_f8_prep(&pa) != FPR_OK) return fail_op(L, "idx_f8.prep", -1);

                                FprIdx2fFcand8LogitsArgs la{};
                                la.call = call;
                                la.q = static_cast<const uint8_t*>(rs.idx_q_fp8.ptr) + static_cast<size_t>(row0) * 32 * 128;
                                la.b = rc;
                                la.next_n = 1;
                                la.kv = static_cast<const uint8_t*>(rs.idx_pools[kv_pool].ptr);
                                la.num_pages = kv_pages;
                                la.page_stride = istride;
                                la.weights = static_cast<const float*>(rs.idx_w_out.ptr) + static_cast<size_t>(row0) * 32;
                                la.ctx = clen_d + row0;
                                la.block_table = (S_cur == 1)
                                                     ? static_cast<const int32_t*>(rs.bt_row_d.ptr)
                                                     : (static_cast<const int32_t*>(rs.bt_row_d.ptr) + static_cast<size_t>(row0) * ld_bt);
                                la.ld_bt = ld_bt;
                                la.ublk = static_cast<const int32_t*>(rs.idx_ublk.ptr);
                                la.uslot = static_cast<const int32_t*>(rs.idx_uslot.ptr);
                                la.nunion = static_cast<const int32_t*>(rs.idx_nunion.ptr);
                                la.ustride = 2048;
                                la.out = static_cast<float*>(rs.idx_logits_f32.ptr);
                                la.ld_out = 16384;
                                la.out_cols = 16384;
                                la.upk = nullptr;
                                if (kernels.idx_f8_logits(&la) != FPR_OK) return fail_op(L, "idx_f8.logits", -1);

                                FprIdx2fTopkBlockMaxArgs bma{};
                                bma.call = call;
                                bma.logits = static_cast<const float*>(rs.idx_logits_f32.ptr);
                                bma.ld_logits = 16384;
                                bma.lens = static_cast<const int32_t*>(rs.idx_clen.ptr);
                                bma.rows = rc;
                                bma.out = static_cast<float*>(rs.idx_bmax_f32.ptr);
                                bma.ld_out = 2048;
                                bma.max_len = 16384;
                                if (kernels.idx_topk_block_max(&bma) != FPR_OK) return fail_op(L, "idx_topk.bmax_c", -1);

                                FprIdx2fTopk4Args tk4{};
                                tk4.call = call;
                                tk4.logits = static_cast<const float*>(rs.idx_logits_f32.ptr);
                                tk4.ld_logits = 16384;
                                tk4.lens = static_cast<const int32_t*>(rs.idx_clen.ptr);
                                tk4.bmax = static_cast<const float*>(rs.idx_bmax_f32.ptr);
                                tk4.ld_bmax = 2048;
                                tk4.nb_max = 2048;
                                tk4.out = static_cast<int32_t*>(rs.idx_local_topk.ptr) + static_cast<size_t>(row0) * 512;
                                tk4.ld_out = 512;
                                tk4.cblk = static_cast<const int32_t*>(rs.idx_cblk.ptr);
                                tk4.ld_cblk = 2048;
                                tk4.k = 512;
                                tk4.slow = static_cast<int32_t*>(rs.idx_slow_cnt.ptr);
                                tk4.tpb = 256;
                                tk4.rows = rc;
                                if (kernels.idx_topk4_topk4(&tk4) != FPR_OK) return fail_op(L, "idx_topk4.topk_c", -1);
                            }
                        } else {
                            const int64_t ld_out = ((max_clen + 7) / 8) * 8;
                            const int64_t nblocks = ld_out / 8;
                            const int64_t max_by_logits = static_cast<int64_t>(rs.idx_logits_f32.bytes / (ld_out * sizeof(float)));
                            const int64_t max_by_bmax = (nblocks > 0) ? static_cast<int64_t>(rs.idx_bmax_f32.bytes / (nblocks * sizeof(float))) : 1024LL;
                            int64_t max_rows_chunk = std::max<int64_t>(1, std::min<int64_t>({1024LL, max_by_logits, max_by_bmax}));
                            if (max_rows_chunk >= 16) max_rows_chunk = (max_rows_chunk / 16) * 16;
                            else if (max_rows_chunk >= 4) max_rows_chunk = (max_rows_chunk / 4) * 4;
                            const bool save_l20_cand = (L == 20 && max_clen > 16384 && nblocks <= 32768);
                            for (int32_t row0 = 0; row0 < R_loc; row0 += static_cast<int32_t>(max_rows_chunk)) {
                                const int32_t rc = std::min<int32_t>(static_cast<int32_t>(max_rows_chunk), R_loc - row0);
                                if (S_cur == 1 && rc >= 16 && (rc % 16) == 0 && (rc / 16) <= 1024 && kernels.idx_pf4_logits_prefill) {
                                    // idx2f_pf4: 4 pseudo-requests of 4 rows (= 16 rows!) share ONE index-K TMA stream -> 4x less HBM!
                                    FprIdx2fPf4LogitsPrefillArgs pfa{};
                                    pfa.call = call;
                                    pfa.q = static_cast<const uint8_t*>(rs.idx_q_fp8.ptr) + static_cast<size_t>(row0) * 32 * 128;
                                    pfa.b = rc / 4;
                                    pfa.kv = static_cast<const uint8_t*>(rs.idx_pools[kv_pool].ptr);
                                    pfa.num_pages = kv_pages;
                                    pfa.page_stride = istride;
                                    pfa.page_tok = rpp;
                                    pfa.weights = static_cast<const float*>(rs.idx_w_out.ptr) + static_cast<size_t>(row0) * 32;
                                    pfa.ctx = clen_d + row0;
                                    pfa.block_table = static_cast<const int32_t*>(rs.bt_d.ptr);
                                    pfa.ld_bt = 0;
                                    pfa.bt_cols = ld_bt;
                                    pfa.gstart = static_cast<const int32_t*>(rs.idx_pf4_gstart4.ptr);
                                    pfa.g = rc / 16;
                                    pfa.out = static_cast<float*>(rs.idx_logits_f32.ptr);
                                    pfa.ld_out = ld_out;
                                    pfa.abl = 0;
                                    if (kernels.idx_pf4_logits_prefill(&pfa) != FPR_OK) return fail_op(L, "idx_pf4.logits_prefill", -1);
                                } else {
                                    const bool use_n4 = (S_cur == 1 && (rc % 4) == 0 && rc >= 4);
                                    FprIdx2fFcand8LogitsDenseArgs da{};
                                    da.call = call;
                                    da.q = static_cast<const uint8_t*>(rs.idx_q_fp8.ptr) + static_cast<size_t>(row0) * 32 * 128;
                                    da.b = use_n4 ? (rc / 4) : rc;
                                    da.next_n = use_n4 ? 4 : 1;
                                    da.kv = static_cast<const uint8_t*>(rs.idx_pools[kv_pool].ptr);
                                    da.num_pages = kv_pages;
                                    da.page_stride = istride;
                                    da.page_tok = rpp;
                                    da.weights = static_cast<const float*>(rs.idx_w_out.ptr) + static_cast<size_t>(row0) * 32;
                                    da.ctx = clen_d + row0;
                                    da.block_table = (S_cur == 1)
                                                         ? static_cast<const int32_t*>(rs.bt_row_d.ptr)
                                                         : (static_cast<const int32_t*>(rs.bt_row_d.ptr) + static_cast<size_t>(row0) * ld_bt);
                                    da.ld_bt = ld_bt;
                                    da.bt_cols = ld_bt;
                                    da.out = static_cast<float*>(rs.idx_logits_f32.ptr);
                                    da.ld_out = ld_out;
                                    if (kernels.idx_f8_logits_dense(&da) != FPR_OK) return fail_op(L, "idx_f8.logits_dense", -1);
                                }

                                if (nblocks <= 32768) {
                                    FprIdx2fTopkBlockMaxArgs bma{};
                                    bma.call = call;
                                    bma.logits = static_cast<const float*>(rs.idx_logits_f32.ptr);
                                    bma.ld_logits = ld_out;
                                    bma.lens = clen_d + row0;
                                    bma.rows = rc;
                                    bma.out = static_cast<float*>(rs.idx_bmax_f32.ptr);
                                    bma.ld_out = nblocks;
                                    bma.max_len = max_clen;
                                    if (kernels.idx_topk_block_max(&bma) != FPR_OK) return fail_op(L, "idx_topk.block_max", -1);

                                    if (save_l20_cand) {
                                        FprIdx2fTopkSelectBlocksArgs sba{};
                                        sba.call = call;
                                        sba.bmax = static_cast<const float*>(rs.idx_bmax_f32.ptr);
                                        sba.ld_bmax = nblocks;
                                        sba.nblocks = nblocks;
                                        sba.nb_lens = static_cast<const int32_t*>(rs.idx_nb_lens.ptr) + row0;
                                        sba.out = static_cast<int32_t*>(rs.idx_cand_l20.ptr) + static_cast<size_t>(row0) * 2048;
                                        sba.ld_out = 2048;
                                        sba.k = 2048;
                                        sba.rows = rc;
                                        if (kernels.idx_topk_select_blocks(&sba) != FPR_OK) return fail_op(L, "idx_topk.select_blocks", -1);
                                    }

                                    FprIdx2fTopk4Args tk4{};
                                    tk4.call = call;
                                    tk4.logits = static_cast<const float*>(rs.idx_logits_f32.ptr);
                                    tk4.ld_logits = ld_out;
                                    tk4.lens = clen_d + row0;
                                    tk4.bmax = static_cast<const float*>(rs.idx_bmax_f32.ptr);
                                    tk4.ld_bmax = nblocks;
                                    tk4.nb_max = nblocks;
                                    tk4.out = static_cast<int32_t*>(rs.idx_local_topk.ptr) + static_cast<size_t>(row0) * 512;
                                    tk4.ld_out = 512;
                                    tk4.cblk = nullptr;
                                    tk4.ld_cblk = 0;
                                    tk4.k = 512;
                                    tk4.slow = static_cast<int32_t*>(rs.idx_slow_cnt.ptr);
                                    tk4.tpb = 256;
                                    tk4.rows = rc;
                                    if (kernels.idx_topk4_topk4(&tk4) != FPR_OK) return fail_op(L, "idx_topk4.topk", -1);
                                } else {
                                    if (launch_radix_topk_512_long(st, static_cast<const float*>(rs.idx_logits_f32.ptr),
                                                                   ld_out, clen_d + row0,
                                                                   static_cast<int32_t*>(rs.idx_local_topk.ptr) + static_cast<size_t>(row0) * 512,
                                                                   rc) != cudaSuccess) {
                                        return fail_op(L, "radix_topk_512_long", -1);
                                    }
                                }
                            }
                            if (save_l20_cand) has_l20_cand = true;
                        }
                        if (launch_local_to_global_topk(st, static_cast<const int32_t*>(rs.idx_local_topk.ptr),
                                                        static_cast<const int32_t*>(rs.bt_d.ptr), ld_bt,
                                                        static_cast<const int32_t*>(rs.seq_of_row_d.ptr),
                                                        clen_d,
                                                        static_cast<int32_t*>(rs.fmla_indices.ptr),
                                                        static_cast<int32_t*>(rs.fmla_topk_len.ptr),
                                                        R_loc, 512, rpp) != cudaSuccess) {
                            return fail_op(L, "local_to_global_sparse", -1);
                        }
                    }
                }

                // q_buf[R_loc, 64*512] = q_normed @ wq_b^T
                if (!mm_fp8_or_bf16(rs, st, R_loc, kNumHeads * kHeadDim, kQLora,
                                    rs.q_normed.ptr, lw.wq_b, lw.wq_b_fp8, lw.wq_b_sfb,
                                    rs.q_buf.ptr, rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr), kDgMinM)) {
                    return fail_op(L, "wq_b", -1);
                }
                // RoPE(q) + sliding-window KV insert into win_pools[L]
                {
                    FprAttnDenseRopeQInsertArgs a{};
                    a.call = call;
                    a.q = rs.q_buf.ptr;
                    a.kv = rs.kv_normed.ptr;
                    a.pos = static_cast<const int64_t*>(rs.pos_d.ptr);
                    a.cos_sin = cs_ptr;
                    a.slot_mapping = static_cast<const int64_t*>(rs.win_slot_map_d.ptr);
                    a.cache = static_cast<uint8_t*>(rs.win_pools[L].ptr);
                    a.page_stride = kWinLayerPageBytes;
                    a.shift = 5;
                    a.t = R_loc;
                    a.nh = kNumHeads;
                    a.do_insert = 1;
                    if (kernels.attn_rope_q_insert(&a) != FPR_OK) return fail_op(L, "attn_rope_q_insert", -1);
                }
            }

            // CP X2 Window Halo Exchange (L <= 20; ALL 4 ranks hit barrier when cp.active!)
            if (ctx.cp.active && L <= 20) {
                for (const auto& pp : ctx.cp.x2_sends[r]) {
                    const void* sw = static_cast<const uint8_t*>(rs.win_pools[L].ptr) + static_cast<size_t>(pp.src_page) * kWinLayerPageBytes;
                    void* dw = static_cast<uint8_t*>(ranks[pp.dst_rank]->win_pools[L].ptr) + static_cast<size_t>(pp.dst_page) * kWinLayerPageBytes;
                    cudaMemcpyAsync(dw, sw, kWinLayerPageBytes, cudaMemcpyDeviceToDevice, st);
                }
                cudaEventRecord(rs.ev_cp_x2, st);
                barrier_wait(local_sense);
                for (int32_t src_r : ctx.cp.x2_wait_from[r]) {
                    cudaStreamWaitEvent(st, ranks[src_r]->ev_cp_x2, 0);
                }
            }

            if (R_loc > 0) {
                const float* cs_ptr = (ratio == 0) ? static_cast<const float*>(rs.cos_sin_c0.ptr)
                                    : (ratio == 2) ? static_cast<const float*>(rs.cos_sin_c2.ptr)
                                                   : static_cast<const float*>(rs.cos_sin_c1.ptr);

                // B4. FlashMLA Attention: WGMMA sparse_prefill for prefill chunks, or sparse_decode with cached sched_meta!
                const bool has_comp = (kv_pool >= 0);
                if (all_seqs_pf_eligible && L <= 20 && r < static_cast<int>(in.batches.size())) {
                    const auto& b = in.batches[r];
                    const int32_t max_clen = (ratio == 2) ? max_comp_len_cr2 : max_comp_len_cr1;
                    const int32_t* clen_d = (ratio == 2) ? static_cast<const int32_t*>(rs.comp_len_cr2_d.ptr)
                                                         : static_cast<const int32_t*>(rs.comp_len_cr1_d.ptr);
                    const int32_t topk_pf = has_comp ? 640 : 128;

                    for (int32_t s = 0; s < S_cur; ++s) {
                        const auto& se = b.seqs[s];
                        const int32_t row0 = se.row0;
                        const int32_t nq = se.n_rows;
                        const int64_t p_lo = rs.h_pos[row0];
                        const int64_t p_hi = rs.h_pos[row0 + nq - 1];
                        const int32_t N_comp = has_comp ? static_cast<int32_t>((ratio == 2) ? ((p_hi + 1) / 2) : (p_hi + 1)) : 0;
                        const int64_t win_lo_blk = std::max<int64_t>(0, p_lo - 127) / kWinPageTokens;
                        const int64_t win_lo_al = win_lo_blk * kWinPageTokens;
                        const int32_t W_win = static_cast<int32_t>((p_hi + 1) - win_lo_al);
                        const int32_t M_tot = N_comp + W_win;

                        // Gather compressed KV into pf_kv[0 .. N_comp) (reused across layers sharing kv_pool when S_cur == 1!)
                        const bool need_comp_gather = has_comp && !(S_cur == 1 && pf_cached_pool == kv_pool && pf_cached_seq_idx == s);
                        if (need_comp_gather) {
                            int32_t sl_h[2] = {N_comp, W_win};
                            cudaMemcpyAsync(rs.pf_seq_lens_d.ptr, sl_h, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                            FprGatherkGatherArgs ga{};
                            ga.call = call;
                            ga.out = rs.pf_kv.ptr;
                            ga.out_sr = static_cast<int64_t>(M_tot) * 512;
                            ga.out_st = 512;
                            ga.max_rows = N_comp;
                            ga.k_cache = static_cast<const uint8_t*>(rs.comp_pools[kv_pool].ptr);
                            ga.page_stride = comp_page_bytes_of_pool(kv_pool);
                            ga.seq_lens = static_cast<const int32_t*>(rs.pf_seq_lens_d.ptr);
                            ga.gather_lens = nullptr;
                            ga.block_table = static_cast<const int32_t*>(rs.bt_d.ptr) + static_cast<size_t>(s) * ld_bt;
                            ga.ld_bt = ld_bt;
                            ga.num_reqs = 1;
                            ga.block_size = kPageTokens / ratio;
                            ga.offset = 0;
                            if (kernels.gatherk_gather(&ga) != FPR_OK) return fail_op(L, "gatherk.comp", -1);
                            pf_cached_pool = kv_pool;
                            pf_cached_seq_idx = s;
                        } else {
                            int32_t sl_h[2] = {N_comp, W_win};
                            cudaMemcpyAsync(rs.pf_seq_lens_d.ptr, sl_h, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                        }

                        // Gather window KV [win_lo_al .. p_hi] into pf_kv[N_comp .. N_comp + W_win)
                        const int32_t n_wblks = (W_win + kWinPageTokens - 1) / kWinPageTokens;
                        rs.h_wbt.resize(n_wblks);
                        for (int32_t wb = 0; wb < n_wblks; ++wb) {
                            const int64_t pg = se.window_table->get(win_lo_blk + wb, 0);
                            rs.h_wbt[wb] = static_cast<int32_t>(pg >= 0 ? pg : 0);
                        }
                        cudaMemcpyAsync(rs.pf_wbt_d.ptr, rs.h_wbt.data(), n_wblks * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                        {
                            FprGatherkGatherArgs ga{};
                            ga.call = call;
                            ga.out = rs.pf_kv.ptr;
                            ga.out_sr = static_cast<int64_t>(M_tot) * 512;
                            ga.out_st = 512;
                            ga.max_rows = W_win;
                            ga.k_cache = static_cast<const uint8_t*>(rs.win_pools[L].ptr);
                            ga.page_stride = kWinLayerPageBytes;
                            ga.seq_lens = static_cast<const int32_t*>(rs.pf_seq_lens_d.ptr) + 1;
                            ga.gather_lens = nullptr;
                            ga.block_table = static_cast<const int32_t*>(rs.pf_wbt_d.ptr);
                            ga.ld_bt = n_wblks;
                            ga.num_reqs = 1;
                            ga.block_size = kWinPageTokens;
                            ga.offset = N_comp;
                            if (kernels.gatherk_gather(&ga) != FPR_OK) return fail_op(L, "gatherk.win", -1);
                        }

                        const int32_t* ltopk = (has_comp && max_clen > 512)
                                                   ? (static_cast<const int32_t*>(rs.idx_local_topk.ptr) + static_cast<size_t>(row0) * 512)
                                                   : nullptr;
                        if (launch_build_pf_indices(st, ltopk, has_comp ? (clen_d + row0) : nullptr,
                                                    static_cast<const int64_t*>(rs.pos_d.ptr) + row0,
                                                    win_lo_al, N_comp, topk_pf,
                                                    static_cast<int32_t*>(rs.pf_indices.ptr),
                                                    static_cast<int32_t*>(rs.pf_clen.ptr),
                                                    nq, has_comp) != cudaSuccess) {
                            return fail_op(L, "build_pf_indices", -1);
                        }

                        FprFlashMlaSparsePrefillArgs pa{};
                        pa.call = call;
                        pa.s_q = nq;
                        pa.s_kv = M_tot;
                        pa.h_q = kNumHeads;
                        pa.h_kv = 1;
                        pa.d_qk = kHeadDim;
                        pa.d_v = kHeadDim;
                        pa.topk = topk_pf;
                        pa.num_sms = 132;
                        pa.sm_scale = kSmScale;
                        pa.q = static_cast<const uint8_t*>(rs.q_buf.ptr) + static_cast<size_t>(row0) * kNumHeads * kHeadDim * 2;
                        pa.kv = rs.pf_kv.ptr;
                        pa.indices = static_cast<const int32_t*>(rs.pf_indices.ptr);
                        pa.attn_sink = static_cast<const float*>(lw.sink.ptr);
                        pa.topk_length = static_cast<const int32_t*>(rs.pf_clen.ptr);
                        pa.stride_q_s_q = kNumHeads * kHeadDim;
                        pa.stride_q_h_q = kHeadDim;
                        pa.stride_kv_s_kv = kHeadDim;
                        pa.stride_kv_h_kv = kHeadDim;
                        pa.stride_indices_s_q = topk_pf;
                        pa.stride_indices_h_kv = topk_pf;
                        pa.out = static_cast<uint8_t*>(rs.o_buf.ptr) + static_cast<size_t>(row0) * kNumHeads * kHeadDim * 2;
                        pa.stride_o_s_q = kNumHeads * kHeadDim;
                        pa.stride_o_h_q = kHeadDim;
                        pa.max_logits = static_cast<float*>(rs.fmla_max_logits.ptr);
                        pa.lse = static_cast<float*>(rs.fmla_lse.ptr);
                        if (kernels.fmla_sparse_prefill(&pa) != FPR_OK) return fail_op(L, "fmla.sparse_prefill", -1);
                    }
                } else {
                    const int sched_slot = (ratio == 0) ? 0 : (ratio == 2 ? 1 : 2);
                    const int32_t n_parts = fpr_flashmla_sm90_num_sm_parts(132, 1, kNumHeads);
                    FprFlashMlaSparseDecodeArgs fa{};
                    fa.call = call;
                    fa.b = R_loc;
                    fa.s_q = 1;
                    fa.h_q = kNumHeads;
                    fa.d_qk = kHeadDim;
                    fa.d_v = kHeadDim;
                    fa.kv_format = FPR_FMLA_FMT_V4;
                    fa.num_blocks = static_cast<int32_t>(win_pages);
                    fa.page_block_size = kWinPageTokens;
                    fa.topk = 128;
                    fa.num_sms = 132;
                    fa.sm_scale = kSmScale;
                    fa.q = rs.q_buf.ptr;
                    fa.kv = rs.win_pools[L].ptr;
                    fa.indices = static_cast<const int32_t*>(rs.win_indices_d.ptr);
                    fa.topk_length = static_cast<const int32_t*>(rs.win_len_d.ptr);
                    fa.attn_sink = static_cast<const float*>(lw.sink.ptr);
                    fa.stride_q_b = kNumHeads * kHeadDim;
                    fa.stride_q_s_q = kNumHeads * kHeadDim;
                    fa.stride_q_h_q = kHeadDim;
                    fa.stride_kv_block = kWinLayerPageBytes;
                    fa.stride_kv_row = kKvBytesPerTokV4;
                    fa.stride_indices_b = 128;
                    fa.stride_indices_s_q = 128;
                    if (has_comp) {
                        fa.extra_num_blocks = static_cast<int32_t>(kv_pages);
                        fa.extra_page_block_size = kPageTokens / ratio;
                        fa.extra_topk = 512;
                        fa.extra_kv = rs.comp_pools[kv_pool].ptr;
                        fa.extra_indices = static_cast<const int32_t*>(rs.fmla_indices.ptr);
                        fa.extra_topk_length = static_cast<const int32_t*>(rs.fmla_topk_len.ptr);
                        fa.stride_extra_kv_block = comp_page_bytes_of_pool(kv_pool);
                        fa.stride_extra_kv_row = kKvBytesPerTokV4;
                        fa.stride_extra_indices_b = 512;
                        fa.stride_extra_indices_s_q = 512;
                    }
                    fa.out = rs.o_buf.ptr;
                    fa.stride_o_b = kNumHeads * kHeadDim;
                    fa.stride_o_s_q = kNumHeads * kHeadDim;
                    fa.stride_o_h_q = kHeadDim;
                    fa.lse = static_cast<float*>(rs.fmla_lse.ptr);
                    fa.compute_sched_meta = sched_valid[sched_slot] ? 0 : 1;
                    fa.num_sm_parts = n_parts;
                    fa.tile_scheduler_metadata = static_cast<int32_t*>(rs.fmla_sched_meta[sched_slot].ptr);
                    fa.num_splits = static_cast<int32_t*>(rs.fmla_num_splits[sched_slot].ptr);
                    fa.lse_accum = static_cast<float*>(rs.fmla_lse_accum.ptr);
                    fa.o_accum = static_cast<float*>(rs.fmla_o_accum.ptr);
                    if (kernels.fmla_sparse_decode(&fa) != FPR_OK) return fail_op(L, "fmla.sparse_decode", -1);
                    sched_valid[sched_slot] = true;
                }

                // Fused Inverse RoPE + FP8 quant + DeepGEMM batched einsum for wo_a when R_loc >= kDgMinM
                bool wo_a_done = false;
                if (R_loc >= kDgMinM && lw.wo_a_fp8.ptr && lw.wo_a_sfb.ptr && kernels.dg_fp8_einsum) {
                    const int32_t sfa_stride = ((R_loc + 3) / 4) * 4;
                    if (launch_inv_rope_fp8_quant_128_bghk(st, rs.o_buf.ptr, static_cast<const int64_t*>(rs.pos_d.ptr),
                                                           cs_ptr, rs.dg_act_fp8.ptr,
                                                           static_cast<float*>(rs.dg_sfa.ptr),
                                                           R_loc, kOGroups, 4096, sfa_stride) == cudaSuccess) {
                        FprDgEinsumArgs ea{};
                        ea.call = call;
                        ea.a = {rs.dg_act_fp8.ptr, {R_loc, kOGroups, 4096, 0}, {4096, R_loc * 4096, 1, 0}, 3, FPR_DG_E4M3};
                        ea.sfa = {rs.dg_sfa.ptr, {R_loc, kOGroups, 32, 0}, {1, 32 * sfa_stride, sfa_stride, 0}, 3, FPR_DG_F32};
                        ea.b = {lw.wo_a_fp8.ptr, {kOGroups, kOLora, 4096, 0}, {kOLora * 4096, 4096, 1, 0}, 3, FPR_DG_E4M3};
                        ea.sfb = {lw.wo_a_sfb.ptr, {kOGroups, kOLora / 128, 32, 0}, {(kOLora / 128) * 32, 32, 1, 0}, 3, FPR_DG_F32};
                        ea.d = {rs.o_a_buf.ptr, {R_loc, kOGroups, kOLora, 0}, {kOGroups * kOLora, kOLora, 1, 0}, 3, FPR_DG_BF16};
                        ea.num_sms = dg_opt_sms(R_loc, kOLora, 4096);
                        if (kernels.dg_fp8_einsum(&ea) == FPR_OK) wo_a_done = true;
                    }
                }
                if (!wo_a_done) {
                    FprAttnDenseInvRopeArgs a{call, rs.o_buf.ptr, static_cast<const int64_t*>(rs.pos_d.ptr),
                                              cs_ptr, R_loc, kNumHeads};
                    if (kernels.attn_inv_rope(&a) != FPR_OK) return fail_op(L, "attn_inv_rope", -1);
                    if (!rs.lt.gemm_bf16_nn_batched(
                            st, kOGroups, R_loc, kOLora, 4096,
                            rs.o_buf.ptr, 4096, kOGroups * 4096,
                            lw.wo_aT.ptr, 4096 * kOLora, kOLora,
                            rs.o_a_buf.ptr, kOLora, kOGroups * kOLora)) {
                        return fail_op(L, "wo_a", -1);
                    }
                }

                // wo_b: y_buf[R_loc, 5120] = o_a_buf[R_loc, 8192] @ wo_b[5120, 8192]^T
                if (!mm_fp8_or_bf16(rs, st, R_loc, kHidden, kOGroups * kOLora,
                                    rs.o_a_buf.ptr, lw.wo_b, lw.wo_b_fp8, lw.wo_b_sfb,
                                    rs.y_buf.ptr, rs.dg_act_fp8.ptr, static_cast<float*>(rs.dg_sfa.ptr), kDgMinM)) {
                    return fail_op(L, "wo_b", -1);
                }

                // C. Pre-FFN mHC boundary (overlapped fmix+fb_mix on side_stream!)
                if (run_mhc_boundary_ex(L, rs.y_buf.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                                        lw.ff_fnf, lw.sf, lw.bf, lw.nf,
                                        static_cast<int32_t*>(rs.ptok_d.ptr), nxt_rs, true) != FPR_OK) {
                    return fail_op(L, "mhc_pre_ffn", -1);
                }

                // D. MoE Router (single-kernel fused Hopper PTX gate GEMM + Top-6 router when enabled!)
                static const bool kPtxGateRouter = []() {
                    const char* e = std::getenv("FPR_PURE_PTX_GATE_ROUTER");
                    return (e && std::atoi(e) != 0);
                }();
                if (kPtxGateRouter && rs.h_img_route_rows.empty()) {
                    if (launch_ptx_gate_router_top6(st, rs.x_buf.ptr, lw.gate_w.ptr,
                                                    static_cast<const float*>(lw.gate_b.ptr),
                                                    static_cast<uint8_t*>(rs.route_row.ptr),
                                                    nullptr,
                                                    static_cast<const int32_t*>(rs.ptok_d.ptr),
                                                    static_cast<const uint8_t*>(rs.valid_d.ptr),
                                                    R_loc, kRouteScale) != cudaSuccess) {
                        return fail_op(L, "ptx_gate_router_top6", -1);
                    }
                } else {
                if (!rs.lt.gemm_bf16_tn_f32out(st, R_loc, kNumExperts, kHidden,
                                               rs.x_buf.ptr, kHidden, lw.gate_w.ptr, kHidden,
                                               static_cast<float*>(rs.gate_logits.ptr), kNumExperts)) {
                    return fail_op(L, "gate_w", -1);
                }
                if (launch_router_top6(st, static_cast<const float*>(rs.gate_logits.ptr),
                                       static_cast<const float*>(lw.gate_b.ptr),
                                       static_cast<uint8_t*>(rs.route_row.ptr),
                                       R_loc, kRouteScale,
                                       static_cast<const int32_t*>(rs.ptok_d.ptr),
                                       static_cast<const uint8_t*>(rs.valid_d.ptr)) != cudaSuccess) {
                    return fail_op(L, "router_top6", -1);
                }
                }
                if (!rs.h_img_route_rows.empty() && lw.bias_vl.ptr) {
                    if (launch_router_top6(st, static_cast<const float*>(rs.gate_logits.ptr),
                                           static_cast<const float*>(lw.bias_vl.ptr),
                                           static_cast<uint8_t*>(rs.route_row_vl.ptr),
                                           R_loc, kRouteScale,
                                           static_cast<const int32_t*>(rs.ptok_d.ptr),
                                           static_cast<const uint8_t*>(rs.valid_d.ptr)) != cudaSuccess) {
                        return fail_op(L, "router_top6_vl", -1);
                    }
                    for (int32_t row : rs.h_img_route_rows) {
                        cudaMemcpyAsync(static_cast<uint8_t*>(rs.route_row.ptr) + static_cast<size_t>(row) * 64,
                                        static_cast<const uint8_t*>(rs.route_row_vl.ptr) + static_cast<size_t>(row) * 64,
                                        64, cudaMemcpyDeviceToDevice, st);
                    }
                }
            }

            // E. Zero-Padding Variable-Length NVLink All-Gather across all 4 GPUs (idle ranks push 0 rows!)
            if (launch_varlen_ag_push2_wait(st, r, W, R_loc, cur_row_off[r],
                                            rs.x_buf.ptr, rs.route_row.ptr,
                                            ctx.ag_x_ptrs, ctx.ag_rt_ptrs, ctx.ag_fl_ptrs,
                                            static_cast<uint32_t*>(rs.ag_epoch.ptr), nullptr) != cudaSuccess) {
                return fail_op(L, "varlen_ag", -1);
            }

            // F. Overlapped TP4 Shared Expert on side_stream || TP4 Routed FP4 MoE on main stream!
            cudaEventRecord(rs.ev_ag_done, st);
            cudaStreamWaitEvent(side, rs.ev_ag_done, 0);
            {
                if (!mm_fp8_or_bf16(rs, side, cur_T_total, 2 * kSharedInterLocal, kHidden,
                                    rs.ag_x.ptr, lw.sw13, lw.sw13_fp8, lw.sw13_sfb,
                                    rs.sh_gu.ptr, rs.dg_sh_act_fp8.ptr, static_cast<float*>(rs.dg_sh_sfa.ptr), kDgMinM)) {
                    return fail_op(L, "sw13", -1);
                }
                bool sw2_done = false;
                if (cur_T_total >= kDgMinM && lw.sw2_fp8.ptr && lw.sw2_sfb.ptr && kernels.dg_fp8_gemm_nt) {
                    const int32_t sfa_stride = ((cur_T_total + 3) / 4) * 4;
                    bool sq_ok = false;
                    if (kernels.comm_c1_swiglu_aq128_576) {
                        FprCommC1SwigluAqArgs sqa{side_call, rs.sh_gu.ptr, rs.dg_sh_act_fp8.ptr,
                                                  static_cast<float*>(rs.dg_sh_sfa.ptr), cur_T_total, 0};
                        sq_ok = (kernels.comm_c1_swiglu_aq128_576(&sqa) == FPR_OK);
                    } else {
                        MoeV4SwigluArgs swa{side_call, rs.sh_gu.ptr, rs.sh_h.ptr, cur_T_total, kSharedInterLocal};
                        if (kernels.moe_v4_swiglu(&swa) == FPR_OK &&
                            launch_pad_bf16_k(side, rs.sh_h.ptr, rs.sh_h_pad.ptr, cur_T_total, kSharedInterLocal, 640) == cudaSuccess &&
                            launch_fp8_act_quant_128(side, rs.sh_h_pad.ptr, rs.dg_sh_act_fp8.ptr,
                                                     static_cast<float*>(rs.dg_sh_sfa.ptr), cur_T_total, 640, sfa_stride) == cudaSuccess) {
                            sq_ok = true;
                        }
                    }
                    if (sq_ok) {
                        FprDgGemmArgs a{};
                        a.call = side_call;
                        a.a = {rs.dg_sh_act_fp8.ptr, {cur_T_total, 640, 0, 0}, {640, 1, 0, 0}, 2, FPR_DG_E4M3};
                        a.sfa = {rs.dg_sh_sfa.ptr, {cur_T_total, 5, 0, 0}, {1, sfa_stride, 0, 0}, 2, FPR_DG_F32};
                        a.b = {lw.sw2_fp8.ptr, {kHidden, 640, 0, 0}, {640, 1, 0, 0}, 2, FPR_DG_E4M3};
                        a.sfb = {lw.sw2_sfb.ptr, {kHidden / 128, 5, 0, 0}, {5, 1, 0, 0}, 2, FPR_DG_F32};
                        a.d = {rs.sh_out.ptr, {cur_T_total, kHidden, 0, 0}, {kHidden, 1, 0, 0}, 2, FPR_DG_BF16};
                        a.num_sms = dg_opt_sms(cur_T_total, kHidden, 640);
                        if (kernels.dg_fp8_gemm_nt(&a) == FPR_OK) sw2_done = true;
                    }
                }
                if (!sw2_done) {
                    MoeV4SwigluArgs swa{side_call, rs.sh_gu.ptr, rs.sh_h.ptr, cur_T_total, kSharedInterLocal};
                    if (kernels.moe_v4_swiglu(&swa) != FPR_OK) return fail_op(L, "sw_swiglu", -1);
                    if (!rs.lt.gemm_bf16_tn(side, cur_T_total, kHidden, kSharedInterLocal,
                                            rs.sh_h.ptr, kSharedInterLocal, lw.sw2.ptr, kSharedInterLocal,
                                            rs.sh_out.ptr, kHidden)) {
                        return fail_op(L, "sw2", -1);
                    }
                }
                cudaEventRecord(rs.ev_sh_done, side);
            }

            // TP4 Routed FP4 MoE: single-pass W4A8/W4A16 moe_prefill for large T (> 512), else moe_x2!
            {
                static const int32_t kMpfMinT = []() {
                    const char* e = std::getenv("FPR_PURE_PF_MOE_MIN_T");
                    return (e && *e) ? std::atoi(e) : 256;
                }();
                static const int64_t kMpfVar = []() {
                    const char* e = std::getenv("FPR_PURE_PF_MOE_VAR");
                    return (e && *e) ? std::strtoll(e, nullptr, 0) : 0x95LL;
                }();
                if (cur_T_total > kMpfMinT && kernels.moe_prefill_run && rs.mpf_ws.ptr) {
                    FprMoePrefillRunArgs ma{};
                    ma.call = call;
                    ma.x = rs.ag_x.ptr;
                    ma.routes = static_cast<const uint8_t*>(rs.ag_route.ptr);
                    ma.sh_addend = rs.sh_out.ptr;
                    ma.out = rs.moe_part.ptr;
                    ma.w13 = static_cast<const uint8_t*>(lw.w13.ptr);
                    ma.s13 = static_cast<const uint8_t*>(lw.s13.ptr);
                    ma.w2 = static_cast<const uint8_t*>(lw.w2.ptr);
                    ma.s2 = static_cast<const uint8_t*>(lw.s2.ptr);
                    ma.T = cur_T_total;
                    ma.H = kHidden;
                    ma.E = kNumExperts;
                    ma.I = kSharedInterLocal;
                    ma.K = kTopKExperts;
                    ma.variant = kMpfVar;
                    ma.limit = kSwigluLimit;
                    ma.ws = rs.mpf_ws.ptr;
                    ma.ws_bytes = static_cast<int64_t>(rs.mpf_ws.bytes);
                    ma.sh_ready_event = rs.ev_sh_done;
                    if (kernels.moe_prefill_run(&ma) != FPR_OK) return fail_op(L, "moe_prefill.run", -1);
                } else {
                constexpr int32_t kMoeChunk = 1024;
                bool waited_sh = false;
                for (int32_t t0 = 0; t0 < cur_T_total; t0 += kMoeChunk) {
                    const int32_t ct = std::min(kMoeChunk, cur_T_total - t0);
                    const void* x_c = static_cast<const uint8_t*>(rs.ag_x.ptr) + static_cast<size_t>(t0) * kHidden * 2;
                    const void* rt_c = static_cast<const uint8_t*>(rs.ag_route.ptr) + static_cast<size_t>(t0) * 64;
                    const void* sh_c = static_cast<const uint8_t*>(rs.sh_out.ptr) + static_cast<size_t>(t0) * kHidden * 2;
                    void* part_c = static_cast<uint8_t*>(rs.moe_part.ptr) + static_cast<size_t>(t0) * kHidden * 2;

                    MoeV4Route2rArgs r2{};
                    r2.call = call;
                    r2.rows = rt_c;
                    r2.T = ct;
                    r2.ecs = rs.moe_ecs.ptr;
                    r2.t1 = rs.moe_t1.ptr;
                    r2.t2 = rs.moe_t2.ptr;
                    r2.counts = static_cast<int32_t*>(rs.moe_counts.ptr);
                    r2.slotmap = static_cast<int32_t*>(rs.moe_slotmap.ptr);
                    r2.ecs_bytes = static_cast<int64_t>(rs.moe_ecs.bytes);
                    r2.t1_bytes = static_cast<int64_t>(rs.moe_t1.bytes);
                    r2.t2_bytes = static_cast<int64_t>(rs.moe_t2.bytes);
                    r2.counts_n = 16;
                    r2.slotmap_n = static_cast<int64_t>(ct) * kTopKExperts;
                    r2.grid = 0;
                    r2.pdl = 3;
                    r2.one_max_t = 1365;
                    if (kernels.moe_v4r_route2r(&r2) != FPR_OK) return fail_op(L, "moe_v4r.route2r", -1);

                    if (kUseV4Moe) {
                        MoeV4Prepr6Args p6{call, x_c, rs.moe_ecs.ptr, static_cast<int32_t*>(rs.moe_counts.ptr),
                                           rs.moe_img.ptr, static_cast<int32_t*>(rs.moe_ptok.ptr),
                                           static_cast<float*>(rs.moe_inv.ptr), ct, 132};
                        if (kernels.moe_v4_prepr6(&p6) != FPR_OK) return fail_op(L, "moe_v4.prepr6", -1);
                        MoeV4Gemm1rArgs g1{call, static_cast<const uint8_t*>(lw.w13.ptr),
                                           static_cast<const uint8_t*>(lw.s13.ptr), kNumExperts,
                                           rs.moe_ecs.ptr, rs.moe_t1.ptr,
                                           static_cast<const int32_t*>(rs.moe_counts.ptr),
                                           rs.moe_img.ptr, rs.moe_himg.ptr, 0};
                        if (kernels.moe_v4_gemm1r(&g1) != FPR_OK) return fail_op(L, "moe_v4.gemm1r", -1);
                        MoeV4Gemm2rArgs g2{call, static_cast<const uint8_t*>(lw.w2.ptr),
                                           static_cast<const uint8_t*>(lw.s2.ptr), kNumExperts,
                                           rs.moe_ecs.ptr, rs.moe_t2.ptr,
                                           static_cast<const int32_t*>(rs.moe_counts.ptr),
                                           rs.moe_himg.ptr, rs.moe_yout.ptr, 0};
                        if (kernels.moe_v4_gemm2r(&g2) != FPR_OK) return fail_op(L, "moe_v4.gemm2r", -1);
                    } else {
                        cudaMemsetAsync(rs.moe_ctr.ptr, 0, 16 * sizeof(int32_t), st);
                        FprMoeX2RunArgs x2{};
                        x2.call = call;
                        x2.w13 = static_cast<const uint8_t*>(lw.w13.ptr);
                        x2.s13 = static_cast<const uint8_t*>(lw.s13.ptr);
                        x2.w2 = static_cast<const uint8_t*>(lw.w2.ptr);
                        x2.s2 = static_cast<const uint8_t*>(lw.s2.ptr);
                        x2.E = kNumExperts;
                        x2.x = x_c;
                        x2.T = ct;
                        x2.ecs = rs.moe_ecs.ptr;
                        x2.counts = static_cast<const int32_t*>(rs.moe_counts.ptr);
                        x2.img = rs.moe_img.ptr;
                        x2.img_bytes = static_cast<int64_t>(rs.moe_img.bytes);
                        x2.himg = rs.moe_himg.ptr;
                        x2.himg_bytes = static_cast<int64_t>(rs.moe_himg.bytes);
                        x2.yout = rs.moe_yout.ptr;
                        x2.ctr = static_cast<int32_t*>(rs.moe_ctr.ptr);
                        if (kernels.moe_x2_run_w4a8(&x2) != FPR_OK) return fail_op(L, "moe_x2.run_w4a8", -1);
                    }

                    if (!waited_sh) {
                        cudaStreamWaitEvent(st, rs.ev_sh_done, 0);
                        waited_sh = true;
                    }
                    MoeV4CombineArgs cb{};
                    cb.call = call;
                    cb.Y = rs.moe_yout.ptr;
                    cb.slotmap = static_cast<const int32_t*>(rs.moe_slotmap.ptr);
                    cb.sh = sh_c;
                    cb.out = part_c;
                    cb.T = ct;
                    if (kernels.moe_v4_combine(&cb) != FPR_OK) return fail_op(L, "moe_v4.combine", -1);
                }
                }
            }

            // G. Zero-Padding Variable-Length NVLink Reduce-Scatter back to each rank's [R_loc, 5120] -> rs.y_buf
            if (launch_varlen_rs_push_sum(st, r, W, cur_row_off, cur_row_cnt,
                                          rs.moe_part.ptr, ctx.rs_recv_ptrs, cfg.max_rows_per_rank,
                                          ctx.rs_fl_ptrs, static_cast<uint32_t*>(rs.rs_epoch.ptr),
                                          rs.y_buf.ptr) != cudaSuccess) {
                return fail_op(L, "varlen_rs", -1);
            }
        }

        // 4. Final mHC fold + final RMSNorm (norm.weight) -> rs.x_buf[R_loc, 5120]
        if (ran_layers_21_39 && R_loc > 0) {
            sync_mhc_mix();
            if (R_loc <= 512) {
                FprMhcfFrowArgs fr{call, rs.y_buf.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                                   static_cast<const float*>(rs.norm_w.ptr), kRmsEps, nxt_rs, rs.x_buf.ptr, nullptr, R_loc};
                if (kernels.mhcf_frow(&fr) != FPR_OK) return fail_op(40, "final_frow", -1);
            } else {
                constexpr int32_t kChunk = 128;
                for (int32_t c0 = 0; c0 < R_loc; c0 += kChunk) {
                    const int32_t cr = std::min(kChunk, R_loc - c0);
                    const void* y_c = static_cast<const uint8_t*>(rs.y_buf.ptr) + static_cast<size_t>(c0) * kHidden * 2;
                    const void* r_c = static_cast<const uint8_t*>(cur_rs) + static_cast<size_t>(c0) * kHcMult * kHidden * 2;
                    void* xn_c = static_cast<uint8_t*>(nxt_rs) + static_cast<size_t>(c0) * kHcMult * kHidden * 2;
                    void* x_c = static_cast<uint8_t*>(rs.x_buf.ptr) + static_cast<size_t>(c0) * kHidden * 2;
                    FprMhcK1aXArgs k1a{call, y_c, r_c, cur_post + c0 * 4, cur_comb + c0 * 16, xn_c, cr};
                    if (kernels.mhc_k1a_x(&k1a) != FPR_OK) return fail_op(40, "final_k1a", -1);
                    FprMhcK1bOutArgs k1b{call, xn_c, cur_pre + c0 * 4, static_cast<const float*>(rs.norm_w.ptr),
                                         kRmsEps, x_c, nullptr, cr};
                    if (kernels.mhc_k1b_out(&k1b) != FPR_OK) return fail_op(40, "final_k1b", -1);
                }
            }
        }
        cudaError_t ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) return fail_op(41, "stream_sync", static_cast<int>(ce));
        cudaError_t ce2 = cudaStreamSynchronize(side);
        if (ce2 != cudaSuccess) return fail_op(41, "side_sync", static_cast<int>(ce2));
        return FPR_OK;
    }
};

FprEnginePure::FprEnginePure(EnginePureConfig cfg, std::shared_ptr<MmImageStore> mm_store)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg = std::move(cfg);
    impl_->mm_store = std::move(mm_store);
}

FprEnginePure::~FprEnginePure() = default;

bool FprEnginePure::init(std::string* err) {
    return impl_->init(err);
}

int64_t FprEnginePure::kv_pages_per_rank() const { return impl_->kv_pages; }
int64_t FprEnginePure::win_pages_per_rank() const { return impl_->win_pages; }
int32_t FprEnginePure::vocab_size() const { return impl_->vocab; }

fpr::Status FprEnginePure::dispatch(const fpr::StepInput& in, fpr::StepHandle** h) {
    auto* ph = new PureStepHandle();
    fpr::Status st = impl_->run_step(in, &ph->results);
    if (st != fpr::Status::OK) {
        delete ph;
        *h = nullptr;
        return st;
    }
    *h = reinterpret_cast<fpr::StepHandle*>(ph);
    return fpr::Status::OK;
}

fpr::Status FprEnginePure::wait(fpr::StepHandle* h, std::vector<fpr::StepResult>* out) {
    auto* ph = reinterpret_cast<PureStepHandle*>(h);
    if (!ph) return fpr::Status::BAD_ARG;
    *out = std::move(ph->results);
    delete ph;
    return fpr::Status::OK;
}

bool FprEnginePure::verify_loaded_weights(std::string* summary) const {
    std::ostringstream ss;
    ss << "wcache_files=" << impl_->wcache_idx.size()
       << " wcache_tensors=" << impl_->wcache_total_tensors
       << " wcache_gib=" << (static_cast<double>(impl_->wcache_total_bytes) / (1024.0 * 1024.0 * 1024.0))
       << " safetensors=" << (impl_->sf_idx ? impl_->sf_idx->num_tensors() : 0)
       << " kv_pages=" << impl_->kv_pages
       << " win_pages=" << impl_->win_pages;
    if (summary) *summary = ss.str();
    return impl_->wcache_total_tensors > 0;
}

}  // namespace fpr::pure
