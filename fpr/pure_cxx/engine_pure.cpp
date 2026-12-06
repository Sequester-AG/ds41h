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
#include <sstream>

#include "../engine/mixed_cxx/fpr_cabi.h"
#include "../kernels/attn_dense/dense_cabi.h"
#include "../kernels/attn_dense/dg_cabi.h"
#include "../kernels/attn_dense/gather_k_cabi.h"
#include "../kernels/attn_dense/ropeq64_cabi.h"
#include "../kernels/attn_dense/w8a16_cabi.h"
#include "../kernels/engram/engram_cabi.h"
#include "../kernels/indexer2f/idx2f_fcand8_cabi.h"
#include "../kernels/indexer2f/idx2f_topk_cabi.h"
#include "../kernels/mhc_fuse/mhcf_cabi.h"
#include "../kernels/moe_v4/moe_v4_cabi.h"
#include "../kernels/moe_x2/moe_x2_cabi.h"
#include "../kernels/pagecopy/pagecopy_cabi.h"
#include "../kernels/sp_layer/comm_cabi.h"
#include "../kernels/sp_layer/mhc_cabi.h"
#include "cuda_ops_pure.h"
#include "deepgemm_pure.h"
#include "engram_pure.h"
#include "flashmla_pure.h"
#include "safetensors_reader.h"
#include "sampler_cxx.h"
#include "sampler_rng.h"
#include "vision_tower.h"
#include "wcache_pure.h"

namespace fpr::pure {

namespace {

constexpr int kNumLayers = 40;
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

    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : dev(o.dev), ptr(o.ptr), bytes(o.bytes) {
        o.dev = -1; o.ptr = nullptr; o.bytes = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { reset(); dev = o.dev; ptr = o.ptr; bytes = o.bytes; o.dev = -1; o.ptr = nullptr; o.bytes = 0; }
        return *this;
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
        return true;
    }

    void reset() {
        if (ptr && dev >= 0) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(dev);
            cudaFree(ptr);
            cudaSetDevice(prev);
        }
        ptr = nullptr;
        bytes = 0;
        dev = -1;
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
    FprCabiFn idx_f8_init = nullptr;
    FprCabiFn idx_f8_prep = nullptr;
    FprCabiFn idx_f8_logits = nullptr;
    FprCabiFn idx_f8_logits_dense = nullptr;
    FprCabiFn idx_f8_remap = nullptr;
    FprCabiFn idx_topk_init = nullptr;
    FprCabiFn idx_topk_block_max = nullptr;
    FprCabiFn idx_topk_topk = nullptr;
    FprCabiFn idx_topk_select_blocks = nullptr;
    FprCabiFn idx_topk_prep2 = nullptr;
    FprCabiFn dg_fp8_gemm_nt = nullptr;
    FprCabiFn dg_fp8_einsum = nullptr;
    FprCabiFn fmla_sched_meta = nullptr;
    FprCabiFn fmla_sparse_decode = nullptr;
    FprCabiFn fmla_sparse_prefill = nullptr;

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
        const FprExtTable* t_mv4 = load("libfpr_k_moe_v4.so", "fpr_moe_v4_table");
        const FprExtTable* t_mv4r = load("libfpr_k_moe_v4r.so", "fpr_moe_v4r_table");
        const FprExtTable* t_mx2 = load("libfpr_k_moe_x2.so", "fpr_moe_x2_table");
        const FprExtTable* t_if8 = load("libfpr_k_idx2f_fcand8.so", "fpr_idx2f_fcand8_table");
        const FprExtTable* t_itk = load("libfpr_k_idx2f_topk.so", "fpr_idx2f_topk_table");
        const FprExtTable* t_dg = load("libfpr_dg_pure.so", "fpr_dg_table");
        const FprExtTable* t_fm = load("libfpr_flashmla_pure.so", "fpr_flashmla_table");
        if (!t_pc || !t_mhcf || !t_mhc || !t_ad || !t_gk || !t_w8 || !t_eg ||
            !t_cm || !t_mv4 || !t_mv4r || !t_mx2 || !t_if8 || !t_itk || !t_dg || !t_fm) {
            return false;
        }

        // Initialize DeepGEMM pure cubin cache on libfpr_dg_pure.so
        if (!dg_cache_dir.empty()) {
            using DgInitFn = int (*)(const char*);
            auto dg_init = reinterpret_cast<DgInitFn>(dlsym(dl_handles[dl_handles.size() - 2], "fpr_dg_pure_init_cache"));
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
               R(t_if8, "idx2f_fcand8.init", sizeof(FprIdx2fFcand8InitArgs), idx_f8_init) &&
               R(t_if8, "idx2f_fcand8.prep", sizeof(FprIdx2fFcand8PrepArgs), idx_f8_prep) &&
               R(t_if8, "idx2f_fcand8.logits", sizeof(FprIdx2fFcand8LogitsArgs), idx_f8_logits) &&
               R(t_if8, "idx2f_fcand8.logits_dense", sizeof(FprIdx2fFcand8LogitsDenseArgs), idx_f8_logits_dense) &&
               R(t_if8, "idx2f_fcand8.remap", sizeof(FprIdx2fFcand8RemapArgs), idx_f8_remap) &&
               R(t_itk, "idx2f_topk.init", sizeof(FprIdx2fTopkInitArgs), idx_topk_init) &&
               R(t_itk, "idx2f_topk.block_max", sizeof(FprIdx2fTopkBlockMaxArgs), idx_topk_block_max) &&
               R(t_itk, "idx2f_topk.topk", sizeof(FprIdx2fTopkTopkArgs), idx_topk_topk) &&
               R(t_itk, "idx2f_topk.select_blocks", sizeof(FprIdx2fTopkSelectBlocksArgs), idx_topk_select_blocks) &&
               R(t_itk, "idx2f_topk.prep2", sizeof(FprIdx2fTopkPrep2Args), idx_topk_prep2) &&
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
    CublasLtPure lt;

    // Global weights
    DevBuf embed;      // bf16 [129280, 5120]
    DevBuf head;       // bf16 [32320, 5120]
    DevBuf norm_w;     // fp32 [5120]
    DevBuf cos_sin_c0; // fp32 [1048576, 64] (plain theta=10000 RoPE for L0, L1)
    DevBuf cos_sin_c1; // fp32 [1048576, 64]
    DevBuf cos_sin_c2; // fp32 [1048576, 64]
    DevBuf token_map;  // int32 [129280]
    EngramLayerWeights engram_w[2];  // L1, L14
    LayerWeights layers[kNumLayers];

    // KV Cache pools:
    //   win_pools[40]: 32-token sliding window per layer (stride 19,008 B)
    //   comp_pools[4]: compressed V4 KV for L2, L8, L14 (stride 19,008 B) and L20 (stride 37,440 B)
    //   idx_pools[4]:  132-B FP8 index keys for L2, L8, L14 (stride 4,608 B) and L20 (stride 8,640 B)
    //   comp_rings[3]: CR2 compressor state rings [max_seqs, 8, 1024] fp32 for L2, L8, L14
    DevBuf win_pools[kNumLayers];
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
    DevBuf bt_row_d;         // int32 [max_R, kMaxBtCols] (for per-row next_n=1 dense indexer)
    DevBuf comp_slot_cr1_d;  // int64 [max_R]
    DevBuf comp_slot_cr2_d;  // int64 [max_R]
    DevBuf ring_slot_d;      // int64 [max_R]
    DevBuf comp_len_cr1_d;   // int32 [max_R]
    DevBuf comp_len_cr2_d;   // int32 [max_R]
    DevBuf win_slot_map_d;   // int64 [max_R] (window KV slots for all 40 layers)
    DevBuf win_indices_d;    // int32 [max_R, 128] (sliding window KV token indices)
    DevBuf win_len_d;        // int32 [max_R]
    DevBuf rs_a, rs_b;       // bf16 [max_R, 4, 5120]
    DevBuf post_a, post_b;   // fp32 [max_R, 4]
    DevBuf comb_a, comb_b;   // fp32 [max_R, 16]
    DevBuf pre_a, pre_b;     // fp32 [max_R, 4]
    DevBuf zero_y;           // bf16 [max_R, 5120] (constant zeros for Engram identity boundary)
    DevBuf zero_post;        // fp32 [max_R, 4] (constant zeros)
    DevBuf eye_comb;         // fp32 [max_R, 16] (constant I_4)
    DevBuf mhc_scratch;      // fp32 [max_R * 4000] scratch for mhcf
    DevBuf ptok_d;           // int32 [max_R] prescale exponents from pre-FFN mhcf -> moe_raw router
    DevBuf x_buf;            // bf16 [max_R, 5120]
    DevBuf y_buf;            // bf16 [max_R, 5120]
    DevBuf qkv_a;            // bf16 [max_R, 1792]
    DevBuf q_normed;         // bf16 [max_R, 1280]
    DevBuf kv_normed;        // bf16 [max_R, 512]
    DevBuf q_buf;            // bf16 [max_R, 64, 512]
    DevBuf o_buf;            // bf16 [max_R, 64, 512]
    DevBuf o_a_buf;          // bf16 [max_R, 8, 1024]
    // Compressor & Indexer workspaces
    DevBuf comp_score_f32;   // fp32 [max_R, 1024]
    DevBuf comp_latent;      // bf16 [max_R, 512]
    DevBuf idx_k_pre;        // bf16 [max_R, 128]
    DevBuf idx_w_bf16;       // bf16 [max_R, 32]
    DevBuf idx_q_bf16;       // bf16 [max_R, 4096]
    DevBuf idx_q_fp8;        // fp8  [max_R, 32, 128]
    DevBuf idx_w_out;        // fp32 [max_R, 32]
    DevBuf idx_logits_f32;   // fp32 [32 MiB chunked scoring workspace]
    DevBuf idx_bmax_f32;     // fp32 [max_idx_chunk, 32768]
    DevBuf idx_local_topk;   // int32 [max_R, 512]
    DevBuf idx_slow_cnt;     // int32 [4]
    DevBuf fmla_indices;     // int32 [max_R, 512]
    DevBuf fmla_topk_len;    // int32 [max_R]
    DevBuf fmla_lse;         // fp32 [max_R, 64]
    DevBuf fmla_max_logits;  // fp32 [max_R, 64]
    DevBuf fmla_sched_meta;  // int32 [132 * 8]
    DevBuf fmla_num_splits;  // int32 [max_R + 1]
    DevBuf fmla_lse_accum;   // fp32 [(max_R + 132) * 64]
    DevBuf fmla_o_accum;     // fp32 [(max_R + 132) * 64 * 512]

    // MoE + NVLink P2P comm buffers
    DevBuf gate_logits;      // fp32 [max_R, 384]
    DevBuf moe_ids_d;        // int32 [max_R, 6]
    DevBuf moe_wts_d;        // fp32 [max_R, 6]
    DevBuf route_row;        // u8 [max_R, 64]
    DevBuf route_row_vl;     // u8 [max_R, 64] (scratch for bias_vl image rows)
    DevBuf ag_x;             // bf16 [4 * max_R, 5120]
    DevBuf ag_route;         // u8 [4 * max_R, 64]
    DevBuf ag_flag, ag_epoch;
    DevBuf rs_recv;          // bf16 [4, max_R, 5120]
    DevBuf rs_flag, rs_epoch;
    DevBuf sh_gu;            // bf16 [4 * max_R, 1152]
    DevBuf sh_h;             // bf16 [4 * max_R, 576]
    DevBuf sh_out;           // bf16 [4 * max_R, 5120]
    DevBuf moe_ecs, moe_t1, moe_t2, moe_counts, moe_slotmap;
    DevBuf moe_img, moe_himg, moe_yout, moe_ctr, moe_ptok, moe_inv;
    DevBuf moe_part;         // bf16 [4 * max_R, 5120]

    // Engram buffers
    DevBuf eg_hash_out;      // int32 [max_R, 2, 24]
    DevBuf eg_keep;          // uint8 [max_R]
    DevBuf eg_err;           // int32 [3]
    DevBuf eg_rows;          // bf16 [max_R, 24, 256]
    DevBuf eg_kv;            // bf16 [max_R, 25600]
    DevBuf eg_ring;          // int32 [max_seqs, 16, 2]
    DevBuf eg_meta_d;        // packed counts/row0/nrows/start/slot/look

    // LM Head & Sampler buffers
    DevBuf sample_rows_d;    // int32 [max_seqs]
    DevBuf h_sample;         // bf16 [max_seqs, 5120]
    DevBuf logits_f32;       // fp32 [max_seqs, 32320]
    DevBuf bitmask_d;        // int32 [max_seqs, 4040]
    DevBuf argmax_id_d;      // int32 [max_seqs]
    DevBuf argmax_val_d;     // fp32 [max_seqs]
};

struct ActiveReqState {
    fpr::Sampling sampling;
    std::vector<int32_t> history;
    int32_t ring_slot = -1;
    std::vector<AdmittedImage> images;
    bool vision_encoded = false;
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

    // Per-request state tracked across steps
    std::unordered_map<fpr::Rid, ActiveReqState> reqs;
    std::vector<int32_t> free_ring_slots;

    ~Impl() {
        for (int i = 0; i < 2; ++i) {
            if (eg_tables[i]) eg_tables[i]->cuda_unregister();
        }
        for (auto& rp : ranks) {
            if (!rp) continue;
            auto& r = *rp;
            if (r.device >= 0) {
                cudaSetDevice(r.device);
                if (r.stream) cudaStreamDestroy(r.stream);
                if (r.side_stream) cudaStreamDestroy(r.side_stream);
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

        for (int r = 0; r < W; ++r) {
            threads.emplace_back([&, r]() {
                rank_errs[r] = init_rank(r, norm_w_f32, bias_vl_host);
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
        const size_t bytes_per_win = static_cast<size_t>(kNumLayers) * kWinLayerPageBytes;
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
            for (int L = 0; L < kNumLayers; ++L) {
                if (!ranks[r]->win_pools[L].alloc(r, static_cast<size_t>(win_pages) * kWinLayerPageBytes, false)) {
                    if (err) *err = "OOM allocating window pool L" + std::to_string(L) + " on rank " + std::to_string(r);
                    return false;
                }
            }
            for (int p = 0; p < 3; ++p) {
                if (!ranks[r]->comp_rings[p].alloc(r, static_cast<size_t>(cfg.max_seqs) * 8 * 1024 * sizeof(float), true)) {
                    if (err) *err = "OOM allocating CR2 compressor ring on rank " + std::to_string(r);
                    return false;
                }
            }
        }

        std::fprintf(stderr, "[FprEnginePure] 4-GPU DeepSeek-V4.1-Flash READY in %.2f s "
                             "(kv_pages=%lld, win_pages=%lld, ZERO Python / ZERO libtorch!)\n",
                     mono_now_s() - t0, (long long)kv_pages, (long long)win_pages);
        return true;
    }

    std::string init_rank(int r, const std::vector<float>& norm_w_f32,
                          const std::vector<std::vector<float>>& bias_vl_host) {
        if (cudaSetDevice(r) != cudaSuccess) return "cudaSetDevice failed";
        RankState& rs = *ranks[r];
        rs.rank = r;
        rs.device = r;
        if (cudaStreamCreateWithFlags(&rs.stream, cudaStreamNonBlocking) != cudaSuccess) return "stream create failed";
        if (cudaStreamCreateWithFlags(&rs.side_stream, cudaStreamNonBlocking) != cudaSuccess) return "side_stream create failed";
        if (!rs.lt.init(r, 32ULL << 20)) return "CublasLtPure init failed";

        // Per-device dynamic SMEM opt-ins for all C-ABI kernels
        FprCall call{rs.stream, r, r};
        { FprMhcfInitArgs a{call}; if (kernels.mhcf_init(&a) != FPR_OK) return "mhcf.init failed"; }
        { FprW8a16InitArgs a{call}; if (kernels.w8a16_init(&a) != FPR_OK) return "w8a16.init failed"; }
        { MoeV4InitArgs a{r, 0}; if (kernels.moe_v4_init(&a) != FPR_OK) return "moe_v4.init failed"; }
        { MoeV4InitArgs a{r, 0}; if (kernels.moe_v4r_init(&a) != FPR_OK) return "moe_v4r.init failed"; }
        { FprMoeX2InitArgs a{r, 0}; if (kernels.moe_x2_init(&a) != FPR_OK) return "moe_x2.init failed"; }
        { FprIdx2fFcand8InitArgs a{call}; if (kernels.idx_f8_init(&a) != FPR_OK) return "idx2f_fcand8.init failed"; }
        { FprIdx2fTopkInitArgs a{call}; if (kernels.idx_topk_init(&a) != FPR_OK) return "idx2f_topk.init failed"; }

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
                err = "missing wcache key: " + key;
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
        }
        cudaStreamSynchronize(rs.stream);
        free_stage();

        // Pre-allocate step workspaces (zero malloc during serving!)
        const int64_t R = cfg.max_rows_per_rank;
        const int64_t W = cfg.world_size;
        const int64_t S = cfg.max_seqs;
        const int64_t WR = W * R;
        // MoE runs in chunks of <= 1024 tokens (below route2r's one_max_t=1365 limit)
        constexpr int64_t kMoeChunkMax = 1024;
        const int64_t max_ec = kNumExperts + (kMoeChunkMax * kTopKExperts + 63) / 64 + 64;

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
            rs.comp_score_f32.alloc(r, R * 1024 * sizeof(float)) &&
            rs.comp_latent.alloc(r, R * 512 * 2) &&
            rs.idx_k_pre.alloc(r, R * 128 * 2) &&
            rs.idx_w_bf16.alloc(r, R * 32 * 2) &&
            rs.idx_q_bf16.alloc(r, R * 4096 * 2) &&
            rs.idx_q_fp8.alloc(r, R * 32 * 128) &&
            rs.idx_w_out.alloc(r, R * 32 * sizeof(float)) &&
            rs.idx_logits_f32.alloc(r, 32ULL << 20) &&
            rs.idx_bmax_f32.alloc(r, 128ULL * 32768 * sizeof(float)) &&
            rs.idx_local_topk.alloc(r, R * 512 * sizeof(int32_t)) &&
            rs.idx_slow_cnt.alloc(r, 4 * sizeof(int32_t), true) &&
            rs.fmla_indices.alloc(r, R * 512 * sizeof(int32_t)) &&
            rs.fmla_topk_len.alloc(r, R * sizeof(int32_t)) &&
            rs.fmla_lse.alloc(r, R * kNumHeads * sizeof(float)) &&
            rs.fmla_max_logits.alloc(r, R * kNumHeads * sizeof(float)) &&
            rs.fmla_sched_meta.alloc(r, 132 * FPR_FMLA_SCHED_META_INTS * sizeof(int32_t)) &&
            rs.fmla_num_splits.alloc(r, (R + 1) * sizeof(int32_t)) &&
            rs.fmla_lse_accum.alloc(r, (R + 132) * kNumHeads * sizeof(float)) &&
            rs.fmla_o_accum.alloc(r, (R + 132) * kNumHeads * kHeadDim * sizeof(float)) &&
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
            rs.eg_hash_out.alloc(r, R * 2 * 24 * sizeof(int32_t)) &&
            rs.eg_keep.alloc(r, R) &&
            rs.eg_err.alloc(r, 3 * sizeof(int32_t), true) &&
            rs.eg_rows.alloc(r, R * 24 * 256 * 2) &&
            rs.eg_kv.alloc(r, R * 25600 * 2) &&
            rs.eg_ring.alloc(r, S * 32 * 2 * sizeof(int32_t), true) &&
            rs.eg_meta_d.alloc(r, (2 + S * 7) * sizeof(int32_t), true) &&
            rs.sample_rows_d.alloc(r, S * sizeof(int32_t)) &&
            rs.h_sample.alloc(r, S * kHidden * 2) &&
            rs.logits_f32.alloc(r, S * kVocabShard * sizeof(float)) &&
            rs.bitmask_d.alloc(r, S * ((kVocabSize + 31) / 32) * sizeof(int32_t)) &&
            rs.argmax_id_d.alloc(r, S * sizeof(int32_t)) &&
            rs.argmax_val_d.alloc(r, S * sizeof(float));

        if (!ok) return "workspace cudaMalloc failed";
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

        // 2. Execute page copies if scheduled (across ranks over NVLink P2P: both comp and idx pools!)
        bool did_copies = false;
        for (int dr = 0; dr < W && dr < static_cast<int>(in.batches.size()); ++dr) {
            for (const auto& cp : in.batches[dr].copies) {
                const int sr = cp.src_rank;
                if (sr < 0 || sr >= W || dr < 0 || dr >= W) continue;
                cudaSetDevice(dr);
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
                did_copies = true;
            }
        }
        if (did_copies) {
            for (int r = 0; r < W; ++r) {
                cudaSetDevice(r);
                cudaStreamSynchronize(ranks[r]->stream);
            }
        }

        // 3. Determine symmetric padded row count R across all 4 ranks (for lockstep NVLink TP4 MoE)
        int32_t max_r_rows = 1;
        for (int r = 0; r < W && r < static_cast<int>(in.batches.size()); ++r) {
            max_r_rows = std::max<int32_t>(max_r_rows, static_cast<int32_t>(in.batches[r].n_rows));
        }
        const int32_t R_pad = std::min<int32_t>(cfg.max_rows_per_rank, ((max_r_rows + 7) / 8) * 8);

        // Build per-rank NVLink peer pointer arrays
        void* ag_x_ptrs[FPR_COMM_W] = {};
        void* ag_rt_ptrs[FPR_COMM_W] = {};
        uint32_t* ag_fl_ptrs[FPR_COMM_W] = {};
        void* rs_recv_ptrs[FPR_COMM_W] = {};
        uint32_t* rs_fl_ptrs[FPR_COMM_W] = {};
        for (int r = 0; r < W; ++r) {
            ag_x_ptrs[r] = ranks[r]->ag_x.ptr;
            ag_rt_ptrs[r] = ranks[r]->ag_route.ptr;
            ag_fl_ptrs[r] = static_cast<uint32_t*>(ranks[r]->ag_flag.ptr);
            rs_recv_ptrs[r] = ranks[r]->rs_recv.ptr;
            rs_fl_ptrs[r] = static_cast<uint32_t*>(ranks[r]->rs_flag.ptr);
        }

        // 4. Launch 4 parallel GPU worker threads for the 40-layer forward pass + TP4 LM Head
        std::vector<int> rank_rc(W, FPR_OK);
        std::vector<std::vector<int32_t>> local_argmax_ids(W);
        std::vector<std::vector<float>> local_argmax_vals(W);

        // Gather total sample requests across all 4 ranks so TP4 LM Head evaluates all of them
        struct SampleItem { int owner_rank; int row_in_owner; fpr::Rid rid; };
        std::vector<SampleItem> all_samples;
        for (int r = 0; r < W && r < static_cast<int>(in.batches.size()); ++r) {
            const auto& b = in.batches[r];
            for (int32_t row : b.sample_rows) {
                fpr::Rid rid;
                for (const auto& se : b.seqs) {
                    if (row >= se.row0 && row < se.row0 + se.n_rows) { rid = se.rid; break; }
                }
                if (!rid.empty()) all_samples.push_back({r, static_cast<int>(row), rid});
            }
        }
        const int32_t n_total_samples = static_cast<int32_t>(all_samples.size());

        std::vector<std::thread> workers;
        for (int r = 0; r < W; ++r) {
            workers.emplace_back([&, r]() {
                rank_rc[r] = run_rank_forward(r, R_pad, in,
                                              ag_x_ptrs, ag_rt_ptrs, ag_fl_ptrs,
                                              rs_recv_ptrs, rs_fl_ptrs);
            });
        }
        for (auto& th : workers) th.join();
        for (int r = 0; r < W; ++r) {
            if (rank_rc[r] != FPR_OK) {
                std::fprintf(stderr, "[FprEnginePure] step %lld rank %d failed rc=%d\n",
                             (long long)in.step, r, rank_rc[r]);
                return fpr::Status::INTERNAL;
            }
        }

        // 5. TP4 LM Head + Optional Bitmask + Distributed Sampling (greedy argmax OR exact Philox4x32-10 temp/top-p/top-k)
        if (n_total_samples > 0) {
            // Check if any sample row has grammar bitmask or stochastic temperature > 0
            std::unordered_map<fpr::Rid, const fpr::GrammarRows*> gram_by_rid;
            for (const auto& gr : in.grammar) gram_by_rid[gr.rid] = &gr;

            bool any_stochastic = false;
            for (int s = 0; s < n_total_samples; ++s) {
                auto it = reqs.find(all_samples[s].rid);
                if (it != reqs.end() && it->second.sampling.temperature > 1e-6f) any_stochastic = true;
            }

            // Stage each sample row's final hidden state h[5120] onto all 4 ranks for TP4 vocab matmul
            for (int r = 0; r < W; ++r) {
                cudaSetDevice(r);
                for (int s = 0; s < n_total_samples; ++s) {
                    const auto& item = all_samples[s];
                    const void* src_h = static_cast<const uint8_t*>(ranks[item.owner_rank]->x_buf.ptr) +
                                        static_cast<size_t>(item.row_in_owner) * kHidden * 2;
                    void* dst_h = static_cast<uint8_t*>(ranks[r]->h_sample.ptr) +
                                  static_cast<size_t>(s) * kHidden * 2;
                    cudaMemcpyAsync(dst_h, src_h, kHidden * 2, cudaMemcpyDeviceToDevice, ranks[r]->stream);
                }
                // TP4 LM Head: logits_f32 [n_total_samples, 32320] = h_sample @ head_r{r}^T
                ranks[r]->lt.gemm_bf16_tn_f32out(
                    ranks[r]->stream,
                    n_total_samples, kVocabShard, kHidden,
                    ranks[r]->h_sample.ptr, kHidden,
                    ranks[r]->head.ptr, kHidden,
                    static_cast<float*>(ranks[r]->logits_f32.ptr), kVocabShard);

                // Apply xgrammar bitmask slice [r * 32320 .. (r+1) * 32320) if present
                if (!gram_by_rid.empty()) {
                    const int32_t shard_words = (kVocabShard + 31) / 32;  // 1010 words
                    for (int s = 0; s < n_total_samples; ++s) {
                        auto git = gram_by_rid.find(all_samples[s].rid);
                        if (git == gram_by_rid.end() || git->second->rows.empty()) continue;
                        const auto* gr = git->second;
                        if (gr->words >= (r + 1) * shard_words) {
                            int32_t* bm_dst = static_cast<int32_t*>(ranks[r]->bitmask_d.ptr) +
                                              static_cast<size_t>(s) * shard_words;
                            cudaMemcpyAsync(bm_dst, gr->rows.data() + r * shard_words,
                                            shard_words * sizeof(int32_t), cudaMemcpyHostToDevice, ranks[r]->stream);
                            launch_apply_bitmask_f32(
                                ranks[r]->stream,
                                static_cast<float*>(ranks[r]->logits_f32.ptr) + static_cast<size_t>(s) * kVocabShard,
                                bm_dst, 1, kVocabShard, shard_words);
                        }
                    }
                }

                // Local argmax + value over this rank's 32,320 vocab shard
                launch_argmax_val_f32(
                    ranks[r]->stream,
                    static_cast<const float*>(ranks[r]->logits_f32.ptr),
                    static_cast<int32_t*>(ranks[r]->argmax_id_d.ptr),
                    static_cast<float*>(ranks[r]->argmax_val_d.ptr),
                    n_total_samples, kVocabShard, r * kVocabShard);

                local_argmax_ids[r].resize(n_total_samples);
                local_argmax_vals[r].resize(n_total_samples);
                cudaMemcpyAsync(local_argmax_ids[r].data(), ranks[r]->argmax_id_d.ptr,
                                n_total_samples * sizeof(int32_t), cudaMemcpyDeviceToHost, ranks[r]->stream);
                cudaMemcpyAsync(local_argmax_vals[r].data(), ranks[r]->argmax_val_d.ptr,
                                n_total_samples * sizeof(float), cudaMemcpyDeviceToHost, ranks[r]->stream);
            }
            for (int r = 0; r < W; ++r) {
                cudaSetDevice(r);
                cudaStreamSynchronize(ranks[r]->stream);
            }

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
                        if (local_argmax_vals[r][s] > best_v ||
                            (local_argmax_vals[r][s] == best_v && local_argmax_ids[r][s] < chosen_id)) {
                            best_v = local_argmax_vals[r][s];
                            chosen_id = local_argmax_ids[r][s];
                        }
                    }
                } else {
                    // Copy this row's 4 FP32 shards [32320 each] -> full_logits[129280] and draw with Philox4x32-10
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
                        chosen_id = local_argmax_ids[0][s];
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
                        uint64_t seed = (rit != reqs.end() && rit->second.sampling.seed >= 0)
                                            ? static_cast<uint64_t>(rit->second.sampling.seed)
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

        return fpr::Status::OK;
    }

    int run_rank_forward(int r, int32_t R_pad, const fpr::StepInput& in,
                         void* ag_x_ptrs[FPR_COMM_W],
                         void* ag_rt_ptrs[FPR_COMM_W],
                         uint32_t* ag_fl_ptrs[FPR_COMM_W],
                         void* rs_recv_ptrs[FPR_COMM_W],
                         uint32_t* rs_fl_ptrs[FPR_COMM_W]) {
        cudaSetDevice(r);
        RankState& rs = *ranks[r];
        cudaStream_t st = rs.stream;
        FprCall call{st, r, r};
        const int W = cfg.world_size;
        const int32_t WR = W * R_pad;

        // 1. Upload token_ids, positions, valid mask, sequence tables, paged/window slot mappings
        std::vector<int32_t> toks(R_pad, 0);
        std::vector<int64_t> pos(R_pad, 0);
        std::vector<uint8_t> valid(R_pad, 0);
        std::vector<int32_t> seq_of_row(R_pad, -1);
        std::vector<int64_t> comp_slot_cr1(R_pad, -1);
        std::vector<int64_t> comp_slot_cr2(R_pad, -1);
        std::vector<int64_t> ring_slots(R_pad, -1);
        std::vector<int32_t> comp_len_cr1(R_pad, 0);
        std::vector<int32_t> comp_len_cr2(R_pad, 0);
        std::vector<int64_t> wslots(R_pad, -1);
        std::vector<int32_t> win_idx(static_cast<size_t>(R_pad) * 128, -1);
        std::vector<int32_t> win_len(R_pad, 1);
        std::vector<int32_t> qsl;
        std::vector<int32_t> img_route_rows;
        int32_t n_real = 0;
        int32_t S_cur = 0;
        int32_t max_bt_cols = 1;
        int32_t max_comp_len_cr1 = 0;
        int32_t max_comp_len_cr2 = 0;

        if (r < static_cast<int>(in.batches.size())) {
            const auto& b = in.batches[r];
            n_real = std::min<int32_t>(R_pad, static_cast<int32_t>(b.n_rows));
            S_cur = static_cast<int32_t>(b.seqs.size());
            if (r < static_cast<int>(in.row_tokens.size())) {
                for (int i = 0; i < n_real && i < static_cast<int>(in.row_tokens[r].size()); ++i) {
                    int32_t t = in.row_tokens[r][i];
                    toks[i] = (t >= 0 && t < vocab) ? t : 0;
                    if (t >= kImageRouteLo && t <= kImageRouteHi) img_route_rows.push_back(i);
                }
            }
            for (int i = 0; i < n_real; ++i) {
                valid[i] = 1;
                if (i < static_cast<int>(b.positions.size())) pos[i] = b.positions[i];
                if (i < static_cast<int>(b.paged_slot.size()) && b.paged_slot[i] >= 0) {
                    const int64_t ps = b.paged_slot[i];
                    comp_slot_cr1[i] = ps;
                    comp_slot_cr2[i] = (ps / kPageTokens) * (kPageTokens / 2) + (ps % kPageTokens) / 2;
                }
                if (i < static_cast<int>(b.window_slot.size())) wslots[i] = b.window_slot[i];
                comp_len_cr1[i] = static_cast<int32_t>(pos[i] + 1);
                comp_len_cr2[i] = static_cast<int32_t>((pos[i] + 1) / 2);
                max_comp_len_cr1 = std::max(max_comp_len_cr1, comp_len_cr1[i]);
                max_comp_len_cr2 = std::max(max_comp_len_cr2, comp_len_cr2[i]);
            }
            qsl.resize(S_cur + 1, n_real);
            for (int32_t s = 0; s < S_cur; ++s) {
                const auto& se = b.seqs[s];
                qsl[s] = se.row0;
                if (se.block_table) {
                    max_bt_cols = std::max<int32_t>(max_bt_cols, static_cast<int32_t>(se.block_table->size()));
                }
                auto rit = reqs.find(se.rid);
                const int32_t rslot = (rit != reqs.end()) ? rit->second.ring_slot : -1;
                for (int32_t k = 0; k < se.n_rows; ++k) {
                    const int32_t row = se.row0 + k;
                    if (row < 0 || row >= R_pad) continue;
                    seq_of_row[row] = s;
                    const int64_t p = pos[row];
                    if (rslot >= 0) ring_slots[row] = static_cast<int64_t>(rslot) * 8 + (p % 8);
                    // Sliding-window KV indices [max(0, p - 127) .. p] (32-token window pages, all 40 layers)
                    const int64_t w_lo = std::max<int64_t>(0, p - 127);
                    const int32_t w_cnt = static_cast<int32_t>(p - w_lo + 1);
                    win_len[row] = w_cnt;
                    int32_t* wdst = win_idx.data() + static_cast<size_t>(row) * 128;
                    for (int32_t j = 0; j < w_cnt; ++j) {
                        const int64_t kv_pos = w_lo + j;
                        const int64_t blk = kv_pos / kWinPageTokens;
                        const int64_t off = kv_pos % kWinPageTokens;
                        int32_t phys = -1;
                        if (se.window_table) {
                            const int64_t pg = se.window_table->get(blk, -1);
                            if (pg >= 0) phys = static_cast<int32_t>(pg * kWinPageTokens + off);
                        }
                        wdst[j] = phys;
                    }
                }
            }
            if (S_cur > 0) {
                const int32_t ld_bt = std::min(kMaxBtCols, max_bt_cols);
                std::vector<int32_t> bt_host(static_cast<size_t>(S_cur) * ld_bt, 0);
                for (int32_t s = 0; s < S_cur; ++s) {
                    const auto& se = b.seqs[s];
                    if (!se.block_table) continue;
                    const size_t nb = std::min<size_t>(se.block_table->size(), static_cast<size_t>(ld_bt));
                    for (size_t j = 0; j < nb; ++j) bt_host[static_cast<size_t>(s) * ld_bt + j] = (*se.block_table)[j];
                }
                cudaMemcpyAsync(rs.bt_d.ptr, bt_host.data(), bt_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                // If any row needs long-context sparse indexer (>512), also upload per-row block table
                if (max_comp_len_cr1 > 512 || max_comp_len_cr2 > 512) {
                    std::vector<int32_t> bt_row_host(static_cast<size_t>(n_real) * ld_bt, 0);
                    for (int32_t i = 0; i < n_real; ++i) {
                        int32_t s = seq_of_row[i];
                        if (s >= 0 && s < S_cur) {
                            std::memcpy(bt_row_host.data() + static_cast<size_t>(i) * ld_bt,
                                        bt_host.data() + static_cast<size_t>(s) * ld_bt,
                                        static_cast<size_t>(ld_bt) * sizeof(int32_t));
                        }
                    }
                    cudaMemcpyAsync(rs.bt_row_d.ptr, bt_row_host.data(),
                                    bt_row_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                }
            }
        }
        const int32_t ld_bt = std::min(kMaxBtCols, max_bt_cols);
        cudaMemcpyAsync(rs.token_ids_d.ptr, toks.data(), R_pad * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.pos_d.ptr, pos.data(), R_pad * sizeof(int64_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.valid_d.ptr, valid.data(), R_pad * sizeof(uint8_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.seq_of_row_d.ptr, seq_of_row.data(), R_pad * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        if (!qsl.empty()) {
            cudaMemcpyAsync(rs.qsl_d.ptr, qsl.data(), qsl.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        }
        cudaMemcpyAsync(rs.comp_slot_cr1_d.ptr, comp_slot_cr1.data(), R_pad * sizeof(int64_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.comp_slot_cr2_d.ptr, comp_slot_cr2.data(), R_pad * sizeof(int64_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.ring_slot_d.ptr, ring_slots.data(), R_pad * sizeof(int64_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.comp_len_cr1_d.ptr, comp_len_cr1.data(), R_pad * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.comp_len_cr2_d.ptr, comp_len_cr2.data(), R_pad * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.win_slot_map_d.ptr, wslots.data(), R_pad * sizeof(int64_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.win_indices_d.ptr, win_idx.data(), win_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rs.win_len_d.ptr, win_len.data(), win_len.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);

        // Prepare Engram hash & /dev/shm gather ahead of layers 1 & 14
        if (cfg.enable_engram && eg_tables[0] && eg_tables[1] && r < static_cast<int>(in.batches.size())) {
            const auto& b = in.batches[r];
            std::vector<int32_t> meta(2 + std::max(1, S_cur) * 7, -1);
            meta[0] = S_cur;
            meta[1] = n_real;
            int32_t* m_row0 = meta.data() + 2;
            int32_t* m_nrows = m_row0 + S_cur;
            int32_t* m_start = m_nrows + S_cur;
            int32_t* m_slot = m_start + S_cur;
            int32_t* m_look = m_slot + S_cur;  // [S_cur, 3]
            std::unordered_map<fpr::Rid, const std::vector<int32_t>*> prev_by_rid;
            for (const auto& pt : in.prev_tokens) prev_by_rid[pt.first] = &pt.second;
            for (int32_t s = 0; s < S_cur; ++s) {
                const auto& se = b.seqs[s];
                m_row0[s] = se.row0;
                m_nrows[s] = se.n_rows;
                m_start[s] = static_cast<int32_t>(se.start);
                auto rit = reqs.find(se.rid);
                m_slot[s] = (rit != reqs.end()) ? rit->second.ring_slot : -1;
                // Exact match to engine.py:5328-5333: s_look[s][col] = token at (start - 1 - col)
                auto pit = prev_by_rid.find(se.rid);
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
            cudaMemcpyAsync(rs.eg_meta_d.ptr, meta.data(), meta.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st);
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
            ha.T = R_pad;
            ha.out = static_cast<int32_t*>(rs.eg_hash_out.ptr);
            ha.keep = static_cast<uint8_t*>(rs.eg_keep.ptr);
            ha.err = static_cast<int32_t*>(rs.eg_err.ptr);
            kernels.engram_hash(&ha);
        }

        // 2. Embed lookup + replicate into mHC 4-stream tensor rs_a[R_pad, 4, 5120]
        launch_embed_lookup_bf16(st, static_cast<const int32_t*>(rs.token_ids_d.ptr),
                                 rs.embed.ptr, rs.rs_a.ptr, R_pad, kHidden, kHcMult, vocab);

        // Scatter any VisionTower embeddings for multimodal rows on this rank
        if (r < static_cast<int>(in.batches.size()) && vision) {
            const auto& b = in.batches[r];
            for (const auto& se : b.seqs) {
                auto it = reqs.find(se.rid);
                if (it == reqs.end() || it->second.images.empty()) continue;
                const int32_t row0 = se.row0;
                const int32_t nrows = se.n_rows;
                for (const auto& img : it->second.images) {
                    std::lock_guard<std::mutex> lk(vision_mu);
                    auto vit = vision_cache.find(img.mm_hash);
                    if (vit == vision_cache.end()) continue;
                    for (int32_t k = 0; k < nrows; ++k) {
                        const int32_t row = row0 + k;
                        if (row >= R_pad) break;
                        const int64_t p = pos[row];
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

        // Initialize layer-0 mHC state (y=0, post=0, comb=I, lag0=[1,0,0,0])
        cudaMemsetAsync(rs.y_buf.ptr, 0, static_cast<size_t>(R_pad) * kHidden * 2, st);
        launch_mhc_init_mix(st, static_cast<float*>(rs.post_a.ptr),
                            static_cast<float*>(rs.comb_a.ptr),
                            static_cast<float*>(rs.pre_a.ptr), R_pad);

        void* cur_rs = rs.rs_a.ptr;
        void* nxt_rs = rs.rs_b.ptr;
        float* cur_post = static_cast<float*>(rs.post_a.ptr);
        float* nxt_post = static_cast<float*>(rs.post_b.ptr);
        float* cur_comb = static_cast<float*>(rs.comb_a.ptr);
        float* nxt_comb = static_cast<float*>(rs.comb_b.ptr);
        float* cur_pre = static_cast<float*>(rs.pre_a.ptr);
        float* nxt_pre = static_cast<float*>(rs.pre_b.ptr);

        auto fail_op = [&](int L, const char* op, int rc) -> int {
            cudaError_t ce = cudaGetLastError();
            std::fprintf(stderr, "[FprEnginePure] FAIL rank=%d L=%d R_pad=%d n_real=%d op=%s rc=%d cuda=%d(%s)\n",
                         r, L, R_pad, n_real, op, rc, (int)ce, cudaGetErrorString(ce));
            return FPR_E_CUDA;
        };
        auto run_mhc_boundary_ex = [&](int L_dbg, const void* in_y, const void* in_rs,
                                       float* in_post, float* in_comb,
                                       float* in_lag,
                                       const DevBuf& fnf, const DevBuf& sc, const DevBuf& bs, const DevBuf& nw,
                                       int32_t* ptok_out, void* out_rs) -> int {
            if (R_pad <= 512) {
                FprMhcfFrowArgs fr{call, in_y, in_rs, in_post, in_comb, in_lag,
                                   static_cast<const float*>(nw.ptr), kRmsEps, out_rs, rs.x_buf.ptr, ptok_out, R_pad};
                int rc = kernels.mhcf_frow(&fr);
                if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.frow", rc);
                FprMhcfFmixArgs fm{call, out_rs, static_cast<const float*>(fnf.ptr),
                                   static_cast<float*>(rs.mhc_scratch.ptr), R_pad, 0};
                rc = kernels.mhcf_fmix(&fm);
                if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fmix", rc);
                FprMhcfFbMixArgs fbm{call, static_cast<float*>(rs.mhc_scratch.ptr),
                                     static_cast<const float*>(sc.ptr), static_cast<const float*>(bs.ptr),
                                     kRmsEps, kHcEps, kHcSinkhornIters, nxt_pre, nxt_post, nxt_comb, R_pad};
                rc = kernels.mhcf_fb_mix(&fbm);
                if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fb_mix", rc);
            } else {
                // Chunked path for R_pad > 512 (128-row chunks matching engine.py:2740)
                constexpr int32_t kChunk = 128;
                for (int32_t c0 = 0; c0 < R_pad; c0 += kChunk) {
                    const int32_t cr = std::min(kChunk, R_pad - c0);
                    float* part = static_cast<float*>(rs.mhc_scratch.ptr) + static_cast<size_t>(c0) * 4000;
                    const void* y_c = static_cast<const uint8_t*>(in_y) + static_cast<size_t>(c0) * kHidden * 2;
                    const void* r_c = static_cast<const uint8_t*>(in_rs) + static_cast<size_t>(c0) * kHcMult * kHidden * 2;
                    void* xn_c = static_cast<uint8_t*>(out_rs) + static_cast<size_t>(c0) * kHcMult * kHidden * 2;
                    void* x_c = static_cast<uint8_t*>(rs.x_buf.ptr) + static_cast<size_t>(c0) * kHidden * 2;
                    int32_t* pt_c = ptok_out ? (ptok_out + c0) : nullptr;
                    FprMhcfFaArgs fa{call, y_c, r_c, in_post + c0 * 4, in_comb + c0 * 16, in_lag + c0 * 4,
                                     static_cast<const float*>(fnf.ptr), xn_c, part, cr, 0};
                    int rc = kernels.mhcf_fa(&fa);
                    if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fa", rc);
                    FprMhcfFbOutArgs fbo{call, part, static_cast<const float*>(nw.ptr), kRmsEps, x_c, pt_c, cr};
                    rc = kernels.mhcf_fb_out(&fbo);
                    if (rc != FPR_OK) return fail_op(L_dbg, "mhcf.fb_out", rc);
                    FprMhcfFbMixArgs fbm{call, part, static_cast<const float*>(sc.ptr), static_cast<const float*>(bs.ptr),
                                         kRmsEps, kHcEps, kHcSinkhornIters,
                                         nxt_pre + c0 * 4, nxt_post + c0 * 4, nxt_comb + c0 * 16, cr};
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

        // 3. 40 Transformer Layers
        for (int L = 0; L < kNumLayers; ++L) {
            const LayerWeights& lw = rs.layers[L];

            // A. Engram Injection BEFORE Pre-Attention mHC on L == 1 (li=0) and L == 14 (li=1)
            // Exact match to engine.py:2905-2912: MODE 1 fused hc_post + injection -> identity-mode mHC boundary!
            if (cfg.enable_engram && is_engram_layer(L) && eg_tables[engram_lidx(L)]) {
                const int li = engram_lidx(L);
                FprEngramGatherArgs ga{};
                ga.c = call;
                ga.hash = static_cast<const int32_t*>(rs.eg_hash_out.ptr);
                ga.T = R_pad;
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
                if (kernels.engram_gather(&ga) != FPR_OK) return fail_op(L, "L_line_1768", -1);

                // w8a16.gemm takes <= 128 rows per call (mixed_cxx_engram.py:159)
                for (int32_t r0 = 0; r0 < R_pad; r0 += 128) {
                    const int32_t rc = std::min(128, R_pad - r0);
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
                    wg.rows_per_group = 0;
                    wg.kx_per_group = 0;
                    wg.splits = 1;
                    if (kernels.w8a16_gemm(&wg) != FPR_OK) return fail_op(L, "L_line_1788", -1);
                }

                // MODE 1 (x_in == nullptr): nxt_rs = hc_post(y_buf, cur_rs, cur_post, cur_comb) + engram_inject
                FprEngramInjectArgs ia{};
                ia.c = call;
                ia.T = R_pad;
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
                if (kernels.engram_inject(&ia) != FPR_OK) return fail_op(L, "L_line_1808", -1);

                // Identity-mode Pre-Attention mHC boundary on (zero_y, nxt_rs, zero_post, eye_comb, lag=cur_pre)
                if (run_mhc_boundary_ex(L, rs.zero_y.ptr, nxt_rs,
                                        static_cast<float*>(rs.zero_post.ptr),
                                        static_cast<float*>(rs.eye_comb.ptr),
                                        cur_pre, lw.fa_fnf, lw.sa, lw.ba, lw.na, nullptr, cur_rs) != FPR_OK) {
                    return fail_op(L, "L_line_1815", -1);
                }
            } else {
                // Standard Pre-Attention mHC boundary
                if (run_mhc_boundary_ex(L, rs.y_buf.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                                        lw.fa_fnf, lw.sa, lw.ba, lw.na, nullptr, nxt_rs) != FPR_OK) {
                    return fail_op(L, "L_line_1821", -1);
                }
            }

            // B. MLA Attention
            // Exact RoPE table per compress ratio: ratio 0 -> cos_sin_c0 (theta=10000), 1 -> c1, 2 -> c2
            const int ratio = kCompressRatio[L];
            const float* cs_ptr = (ratio == 0) ? static_cast<const float*>(rs.cos_sin_c0.ptr)
                                : (ratio == 2) ? static_cast<const float*>(rs.cos_sin_c2.ptr)
                                               : static_cast<const float*>(rs.cos_sin_c1.ptr);

            // qkv_a[R_pad, 1792] = x_buf[R_pad, 5120] @ wqkv_a[1792, 5120]^T
            if (!rs.lt.gemm_bf16_tn(st, R_pad, kQLora + kKvLora, kHidden,
                                    rs.x_buf.ptr, kHidden, lw.wqkv_a.ptr, kHidden,
                                    rs.qkv_a.ptr, kQLora + kKvLora)) {
                return fail_op(L, "L_line_1836", -1);
            }
            // Fused RMSNorm(q_a) + RMSNorm(kv_a) + RoPE(kv_a[:, 448:512])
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
                a.rows = R_pad;
                a.eps = kRmsEps;
                a.pos = static_cast<const int64_t*>(rs.pos_d.ptr);
                a.cos_sin = cs_ptr;
                if (kernels.attn_norm_rope2(&a) != FPR_OK) return fail_op(L, "L_line_1858", -1);
            }

            // B2. Compressor (KV-source layers 2, 8, 14, 20) + DSA Sparse Indexer (layers 2, 8, 14, 20, 24, 28, 32, 36)
            const int kv_pool = kv_pool_of_layer(L);
            if (is_kv_source_layer(L) && n_real > 0) {
                const int32_t rpp = kPageTokens / ratio;
                const int64_t cstride = comp_page_bytes_of_pool(kv_pool);
                const int64_t istride = idx_page_bytes_of_pool(kv_pool);
                const int64_t* cslot_d = (ratio == 2) ? static_cast<const int64_t*>(rs.comp_slot_cr2_d.ptr)
                                                      : static_cast<const int64_t*>(rs.comp_slot_cr1_d.ptr);
                const int64_t* sslot_d = (ratio == 2) ? static_cast<const int64_t*>(rs.ring_slot_d.ptr)
                                                      : static_cast<const int64_t*>(rs.comp_slot_cr1_d.ptr);
                float* ring_d = (ratio == 2) ? static_cast<float*>(rs.comp_rings[kv_pool].ptr) : nullptr;

                // 1. kv_score_f32 [n_real, 512 * ratio] = x_buf @ comp_w^T
                if (!rs.lt.gemm_bf16_tn_f32out(st, n_real, 512 * ratio, kHidden,
                                               rs.x_buf.ptr, kHidden, lw.comp_w.ptr, kHidden,
                                               static_cast<float*>(rs.comp_score_f32.ptr), 512 * ratio)) {
                    return fail_op(L, "L_line_1877", -1);
                }
                // 2. fused_save_compress_norm -> comp_latent [n_real, 512] bf16
                if (launch_compress_norm(st, static_cast<const float*>(rs.comp_score_f32.ptr),
                                         static_cast<const int64_t*>(rs.pos_d.ptr),
                                         ring_d, sslot_d,
                                         static_cast<const int32_t*>(rs.qsl_d.ptr),
                                         static_cast<const int32_t*>(rs.seq_of_row_d.ptr),
                                         lw.comp_norm.ptr, rs.comp_latent.ptr,
                                         n_real, S_cur, 8, ratio, kRmsEps) != cudaSuccess) {
                    return fail_op(L, "L_line_1887", -1);
                }
                // 3. rope_quant_insert_v4 -> comp_pools[kv_pool] (584-B V4 record)
                if (launch_rope_quant_insert_v4(st, rs.comp_latent.ptr,
                                                static_cast<const int64_t*>(rs.pos_d.ptr),
                                                cs_ptr,
                                                static_cast<uint8_t*>(rs.comp_pools[kv_pool].ptr),
                                                cslot_d, n_real, cstride, rpp, ratio) != cudaSuccess) {
                    return fail_op(L, "L_line_1895", -1);
                }
                // 4. k_pre [n_real, 128] = comp_latent @ idx_wk^T -> indexer_k_norm_rope_store -> idx_pools[kv_pool]
                if (!rs.lt.gemm_bf16_tn(st, n_real, 128, 512,
                                        rs.comp_latent.ptr, 512, lw.idx_wk.ptr, 512,
                                        rs.idx_k_pre.ptr, 128)) {
                    return fail_op(L, "L_line_1901", -1);
                }
                if (launch_indexer_k_norm_rope_store(st, rs.idx_k_pre.ptr,
                                                     static_cast<const int64_t*>(rs.pos_d.ptr),
                                                     cs_ptr, lw.idx_k_norm.ptr,
                                                     static_cast<uint8_t*>(rs.idx_pools[kv_pool].ptr),
                                                     cslot_d, n_real, istride, rpp, ratio, kRmsEps) != cudaSuccess) {
                    return fail_op(L, "L_line_1908", -1);
                }
            }

            if (is_index_layer(L)) {
                const int32_t rpp = kPageTokens / ratio;
                const int32_t max_clen = (ratio == 2) ? max_comp_len_cr2 : max_comp_len_cr1;
                const int32_t* clen_d = (ratio == 2) ? static_cast<const int32_t*>(rs.comp_len_cr2_d.ptr)
                                                     : static_cast<const int32_t*>(rs.comp_len_cr1_d.ptr);
                if (max_clen <= 512) {
                    // Exact fast path: all compressed tokens [0 .. comp_len) fit inside top-512
                    if (launch_local_to_global_topk(st, nullptr,
                                                    static_cast<const int32_t*>(rs.bt_d.ptr), ld_bt,
                                                    static_cast<const int32_t*>(rs.seq_of_row_d.ptr),
                                                    clen_d,
                                                    static_cast<int32_t*>(rs.fmla_indices.ptr),
                                                    static_cast<int32_t*>(rs.fmla_topk_len.ptr),
                                                    R_pad, 512, rpp) != cudaSuccess) {
                        return fail_op(L, "L_line_1926", -1);
                    }
                } else {
                    // Long-context (>512) exact DSA sparse indexer using M3 libfpr_k_idx2f_fcand8 + idx2f_topk
                    if (!rs.lt.gemm_bf16_tn(st, n_real, 32, kHidden,
                                            rs.x_buf.ptr, kHidden, lw.idx_wp.ptr, kHidden,
                                            rs.idx_w_bf16.ptr, 32) ||
                        !rs.lt.gemm_bf16_tn(st, n_real, 4096, kQLora,
                                            rs.q_normed.ptr, kQLora, lw.idx_wq_b.ptr, kQLora,
                                            rs.idx_q_bf16.ptr, 4096)) {
                        return fail_op(L, "L_line_1936", -1);
                    }
                    const float sm_s = 1.0f / std::sqrt(128.0f);
                    const float hd_s = 1.0f / std::sqrt(32.0f);
                    if (launch_indexer_q_rope_quant(st, static_cast<const int64_t*>(rs.pos_d.ptr),
                                                    rs.idx_q_bf16.ptr, cs_ptr, rs.idx_w_bf16.ptr,
                                                    rs.idx_q_fp8.ptr, static_cast<float*>(rs.idx_w_out.ptr),
                                                    n_real, sm_s, hd_s) != cudaSuccess) {
                        return fail_op(L, "L_line_1944", -1);
                    }
                    const int64_t ld_out = ((max_clen + 7) / 8) * 8;
                    const int64_t nblocks = ld_out / 8;
                    const int64_t max_rows_chunk = std::max<int64_t>(
                        1, std::min<int64_t>(128, static_cast<int64_t>(rs.idx_logits_f32.bytes / (ld_out * sizeof(float)))));
                    const int64_t istride = idx_page_bytes_of_pool(kv_pool);
                    for (int32_t row0 = 0; row0 < n_real; row0 += static_cast<int32_t>(max_rows_chunk)) {
                        const int32_t rc = std::min<int32_t>(static_cast<int32_t>(max_rows_chunk), n_real - row0);
                        FprIdx2fFcand8LogitsDenseArgs da{};
                        da.call = call;
                        da.q = static_cast<const uint8_t*>(rs.idx_q_fp8.ptr) + static_cast<size_t>(row0) * 32 * 128;
                        da.b = rc;
                        da.next_n = 1;
                        da.kv = static_cast<const uint8_t*>(rs.idx_pools[kv_pool].ptr);
                        da.num_pages = kv_pages;
                        da.page_stride = istride;
                        da.page_tok = rpp;
                        da.weights = static_cast<const float*>(rs.idx_w_out.ptr) + static_cast<size_t>(row0) * 32;
                        da.ctx = clen_d + row0;
                        da.block_table = static_cast<const int32_t*>(rs.bt_row_d.ptr) + static_cast<size_t>(row0) * ld_bt;
                        da.ld_bt = ld_bt;
                        da.bt_cols = ld_bt;
                        da.out = static_cast<float*>(rs.idx_logits_f32.ptr);
                        da.ld_out = ld_out;
                        if (kernels.idx_f8_logits_dense(&da) != FPR_OK) return fail_op(L, "L_line_1969", -1);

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

                            FprIdx2fTopkTopkArgs tka{};
                            tka.call = call;
                            tka.logits = static_cast<const float*>(rs.idx_logits_f32.ptr);
                            tka.ld_logits = ld_out;
                            tka.lens = clen_d + row0;
                            tka.bmax = static_cast<const float*>(rs.idx_bmax_f32.ptr);
                            tka.ld_bmax = nblocks;
                            tka.nblocks = nblocks;
                            tka.out = static_cast<int32_t*>(rs.idx_local_topk.ptr) + static_cast<size_t>(row0) * 512;
                            tka.ld_out = 512;
                            tka.cblk = nullptr;
                            tka.ld_cblk = 0;
                            tka.k = 512;
                            tka.slow = static_cast<int32_t*>(rs.idx_slow_cnt.ptr);
                            tka.stop = 0;
                            tka.rows = rc;
                            if (kernels.idx_topk_topk(&tka) != FPR_OK) return fail_op(L, "idx_topk.topk", -1);
                        } else {
                            // Streaming exact radix top-512 for long contexts > 262,144 tokens (up to 655K+)
                            if (launch_radix_topk_512_long(st, static_cast<const float*>(rs.idx_logits_f32.ptr),
                                                           ld_out, clen_d + row0,
                                                           static_cast<int32_t*>(rs.idx_local_topk.ptr) + static_cast<size_t>(row0) * 512,
                                                           rc) != cudaSuccess) {
                                return fail_op(L, "radix_topk_512_long", -1);
                            }
                        }
                    }
                    if (launch_local_to_global_topk(st, static_cast<const int32_t*>(rs.idx_local_topk.ptr),
                                                    static_cast<const int32_t*>(rs.bt_d.ptr), ld_bt,
                                                    static_cast<const int32_t*>(rs.seq_of_row_d.ptr),
                                                    clen_d,
                                                    static_cast<int32_t*>(rs.fmla_indices.ptr),
                                                    static_cast<int32_t*>(rs.fmla_topk_len.ptr),
                                                    R_pad, 512, rpp) != cudaSuccess) {
                        return fail_op(L, "L_line_2007", -1);
                    }
                }
            }

            // q_buf[R_pad, 64*512] = q_normed[R_pad, 1280] @ wq_b[32768, 1280]^T
            if (!rs.lt.gemm_bf16_tn(st, R_pad, kNumHeads * kHeadDim, kQLora,
                                    rs.q_normed.ptr, kQLora, lw.wq_b.ptr, kQLora,
                                    rs.q_buf.ptr, kNumHeads * kHeadDim)) {
                return fail_op(L, "L_line_2016", -1);
            }
            // RoPE(q) + sliding-window KV cache insert into win_pools[L] (ALL 40 layers, block=32, shift=5, stride=19,008 B)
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
                a.shift = 5;  // log2(32) sliding-window page size
                a.t = R_pad;
                a.nh = kNumHeads;
                a.do_insert = 1;
                if (kernels.attn_rope_q_insert(&a) != FPR_OK) return fail_op(L, "L_line_2033", -1);
            }

            // FlashMLA Sparse Decode:
            //   Primary cache:  win_pools[L] (sliding window 128, block=32, stride=19,008 B) on ALL 40 layers
            //   Extra cache:    comp_pools[kv_pool] (compressed top-512) on layers 2..39!
            {
                const bool has_comp = (kv_pool >= 0);
                const int32_t n_parts = fpr_flashmla_sm90_num_sm_parts(132, 1, kNumHeads);
                FprFlashMlaSparseDecodeArgs fa{};
                fa.call = call;
                fa.b = R_pad;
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
                fa.compute_sched_meta = 1;
                fa.num_sm_parts = n_parts;
                fa.tile_scheduler_metadata = static_cast<int32_t*>(rs.fmla_sched_meta.ptr);
                fa.num_splits = static_cast<int32_t*>(rs.fmla_num_splits.ptr);
                fa.lse_accum = static_cast<float*>(rs.fmla_lse_accum.ptr);
                fa.o_accum = static_cast<float*>(rs.fmla_o_accum.ptr);
                if (kernels.fmla_sparse_decode(&fa) != FPR_OK) return fail_op(L, "L_line_2090", -1);
            }

            // Inverse RoPE on o[:, :, 448:512]
            {
                FprAttnDenseInvRopeArgs a{call, rs.o_buf.ptr, static_cast<const int64_t*>(rs.pos_d.ptr),
                                          cs_ptr, R_pad, kNumHeads};
                if (kernels.attn_inv_rope(&a) != FPR_OK) return fail_op(L, "L_line_2097", -1);
            }

            // Grouped Output Projection wo_a: NN batched GEMM (o[R_pad, 8, 4096] @ wo_aT[8, 4096, 1024] -> o_a[R_pad, 8, 1024])
            if (!rs.lt.gemm_bf16_nn_batched(
                    st, kOGroups, R_pad, kOLora, 4096,
                    rs.o_buf.ptr, 4096, kOGroups * 4096,
                    lw.wo_aT.ptr, 4096 * kOLora, kOLora,
                    rs.o_a_buf.ptr, kOLora, kOGroups * kOLora)) {
                return fail_op(L, "L_line_2106", -1);
            }
            // wo_b: y_buf[R_pad, 5120] = o_a_buf[R_pad, 8192] @ wo_b[5120, 8192]^T
            if (!rs.lt.gemm_bf16_tn(st, R_pad, kHidden, kOGroups * kOLora,
                                    rs.o_a_buf.ptr, kOGroups * kOLora, lw.wo_b.ptr, kOGroups * kOLora,
                                    rs.y_buf.ptr, kHidden)) {
                return fail_op(L, "L_line_2112", -1);
            }

            // C. Pre-FFN mHC boundary (produces ptok_d prescale exponents for MoE FP4 quantization!)
            if (run_mhc_boundary_ex(L, rs.y_buf.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                                    lw.ff_fnf, lw.sf, lw.bf, lw.nf,
                                    static_cast<int32_t*>(rs.ptok_d.ptr), nxt_rs) != FPR_OK) {
                return fail_op(L, "L_line_2119", -1);
            }

            // D. MoE Router (exact moe_raw.cu k_router_top with ptok_d + valid_d + multimodal bias_vl!)
            if (!rs.lt.gemm_bf16_tn_f32out(st, R_pad, kNumExperts, kHidden,
                                           rs.x_buf.ptr, kHidden, lw.gate_w.ptr, kHidden,
                                           static_cast<float*>(rs.gate_logits.ptr), kNumExperts)) {
                return fail_op(L, "L_line_2126", -1);
            }
            if (launch_router_top6(st, static_cast<const float*>(rs.gate_logits.ptr),
                                   static_cast<const float*>(lw.gate_b.ptr),
                                   static_cast<uint8_t*>(rs.route_row.ptr),
                                   R_pad, kRouteScale,
                                   static_cast<const int32_t*>(rs.ptok_d.ptr),
                                   static_cast<const uint8_t*>(rs.valid_d.ptr)) != cudaSuccess) {
                return fail_op(L, "L_line_2134", -1);
            }
            // Multimodal image tokens (129264..129268) route with bias_vl (exact match to engine.py:2842)
            if (!img_route_rows.empty() && lw.bias_vl.ptr) {
                if (launch_router_top6(st, static_cast<const float*>(rs.gate_logits.ptr),
                                       static_cast<const float*>(lw.bias_vl.ptr),
                                       static_cast<uint8_t*>(rs.route_row_vl.ptr),
                                       R_pad, kRouteScale,
                                       static_cast<const int32_t*>(rs.ptok_d.ptr),
                                       static_cast<const uint8_t*>(rs.valid_d.ptr)) != cudaSuccess) {
                    return fail_op(L, "L_line_2144", -1);
                }
                for (int32_t row : img_route_rows) {
                    cudaMemcpyAsync(static_cast<uint8_t*>(rs.route_row.ptr) + static_cast<size_t>(row) * 64,
                                    static_cast<const uint8_t*>(rs.route_row_vl.ptr) + static_cast<size_t>(row) * 64,
                                    64, cudaMemcpyDeviceToDevice, st);
                }
            }

            // NVLink All-Gather (x_buf + 64-byte route_row) across all 4 GPUs
            const int32_t ag_ncta = 8;
            {
                FprCommAgPush2Args ag{};
                ag.c = call;
                ag.src = rs.x_buf.ptr;
                ag.src2 = rs.route_row.ptr;
                ag.R = R_pad;
                ag.RB = kHidden * 2;
                ag.RB2 = 64;
                for (int j = 0; j < W; ++j) {
                    ag.bufs[j] = ag_x_ptrs[j];
                    ag.bufs2[j] = ag_rt_ptrs[j];
                    ag.flags[j] = ag_fl_ptrs[j];
                }
                ag.epoch = static_cast<uint32_t*>(rs.ag_epoch.ptr);
                ag.ncta = ag_ncta;
                if (kernels.comm_ag_push2(&ag) != FPR_OK) return fail_op(L, "L_line_2170", -1);

                FprCommWaitArgs wt{call, static_cast<const uint32_t*>(rs.ag_flag.ptr),
                                   static_cast<const uint32_t*>(rs.ag_epoch.ptr),
                                   static_cast<uint32_t>(W * ag_ncta)};
                if (kernels.comm_wait(&wt) != FPR_OK) return fail_op(L, "L_line_2175", -1);
            }

            // TP4 Shared Expert: sh_out[WR, 5120] = moe_v4.swiglu(ag_x @ sw13^T) @ sw2^T
            if (!rs.lt.gemm_bf16_tn(st, WR, 2 * kSharedInterLocal, kHidden,
                                    rs.ag_x.ptr, kHidden, lw.sw13.ptr, kHidden,
                                    rs.sh_gu.ptr, 2 * kSharedInterLocal)) {
                return fail_op(L, "L_line_2182", -1);
            }
            {
                MoeV4SwigluArgs swa{call, rs.sh_gu.ptr, rs.sh_h.ptr, WR, kSharedInterLocal};
                if (kernels.moe_v4_swiglu(&swa) != FPR_OK) return fail_op(L, "L_line_2186", -1);
            }
            if (!rs.lt.gemm_bf16_tn(st, WR, kHidden, kSharedInterLocal,
                                    rs.sh_h.ptr, kSharedInterLocal, lw.sw2.ptr, kSharedInterLocal,
                                    rs.sh_out.ptr, kHidden)) {
                return fail_op(L, "L_line_2191", -1);
            }

            // TP4 Routed FP4 MoE in <= 1024-token chunks (stays below route2r's one_max_t=1365 limit)
            {
                static const bool use_v4_moe = (std::getenv("FPR_PURE_MOE_V4") != nullptr &&
                                                std::getenv("FPR_PURE_MOE_V4")[0] == '1');
                constexpr int32_t kMoeChunk = 1024;
                for (int32_t t0 = 0; t0 < WR; t0 += kMoeChunk) {
                    const int32_t ct = std::min(kMoeChunk, WR - t0);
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

                    if (use_v4_moe) {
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

            // NVLink Reduce-Scatter back to each rank's [R_pad, 5120] -> rs.y_buf
            const int32_t rs_ncta = 8;
            {
                FprCommRsPushArgs rsp{};
                rsp.c = call;
                rsp.part = rs.moe_part.ptr;
                rsp.R = R_pad;
                rsp.H = kHidden;
                for (int j = 0; j < W; ++j) {
                    rsp.bufs[j] = rs_recv_ptrs[j];
                    rsp.flags[j] = rs_fl_ptrs[j];
                }
                rsp.epoch = static_cast<uint32_t*>(rs.rs_epoch.ptr);
                rsp.ncta = rs_ncta;
                if (kernels.comm_rs_push(&rsp) != FPR_OK) return fail_op(L, "L_line_2259", -1);

                FprCommRsSumArgs rss{};
                rss.c = call;
                rss.recv = rs.rs_recv.ptr;
                rss.R = R_pad;
                rss.H = kHidden;
                rss.flag = static_cast<const uint32_t*>(rs.rs_flag.ptr);
                rss.epoch = static_cast<const uint32_t*>(rs.rs_epoch.ptr);
                rss.signals = static_cast<uint32_t>(W * rs_ncta);
                rss.out = rs.y_buf.ptr;
                rss.ncta = 64;
                if (kernels.comm_rs_sum(&rss) != FPR_OK) return fail_op(L, "L_line_2271", -1);
            }
        }

        // 4. Final mHC fold + final RMSNorm (norm.weight) -> rs.x_buf[R_pad, 5120]
        if (R_pad <= 512) {
            FprMhcfFrowArgs fr{call, rs.y_buf.ptr, cur_rs, cur_post, cur_comb, cur_pre,
                               static_cast<const float*>(rs.norm_w.ptr), kRmsEps, nxt_rs, rs.x_buf.ptr, nullptr, R_pad};
            if (kernels.mhcf_frow(&fr) != FPR_OK) return fail_op(40, "final_frow", -1);
        } else {
            // Chunked mhc.k1a_x + mhc.k1b_out for R_pad > 512 (exact match to engine.py:3929)
            constexpr int32_t kChunk = 128;
            for (int32_t c0 = 0; c0 < R_pad; c0 += kChunk) {
                const int32_t cr = std::min(kChunk, R_pad - c0);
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
        cudaStreamSynchronize(st);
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
