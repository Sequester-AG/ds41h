// engine_pure.h -- 100% Pure C++20 + CUDA 13 4-GPU DeepSeek-V4.1-Flash Engine.
// Implements fpr::IWorker directly for fpr_core_cxx.
// ZERO Python, ZERO libtorch, ZERO Triton, ZERO vLLM!
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../core/include/core.h"
#include "../core/include/geometry.h"
#include "../core/include/kv.h"
#include "../core/include/tables.h"
#include "mm_admitter.h"

namespace fpr::pure {

struct EnginePureConfig {
    std::string model_dir;            // HF safetensors + config.json + token_map.npy
    std::string wcache_dir;           // /data/claude-ds/r8_stage/wcache_official
    std::string kernel_dir;           // directory containing libfpr_k_*.so + libfpr_dg_pure.so + libfpr_flashmla_pure.so
    std::string dg_cache_dir;         // /data/claude-ds/r8_stage/cache/deepgemm/cache
    std::string engram_token_map;     // optional explicit path to token_map.npy
    std::string engram_shm_prefix = "/ds41h_engram_";
    int32_t world_size = 4;
    int32_t max_seqs = 256;
    int32_t max_rows_per_rank = 4096;
    int32_t spec_k = 0;               // 0 = direct decode (1 tok/step), 3 = DSpark speculative
    int64_t max_model_len = 655360;
    int64_t num_kv_pages_per_rank = 0; // 0 = auto-size from free VRAM
    int64_t num_win_pages_per_rank = 0;
    bool enable_engram = true;
    bool enable_vision = true;
    bool dry_run_cpu = false;         // CPU-only validation mode (no CUDA device calls)
};

// Complete 4-GPU DeepSeek-V4.1-Flash pure-C++ engine implementing fpr::IWorker.
class FprEnginePure final : public fpr::IWorker {
public:
    FprEnginePure(EnginePureConfig cfg, std::shared_ptr<MmImageStore> mm_store);
    ~FprEnginePure() override;

    FprEnginePure(const FprEnginePure&) = delete;
    FprEnginePure& operator=(const FprEnginePure&) = delete;

    // Load all C-ABI kernel tables, model weights (4-GPU parallel DMA), Engram /dev/shm tables,
    // VisionTower weights, DeepGEMM cubin cache, and allocate KV pools & workspaces.
    bool init(std::string* err);

    // Query initialized KV page counts so OwnedKVManager matches GPU allocation exactly.
    int64_t kv_pages_per_rank() const;
    int64_t win_pages_per_rank() const;
    int32_t vocab_size() const;

    // fpr::IWorker interface (called by fpr::Core loop thread)
    fpr::Status dispatch(const fpr::StepInput& in, fpr::StepHandle** h) override;
    fpr::Status wait(fpr::StepHandle* h, std::vector<fpr::StepResult>* out) override;

    // Standalone GPU parity & diagnostics hooks (for Milestone 5 idle-GPU verification)
    bool verify_loaded_weights(std::string* summary) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fpr::pure
