#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fpr::pure {

constexpr int kEngramNL = 2;
constexpr int kEngramNG = 4;
constexpr int kEngramNC = 24;
constexpr int kEngramDim = 256;
constexpr int kEngramPackedStride = 272;

// Exact ABI-compatible copy of FprEngramHashParams from fpr/kernels/engram/engram_cabi.h.
struct EngramHashParams {
    int64_t mult[kEngramNL][kEngramNG] = {};
    int64_t prime[kEngramNL][kEngramNC] = {};
    int64_t off[kEngramNL][kEngramNC] = {};
    int32_t pad_id = 0;
    int32_t vocab = 0;
};

struct EngramLayout {
    std::vector<int> layer_ids;
    std::vector<int64_t> num_embeddings;
    int64_t primes[kEngramNL][kEngramNC] = {};
    int64_t offsets[kEngramNL][kEngramNC] = {};
    int64_t mult[kEngramNL][kEngramNG] = {};
    int64_t lo[kEngramNL][kEngramNC] = {};
    int64_t hi[kEngramNL][kEngramNC] = {};
    int compressed_vocab = 0;
    int pad_token_id = 0;

    // Parse DeepSeek-V4.1 `config.json` (zero external deps) and compute exact primes,
    // offsets, TP ownership ranges, and NumPy-PCG64 hash multipliers.
    static EngramLayout from_model_dir(const std::string& model_dir, int tp = 4);

    // Fill FprEngramHashParams directly for engram.cu (`engram.hash`).
    EngramHashParams to_hash_params(const std::vector<int32_t>& token_map) const;
};

// Pure C++20 `.npy` loader for int32 1D token_map.npy (zero NumPy/Python).
std::vector<int32_t> load_token_map_npy(const std::string& npy_path);

// Pure C++20 `/dev/shm/ds41h_engram_L{layer}_packed_*.bin` reader & CUDA host registrar.
// Uses flock(LOCK_SH) so production cleanup never unlinks the file while attached.
class EngramHostTable {
public:
    EngramHostTable() = default;
    ~EngramHostTable();

    EngramHostTable(const EngramHostTable&) = delete;
    EngramHostTable& operator=(const EngramHostTable&) = delete;

    // Open and validate packed shm table for `layer` (1 or 14) in `shm_dir` ("/dev/shm").
    // If `expected_rows > 0`, asserts exact row count match.
    // If `header_only` is true, maps only the 4 KiB header for offline CPU validation.
    static std::unique_ptr<EngramHostTable> open(int layer,
                                                 const std::string& shm_dir = "/dev/shm",
                                                 int64_t expected_rows = 0,
                                                 bool header_only = false);

    // Register full mmap into CUDA pinned/mapped space using parallel worker threads.
    // Returns registration time in seconds.
    double cuda_register(int num_threads = 8, size_t chunk_bytes = size_t(2) << 30);
    void cuda_unregister();

    const void* rec0_host() const { return base_ ? (base_ + w_off_) : nullptr; }
    void* rec0_device() const;
    int64_t num_rows() const { return rows_; }
    size_t file_size() const { return size_; }
    size_t w_offset() const { return w_off_; }
    const std::string& path() const { return path_; }
    const std::string& key() const { return key_; }

private:
    std::string path_;
    std::string key_;
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    size_t map_size_ = 0;
    size_t size_ = 0;
    size_t w_off_ = 0;
    int64_t rows_ = 0;
    std::vector<void*> reg_chunks_;
};

}  // namespace fpr::pure
