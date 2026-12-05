#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fpr::pure {

struct WCacheTensorEntry {
    std::string file;     // basename inside wcache root
    std::string key;      // wcache key (basename without .pt / .fprw)
    std::string name;     // dotted tensor path inside key
    uint64_t offset = 0;  // exact byte offset inside `file`
    uint64_t nbytes = 0;
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;
    std::string dtype;    // e.g. "bfloat16", "float32", "float8_e4m3fn", "int32", "uint8"
    bool contiguous = true;
};

struct WCacheFileIndex {
    std::string file;
    std::string key;
    uint64_t total_bytes = 0;
    std::vector<WCacheTensorEntry> tensors;
};

// Pure C++20 zero-Python, zero-libtorch PyTorch `.pt` (ZIP32/ZIP64 + Pickle)
// and `.fprw` weight-cache indexer.
// Never loads tensor payloads into RAM — only reads ZIP central directory + tiny data.pkl.
class WCacheIndexer {
public:
    // Inspect a single uncompressed PyTorch `.pt` file.
    static bool index_pt_file(const std::string& pt_path, WCacheFileIndex* out, std::string* err = nullptr);

    // Inspect an entire wcache directory (*.pt and *.fprw).
    static bool index_directory(const std::string& wcache_dir,
                                std::unordered_map<std::string, WCacheFileIndex>* out,
                                size_t* total_tensors = nullptr,
                                uint64_t* total_bytes = nullptr,
                                std::string* err = nullptr);

    // Emit `wcache_index.json` compatible with fpr/core/src/runtime/weight_loader.cpp.
    static bool write_index_json(const std::string& wcache_dir,
                                 const std::unordered_map<std::string, WCacheFileIndex>& idx,
                                 const std::string& out_json_path,
                                 std::string* err = nullptr);
};

// Pure C++20 `.fprw` binary cache format (zero Pickle, 256-byte aligned payloads):
//   [0..7]   "FPRW0001"
//   [8..15]  uint64 header_json_bytes
//   [16..]   JSON header: {"tensors":[{"name":...,"dtype":...,"shape":[...],"offset":...,"nbytes":...}]}
//   [aligned 256] raw tensor data
class FprwFile {
public:
    struct WriteItem {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        const void* data = nullptr;
        uint64_t nbytes = 0;
    };

    static bool write(const std::string& path, const std::vector<WriteItem>& items, std::string* err = nullptr);
    static bool index_file(const std::string& path, WCacheFileIndex* out, std::string* err = nullptr);
};

}  // namespace fpr::pure
