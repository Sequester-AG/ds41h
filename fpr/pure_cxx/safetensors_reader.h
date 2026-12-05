#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fpr::pure {

enum class DType : uint8_t {
    Unknown = 0,
    BF16,
    F16,
    F32,
    F64,
    F8_E4M3,
    F8_E5M2,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    BOOL,
};

size_t dtype_size(DType dt);
const char* dtype_name(DType dt);
DType parse_dtype(std::string_view s);

struct TensorView {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

// Zero-dependency C++20 mmap reader for HuggingFace `.safetensors` files and
// `model.safetensors.index.json` multi-shard model directories.
// Shards are memory-mapped read-only on demand so large unused shards (e.g.
// 195 GB Engram tables) never fault pages into RAM unless explicitly read.
class SafetensorsReader {
public:
    SafetensorsReader() = default;
    ~SafetensorsReader();

    SafetensorsReader(const SafetensorsReader&) = delete;
    SafetensorsReader& operator=(const SafetensorsReader&) = delete;
    SafetensorsReader(SafetensorsReader&&) noexcept;
    SafetensorsReader& operator=(SafetensorsReader&&) noexcept;

    // Open either a directory (containing model.safetensors.index.json or
    // model.safetensors) or a single .safetensors file.
    static std::unique_ptr<SafetensorsReader> open(const std::string& path);

    bool has(const std::string& name) const;
    TensorView get(const std::string& name) const;
    TensorView require(const std::string& name, DType expected_dtype,
                       const std::vector<int64_t>& expected_shape) const;

    std::vector<std::string> names_with_prefix(std::string_view prefix) const;
    size_t num_tensors() const { return index_.size(); }

private:
    struct MappedShard {
        std::string path;
        int fd = -1;
        uint8_t* base = nullptr;
        size_t file_size = 0;
        size_t data_base = 0;  // 8 + header_len
        bool parsed = false;

        ~MappedShard();
        MappedShard() = default;
        MappedShard(const MappedShard&) = delete;
        MappedShard& operator=(const MappedShard&) = delete;
    };

    struct Entry {
        size_t shard_idx = 0;
        DType dtype = DType::Unknown;
        std::vector<int64_t> shape;
        size_t offset_begin = 0;
        size_t offset_end = 0;
        bool meta_loaded = false;
    };

    void load_single_file(const std::string& file_path);
    void load_index_json(const std::string& dir, const std::string& index_path);
    void ensure_shard_mapped(size_t shard_idx) const;

    mutable std::vector<std::unique_ptr<MappedShard>> shards_;
    mutable std::unordered_map<std::string, Entry> index_;
};

}  // namespace fpr::pure
