#include "safetensors_reader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fpr::pure {

size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::BF16:
        case DType::F16:
        case DType::I16:
        case DType::U16:
            return 2;
        case DType::F32:
        case DType::I32:
        case DType::U32:
            return 4;
        case DType::F64:
        case DType::I64:
        case DType::U64:
            return 8;
        case DType::F8_E4M3:
        case DType::F8_E5M2:
        case DType::I8:
        case DType::U8:
        case DType::BOOL:
            return 1;
        default:
            return 0;
    }
}

const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::BF16: return "BF16";
        case DType::F16: return "F16";
        case DType::F32: return "F32";
        case DType::F64: return "F64";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
        case DType::I8: return "I8";
        case DType::U8: return "U8";
        case DType::I16: return "I16";
        case DType::U16: return "U16";
        case DType::I32: return "I32";
        case DType::U32: return "U32";
        case DType::I64: return "I64";
        case DType::U64: return "U64";
        case DType::BOOL: return "BOOL";
        default: return "UNKNOWN";
    }
}

DType parse_dtype(std::string_view s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "F64") return DType::F64;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E5M2") return DType::F8_E5M2;
    if (s == "I8") return DType::I8;
    if (s == "U8") return DType::U8;
    if (s == "I16") return DType::I16;
    if (s == "U16") return DType::U16;
    if (s == "I32") return DType::I32;
    if (s == "U32") return DType::U32;
    if (s == "I64") return DType::I64;
    if (s == "U64") return DType::U64;
    if (s == "BOOL") return DType::BOOL;
    return DType::Unknown;
}

namespace {

// Minimal zero-dependency JSON cursor for safetensors headers & index.json.
class JsonCursor {
public:
    explicit JsonCursor(std::string_view src) : s_(src), p_(0) {}

    void skip_ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\r' || s_[p_] == '\n')) {
            ++p_;
        }
    }

    char peek() {
        skip_ws();
        if (p_ >= s_.size()) throw std::runtime_error("safetensors JSON: unexpected EOF");
        return s_[p_];
    }

    void expect(char c) {
        if (peek() != c) {
            throw std::runtime_error(std::string("safetensors JSON: expected '") + c + "'");
        }
        ++p_;
    }

    bool consume(char c) {
        skip_ws();
        if (p_ < s_.size() && s_[p_] == c) {
            ++p_;
            return true;
        }
        return false;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p_ >= s_.size()) throw std::runtime_error("safetensors JSON: unterminated escape");
                char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) throw std::runtime_error("safetensors JSON: bad \\u escape");
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[p_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else throw std::runtime_error("safetensors JSON: bad hex");
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default:
                        out.push_back(e);
                        break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("safetensors JSON: unterminated string");
    }

    int64_t parse_int64() {
        skip_ws();
        bool neg = false;
        if (p_ < s_.size() && s_[p_] == '-') {
            neg = true;
            ++p_;
        }
        if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) {
            throw std::runtime_error("safetensors JSON: expected integer");
        }
        uint64_t v = 0;
        while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) {
            v = v * 10 + static_cast<uint64_t>(s_[p_++] - '0');
        }
        return neg ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
    }

    uint64_t parse_uint64() {
        skip_ws();
        if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) {
            throw std::runtime_error("safetensors JSON: expected unsigned integer");
        }
        uint64_t v = 0;
        while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) {
            v = v * 10 + static_cast<uint64_t>(s_[p_++] - '0');
        }
        return v;
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++p_;
            if (consume('}')) return;
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (consume('}')) return;
                expect(',');
            }
        } else if (c == '[') {
            ++p_;
            if (consume(']')) return;
            while (true) {
                skip_value();
                if (consume(']')) return;
                expect(',');
            }
        } else if (c == 't') {
            p_ += 4;
        } else if (c == 'f') {
            p_ += 5;
        } else if (c == 'n') {
            p_ += 4;
        } else {
            // number
            while (p_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[p_])) ||
                                      s_[p_] == '-' || s_[p_] == '+' || s_[p_] == '.' ||
                                      s_[p_] == 'e' || s_[p_] == 'E')) {
                ++p_;
            }
        }
    }

private:
    std::string_view s_;
    size_t p_;
};

}  // namespace

SafetensorsReader::MappedShard::~MappedShard() {
    if (base && base != MAP_FAILED) {
        munmap(base, file_size);
    }
    if (fd >= 0) {
        close(fd);
    }
}

SafetensorsReader::~SafetensorsReader() = default;
SafetensorsReader::SafetensorsReader(SafetensorsReader&&) noexcept = default;
SafetensorsReader& SafetensorsReader::operator=(SafetensorsReader&&) noexcept = default;

std::unique_ptr<SafetensorsReader> SafetensorsReader::open(const std::string& path) {
    namespace fs = std::filesystem;
    auto r = std::make_unique<SafetensorsReader>();
    fs::path p(path);
    if (!fs::exists(p)) {
        throw std::runtime_error("SafetensorsReader: path does not exist: " + path);
    }
    if (fs::is_directory(p)) {
        fs::path idx = p / "model.safetensors.index.json";
        if (fs::exists(idx)) {
            r->load_index_json(p.string(), idx.string());
            return r;
        }
        fs::path single = p / "model.safetensors";
        if (fs::exists(single)) {
            r->load_single_file(single.string());
            return r;
        }
        throw std::runtime_error("SafetensorsReader: no model.safetensors[.index.json] in " + path);
    }
    r->load_single_file(p.string());
    return r;
}

void SafetensorsReader::load_single_file(const std::string& file_path) {
    auto sh = std::make_unique<MappedShard>();
    sh->path = file_path;
    shards_.push_back(std::move(sh));
    ensure_shard_mapped(0);
}

void SafetensorsReader::load_index_json(const std::string& dir, const std::string& index_path) {
    std::ifstream ifs(index_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("SafetensorsReader: failed to open " + index_path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string body = oss.str();

    std::unordered_map<std::string, size_t> shard_by_file;
    JsonCursor cur(body);
    cur.expect('{');
    if (!cur.consume('}')) {
        while (true) {
            std::string key = cur.parse_string();
            cur.expect(':');
            if (key == "weight_map") {
                cur.expect('{');
                if (!cur.consume('}')) {
                    while (true) {
                        std::string tname = cur.parse_string();
                        cur.expect(':');
                        std::string fname = cur.parse_string();
                        size_t sidx = 0;
                        auto it = shard_by_file.find(fname);
                        if (it == shard_by_file.end()) {
                            sidx = shards_.size();
                            shard_by_file.emplace(fname, sidx);
                            auto sh = std::make_unique<MappedShard>();
                            sh->path = (std::filesystem::path(dir) / fname).string();
                            shards_.push_back(std::move(sh));
                        } else {
                            sidx = it->second;
                        }
                        Entry e;
                        e.shard_idx = sidx;
                        e.meta_loaded = false;
                        index_.emplace(std::move(tname), std::move(e));
                        if (cur.consume('}')) break;
                        cur.expect(',');
                    }
                }
            } else {
                cur.skip_value();
            }
            if (cur.consume('}')) break;
            cur.expect(',');
        }
    }
}

void SafetensorsReader::ensure_shard_mapped(size_t shard_idx) const {
    auto& sh = *shards_.at(shard_idx);
    if (sh.parsed) return;

    int fd = ::open(sh.path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("SafetensorsReader: failed to open shard: " + sh.path);
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("SafetensorsReader: invalid shard size: " + sh.path);
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    void* mem = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mem == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("SafetensorsReader: mmap failed: " + sh.path);
    }
    sh.fd = fd;
    sh.base = static_cast<uint8_t*>(mem);
    sh.file_size = fsize;

    uint64_t header_len = 0;
    std::memcpy(&header_len, sh.base, 8);
    if (8 + header_len > fsize) {
        throw std::runtime_error("SafetensorsReader: corrupt header length in " + sh.path);
    }
    sh.data_base = 8 + static_cast<size_t>(header_len);

    std::string_view hdr(reinterpret_cast<const char*>(sh.base + 8), static_cast<size_t>(header_len));
    JsonCursor cur(hdr);
    cur.expect('{');
    if (!cur.consume('}')) {
        while (true) {
            std::string tname = cur.parse_string();
            cur.expect(':');
            if (tname == "__metadata__") {
                cur.skip_value();
            } else {
                Entry e;
                e.shard_idx = shard_idx;
                e.meta_loaded = true;
                cur.expect('{');
                if (!cur.consume('}')) {
                    while (true) {
                        std::string f = cur.parse_string();
                        cur.expect(':');
                        if (f == "dtype") {
                            e.dtype = parse_dtype(cur.parse_string());
                        } else if (f == "shape") {
                            cur.expect('[');
                            if (!cur.consume(']')) {
                                while (true) {
                                    e.shape.push_back(cur.parse_int64());
                                    if (cur.consume(']')) break;
                                    cur.expect(',');
                                }
                            }
                        } else if (f == "data_offsets") {
                            cur.expect('[');
                            e.offset_begin = static_cast<size_t>(cur.parse_uint64());
                            cur.expect(',');
                            e.offset_end = static_cast<size_t>(cur.parse_uint64());
                            cur.expect(']');
                        } else {
                            cur.skip_value();
                        }
                        if (cur.consume('}')) break;
                        cur.expect(',');
                    }
                }
                if (sh.data_base + e.offset_end > sh.file_size || e.offset_end < e.offset_begin) {
                    throw std::runtime_error("SafetensorsReader: invalid data_offsets for " + tname);
                }
                index_[tname] = std::move(e);
            }
            if (cur.consume('}')) break;
            cur.expect(',');
        }
    }
    sh.parsed = true;
}

bool SafetensorsReader::has(const std::string& name) const {
    return index_.find(name) != index_.end();
}

TensorView SafetensorsReader::get(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) {
        throw std::runtime_error("SafetensorsReader: tensor not found: " + name);
    }
    if (!it->second.meta_loaded) {
        ensure_shard_mapped(it->second.shard_idx);
        it = index_.find(name);
    }
    const Entry& e = it->second;
    const MappedShard& sh = *shards_.at(e.shard_idx);
    TensorView tv;
    tv.name = name;
    tv.dtype = e.dtype;
    tv.shape = e.shape;
    tv.data = sh.base + sh.data_base + e.offset_begin;
    tv.nbytes = e.offset_end - e.offset_begin;
    return tv;
}

TensorView SafetensorsReader::require(const std::string& name, DType expected_dtype,
                                      const std::vector<int64_t>& expected_shape) const {
    TensorView tv = get(name);
    if (tv.dtype != expected_dtype) {
        throw std::runtime_error("SafetensorsReader: dtype mismatch for " + name + ": got " +
                                 dtype_name(tv.dtype) + ", expected " + dtype_name(expected_dtype));
    }
    if (tv.shape != expected_shape) {
        std::ostringstream oss;
        oss << "SafetensorsReader: shape mismatch for " << name << ": got [";
        for (size_t i = 0; i < tv.shape.size(); ++i) oss << (i ? "," : "") << tv.shape[i];
        oss << "], expected [";
        for (size_t i = 0; i < expected_shape.size(); ++i) oss << (i ? "," : "") << expected_shape[i];
        oss << "]";
        throw std::runtime_error(oss.str());
    }
    size_t expected_bytes = static_cast<size_t>(tv.numel()) * dtype_size(tv.dtype);
    if (tv.nbytes != expected_bytes) {
        throw std::runtime_error("SafetensorsReader: byte size mismatch for " + name);
    }
    return tv;
}

std::vector<std::string> SafetensorsReader::names_with_prefix(std::string_view prefix) const {
    std::vector<std::string> out;
    for (const auto& kv : index_) {
        if (kv.first.size() >= prefix.size() &&
            std::string_view(kv.first).substr(0, prefix.size()) == prefix) {
            out.push_back(kv.first);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace fpr::pure
