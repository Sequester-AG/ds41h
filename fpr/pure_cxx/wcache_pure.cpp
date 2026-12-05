#include "wcache_pure.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <variant>

namespace fpr::pure {

namespace {

// ============================================================================
// Pure C++20 ZIP32 / ZIP64 reader (zero zlib needed for STORED .pt records)
// ============================================================================

struct ZipEntry {
    std::string name;
    uint16_t method = 0;
    uint64_t comp_size = 0;
    uint64_t uncomp_size = 0;
    uint64_t local_hdr_offset = 0;
    uint64_t data_offset = 0;
};

inline uint16_t rd16(const uint8_t* p) {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t rd32(const uint8_t* p) {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}
inline uint64_t rd64(const uint8_t* p) {
    uint64_t v; std::memcpy(&v, p, 8); return v;
}

bool pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

bool read_zip_directory(int fd, uint64_t fsize, std::vector<ZipEntry>* entries, std::string* err) {
    if (fsize < 22) {
        if (err) *err = "file too small for ZIP";
        return false;
    }
    size_t tail_len = static_cast<size_t>(std::min<uint64_t>(fsize, 65557));
    std::vector<uint8_t> tail(tail_len);
    if (!pread_exact(fd, tail.data(), tail_len, fsize - tail_len)) {
        if (err) *err = "pread tail failed";
        return false;
    }

    // Locate EOCD signature 0x06054b50 from end
    int64_t eocd_pos = -1;
    for (int64_t i = int64_t(tail_len) - 22; i >= 0; --i) {
        if (rd32(tail.data() + i) == 0x06054b50u) {
            eocd_pos = i;
            break;
        }
    }
    if (eocd_pos < 0) {
        if (err) *err = "ZIP EOCD signature not found";
        return false;
    }

    uint64_t cd_entries = rd16(tail.data() + eocd_pos + 10);
    uint64_t cd_size = rd32(tail.data() + eocd_pos + 12);
    uint64_t cd_offset = rd32(tail.data() + eocd_pos + 16);

    // Check for ZIP64 EOCD locator right before EOCD (20 bytes, sig 0x07064b50)
    if (eocd_pos >= 20 && rd32(tail.data() + eocd_pos - 20) == 0x07064b50u) {
        uint64_t z64_eocd_off = rd64(tail.data() + eocd_pos - 20 + 8);
        uint8_t z64[56];
        if (z64_eocd_off + 56 <= fsize && pread_exact(fd, z64, 56, z64_eocd_off) &&
            rd32(z64) == 0x06064b50u) {
            cd_entries = rd64(z64 + 32);
            cd_size = rd64(z64 + 40);
            cd_offset = rd64(z64 + 48);
        }
    }

    if (cd_offset + cd_size > fsize) {
        if (err) *err = "ZIP central directory out of bounds";
        return false;
    }
    std::vector<uint8_t> cd(static_cast<size_t>(cd_size));
    if (!pread_exact(fd, cd.data(), cd.size(), cd_offset)) {
        if (err) *err = "pread central directory failed";
        return false;
    }

    entries->clear();
    entries->reserve(static_cast<size_t>(cd_entries));
    size_t pos = 0;
    while (pos + 46 <= cd.size()) {
        if (rd32(cd.data() + pos) != 0x02014b50u) break;
        ZipEntry ze;
        ze.method = rd16(cd.data() + pos + 10);
        ze.comp_size = rd32(cd.data() + pos + 20);
        ze.uncomp_size = rd32(cd.data() + pos + 24);
        uint16_t name_len = rd16(cd.data() + pos + 28);
        uint16_t extra_len = rd16(cd.data() + pos + 30);
        uint16_t comm_len = rd16(cd.data() + pos + 32);
        ze.local_hdr_offset = rd32(cd.data() + pos + 42);
        if (pos + 46 + name_len + extra_len + comm_len > cd.size()) break;
        ze.name.assign(reinterpret_cast<const char*>(cd.data() + pos + 46), name_len);

        // Parse ZIP64 extra field (header ID 0x0001) if any field is 0xFFFFFFFF
        const uint8_t* ex = cd.data() + pos + 46 + name_len;
        size_t ep = 0;
        while (ep + 4 <= extra_len) {
            uint16_t eid = rd16(ex + ep);
            uint16_t esz = rd16(ex + ep + 2);
            if (ep + 4 + esz > extra_len) break;
            if (eid == 0x0001u) {
                size_t fp = ep + 4;
                if (ze.uncomp_size == 0xFFFFFFFFu && fp + 8 <= ep + 4 + esz) {
                    ze.uncomp_size = rd64(ex + fp); fp += 8;
                }
                if (ze.comp_size == 0xFFFFFFFFu && fp + 8 <= ep + 4 + esz) {
                    ze.comp_size = rd64(ex + fp); fp += 8;
                }
                if (ze.local_hdr_offset == 0xFFFFFFFFu && fp + 8 <= ep + 4 + esz) {
                    ze.local_hdr_offset = rd64(ex + fp); fp += 8;
                }
            }
            ep += 4 + esz;
        }

        // Read local file header (30 bytes) to get exact data offset
        uint8_t lfh[30];
        if (ze.local_hdr_offset + 30 <= fsize && pread_exact(fd, lfh, 30, ze.local_hdr_offset) &&
            rd32(lfh) == 0x04034b50u) {
            uint16_t l_name = rd16(lfh + 26);
            uint16_t l_extra = rd16(lfh + 28);
            ze.data_offset = ze.local_hdr_offset + 30 + l_name + l_extra;
        }
        entries->push_back(std::move(ze));
        pos += 46 + name_len + extra_len + comm_len;
    }
    return true;
}

// ============================================================================
// Minimal pure-C++20 Pickle VM for PyTorch `.pt` tensor manifests
// ============================================================================

struct PVal;
using PValPtr = std::shared_ptr<PVal>;

struct PStorage {
    std::string storage_type;  // e.g. "BFloat16Storage", "FloatStorage", "ByteStorage", "UntypedStorage"
    std::string key;           // e.g. "0", "1"
    int64_t numel = 0;
};

struct PTensor {
    PStorage storage;
    int64_t storage_offset = 0;
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;
    std::string dtype_override;  // used by _rebuild_tensor_v3 (e.g. float8_e4m3fn)
};

struct PGlobal {
    std::string mod;
    std::string name;
};

struct PVal {
    enum Kind { None, Bool, Int, Float, Str, List, Tuple, Dict, Global, Storage, Tensor, Mark } kind = None;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<PValPtr> seq;
    std::vector<std::pair<std::string, PValPtr>> dict;
    PGlobal glob;
    PStorage stor;
    PTensor tens;

    static PValPtr make(Kind k) {
        auto p = std::make_shared<PVal>();
        p->kind = k;
        return p;
    }
};

std::pair<std::string, size_t> storage_to_dtype(const std::string& st, const std::string& dtype_override) {
    if (!dtype_override.empty()) {
        if (dtype_override == "float8_e4m3fn") return {"float8_e4m3fn", 1};
        if (dtype_override == "float8_e5m2") return {"float8_e5m2", 1};
        if (dtype_override == "bfloat16") return {"bfloat16", 2};
        if (dtype_override == "float16") return {"float16", 2};
        if (dtype_override == "float32") return {"float32", 4};
        if (dtype_override == "float64") return {"float64", 8};
        if (dtype_override == "uint8") return {"uint8", 1};
        if (dtype_override == "int8") return {"int8", 1};
        if (dtype_override == "int16") return {"int16", 2};
        if (dtype_override == "int32") return {"int32", 4};
        if (dtype_override == "int64") return {"int64", 8};
        if (dtype_override == "bool") return {"bool", 1};
    }
    if (st == "BFloat16Storage") return {"bfloat16", 2};
    if (st == "HalfStorage") return {"float16", 2};
    if (st == "FloatStorage") return {"float32", 4};
    if (st == "DoubleStorage") return {"float64", 8};
    if (st == "ByteStorage") return {"uint8", 1};
    if (st == "CharStorage") return {"int8", 1};
    if (st == "ShortStorage") return {"int16", 2};
    if (st == "IntStorage") return {"int32", 4};
    if (st == "LongStorage") return {"int64", 8};
    if (st == "BoolStorage") return {"bool", 1};
    if (st == "UntypedStorage") return {"uint8", 1};
    return {st, 1};
}

std::string map_torch_dtype_enum(int64_t code) {
    // c10::ScalarType enum values in PyTorch
    switch (code) {
        case 0: return "uint8";
        case 1: return "int8";
        case 2: return "int16";
        case 3: return "int32";
        case 4: return "int64";
        case 5: return "float16";
        case 6: return "float32";
        case 7: return "float64";
        case 11: return "bool";
        case 15: return "bfloat16";
        case 23: return "float8_e5m2";
        case 24: return "float8_e4m3fn";
        default: return "";
    }
}

bool is_row_major_contiguous(const std::vector<int64_t>& shape, const std::vector<int64_t>& stride) {
    if (shape.size() != stride.size()) return false;
    int64_t expected = 1;
    for (int i = int(shape.size()) - 1; i >= 0; --i) {
        if (shape[i] == 0) return true;
        if (shape[i] != 1 && stride[i] != expected) return false;
        expected *= shape[i];
    }
    return true;
}

class PickleVM {
public:
    PickleVM(const uint8_t* data, size_t len) : d_(data), n_(len), p_(0) {}

    PValPtr run(std::string* err) {
        while (p_ < n_) {
            uint8_t op = d_[p_++];
            switch (op) {
                case 0x80:  // PROTO
                    if (p_ >= n_) return fail(err, "PROTO EOF");
                    ++p_;
                    break;
                case 0x95:  // FRAME (proto 4)
                    if (p_ + 8 > n_) return fail(err, "FRAME EOF");
                    p_ += 8;
                    break;
                case '.':   // STOP
                    return stack_.empty() ? PVal::make(PVal::None) : stack_.back();
                case '(':   // MARK
                    stack_.push_back(PVal::make(PVal::Mark));
                    break;
                case '}':   // EMPTY_DICT
                    stack_.push_back(PVal::make(PVal::Dict));
                    break;
                case ']':   // EMPTY_LIST
                    stack_.push_back(PVal::make(PVal::List));
                    break;
                case ')':   // EMPTY_TUPLE
                    stack_.push_back(PVal::make(PVal::Tuple));
                    break;
                case 'N':   // NONE
                    stack_.push_back(PVal::make(PVal::None));
                    break;
                case 0x88: { // NEWTRUE
                    auto v = PVal::make(PVal::Bool); v->b = true;
                    stack_.push_back(v);
                    break;
                }
                case 0x89: { // NEWFALSE
                    auto v = PVal::make(PVal::Bool); v->b = false;
                    stack_.push_back(v);
                    break;
                }
                case 'K': { // BININT1
                    if (p_ >= n_) return fail(err, "BININT1 EOF");
                    auto v = PVal::make(PVal::Int); v->i = d_[p_++];
                    stack_.push_back(v);
                    break;
                }
                case 'M': { // BININT2
                    if (p_ + 2 > n_) return fail(err, "BININT2 EOF");
                    auto v = PVal::make(PVal::Int); v->i = rd16(d_ + p_); p_ += 2;
                    stack_.push_back(v);
                    break;
                }
                case 'J': { // BININT
                    if (p_ + 4 > n_) return fail(err, "BININT EOF");
                    int32_t iv = 0; std::memcpy(&iv, d_ + p_, 4); p_ += 4;
                    auto v = PVal::make(PVal::Int); v->i = iv;
                    stack_.push_back(v);
                    break;
                }
                case 0x8a: { // LONG1
                    if (p_ >= n_) return fail(err, "LONG1 EOF");
                    uint8_t nb = d_[p_++];
                    if (p_ + nb > n_) return fail(err, "LONG1 payload EOF");
                    int64_t val = 0;
                    if (nb > 0) {
                        uint64_t u = 0;
                        for (uint8_t i = 0; i < nb && i < 8; ++i) u |= uint64_t(d_[p_ + i]) << (8 * i);
                        if (nb < 8 && (d_[p_ + nb - 1] & 0x80)) {
                            u |= (~uint64_t(0)) << (8 * nb);
                        }
                        val = static_cast<int64_t>(u);
                    }
                    p_ += nb;
                    auto v = PVal::make(PVal::Int); v->i = val;
                    stack_.push_back(v);
                    break;
                }
                case 'G': { // BINFLOAT (big-endian IEEE754 double)
                    if (p_ + 8 > n_) return fail(err, "BINFLOAT EOF");
                    uint64_t u = 0;
                    for (int i = 0; i < 8; ++i) u = (u << 8) | d_[p_ + i];
                    p_ += 8;
                    auto v = PVal::make(PVal::Float);
                    std::memcpy(&v->d, &u, 8);
                    stack_.push_back(v);
                    break;
                }
                case 'X': { // BINUNICODE
                    if (p_ + 4 > n_) return fail(err, "BINUNICODE EOF");
                    uint32_t l = rd32(d_ + p_); p_ += 4;
                    if (p_ + l > n_) return fail(err, "BINUNICODE payload EOF");
                    auto v = PVal::make(PVal::Str);
                    v->s.assign(reinterpret_cast<const char*>(d_ + p_), l);
                    p_ += l;
                    stack_.push_back(v);
                    break;
                }
                case 0x8c: { // SHORT_BINUNICODE
                    if (p_ >= n_) return fail(err, "SHORT_BINUNICODE EOF");
                    uint8_t l = d_[p_++];
                    if (p_ + l > n_) return fail(err, "SHORT_BINUNICODE payload EOF");
                    auto v = PVal::make(PVal::Str);
                    v->s.assign(reinterpret_cast<const char*>(d_ + p_), l);
                    p_ += l;
                    stack_.push_back(v);
                    break;
                }
                case 'U': { // SHORT_BINSTRING
                    if (p_ >= n_) return fail(err, "SHORT_BINSTRING EOF");
                    uint8_t l = d_[p_++];
                    if (p_ + l > n_) return fail(err, "SHORT_BINSTRING payload EOF");
                    auto v = PVal::make(PVal::Str);
                    v->s.assign(reinterpret_cast<const char*>(d_ + p_), l);
                    p_ += l;
                    stack_.push_back(v);
                    break;
                }
                case 'B': { // BINBYTES
                    if (p_ + 4 > n_) return fail(err, "BINBYTES EOF");
                    uint32_t l = rd32(d_ + p_); p_ += 4;
                    if (p_ + l > n_) return fail(err, "BINBYTES payload EOF");
                    auto v = PVal::make(PVal::Str);
                    v->s.assign(reinterpret_cast<const char*>(d_ + p_), l);
                    p_ += l;
                    stack_.push_back(v);
                    break;
                }
                case 'C': { // SHORT_BINBYTES
                    if (p_ >= n_) return fail(err, "SHORT_BINBYTES EOF");
                    uint8_t l = d_[p_++];
                    if (p_ + l > n_) return fail(err, "SHORT_BINBYTES payload EOF");
                    auto v = PVal::make(PVal::Str);
                    v->s.assign(reinterpret_cast<const char*>(d_ + p_), l);
                    p_ += l;
                    stack_.push_back(v);
                    break;
                }
                case 'c': { // GLOBAL (two newline-terminated strings)
                    std::string mod = read_line();
                    std::string nm = read_line();
                    auto v = PVal::make(PVal::Global);
                    v->glob = {std::move(mod), std::move(nm)};
                    stack_.push_back(v);
                    break;
                }
                case 0x93: { // STACK_GLOBAL
                    if (stack_.size() < 2) return fail(err, "STACK_GLOBAL underflow");
                    auto nm = pop();
                    auto mod = pop();
                    auto v = PVal::make(PVal::Global);
                    v->glob = {mod->s, nm->s};
                    stack_.push_back(v);
                    break;
                }
                case 'q': { // BINPUT
                    if (p_ >= n_ || stack_.empty()) return fail(err, "BINPUT");
                    memo_[d_[p_++]] = stack_.back();
                    break;
                }
                case 'r': { // LONG_BINPUT
                    if (p_ + 4 > n_ || stack_.empty()) return fail(err, "LONG_BINPUT");
                    uint32_t idx = rd32(d_ + p_); p_ += 4;
                    memo_[idx] = stack_.back();
                    break;
                }
                case 0x94: { // MEMOIZE
                    if (stack_.empty()) return fail(err, "MEMOIZE");
                    memo_[static_cast<uint32_t>(memo_.size())] = stack_.back();
                    break;
                }
                case 'h': { // BINGET
                    if (p_ >= n_) return fail(err, "BINGET");
                    stack_.push_back(memo_[d_[p_++]]);
                    break;
                }
                case 'j': { // LONG_BINGET
                    if (p_ + 4 > n_) return fail(err, "LONG_BINGET");
                    uint32_t idx = rd32(d_ + p_); p_ += 4;
                    stack_.push_back(memo_[idx]);
                    break;
                }
                case 't': { // TUPLE
                    auto items = pop_to_mark();
                    auto v = PVal::make(PVal::Tuple);
                    v->seq = std::move(items);
                    stack_.push_back(v);
                    break;
                }
                case 0x85: { // TUPLE1
                    auto a = pop();
                    auto v = PVal::make(PVal::Tuple);
                    v->seq = {a};
                    stack_.push_back(v);
                    break;
                }
                case 0x86: { // TUPLE2
                    auto b = pop(); auto a = pop();
                    auto v = PVal::make(PVal::Tuple);
                    v->seq = {a, b};
                    stack_.push_back(v);
                    break;
                }
                case 0x87: { // TUPLE3
                    auto c = pop(); auto b = pop(); auto a = pop();
                    auto v = PVal::make(PVal::Tuple);
                    v->seq = {a, b, c};
                    stack_.push_back(v);
                    break;
                }
                case 'l': { // LIST
                    auto items = pop_to_mark();
                    auto v = PVal::make(PVal::List);
                    v->seq = std::move(items);
                    stack_.push_back(v);
                    break;
                }
                case 'd': { // DICT
                    auto items = pop_to_mark();
                    auto v = PVal::make(PVal::Dict);
                    for (size_t i = 0; i + 1 < items.size(); i += 2) {
                        v->dict.emplace_back(val_key(items[i]), items[i + 1]);
                    }
                    stack_.push_back(v);
                    break;
                }
                case 'a': { // APPEND
                    auto val = pop();
                    if (!stack_.empty()) stack_.back()->seq.push_back(val);
                    break;
                }
                case 'e': { // APPENDS
                    auto items = pop_to_mark();
                    if (!stack_.empty()) {
                        for (auto& x : items) stack_.back()->seq.push_back(std::move(x));
                    }
                    break;
                }
                case 's': { // SETITEM
                    auto val = pop(); auto key = pop();
                    if (!stack_.empty()) stack_.back()->dict.emplace_back(val_key(key), val);
                    break;
                }
                case 'u': { // SETITEMS
                    auto items = pop_to_mark();
                    if (!stack_.empty()) {
                        for (size_t i = 0; i + 1 < items.size(); i += 2) {
                            stack_.back()->dict.emplace_back(val_key(items[i]), items[i + 1]);
                        }
                    }
                    break;
                }
                case 'Q': { // BINPERSID -> ('storage', StorageType, key, device, numel)
                    auto pid = pop();
                    auto v = PVal::make(PVal::Storage);
                    if (pid && pid->kind == PVal::Tuple && pid->seq.size() >= 5 &&
                        pid->seq[0]->s == "storage") {
                        v->stor.storage_type = pid->seq[1]->glob.name;
                        v->stor.key = pid->seq[2]->s;
                        v->stor.numel = pid->seq[4]->i;
                    }
                    stack_.push_back(v);
                    break;
                }
                case 'R': { // REDUCE
                    auto args = pop();
                    auto fn = pop();
                    stack_.push_back(apply_reduce(fn, args));
                    break;
                }
                case 0x81: { // NEWOBJ
                    auto args = pop();
                    auto cls = pop();
                    stack_.push_back(apply_reduce(cls, args));
                    break;
                }
                case 'b': { // BUILD
                    auto state = pop();
                    if (!stack_.empty() && state && state->kind == PVal::Dict) {
                        for (auto& kv : state->dict) stack_.back()->dict.push_back(kv);
                    }
                    break;
                }
                case '0': { // POP
                    (void)pop();
                    break;
                }
                case '1': { // POP_MARK
                    (void)pop_to_mark();
                    break;
                }
                case '2': { // DUP
                    if (!stack_.empty()) stack_.push_back(stack_.back());
                    break;
                }
                default:
                    return fail(err, "unsupported pickle opcode 0x" + to_hex(op));
            }
        }
        return stack_.empty() ? PVal::make(PVal::None) : stack_.back();
    }

private:
    const uint8_t* d_;
    size_t n_;
    size_t p_;
    std::vector<PValPtr> stack_;
    std::unordered_map<uint32_t, PValPtr> memo_;

    static std::string to_hex(uint8_t b) {
        char buf[8]; std::snprintf(buf, sizeof(buf), "%02x", b); return buf;
    }

    static std::string val_key(const PValPtr& v) {
        if (!v) return "";
        if (v->kind == PVal::Str) return v->s;
        if (v->kind == PVal::Int) return std::to_string(v->i);
        return "";
    }

    PValPtr fail(std::string* err, const std::string& msg) {
        if (err) *err = "pickle: " + msg;
        return nullptr;
    }

    PValPtr pop() {
        if (stack_.empty()) return PVal::make(PVal::None);
        auto v = stack_.back();
        stack_.pop_back();
        return v;
    }

    std::vector<PValPtr> pop_to_mark() {
        std::vector<PValPtr> out;
        while (!stack_.empty()) {
            auto v = stack_.back();
            stack_.pop_back();
            if (v->kind == PVal::Mark) break;
            out.push_back(std::move(v));
        }
        std::reverse(out.begin(), out.end());
        return out;
    }

    std::string read_line() {
        size_t s = p_;
        while (p_ < n_ && d_[p_] != '\n') ++p_;
        std::string out(reinterpret_cast<const char*>(d_ + s), p_ - s);
        if (p_ < n_ && d_[p_] == '\n') ++p_;
        return out;
    }

    static std::vector<int64_t> extract_i64_seq(const PValPtr& v) {
        std::vector<int64_t> out;
        if (v && (v->kind == PVal::Tuple || v->kind == PVal::List)) {
            out.reserve(v->seq.size());
            for (const auto& x : v->seq) out.push_back(x ? x->i : 0);
        }
        return out;
    }

    static PValPtr apply_reduce(const PValPtr& fn, const PValPtr& args) {
        if (fn && fn->kind == PVal::Global && args && args->kind == PVal::Tuple) {
            const std::string& nm = fn->glob.name;
            if ((nm == "_rebuild_tensor_v2" || nm == "_rebuild_tensor_v3") && args->seq.size() >= 4) {
                auto tv = PVal::make(PVal::Tensor);
                if (args->seq[0] && args->seq[0]->kind == PVal::Storage) {
                    tv->tens.storage = args->seq[0]->stor;
                }
                tv->tens.storage_offset = args->seq[1] ? args->seq[1]->i : 0;
                tv->tens.shape = extract_i64_seq(args->seq[2]);
                tv->tens.stride = extract_i64_seq(args->seq[3]);
                if (nm == "_rebuild_tensor_v3" && args->seq.size() >= 7 && args->seq[6]) {
                    if (args->seq[6]->kind == PVal::Str) {
                        tv->tens.dtype_override = args->seq[6]->s;
                    } else if (args->seq[6]->kind == PVal::Int) {
                        tv->tens.dtype_override = map_torch_dtype_enum(args->seq[6]->i);
                    }
                }
                return tv;
            }
            if (nm == "OrderedDict") {
                auto dv = PVal::make(PVal::Dict);
                if (args->seq.size() == 1 && args->seq[0] && args->seq[0]->kind == PVal::List) {
                    for (const auto& pair : args->seq[0]->seq) {
                        if (pair && pair->seq.size() == 2) {
                            dv->dict.emplace_back(val_key(pair->seq[0]), pair->seq[1]);
                        }
                    }
                }
                return dv;
            }
            // NamedTuple or custom class holding a tuple/dict of tensors
            if (args->seq.size() == 1 && args->seq[0] &&
                (args->seq[0]->kind == PVal::Tuple || args->seq[0]->kind == PVal::List || args->seq[0]->kind == PVal::Dict)) {
                return args->seq[0];
            }
            auto tv = PVal::make(PVal::Tuple);
            tv->seq = args->seq;
            return tv;
        }
        return PVal::make(PVal::None);
    }
};

void collect_tensors(const PValPtr& v, const std::string& prefix,
                     const std::unordered_map<std::string, ZipEntry>& data_by_key,
                     const std::string& fname, const std::string& wkey,
                     std::vector<WCacheTensorEntry>* out) {
    if (!v) return;
    if (v->kind == PVal::Tensor) {
        const auto& t = v->tens;
        auto [dt_name, esz] = storage_to_dtype(t.storage.storage_type, t.dtype_override);
        int64_t numel = 1;
        for (int64_t d : t.shape) numel *= d;
        uint64_t nbytes = static_cast<uint64_t>(numel) * esz;
        auto it = data_by_key.find(t.storage.key);
        if (it == data_by_key.end()) return;
        WCacheTensorEntry e;
        e.file = fname;
        e.key = wkey;
        e.name = prefix;
        e.offset = it->second.data_offset + static_cast<uint64_t>(t.storage_offset) * esz;
        e.nbytes = nbytes;
        e.shape = t.shape;
        e.stride = t.stride;
        e.dtype = dt_name;
        e.contiguous = is_row_major_contiguous(t.shape, t.stride);
        out->push_back(std::move(e));
    } else if (v->kind == PVal::Dict) {
        for (const auto& kv : v->dict) {
            std::string p = prefix.empty() ? kv.first : (prefix + "." + kv.first);
            collect_tensors(kv.second, p, data_by_key, fname, wkey, out);
        }
    } else if (v->kind == PVal::List || v->kind == PVal::Tuple) {
        for (size_t i = 0; i < v->seq.size(); ++i) {
            std::string p = prefix + "[" + std::to_string(i) + "]";
            collect_tensors(v->seq[i], p, data_by_key, fname, wkey, out);
        }
    }
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

}  // namespace

bool WCacheIndexer::index_pt_file(const std::string& pt_path, WCacheFileIndex* out, std::string* err) {
    int fd = ::open(pt_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "open failed: " + pt_path;
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        if (err) *err = "fstat failed: " + pt_path;
        return false;
    }

    std::vector<ZipEntry> entries;
    if (!read_zip_directory(fd, static_cast<uint64_t>(st.st_size), &entries, err)) {
        ::close(fd);
        return false;
    }

    const ZipEntry* pkl_ent = nullptr;
    std::unordered_map<std::string, ZipEntry> data_by_key;
    for (const auto& ze : entries) {
        if (ze.name.size() >= 8 && ze.name.substr(ze.name.size() - 8) == "data.pkl") {
            pkl_ent = &ze;
        }
        size_t dp = ze.name.find("/data/");
        if (dp != std::string::npos) {
            std::string k = ze.name.substr(dp + 6);
            data_by_key.emplace(std::move(k), ze);
        }
    }
    if (!pkl_ent || pkl_ent->method != 0) {
        ::close(fd);
        if (err) *err = "missing uncompressed data.pkl in " + pt_path;
        return false;
    }

    std::vector<uint8_t> pkl(static_cast<size_t>(pkl_ent->uncomp_size));
    bool rd_ok = pread_exact(fd, pkl.data(), pkl.size(), pkl_ent->data_offset);
    ::close(fd);
    if (!rd_ok) {
        if (err) *err = "pread data.pkl failed in " + pt_path;
        return false;
    }

    PickleVM vm(pkl.data(), pkl.size());
    PValPtr root = vm.run(err);
    if (!root) return false;

    namespace fs = std::filesystem;
    WCacheFileIndex res;
    res.file = fs::path(pt_path).filename().string();
    res.key = fs::path(pt_path).stem().string();
    collect_tensors(root, "", data_by_key, res.file, res.key, &res.tensors);
    for (const auto& t : res.tensors) {
        if (t.contiguous) res.total_bytes += t.nbytes;
    }
    *out = std::move(res);
    return true;
}

bool WCacheIndexer::index_directory(const std::string& wcache_dir,
                                    std::unordered_map<std::string, WCacheFileIndex>* out,
                                    size_t* total_tensors,
                                    uint64_t* total_bytes,
                                    std::string* err) {
    namespace fs = std::filesystem;
    if (!fs::exists(wcache_dir)) {
        if (err) *err = "wcache_dir does not exist: " + wcache_dir;
        return false;
    }
    out->clear();
    size_t tt = 0;
    uint64_t tb = 0;

    std::vector<fs::path> files;
    std::error_code ec;
    for (const auto& de : fs::directory_iterator(wcache_dir, ec)) {
        if (!de.is_regular_file()) continue;
        auto ext = de.path().extension().string();
        if (ext == ".pt" || ext == ".fprw") files.push_back(de.path());
    }
    std::sort(files.begin(), files.end());

    for (const auto& p : files) {
        WCacheFileIndex fi;
        bool ok = false;
        if (p.extension() == ".pt") {
            ok = index_pt_file(p.string(), &fi, nullptr);
        } else {
            ok = FprwFile::index_file(p.string(), &fi, nullptr);
        }
        if (ok && !fi.tensors.empty()) {
            tt += fi.tensors.size();
            tb += fi.total_bytes;
            out->emplace(fi.key, std::move(fi));
        }
    }
    if (total_tensors) *total_tensors = tt;
    if (total_bytes) *total_bytes = tb;
    return true;
}

bool WCacheIndexer::write_index_json(const std::string& wcache_dir,
                                     const std::unordered_map<std::string, WCacheFileIndex>& idx,
                                     const std::string& out_json_path,
                                     std::string* err) {
    std::ofstream ofs(out_json_path, std::ios::binary);
    if (!ofs) {
        if (err) *err = "cannot open for write: " + out_json_path;
        return false;
    }
    std::vector<std::string> keys;
    keys.reserve(idx.size());
    for (const auto& kv : idx) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());

    ofs << "{\"root\":\"" << json_escape(wcache_dir) << "\",\"keys\":{";
    for (size_t ki = 0; ki < keys.size(); ++ki) {
        const auto& fi = idx.at(keys[ki]);
        if (ki) ofs << ",";
        ofs << "\"" << json_escape(fi.key) << "\":{\"file\":\"" << json_escape(fi.file)
            << "\",\"total_bytes\":" << fi.total_bytes << ",\"tensors\":[";
        bool first = true;
        for (const auto& t : fi.tensors) {
            if (!t.contiguous) continue;
            if (!first) ofs << ",";
            first = false;
            ofs << "{\"name\":\"" << json_escape(t.name)
                << "\",\"offset\":" << t.offset
                << ",\"nbytes\":" << t.nbytes
                << ",\"dtype\":\"" << json_escape(t.dtype)
                << "\",\"shape\":[";
            for (size_t di = 0; di < t.shape.size(); ++di) {
                if (di) ofs << ",";
                ofs << t.shape[di];
            }
            ofs << "]}";
        }
        ofs << "]}";
    }
    ofs << "}}\n";
    return bool(ofs);
}

// ============================================================================
// Pure C++20 `.fprw` binary cache writer & reader
// ============================================================================

bool FprwFile::write(const std::string& path, const std::vector<WriteItem>& items, std::string* err) {
    auto align256 = [](uint64_t x) { return (x + 255u) & ~uint64_t(255u); };

    // Two-pass header sizing so offsets are exact file offsets
    auto build_hdr = [&](uint64_t data_base) {
        std::ostringstream oss;
        oss << "{\"tensors\":[";
        uint64_t cur = data_base;
        for (size_t i = 0; i < items.size(); ++i) {
            if (i) oss << ",";
            oss << "{\"name\":\"" << json_escape(items[i].name)
                << "\",\"dtype\":\"" << json_escape(items[i].dtype)
                << "\",\"offset\":" << cur
                << ",\"nbytes\":" << items[i].nbytes
                << ",\"shape\":[";
            for (size_t j = 0; j < items[i].shape.size(); ++j) {
                if (j) oss << ",";
                oss << items[i].shape[j];
            }
            oss << "]}";
            cur = align256(cur + items[i].nbytes);
        }
        oss << "]}";
        return oss.str();
    };

    std::string hdr = build_hdr(0);
    uint64_t data_base = align256(16 + hdr.size() + 64);
    hdr = build_hdr(data_base);
    if (16 + hdr.size() > data_base) {
        data_base = align256(16 + hdr.size() + 128);
        hdr = build_hdr(data_base);
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        if (err) *err = "FprwFile::write failed to open " + path;
        return false;
    }
    ofs.write("FPRW0001", 8);
    uint64_t hdr_len = hdr.size();
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));

    uint64_t pos = 16 + hdr.size();
    std::vector<char> zeros(256, 0);
    while (pos < data_base) {
        uint64_t take = std::min<uint64_t>(zeros.size(), data_base - pos);
        ofs.write(zeros.data(), static_cast<std::streamsize>(take));
        pos += take;
    }
    for (const auto& it : items) {
        if (it.nbytes > 0) {
            ofs.write(static_cast<const char*>(it.data), static_cast<std::streamsize>(it.nbytes));
            pos += it.nbytes;
        }
        uint64_t next = align256(pos);
        if (next > pos) {
            ofs.write(zeros.data(), static_cast<std::streamsize>(next - pos));
            pos = next;
        }
    }
    return bool(ofs);
}

bool FprwFile::index_file(const std::string& path, WCacheFileIndex* out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "FprwFile::index_file cannot open " + path;
        return false;
    }
    char magic[8];
    uint64_t hdr_len = 0;
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || std::memcmp(magic, "FPRW0001", 8) != 0 || hdr_len > (64u << 20)) {
        if (err) *err = "FprwFile: invalid header in " + path;
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    ifs.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) return false;

    namespace fs = std::filesystem;
    WCacheFileIndex res;
    res.file = fs::path(path).filename().string();
    res.key = fs::path(path).stem().string();

    // Parse compact {"tensors":[{...},...]}
    size_t p = hdr.find('[');
    if (p == std::string::npos) return false;
    ++p;
    auto skip_ws = [&]() { while (p < hdr.size() && std::isspace(static_cast<unsigned char>(hdr[p]))) ++p; };
    auto rd_str = [&]() {
        skip_ws();
        std::string s;
        if (p >= hdr.size() || hdr[p] != '"') return s;
        ++p;
        while (p < hdr.size() && hdr[p] != '"') {
            if (hdr[p] == '\\' && p + 1 < hdr.size()) ++p;
            s.push_back(hdr[p++]);
        }
        if (p < hdr.size()) ++p;
        return s;
    };
    auto rd_u64 = [&]() {
        skip_ws();
        char* end = nullptr;
        uint64_t v = std::strtoull(hdr.c_str() + p, &end, 10);
        p = static_cast<size_t>(end - hdr.c_str());
        return v;
    };

    while (p < hdr.size()) {
        skip_ws();
        if (hdr[p] == ']') break;
        if (hdr[p] == ',') { ++p; continue; }
        if (hdr[p] != '{') break;
        ++p;
        WCacheTensorEntry e;
        e.file = res.file;
        e.key = res.key;
        while (p < hdr.size()) {
            skip_ws();
            if (hdr[p] == '}') { ++p; break; }
            if (hdr[p] == ',') { ++p; continue; }
            std::string k = rd_str();
            skip_ws();
            if (p < hdr.size() && hdr[p] == ':') ++p;
            if (k == "name") e.name = rd_str();
            else if (k == "dtype") e.dtype = rd_str();
            else if (k == "offset") e.offset = rd_u64();
            else if (k == "nbytes") e.nbytes = rd_u64();
            else if (k == "shape") {
                skip_ws();
                if (p < hdr.size() && hdr[p] == '[') ++p;
                while (p < hdr.size()) {
                    skip_ws();
                    if (hdr[p] == ']') { ++p; break; }
                    if (hdr[p] == ',') { ++p; continue; }
                    e.shape.push_back(static_cast<int64_t>(rd_u64()));
                }
            }
        }
        res.total_bytes += e.nbytes;
        res.tensors.push_back(std::move(e));
    }
    *out = std::move(res);
    return true;
}

}  // namespace fpr::pure
