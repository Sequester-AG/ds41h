#include "engram_pure.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace fpr::pure {

namespace {

// Deterministic Miller-Rabin primality test matching engram.py::_is_prime.
bool is_prime_i64(int64_t n) {
    if (n < 2) return false;
    static constexpr int64_t kSmall[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int64_t p : kSmall) {
        if (n % p == 0) return n == p;
    }
    int64_t d = n - 1;
    int r = 0;
    while ((d & 1) == 0) {
        d >>= 1;
        ++r;
    }
    auto mod_pow = [](int64_t base, int64_t exp, int64_t mod) -> int64_t {
        __int128 res = 1;
        __int128 b = base % mod;
        while (exp > 0) {
            if (exp & 1) res = (res * b) % mod;
            b = (b * b) % mod;
            exp >>= 1;
        }
        return static_cast<int64_t>(res);
    };
    static constexpr int64_t kBases[] = {2, 7, 61};
    for (int64_t a : kBases) {
        if (a >= n) continue;
        int64_t x = mod_pow(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int i = 0; i < r - 1; ++i) {
            x = static_cast<int64_t>((__int128(x) * x) % n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

// ============================================================================
// Exact NumPy SeedSequence + PCG64 (XSL-RR-128/64) + bounded uint64 generator
// Reproduces `np.random.default_rng(seed).integers(0, bound, size=(n,), dtype=np.int64)`
// bit-for-bit with zero Python/NumPy dependency.
// ============================================================================

struct NumpySeedSequence {
    static constexpr uint32_t INIT_A = 0x43b0d7e5u;
    static constexpr uint32_t MULT_A = 0x931e8875u;
    static constexpr uint32_t INIT_B = 0x8b51f9ddu;
    static constexpr uint32_t MULT_B = 0x58f38dedu;
    static constexpr uint32_t MIX_MULT_L = 0xca01f9ddu;
    static constexpr uint32_t MIX_MULT_R = 0x4973f715u;
    static constexpr uint32_t XSHIFT = 16u;

    uint32_t pool[4] = {};

    static uint32_t hashmix(uint32_t& hash_const, uint32_t value) {
        value ^= hash_const;
        hash_const *= MULT_A;
        value *= hash_const;
        value ^= value >> XSHIFT;
        return value;
    }

    static uint32_t mix(uint32_t x, uint32_t y) {
        uint32_t result = MIX_MULT_L * x - MIX_MULT_R * y;
        result ^= result >> XSHIFT;
        return result;
    }

    explicit NumpySeedSequence(uint64_t seed) {
        uint32_t entropy[2] = {uint32_t(seed & 0xFFFFFFFFu), uint32_t(seed >> 32)};
        size_t n_ent = (entropy[1] != 0) ? 2 : 1;
        uint32_t hc = INIT_A;
        for (int i = 0; i < 4; ++i) {
            pool[i] = hashmix(hc, (size_t(i) < n_ent) ? entropy[i] : 0u);
        }
        for (int i_src = 0; i_src < 4; ++i_src) {
            for (int i_dst = 0; i_dst < 4; ++i_dst) {
                if (i_src != i_dst) {
                    pool[i_dst] = mix(pool[i_dst], hashmix(hc, pool[i_src]));
                }
            }
        }
    }

    void generate_state(uint32_t* out, int n) const {
        uint32_t hc = INIT_B;
        for (int i = 0; i < n; ++i) {
            uint32_t v = pool[i % 4];
            v ^= hc;
            hc *= MULT_B;
            v *= hc;
            v ^= v >> XSHIFT;
            out[i] = v;
        }
    }
};

struct NumpyPCG64 {
    using u128 = unsigned __int128;
    static constexpr u128 kMult = (u128(2549297995355413924ULL) << 64) | u128(4865540595714422341ULL);

    u128 state = 0;
    u128 inc = 0;

    static uint64_t rotr64(uint64_t v, unsigned int rot) {
        return (v >> rot) | (v << ((-rot) & 63u));
    }

    void step() { state = state * kMult + inc; }

    explicit NumpyPCG64(uint64_t seed) {
        NumpySeedSequence ss(seed);
        uint32_t words[8] = {};
        ss.generate_state(words, 8);
        auto make_u128 = [&](int off) -> u128 {
            uint64_t lo = uint64_t(words[off]) | (uint64_t(words[off + 1]) << 32);
            uint64_t hi = uint64_t(words[off + 2]) | (uint64_t(words[off + 3]) << 32);
            // NumPy PCG64 uses generate_state(4, uint64): state = (w[0]<<64)|w[1], inc = (w[2]<<64)|w[3]
            return (u128(lo) << 64) | u128(hi);
        };
        u128 init_state = make_u128(0);
        u128 init_seq = make_u128(4);
        state = 0;
        inc = (init_seq << 1) | u128(1);
        step();
        state += init_state;
        step();
    }

    uint64_t next_u64() {
        step();
        uint64_t xorshifted = uint64_t(state >> 64) ^ uint64_t(state);
        unsigned int rot = static_cast<unsigned int>(state >> 122);
        return rotr64(xorshifted, rot);
    }

    // Matches NumPy random_bounded_uint64 (Lemire's method, Generator.integers(0, bound)).
    int64_t next_bounded_i64(int64_t bound) {
        if (bound <= 1) return 0;
        uint64_t range = static_cast<uint64_t>(bound);
        u128 m = u128(next_u64()) * u128(range);
        uint64_t leftover = static_cast<uint64_t>(m);
        if (leftover < range) {
            uint64_t threshold = (uint64_t(0) - range) % range;
            while (leftover < threshold) {
                m = u128(next_u64()) * u128(range);
                leftover = static_cast<uint64_t>(m);
            }
        }
        return static_cast<int64_t>(m >> 64);
    }
};

// Minimal JSON helpers for config.json parsing (zero external deps).
int64_t extract_json_int(const std::string& json, const std::string& key, int64_t fallback = -1) {
    std::string pat = "\"" + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return fallback;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return fallback;
    ++p;
    while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
    return std::strtoll(json.c_str() + p, nullptr, 10);
}

std::vector<int64_t> extract_json_int_array(const std::string& json, const std::string& key) {
    std::vector<int64_t> out;
    std::string pat = "\"" + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return out;
    p = json.find('[', p + pat.size());
    if (p == std::string::npos) return out;
    size_t end = json.find(']', p);
    if (end == std::string::npos) return out;
    const char* cur = json.c_str() + p + 1;
    const char* stop = json.c_str() + end;
    while (cur < stop) {
        while (cur < stop && !std::isdigit(static_cast<unsigned char>(*cur)) && *cur != '-') ++cur;
        if (cur >= stop) break;
        char* next = nullptr;
        out.push_back(std::strtoll(cur, &next, 10));
        cur = next;
    }
    return out;
}

}  // namespace

EngramLayout EngramLayout::from_model_dir(const std::string& model_dir, int tp) {
    std::string cfg_path = (std::filesystem::path(model_dir) / "config.json").string();
    std::ifstream ifs(cfg_path);
    if (!ifs) {
        throw std::runtime_error("EngramLayout: failed to open " + cfg_path);
    }
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    // Prefer text_config sub-object if present
    size_t tc_pos = body.find("\"text_config\"");
    std::string scope = (tc_pos != std::string::npos) ? body.substr(tc_pos) : body;

    auto ids64 = extract_json_int_array(scope, "engram_layer_ids");
    auto num_emb = extract_json_int_array(scope, "engram_num_embeddings");
    int n_heads = static_cast<int>(extract_json_int(scope, "engram_n_heads", 8));
    int max_ng = static_cast<int>(extract_json_int(scope, "engram_max_ngram_size", 4));
    int64_t vocab_size = extract_json_int(scope, "engram_vocab_size", 16000000);
    int comp_vocab = static_cast<int>(extract_json_int(scope, "engram_compressed_vocab_size", 99092));
    int pad_id = static_cast<int>(extract_json_int(scope, "engram_pad_token_id", 2));

    if (ids64.size() != kEngramNL || max_ng != kEngramNG || (max_ng - 1) * n_heads != kEngramNC) {
        throw std::runtime_error("EngramLayout: unexpected Engram config geometry");
    }

    EngramLayout lay;
    lay.compressed_vocab = comp_vocab;
    lay.pad_token_id = pad_id;
    lay.num_embeddings = num_emb;
    for (int64_t lid : ids64) lay.layer_ids.push_back(static_cast<int>(lid));

    std::unordered_set<int64_t> seen;
    for (int li = 0; li < kEngramNL; ++li) {
        int col = 0;
        for (int ng = 0; ng < max_ng - 1; ++ng) {
            int64_t cur = vocab_size - 1;
            for (int h = 0; h < n_heads; ++h) {
                ++cur;
                while (!is_prime_i64(cur) || seen.count(cur)) ++cur;
                seen.insert(cur);
                lay.primes[li][col++] = cur;
            }
        }
        int64_t acc = 0;
        for (int c = 0; c < kEngramNC; ++c) {
            lay.offsets[li][c] = acc;
            acc += lay.primes[li][c];
        }
    }

    int64_t bound = std::max<int64_t>(1, (INT64_MAX / comp_vocab) / 2);
    for (int li = 0; li < kEngramNL; ++li) {
        NumpyPCG64 rng(static_cast<uint64_t>(10007LL * lay.layer_ids[li]));
        for (int sh = 0; sh < kEngramNG; ++sh) {
            lay.mult[li][sh] = rng.next_bounded_i64(bound) * 2 + 1;
        }
    }

    int part = (kEngramNC + tp - 1) / tp;
    for (int li = 0; li < kEngramNL; ++li) {
        for (int c = 0; c < kEngramNC; ++c) {
            int r = c / part;
            int64_t lo_sum = 0, hi_sum = 0;
            for (int k = 0; k < r * part && k < kEngramNC; ++k) lo_sum += lay.primes[li][k];
            for (int k = 0; k < (r + 1) * part && k < kEngramNC; ++k) hi_sum += lay.primes[li][k];
            lay.lo[li][c] = lo_sum;
            lay.hi[li][c] = hi_sum;
        }
    }
    return lay;
}

EngramHashParams EngramLayout::to_hash_params(const std::vector<int32_t>& token_map) const {
    EngramHashParams hp;
    std::memcpy(hp.mult, mult, sizeof(mult));
    std::memcpy(hp.prime, primes, sizeof(primes));
    std::memcpy(hp.off, offsets, sizeof(offsets));
    hp.vocab = static_cast<int32_t>(token_map.size());
    hp.pad_id = (pad_token_id >= 0 && pad_token_id < hp.vocab) ? token_map[pad_token_id] : pad_token_id;
    return hp;
}

std::vector<int32_t> load_token_map_npy(const std::string& npy_path) {
    std::ifstream ifs(npy_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("load_token_map_npy: cannot open " + npy_path);
    }
    uint8_t magic[8] = {};
    ifs.read(reinterpret_cast<char*>(magic), 8);
    if (!ifs || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("load_token_map_npy: bad .npy magic in " + npy_path);
    }
    uint8_t major = magic[6];
    uint32_t hdr_len = 0;
    if (major == 1) {
        uint16_t h16 = 0;
        ifs.read(reinterpret_cast<char*>(&h16), 2);
        hdr_len = h16;
    } else {
        ifs.read(reinterpret_cast<char*>(&hdr_len), 4);
    }
    std::string hdr(hdr_len, '\0');
    ifs.read(hdr.data(), hdr_len);
    if (hdr.find("<i4") == std::string::npos && hdr.find("int32") == std::string::npos) {
        throw std::runtime_error("load_token_map_npy: expected int32 (<i4) dtype");
    }
    // Extract shape (N,)
    size_t sp = hdr.find("shape");
    size_t lp = hdr.find('(', sp);
    size_t rp = hdr.find(')', lp);
    if (sp == std::string::npos || lp == std::string::npos || rp == std::string::npos) {
        throw std::runtime_error("load_token_map_npy: malformed header shape");
    }
    size_t n = std::strtoull(hdr.c_str() + lp + 1, nullptr, 10);
    std::vector<int32_t> out(n);
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(int32_t)));
    if (!ifs) {
        throw std::runtime_error("load_token_map_npy: truncated payload");
    }
    return out;
}

// ============================================================================
// EngramHostTable (/dev/shm/ds41h_engram_L{layer}_packed_*.bin)
// ============================================================================

EngramHostTable::~EngramHostTable() {
    cuda_unregister();
    if (base_ && base_ != MAP_FAILED) {
        munmap(base_, map_size_);
    }
    if (fd_ >= 0) {
        flock(fd_, LOCK_UN);
        close(fd_);
    }
}

std::unique_ptr<EngramHostTable> EngramHostTable::open(int layer,
                                                       const std::string& shm_dir,
                                                       int64_t expected_rows,
                                                       bool header_only) {
    namespace fs = std::filesystem;
    std::string prefix = "ds41h_engram_L" + std::to_string(layer) + "_packed_";
    std::vector<fs::path> cands;
    std::error_code ec;
    for (const auto& de : fs::directory_iterator(shm_dir, ec)) {
        std::string fn = de.path().filename().string();
        if (fn.rfind(prefix, 0) == 0 && fn.size() > 4 && fn.substr(fn.size() - 4) == ".bin") {
            cands.push_back(de.path());
        }
    }
    if (cands.empty()) {
        throw std::runtime_error("EngramHostTable: no packed table for layer " + std::to_string(layer) + " in " + shm_dir);
    }
    std::sort(cands.begin(), cands.end());

    auto t = std::make_unique<EngramHostTable>();
    t->path_ = cands[0].string();
    int open_flags = header_only ? O_RDONLY : O_RDWR;
    t->fd_ = ::open(t->path_.c_str(), open_flags);
    if (t->fd_ < 0) {
        throw std::runtime_error("EngramHostTable: open failed: " + t->path_);
    }
    if (flock(t->fd_, LOCK_SH) != 0) {
        throw std::runtime_error("EngramHostTable: flock(LOCK_SH) failed: " + t->path_);
    }
    struct stat st {};
    if (fstat(t->fd_, &st) != 0 || st.st_size < 4096) {
        throw std::runtime_error("EngramHostTable: invalid file size: " + t->path_);
    }
    t->size_ = static_cast<size_t>(st.st_size);
    t->map_size_ = header_only ? 4096u : t->size_;
    int prot = header_only ? PROT_READ : (PROT_READ | PROT_WRITE);
    void* mem = mmap(nullptr, t->map_size_, prot, MAP_SHARED, t->fd_, 0);
    if (mem == MAP_FAILED) {
        throw std::runtime_error("EngramHostTable: mmap failed: " + t->path_);
    }
    t->base_ = static_cast<uint8_t*>(mem);

    // Validate DS41HENG header (matches engram.py::_GEOM = "<IIQIIQQQQQ")
    if (std::memcmp(t->base_, "DS41HENG", 8) != 0) {
        throw std::runtime_error("EngramHostTable: bad magic in " + t->path_);
    }
    auto rd_u32 = [&](size_t off) { uint32_t v; std::memcpy(&v, t->base_ + off, 4); return v; };
    auto rd_u64 = [&](size_t off) { uint64_t v; std::memcpy(&v, t->base_ + off, 8); return v; };

    uint32_t layout = rd_u32(12);
    uint64_t nrows = rd_u64(16);
    uint32_t dim = rd_u32(24);
    uint32_t sdim = rd_u32(28);
    uint64_t w_off = rd_u64(32);
    uint64_t s_off = rd_u64(40);
    uint64_t w_stride = rd_u64(48);
    uint32_t ready = rd_u32(120);
    uint32_t key_len = rd_u32(128);
    uint32_t n_sh = rd_u32(1024);

    if (layout != 1 || dim != kEngramDim || sdim != 8 ||
        w_stride != kEngramPackedStride || s_off != w_off + kEngramDim) {
        throw std::runtime_error("EngramHostTable: unexpected packed layout in " + t->path_);
    }
    if (ready != 0xA5A5A5A5u) {
        throw std::runtime_error("EngramHostTable: header not ready in " + t->path_);
    }
    for (uint32_t i = 0; i < 2 * n_sh; ++i) {
        if (t->base_[1028 + i] != 2) {
            throw std::runtime_error("EngramHostTable: incomplete shard in " + t->path_);
        }
    }
    if (expected_rows > 0 && static_cast<int64_t>(nrows) != expected_rows) {
        throw std::runtime_error("EngramHostTable: row count mismatch in " + t->path_);
    }

    t->rows_ = static_cast<int64_t>(nrows);
    t->w_off_ = static_cast<size_t>(w_off);
    if (key_len > 0 && 132 + key_len <= 1024) {
        t->key_.assign(reinterpret_cast<const char*>(t->base_ + 132), key_len);
    }
    return t;
}

double EngramHostTable::cuda_register(int num_threads, size_t chunk_bytes) {
    if (!base_ || map_size_ < size_) {
        throw std::runtime_error("EngramHostTable::cuda_register requires full mmap");
    }
    if (!reg_chunks_.empty()) return 0.0;

    auto t0 = std::chrono::steady_clock::now();
    size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    size_t step = std::max(page, (chunk_bytes / page) * page);

    std::vector<std::pair<void*, size_t>> slices;
    for (size_t off = 0; off < size_; off += step) {
        size_t len = std::min(step, size_ - off);
        slices.emplace_back(base_ + off, len);
    }

    std::atomic<size_t> next{0};
    std::atomic<int> first_err{0};
    int nt = std::max(1, std::min(num_threads, static_cast<int>(slices.size())));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int i = 0; i < nt; ++i) {
        workers.emplace_back([&]() {
            for (;;) {
                size_t idx = next.fetch_add(1);
                if (idx >= slices.size() || first_err.load() != 0) break;
                cudaError_t err = cudaHostRegister(
                    slices[idx].first, slices[idx].second,
                    cudaHostRegisterMapped | cudaHostRegisterPortable);
                if (err != cudaSuccess) {
                    first_err.store(static_cast<int>(err));
                    break;
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (first_err.load() != 0) {
        for (const auto& s : slices) cudaHostUnregister(s.first);
        throw std::runtime_error("EngramHostTable::cudaHostRegister failed (cudaError=" +
                                 std::to_string(first_err.load()) + ")");
    }
    reg_chunks_.reserve(slices.size());
    for (const auto& s : slices) reg_chunks_.push_back(s.first);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

void EngramHostTable::cuda_unregister() {
    for (void* p : reg_chunks_) {
        cudaHostUnregister(p);
    }
    reg_chunks_.clear();
}

void* EngramHostTable::rec0_device() const {
    if (!base_ || reg_chunks_.empty()) return nullptr;
    void* dptr = nullptr;
    if (cudaHostGetDevicePointer(&dptr, base_ + w_off_, 0) != cudaSuccess) return nullptr;
    return dptr;
}

}  // namespace fpr::pure
