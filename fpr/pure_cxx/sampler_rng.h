#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define FPR_HD __host__ __device__ __forceinline__
#else
#define FPR_HD inline
#endif

namespace fpr::pure {

constexpr float kTlRandMin = 4.6566127342e-10f;
constexpr int64_t kDraftNoiseSalt = int64_t(1) << 30;

FPR_HD uint32_t umulhi32(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__)
    return __umulhi(a, b);
#else
    return static_cast<uint32_t>((uint64_t(a) * uint64_t(b)) >> 32);
#endif
}

// Exact bit-for-bit match to Triton's triton/language/random.py philox(n_rounds=10) + rand.
FPR_HD uint32_t philox_randint_u32(int64_t seed_i64, int64_t offset_i64) {
    constexpr uint32_t PHILOX_KEY_A = 0x9E3779B9u;
    constexpr uint32_t PHILOX_KEY_B = 0xBB67AE85u;
    constexpr uint32_t PHILOX_ROUND_A = 0xD2511F53u;
    constexpr uint32_t PHILOX_ROUND_B = 0xCD9E8D57u;

    uint64_t seed = static_cast<uint64_t>(seed_i64);
    uint64_t off = static_cast<uint64_t>(offset_i64);
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFu);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(off & 0xFFFFFFFFu);
    uint32_t c1 = static_cast<uint32_t>(off >> 32);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;

#if defined(__CUDA_ARCH__)
    #pragma unroll
#endif
    for (int r = 0; r < 10; ++r) {
        uint32_t _c0 = c0;
        uint32_t _c2 = c2;
        c0 = umulhi32(PHILOX_ROUND_B, _c2) ^ c1 ^ k0;
        c2 = umulhi32(PHILOX_ROUND_A, _c0) ^ c3 ^ k1;
        c1 = PHILOX_ROUND_B * _c2;
        c3 = PHILOX_ROUND_A * _c0;
        k0 += PHILOX_KEY_A;
        k1 += PHILOX_KEY_B;
    }
    return c0;
}

FPR_HD float tl_rand32(int64_t seed, int64_t offset, bool includes_zero = false) {
    uint32_t raw = philox_randint_u32(seed, offset);
    int32_t xi = static_cast<int32_t>(raw);
    int32_t folded = (xi < 0) ? (~xi) : xi;  // exact two's complement of (-xi - 1)
    float u = static_cast<float>(folded) * 4.6566127342e-10f;
    if (!includes_zero && u < kTlRandMin) {
        u = kTlRandMin;
    }
    return u;
}

FPR_HD uint32_t murmur3_rotl32(uint32_t v, int shift) {
    return (v << shift) | (v >> (32 - shift));
}

FPR_HD uint32_t murmur3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = murmur3_rotl32(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = murmur3_rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

FPR_HD uint32_t murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

// Exact bit-for-bit match to vLLM gpu/sample/gumbel.py::murmur3_hash32.
FPR_HD uint32_t murmur3_hash32(int64_t seed_i64, int64_t pos_i64, uint32_t offset, uint32_t domain = 0u) {
    uint64_t seed = static_cast<uint64_t>(seed_i64);
    uint64_t pos = static_cast<uint64_t>(pos_i64);
    uint32_t h = domain;
    h = murmur3_mix(h, static_cast<uint32_t>(seed & 0xFFFFFFFFu));
    h = murmur3_mix(h, static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFu));
    h = murmur3_mix(h, static_cast<uint32_t>(pos & 0xFFFFFFFFu));
    h = murmur3_mix(h, offset);
    return murmur3_fmix32(h ^ 16u);
}

// Exact bit-for-bit match to vLLM gpu/sample/gumbel.py::murmur3_uniform32.
FPR_HD float murmur3_uniform32(int64_t seed, int64_t pos, uint32_t offset) {
    uint32_t r = murmur3_hash32(seed, pos, offset, 0u);
    int32_t hi16 = static_cast<int32_t>(r >> 16);
    int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
    return static_cast<float>(hi16) * 1.52587890625e-05f +
           (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

// Exact match to vLLM gpu/sample/gumbel.py::_log1p_neg_stable.
FPR_HD float log1p_neg_stable(float value) {
    float p = 1.0f / 8.0f;
    p = 1.0f / 7.0f + value * p;
    p = 1.0f / 6.0f + value * p;
    p = 1.0f / 5.0f + value * p;
    p = 1.0f / 4.0f + value * p;
    p = 1.0f / 3.0f + value * p;
    p = 1.0f / 2.0f + value * p;
    p = 1.0f + value * p;
    float series = -value * p;
    float direct = logf(fmaxf(1.0f - value, 5.960464477539063e-08f));
    return (value < 0.25f) ? series : direct;
}

// Precompute the 3 loop-invariant Murmur3 rounds for (seed, pos, is_drafting) once per row.
FPR_HD uint32_t murmur3_hash32_prefix(int64_t seed_i64, int64_t pos_i64, bool is_drafting, uint32_t domain = 0u) {
    if (is_drafting) pos_i64 += kDraftNoiseSalt;
    uint64_t seed = static_cast<uint64_t>(seed_i64);
    uint64_t pos = static_cast<uint64_t>(pos_i64);
    uint32_t h = domain;
    h = murmur3_mix(h, static_cast<uint32_t>(seed & 0xFFFFFFFFu));
    h = murmur3_mix(h, static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFu));
    h = murmur3_mix(h, static_cast<uint32_t>(pos & 0xFFFFFFFFu));
    return h;
}

FPR_HD float gumbel_noise32_from_prefix(uint32_t h_base, uint32_t token_id) {
    uint32_t r = murmur3_fmix32(murmur3_mix(h_base, token_id) ^ 16u);
    int32_t hi16 = static_cast<int32_t>(r >> 16);
    int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
    float u = static_cast<float>(hi16) * 1.52587890625e-05f +
              (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
    return -logf(-log1p_neg_stable(u));
}

FPR_HD float gumbel_noise32(int64_t seed, int64_t pos, uint32_t token_id, bool is_drafting) {
    return gumbel_noise32_from_prefix(murmur3_hash32_prefix(seed, pos, is_drafting, 0u), token_id);
}

}  // namespace fpr::pure

#undef FPR_HD
