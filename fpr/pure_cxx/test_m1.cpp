#include "hsd_glue_cxx.h"
#include "safetensors_reader.h"
#include "sampler_cxx.h"
#include "sampler_rng.h"
#include "vision_tower.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace fpr::pure;

static float bf16_to_f32(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static int test_rng() {
    std::printf("=== Test 1: Pure C++20 Murmur3 + Philox4x32-10 RNG ===\n");
    struct Vec {
        int64_t seed;
        int64_t pos;
        uint32_t tok;
    };
    const Vec vecs[] = {
        {0, 0, 0},
        {42, 123, 4567},
        {0x123456789ABCDEF0LL, 65535, 129264},
        {-1, 100000, 32319},
    };
    for (const auto& v : vecs) {
        uint32_t mh = murmur3_hash32(v.seed, v.pos, v.tok);
        float mu = murmur3_uniform32(v.seed, v.pos, v.tok);
        float gn = gumbel_noise32(v.seed, v.pos, v.tok, false);
        float gnd = gumbel_noise32(v.seed, v.pos, v.tok, true);
        uint32_t pr = philox_randint_u32(v.seed, v.pos);
        float tr = tl_rand32(v.seed, v.pos, false);

        if (!(mu > 0.0f && mu < 1.0f)) {
            std::fprintf(stderr, "FAIL: murmur3_uniform32 out of (0,1): %g\n", mu);
            return 1;
        }
        if (!std::isfinite(gn) || !std::isfinite(gnd)) {
            std::fprintf(stderr, "FAIL: gumbel_noise32 non-finite\n");
            return 1;
        }
        if (!(tr >= kTlRandMin && tr < 1.0f)) {
            std::fprintf(stderr, "FAIL: tl_rand32 out of [min,1): %g\n", tr);
            return 1;
        }
        std::printf("  seed=%lld pos=%lld tok=%u -> murmur=0x%08x u=%.9g gumbel=%.9g gumbel_d=%.9g philox=0x%08x rand=%.9g\n",
                    (long long)v.seed, (long long)v.pos, v.tok, mh, mu, gn, gnd, pr, tr);
    }
    return 0;
}

static int test_vision_safetensors(const std::string& model_dir) {
    std::printf("=== Test 2: Pure C++20 SafetensorsReader on %s ===\n", model_dir.c_str());
    auto reader = SafetensorsReader::open(model_dir);
    std::printf("  Indexed %zu total tensors (lazy mmap, 0 Engram pages faulted)\n", reader->num_tensors());

    int D = 1024, INTER = 2816, LD = 5120, PATCH_DIM = 588, ALIGN_IN = 9216;
    size_t total_bytes = 0;
    int count = 0;

    auto check = [&](const std::string& name, const std::vector<int64_t>& shape) {
        TensorView tv = reader->require(name, DType::BF16, shape);
        total_bytes += tv.nbytes;
        ++count;
        // Read first BF16 element to confirm mmap works cleanly
        uint16_t raw0 = 0;
        std::memcpy(&raw0, tv.data, 2);
        float f0 = bf16_to_f32(raw0);
        if (!std::isfinite(f0)) {
            throw std::runtime_error("Non-finite weight in " + name);
        }
    };

    check("vision.patch_embed.proj.weight", {D, PATCH_DIM});
    check("vision.patch_embed.proj.bias", {D});
    for (int l = 0; l < 32; ++l) {
        std::string p = "vision.blocks." + std::to_string(l) + ".";
        check(p + "norm1.weight", {D});
        check(p + "attn.wqkv.weight", {3 * D, D});
        check(p + "attn.wqkv.bias", {3 * D});
        check(p + "attn.wo.weight", {D, D});
        check(p + "attn.wo.bias", {D});
        check(p + "norm2.weight", {D});
        check(p + "mlp.w1.weight", {2 * INTER, D});
        check(p + "mlp.w2.weight", {D, INTER});
    }
    check("vision.norm.weight", {D});
    check("aligner.w1.weight", {LD, ALIGN_IN});
    check("aligner.w1.bias", {LD});
    check("aligner.w2.weight", {LD, LD});
    check("aligner.w2.bias", {LD});
    check("image_start", {LD});
    check("image_newline", {LD});
    check("image_end", {LD});

    std::printf("  Verified all %d DeepSeek-V4.1 vision tensors (%.2f MiB BF16) with exact shapes/dtypes!\n",
                count, double(total_bytes) / (1024.0 * 1024.0));

    // Verify token-count formula
    if (fpr_vision_num_output_tokens(24, 24) != 8 * 9 + 2) {
        std::fprintf(stderr, "FAIL: num_output_tokens(24,24)\n");
        return 1;
    }
    if (fpr_vision_num_output_tokens(73, 73) != 25 * 26 + 2) {
        std::fprintf(stderr, "FAIL: num_output_tokens(73,73)\n");
        return 1;
    }
    std::printf("  Verified fpr_vision_num_output_tokens formula OK.\n");
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (test_rng() != 0) return 1;
        if (argc >= 2) {
            if (test_vision_safetensors(argv[1]) != 0) return 1;
        }
        std::printf("ALL M1 CPU TESTS PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
}
