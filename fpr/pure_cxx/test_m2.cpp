#include "deepgemm_pure.h"
#include "engram_pure.h"
#include "wcache_pure.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace fpr::pure;

static int test_deepgemm_cache(const std::string& dg_dir) {
    std::printf("=== Test 1: Pure C++20 DeepGEMM Cubin Indexer (%s) ===\n", dg_dir.c_str());
    auto t0 = std::chrono::steady_clock::now();
    DeepGemmPure dg(dg_dir);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    size_t n_tot = dg.num_indexed_kernels();
    size_t n_norm = 0, n_batch = 0;
    for (const auto& sp : dg.specs()) {
        if (sp.gemm_type == DgGemmType::Normal) ++n_norm;
        else if (sp.gemm_type == DgGemmType::Batched) ++n_batch;
    }
    std::printf("  Indexed %zu cubins (Normal=%zu, Batched=%zu) in %.1f ms\n", n_tot, n_norm, n_batch, ms);
    if (n_tot == 0) {
        std::fprintf(stderr, "FAIL: expected >0 DeepGEMM cubins in %s\n", dg_dir.c_str());
        return 1;
    }

    // Check production DeepSeek-V4.1 shapes (e.g. wq_b/wo_b/sh1/batched einsum)
    struct Probe { DgGemmType gt; uint32_t M, N, K, G, sms; };
    const Probe probes[] = {
        {DgGemmType::Normal, 1024, 1792, 5120, 1, 128},
        {DgGemmType::Normal, 1024, 5120, 8192, 1, 128},
        {DgGemmType::Batched, 1024, 1024, 4096, 8, 128},
    };
    for (const auto& pr : probes) {
        const DgKernelSpec* sp = dg.select_kernel(pr.gt, pr.M, pr.N, pr.K, pr.G, pr.sms);
        if (!sp) {
            std::printf("  probe (%d, M=%u, N=%u, K=%u, G=%u): not cached\n", int(pr.gt), pr.M, pr.N, pr.K, pr.G);
        } else {
            std::printf("  probe (%d, M=%u, N=%u, K=%u, G=%u) -> BM=%u BN=%u BK=%u stages=%u sms=%u grid=%u smem=%u B\n",
                        int(pr.gt), pr.M, pr.N, pr.K, pr.G,
                        sp->block_m, sp->block_n, sp->block_k, sp->num_stages, sp->num_sms,
                        sp->grid_dim_x(pr.M, pr.N), sp->smem_bytes(pr.K));
        }
    }
    return 0;
}

static int test_engram(const std::string& model_dir, const std::string& tmap_npy) {
    std::printf("=== Test 2: Pure C++20 Engram Layout + PCG64 + NPY + /dev/shm ===\n");
    EngramLayout lay = EngramLayout::from_model_dir(model_dir, 4);

    // Exact bit-for-bit verification against NumPy PCG64 (np.random.default_rng(10007 * lid))
    static constexpr int64_t kExpectedMult[2][4] = {
        {76632096046245LL, 4839876093313LL, 35959672319349LL, 73987337458391LL},
        {67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL},
    };
    for (int li = 0; li < 2; ++li) {
        for (int sh = 0; sh < 4; ++sh) {
            if (lay.mult[li][sh] != kExpectedMult[li][sh]) {
                std::fprintf(stderr, "FAIL: PCG64 mult[%d][%d] got %lld expected %lld\n",
                             li, sh, (long long)lay.mult[li][sh], (long long)kExpectedMult[li][sh]);
                return 1;
            }
        }
    }
    std::printf("  Bit-exact NumPy SeedSequence+PCG64 multipliers verified (8/8 exact)!\n");

    // Verify prime sum matches num_embeddings in config.json
    for (int li = 0; li < 2; ++li) {
        int64_t sum = 0;
        for (int c = 0; c < kEngramNC; ++c) sum += lay.primes[li][c];
        if (sum != lay.num_embeddings[li]) {
            std::fprintf(stderr, "FAIL: layer %d prime sum %lld != config %lld\n",
                         lay.layer_ids[li], (long long)sum, (long long)lay.num_embeddings[li]);
            return 1;
        }
        std::printf("  Layer %d primes verified: 24 primes summing to %lld rows\n",
                    lay.layer_ids[li], (long long)sum);
    }

    auto tmap = load_token_map_npy(tmap_npy);
    auto hp = lay.to_hash_params(tmap);
    std::printf("  Loaded token_map.npy (%zu entries, pad_id=%d)\n", tmap.size(), hp.pad_id);

    // Inspect live /dev/shm Engram packed tables (header_only=true, LOCK_SH, zero GPU!)
    for (int li = 0; li < 2; ++li) {
        auto ht = EngramHostTable::open(lay.layer_ids[li], "/dev/shm", lay.num_embeddings[li], true);
        std::printf("  Verified live /dev/shm L%d table: %s (%lld rows, %.2f GiB, w_off=%zu)\n",
                    lay.layer_ids[li], ht->path().c_str(), (long long)ht->num_rows(),
                    double(ht->file_size()) / (1024.0 * 1024.0 * 1024.0), ht->w_offset());
    }
    return 0;
}

static int test_wcache(const std::string& wcache_dir) {
    std::printf("=== Test 3: Pure C++20 WCache ZIP+Pickle Indexer (%s) ===\n", wcache_dir.c_str());
    auto t0 = std::chrono::steady_clock::now();
    std::unordered_map<std::string, WCacheFileIndex> idx;
    size_t total_tensors = 0;
    uint64_t total_bytes = 0;
    std::string err;
    if (!WCacheIndexer::index_directory(wcache_dir, &idx, &total_tensors, &total_bytes, &err)) {
        std::fprintf(stderr, "FAIL: index_directory: %s\n", err.c_str());
        return 1;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  Indexed %zu wcache files (%zu tensors, %.2f GiB) in %.1f ms (ZERO Python / ZERO libtorch)!\n",
                idx.size(), total_tensors, double(total_bytes) / (1024.0 * 1024.0 * 1024.0), ms);

    if (idx.empty() || total_tensors < 100) {
        std::fprintf(stderr, "FAIL: too few indexed tensors (%zu)\n", total_tensors);
        return 1;
    }

    // Spot-check L0_r0_dense_v1
    auto it = idx.find("L0_r0_dense_v1");
    if (it != idx.end()) {
        std::printf("  Spot-check L0_r0_dense_v1: %zu tensors, %llu bytes:\n",
                    it->second.tensors.size(), (unsigned long long)it->second.total_bytes);
        for (const auto& t : it->second.tensors) {
            std::printf("    - %-12s dtype=%-10s offset=%-10llu nbytes=%-10llu contig=%d\n",
                        t.name.c_str(), t.dtype.c_str(),
                        (unsigned long long)t.offset, (unsigned long long)t.nbytes, int(t.contiguous));
        }
    }

    // Test .fprw binary cache roundtrip
    std::string tmp_fprw = "/tmp/fpr_pure_m2_roundtrip.fprw";
    std::vector<float> buf1(128, 1.5f);
    std::vector<uint16_t> buf2(64, 0x3f80);
    std::vector<FprwFile::WriteItem> items = {
        {"w1", "float32", {16, 8}, buf1.data(), buf1.size() * 4},
        {"w2", "bfloat16", {8, 8}, buf2.data(), buf2.size() * 2},
    };
    if (!FprwFile::write(tmp_fprw, items, &err)) {
        std::fprintf(stderr, "FAIL: FprwFile::write: %s\n", err.c_str());
        return 1;
    }
    WCacheFileIndex fi;
    if (!FprwFile::index_file(tmp_fprw, &fi, &err) || fi.tensors.size() != 2 ||
        fi.tensors[0].offset % 256 != 0 || fi.tensors[1].offset % 256 != 0) {
        std::fprintf(stderr, "FAIL: FprwFile::index_file roundtrip: %s\n", err.c_str());
        return 1;
    }
    std::filesystem::remove(tmp_fprw);
    std::printf("  Verified .fprw binary cache write + 256B-aligned read roundtrip OK!\n");
    return 0;
}

int main(int argc, char** argv) {
    try {
        std::string dg_dir = (argc >= 2) ? argv[1] : "/data/claude-ds/r8_stage/cache/deepgemm/cache";
        std::string model_dir = (argc >= 3) ? argv[2] : "/home/dachtuer/claude-ds/model";
        std::string tmap_npy = (argc >= 4) ? argv[3] : "/data/claude-ds/r8_stage/ds41h/fpr/kernels/engram/cache/token_map.npy";
        std::string wcache_dir = (argc >= 5) ? argv[4] : "/data/claude-ds/r8_stage/wcache_official";

        if (test_deepgemm_cache(dg_dir) != 0) return 1;
        if (test_engram(model_dir, tmap_npy) != 0) return 1;
        if (test_wcache(wcache_dir) != 0) return 1;
        std::printf("ALL M2 CPU TESTS PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
}
