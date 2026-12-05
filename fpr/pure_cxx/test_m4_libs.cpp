// test_m4_libs.cpp -- CPU-only dlopen & C-ABI verification of libfpr_dg_pure.so and libfpr_flashmla_pure.so
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "fpr_cabi.h"

using TableFn = const FprExtTable* (*)();
using DgInitFn = int (*)(const char*);

static bool check_lib(const std::string& path, const char* sym, const char* expected_ext, int expected_fns) {
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "FAIL dlopen(%s): %s\n", path.c_str(), dlerror());
        return false;
    }
    auto fn = reinterpret_cast<TableFn>(dlsym(h, sym));
    if (!fn) {
        std::fprintf(stderr, "FAIL dlsym(%s, %s): %s\n", path.c_str(), sym, dlerror());
        return false;
    }
    const FprExtTable* t = fn();
    if (!t || t->abi_version != FPR_CABI_VERSION || std::strcmp(t->ext, expected_ext) != 0 || t->n_fns != expected_fns) {
        std::fprintf(stderr, "FAIL table mismatch for %s\n", path.c_str());
        return false;
    }
    std::printf("  OK %-22s (ext=%-10s abi=%d n_fns=%d):", path.c_str(), t->ext, t->abi_version, t->n_fns);
    for (int i = 0; i < t->n_fns; ++i) {
        std::printf(" %s(%lldB)", t->fns[i].name, (long long)t->fns[i].args_size);
    }
    std::printf("\n");

    if (std::strcmp(expected_ext, "dg") == 0) {
        auto init_fn = reinterpret_cast<DgInitFn>(dlsym(h, "fpr_dg_pure_init_cache"));
        if (!init_fn) {
            std::fprintf(stderr, "FAIL dlsym fpr_dg_pure_init_cache\n");
            return false;
        }
        int rc = init_fn("/data/claude-ds/r8_stage/cache/deepgemm/cache");
        if (rc != FPR_OK) {
            std::fprintf(stderr, "FAIL fpr_dg_pure_init_cache rc=%d\n", rc);
            return false;
        }
        std::printf("  OK fpr_dg_pure_init_cache loaded production DeepGEMM cubin cache!\n");
    }
    return true;
}

int main(int argc, char** argv) {
    std::string dir = (argc > 1) ? argv[1] : ".";
    bool ok = true;
    ok &= check_lib(dir + "/libfpr_dg_pure.so", "fpr_dg_table", "dg", 2);
    ok &= check_lib(dir + "/libfpr_flashmla_pure.so", "fpr_flashmla_table", "flashmla", 3);
    if (!ok) return 1;
    std::printf("ALL M4 PURE C-ABI LIBRARIES (DeepGEMM + FlashMLA) PASSED (ZERO Python / ZERO libtorch)!\n");
    return 0;
}
