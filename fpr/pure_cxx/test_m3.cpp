#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "kernel_registry.h"

struct FprFnEntry {
    const char* name;
    int (*fn)(const void*);
    int64_t (*ws_bytes)(const void*);
    int64_t args_size;
};

struct FprExtTable {
    int abi_version;
    const char* ext;
    const char* src_md5;
    int n_fns;
    const FprFnEntry* fns;
};

using TableFn = const FprExtTable* (*)();

int main(int argc, char** argv) {
    std::string dir = (argc >= 2) ? argv[1] : ".";
    struct Spec {
        const char* lib;
        const char* sym;
    };
    const std::vector<Spec> specs = {
        {"pagecopy", "fpr_pagecopy_table"},
        {"p1", "fpr_p1_table"},
        {"tail_gather", "fpr_tail_gather_table"},
        {"d13tail", "fpr_d13tail_table"},
        {"hsdprep", "fpr_hsdprep_table"},
        {"rowexp", "fpr_rowexp_table"},
        {"attn_dense", "fpr_attn_dense_table"},
        {"gatherk", "fpr_gatherk_table"},
        {"ropeq64", "fpr_ropeq64_table"},
        {"w8a16", "fpr_w8a16_table"},
        {"ctx3", "fpr_ctx3_table"},
        {"dtail", "fpr_dtail_table"},
        {"rtag", "fpr_rtag_table"},
        {"xg", "fpr_xg_table"},
        {"engram", "fpr_engram_table"},
        {"comm", "fpr_comm_table"},
        {"comm_c1", "fpr_comm_c1_table"},
        {"mhc", "fpr_mhc_table"},
        {"mhcf", "fpr_mhcf_table"},
        {"idx2f_tab", "fpr_idx2f_tab_table"},
        {"idx2f_cand", "fpr_idx2f_cand_table"},
        {"idx2f_fcand8", "fpr_idx2f_fcand8_table"},
        {"idx2f_pf4", "fpr_idx2f_pf4_table"},
        {"idx2f_topk", "fpr_idx2f_topk_table"},
        {"moe_x2", "fpr_moe_x2_table"},
        {"moe_v4", "fpr_moe_v4_table"},
        {"moe_v4r", "fpr_moe_v4r_table"},
    };

    fpr::rt::KernelRegistry reg;
    int total_fns = 0;
    for (const auto& sp : specs) {
        std::string so = dir + "/libfpr_k_" + sp.lib + ".so";
        std::string err;
        if (!reg.load(sp.lib, so, &err)) {
            std::fprintf(stderr, "FAIL load %s: %s\n", so.c_str(), err.c_str());
            return 1;
        }
        TableFn tf = nullptr;
        if (!reg.resolve(sp.lib, sp.sym, &tf, &err) || !tf) {
            std::fprintf(stderr, "FAIL resolve %s:%s: %s\n", sp.lib, sp.sym, err.c_str());
            return 1;
        }
        const FprExtTable* tab = tf();
        if (!tab || tab->n_fns <= 0) {
            std::fprintf(stderr, "FAIL empty table for %s\n", sp.lib);
            return 1;
        }
        std::printf("  OK %-13s (ext=%-13s abi=%d n_fns=%2d):", sp.lib, tab->ext, tab->abi_version, tab->n_fns);
        for (int i = 0; i < tab->n_fns; ++i) {
            std::printf(" %s(%lldB)", tab->fns[i].name, (long long)tab->fns[i].args_size);
        }
        std::printf("\n");
        total_fns += tab->n_fns;
    }
    std::printf("ALL %zu PURE C-ABI KERNEL LIBRARIES LOADED (%d C-ABI functions, ZERO Python / ZERO libtorch)!\n",
                specs.size(), total_fns);
    return 0;
}
