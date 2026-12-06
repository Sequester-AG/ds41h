// c1idx_host_cabi.h -- Pure Zero-Python/Zero-libtorch C ABI for c1idx_host.cu (indexer/compressor/Engram phases of c1mega).
#pragma once
#include <stdint.h>
#include "../../../engine/mixed_cxx/fpr_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int64_t ix_bytes;
  int64_t eg_bytes;
  int64_t e0_bytes;
  int64_t xs_bytes;
  int64_t ds_words;
  int64_t nrm;
} FprC1ixInfoArgs;

typedef struct {
  void* out_maps;           // host buffer: 5 * 128 = 640 bytes
  int64_t out_bytes;
  const void* comp_w;       // bf16 [comp_rows, 5120] or NULL
  int64_t comp_rows;
  const void* wp;           // bf16 [32, 5120]
  const void* wq;           // e4m3 [4096, 1280]
  const void* kpages;       // index-K pool base (16-B aligned)
  int64_t bs;               // 64 (ratio=2) or 128 (ratio=1)
  int64_t kstride;          // index-K page stride in bytes
  int64_t npages;
} FprC1ixMapsArgs;

typedef struct {
  void* out_ix;             // host buffer: sizeof(IxLayer) bytes
  int64_t out_bytes;
  int64_t p[40];            // same 40 device pointer slots as c1idx_host.cu pack_ix
  int32_t n_p;              // 35..40
  int64_t v[16];            // same 16 int slots as c1idx_host.cu pack_ix
  int32_t n_v;              // 13..16
  float eps;
} FprC1ixPackIxArgs;

typedef struct {
  void* out_eg;             // host buffer: sizeof(EngArgs) bytes
  int64_t out_bytes;
  int64_t p[26];            // same 21 or 26 device pointer slots as c1idx_host.cu pack_eg
  int32_t n_p;              // 21 or 26
  int32_t li;               // 0, 1, or -1 (E0)
  int64_t kv_stride;
  double eps;
  double clampv;
} FprC1ixPackEgArgs;

typedef struct {
  void* out_e0;             // host buffer: sizeof(E0Args) bytes
  int64_t out_bytes;
  int64_t p[35];
  int32_t NR;
  int32_t owner;
  int64_t cstride;
} FprC1ixPackE0Args;

typedef struct {
  FprCall call;
  const void* e0b;          // device: E0Args bytes (16-B aligned)
  int32_t rank;
} FprC1ixE0RunArgs;

typedef struct {
  FprCall call;
  const void* x0;           // bf16 [M, 4, 5120]
  const void* x1;           // bf16 [M, 4, 5120]
  const void* x2;           // bf16 [M, 4, 5120]
  void* dst;                // bf16 [M, 3, 5120]
  int32_t M;
  int64_t dst_s0;
  int64_t dst_s1;
} FprC1ixAux3MeanArgs;

const FprExtTable* fpr_c1ix_table(void);

#ifdef __cplusplus
}
#endif
