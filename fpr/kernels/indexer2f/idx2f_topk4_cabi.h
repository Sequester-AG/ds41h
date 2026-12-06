// idx2f_topk4_cabi.h -- Pure C ABI for idx2f_topk4.cu (256-thread CTA exact top-K, 3x SM occupancy).
#pragma once
#include "../../engine/mixed_cxx/fpr_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  FprCall call;
} FprIdx2fTopk4InitArgs;

typedef struct {
  FprCall call;
  const float* logits;  // [rows, ld_logits]
  int64_t ld_logits;
  const int32_t* lens;  // [rows]
  const float* bmax;    // [rows, ld_bmax]
  int64_t ld_bmax;
  int64_t nb_max;       // widest row's blocks (0 = ld_bmax)
  int32_t* out;         // [rows, ld_out]
  int64_t ld_out;
  const int32_t* cblk;  // [rows, ld_cblk] or NULL
  int64_t ld_cblk;
  int64_t k;            // 1 .. 8192
  int32_t* slow;        // >= 1 int32
  int64_t tpb;          // 256 / 512 / 1024
  int64_t rows;
  const int32_t* bt;         // [*, ld_bt] or NULL; when non-NULL, out receives global FlashMLA slots directly
  int64_t ld_bt;
  const int32_t* seq_of_row; // [rows] row -> block_table row (when bt != NULL)
  int32_t* glen;             // [rows] optional output: max(0, min(lens[row], k))
  int32_t rpp;               // compressed tokens per page (power of 2: 64 or 128)
} FprIdx2fTopk4Args;

const FprExtTable* fpr_idx2f_topk4_table(void);

#ifdef __cplusplus
}
#endif
