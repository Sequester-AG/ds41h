// moe_x2_cabi.h -- C ABI of moe_x2.cu (W4A8 fork-MoE for mixed_cxx pieces_moe.cpp).
// Table fpr_moe_x2_table() -> ext "moe_x2": "moe_x2.init", "moe_x2.run_w4a8".
#pragma once
#include <stdint.h>
#include "../../engine/mixed_cxx/fpr_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int32_t device;
  int32_t pad_;
} FprMoeX2InitArgs;

typedef struct {
  FprCall call;
  const uint8_t* w13;
  const uint8_t* s13;
  const uint8_t* w2;
  const uint8_t* s2;
  int64_t E;
  const void* x;           // bf16 [T, 5120]
  int64_t T;
  const void* ecs;
  const int32_t* counts;
  void* img;
  int64_t img_bytes;
  void* himg;
  int64_t himg_bytes;
  void* yout;              // bf16 [slots, 5120]
  int32_t* ctr;            // int32 [>= 2], zeroed
} FprMoeX2RunArgs;

typedef struct {
  FprCall call;
  const void* x;           // bf16 [T, 5120]
  int64_t T;
  void* img;               // holds qtok+stok in second half
  int64_t img_bytes;
} FprMoeX2QuantTokArgs;

typedef struct {
  FprCall call;
  const void* ecs;
  const int32_t* counts;
  void* img;
  int64_t img_bytes;
  int64_t T;
  int32_t grid;            // 0 = 4 * sms
  int32_t pad_;
} FprMoeX2GatherQ8Args;

const FprExtTable* fpr_moe_x2_table(void);

#ifdef __cplusplus
}
#endif
