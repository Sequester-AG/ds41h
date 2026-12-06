// moe_prefill_pure_cabi.h -- 100% Pure-CUDA C-ABI for DeepSeek-V4.1 W4A8/W4A16 Prefill MoE.
// ZERO Python, ZERO libtorch!
#pragma once
#include <stdint.h>
#include "../engine/mixed_cxx/fpr_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  FprCall call;
  const void* x;           // bf16 [T, H] (ag_x)
  const uint8_t* routes;   // u8 [T, 64] (ag_route: ids[6] i32 | wts[6] f32 | ...)
  const void* sh_addend;   // bf16 [T, H] (sh_out) or NULL
  void* out;               // bf16 [T, H] (moe_part)
  const uint8_t* w13;      // [E, 2I, H/2]
  const uint8_t* s13;      // [E, 2I, H/32]
  const uint8_t* w2;       // [E, H, I/2]
  const uint8_t* s2;       // [E, H, I/32]
  int64_t T;
  int64_t H;               // 5120
  int64_t E;               // 384
  int64_t I;               // 576
  int64_t K;               // 6
  int64_t variant;         // 0x75 (W4A8 TMA deterministic) or 0xB9 (W4A16)
  double limit;            // 10.0
  void* ws;                // caller-owned scratch (>= fpr_moe_prefill_ws_bytes)
  int64_t ws_bytes;
  void* sh_ready_event;    // optional cudaEvent_t waited right before adding sh_addend
} FprMoePrefillRunArgs;

int64_t fpr_moe_prefill_ws_bytes(int64_t T, int64_t H, int64_t E, int64_t I, int64_t K);
const FprExtTable* fpr_moe_prefill_table(void);

#ifdef __cplusplus
}
#endif
