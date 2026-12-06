// c1mega_cabi.h -- Pure Zero-Python/Zero-libtorch C ABI for c1mega_s8mc_k7.cu and c1d_s8m3_r11_k7.cu.
#pragma once
#include <stdint.h>
#include "../../../engine/mixed_cxx/fpr_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int64_t args_bytes;
  int64_t tm_n;
  int64_t stg_bytes;
  int64_t nrm;
  int64_t cnt_n;
  int64_t lamport;
  int64_t smem_full;
  int32_t has_phases;
  int32_t fn_frag;
  int32_t wqkv_f8bf;
  int32_t fixed_amode;
  int32_t fixed_b16;
  int32_t ne;
  int32_t topk;
  int32_t cls;
} FprC1mInfoArgs;

typedef struct {
  int32_t device;
  void* out_maps;           // host buffer: tm_n * 128 bytes (zeroed by callee)
  int64_t out_bytes;
  const void* woa;          // fp8 [2048, 4096] or NULL
  const void* wob;          // fp8 [5120, wob_cols] or NULL
  int64_t wob_cols;         // 8192 or 2048
  const void* wqkv;         // fp8 [1792, 5120] or NULL
  const void* wqb;          // fp8 [8192, 1280] or W8A16 packed [10][32][32896] or NULL
  int32_t wqb_is_packed;    // 1 = W8A16 packed view, 0 = fp8 [8192, 1280]
  int64_t wqb_stride0;      // bytes between chunks when wqb_is_packed == 1
  const void* sw13;         // fp8 [1152, 5120] or NULL
  const void* w13;          // fp4 [E, 1152, 2560]
  const void* s13;          // u8  [E, 1152, 160]
  const void* fn;           // fp32 [160,16,3,32,2] (frag2) or [132,96,48]
  int32_t fn_is_frag2;
  const void* afn;          // fp32 [160,16,3,32,2] (frag2) or [132,96,48]
  int32_t afn_is_frag2;
  const void* wqkv16;       // bf16 [1792, 5120] or NULL
  const void* woaT16;       // bf16 [8, 4096, 1024] or NULL
  const void* wob16;        // bf16 [5120, 8192] or NULL
  const void* sw13_16;      // bf16 [1152, 5120] or NULL
  const void* sw2_16;       // bf16 [5120, 576] or NULL
  const void* woa8;         // W8A16 packed view [32][8][32896] or NULL
  int64_t woa8_stride0;     // bytes between chunks (32 * 32896)
  const void* wob8;         // W8A16 packed view [16][20][32896] or NULL
  int64_t wob8_stride0;     // bytes between chunks (20 * 32896)
  const void* gate16;       // bf16 [384, 5120] or NULL (C1M_RKS only)
} FprC1mMapsArgs;

typedef struct {
  void* out_args;           // host buffer: sizeof(Args) bytes
  int64_t out_bytes;
  int32_t rank;
  int32_t NR;
  int32_t amode;
  int32_t owner;
  int32_t do_insert;
  int32_t wob_is_quarter;   // 1 if wob is [5120, 2048] + scales [160, 64]
  float norm_eps;
  float hc_eps;
  int32_t hc_iters;
  float route_scale;
  float attn_eps;
  float softmax_scale;
  // Post inputs (5): og, X, apost, acomb, apre
  const void* in_ptrs[5];
  // Post weights (18): woa, woa_s, wob, wob_s, fn, fscale, fbase, nw, gate_w, gate_b, sw13, sw13_s, sw2, sw2_s, w13, s13, w2, s2
  const void* wt_ptrs[18];
  // Post outputs (11): y, xm2, fout, ptok, fpre, fpost, fcomb, logits, ids, wts, moe_out
  void* out_ptrs[11];
  // Scratch (12): z, inb, ssp, mixp, rtp, shp, hsh, hmax, himg, cnt, tick, tm
  void* scr_ptrs[12];
  // All-reduce peers
  void* ar1[4];
  void* ar2[4];
  // Front inputs (11): xin, rsin, pin, cin, lin, pos, own, si, sl, ti, tl
  const void* fin_ptrs[11];
  // Front weights (12): afn, ascale, abase, anw, wqkv, wqkv_s, q_norm, kv_norm, wqb, wqb_s, sink, cos_sin
  const void* fw_ptrs[12];
  // Front outputs (10): Xo, ain, apre_o, apost_o, acomb_o, qakv, qrout, kvout, q, o
  void* fo_ptrs[10];
  // Front scratch (4): ssp_a, mixp_a, apart, aml
  void* fscr_ptrs[4];
  // KV pools
  void* win;
  int64_t win_stride;
  int32_t win_bs;
  const void* comp;
  int64_t comp_stride;
  int32_t comp_bs;
  // Owner-mode / integration pointers
  void* qall[4];
  void* ogl[4];
  void* rdy[4];
  void* stg[4];
  int32_t si_rs;
  int32_t ti_rs;
  // Optional overrides (NULL = off)
  const void* wqkv16;
  const void* woaT16;
  const void* wob16;
  const void* sw13_16;
  const void* sw2_16;
  const void* wqb8;
  const void* woa8;
  const void* wob8;
  const void* ix;
  const void* eg;
  void* aout;
  int32_t push_topk;
  void* rkp;
} FprC1mPackLayerArgs;

typedef struct {
  FprCall call;
  const void* packed;       // device: nly * sizeof(Args), 16-B aligned
  int32_t nly;
  int32_t full;             // 1 = k_layer<true>
} FprC1mRunArgs;

const FprExtTable* fpr_c1m_table(void);

#ifdef __cplusplus
}
#endif
