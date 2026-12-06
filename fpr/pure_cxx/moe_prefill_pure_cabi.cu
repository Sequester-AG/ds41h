// moe_prefill_pure_cabi.cu -- 100% Pure-CUDA C-ABI wrapper around ds41h moe_prefill.cu.
// ZERO Python, ZERO libtorch!
#define FPR_PURE_CABI 1
#include "moe_prefill_shim/host.cuh"
#include "moe_prefill_pure_cabi.h"
#include "../../ds41h/kernels/moe_prefill.cu"

extern "C" {
int64_t fpr_mpf_meta_ints(int64_t E, int64_t R);
int64_t fpr_mpf_hist_ints(int64_t E, int64_t R);
void fpr_mpf_unpack_routes(cudaStream_t stream, const uint8_t* routes, int* ids, float* wts, int T, int K);
void fpr_mpf_permute(cudaStream_t stream, const int* topk_ids, const float* topk_w,
                     int R, int K, int E, int* meta, float* perm_w, int* hist);
void fpr_mpf_act_quant_perm(cudaStream_t stream, const void* x, int T, int H, int K,
                            const int* pos_of, uint8_t* xq, float* xs);
void fpr_mpf_act_perm16(cudaStream_t stream, const void* x, int T, int H, int K,
                        const int* pos_of, void* xp);
void fpr_mpf_h_quant(cudaStream_t stream, const void* h, int R, int I,
                     const int* nrows, uint8_t* hq, float* hs, const int* hs_idx);
void fpr_mpf_combine(cudaStream_t stream, const void* slot, const int* topk_ids,
                     int T, int K, int H, int E, const float* sscale, const void* addend, void* out);
}

namespace {

inline int64_t up4k(int64_t v) { return (v + 4095) & ~int64_t(4095); }

struct WsLayout {
  int64_t ids_off, wts_off, meta_off, hist_off, perm_w_off;
  int64_t xs_off, h_off, hq_off, hs_off, xq_slot_off, total_bytes;
};

WsLayout compute_ws_layout(int64_t T, int64_t H, int64_t E, int64_t I, int64_t K) {
  const int64_t R = T * K;
  WsLayout L{};
  int64_t off = 0;
  L.ids_off = off;     off += up4k(R * sizeof(int32_t));
  L.wts_off = off;     off += up4k(R * sizeof(float));
  L.meta_off = off;    off += up4k(fpr_mpf_meta_ints(E, R) * sizeof(int32_t));
  L.hist_off = off;    off += up4k(fpr_mpf_hist_ints(E, R) * sizeof(int32_t));
  L.perm_w_off = off;  off += up4k(R * sizeof(float));
  L.xs_off = off;      off += up4k(T * sizeof(float));
  L.h_off = off;       off += up4k(R * I * 2);
  L.hq_off = off;      off += up4k(R * I);
  L.hs_off = off;      off += up4k(R * sizeof(float));
  // xq [R, H] u8 (for W4A8) or xp [R, H] bf16 (for W4A16) aliases slot [R, H] bf16!
  L.xq_slot_off = off; off += up4k(R * H * 2);
  L.total_bytes = off;
  return L;
}

int c_moe_prefill_run(const void* p) {
  if (!p) return FPR_E_ARG;
  const auto& a = *static_cast<const FprMoePrefillRunArgs*>(p);
  if (a.T <= 0) return FPR_OK;
  if (!a.x || !a.routes || !a.out || !a.w13 || !a.s13 || !a.w2 || !a.s2 || !a.ws) return FPR_E_ARG;

  const int64_t T = a.T, H = a.H, E = a.E, I = a.I, K = a.K;
  const int64_t R = T * K;
  const WsLayout wl = compute_ws_layout(T, H, E, I, K);
  if (a.ws_bytes < wl.total_bytes) return FPR_E_ARG;

  auto* base = static_cast<uint8_t*>(a.ws);
  int32_t* ids = reinterpret_cast<int32_t*>(base + wl.ids_off);
  float* wts = reinterpret_cast<float*>(base + wl.wts_off);
  int32_t* meta = reinterpret_cast<int32_t*>(base + wl.meta_off);
  int32_t* hist = reinterpret_cast<int32_t*>(base + wl.hist_off);
  float* perm_w = reinterpret_cast<float*>(base + wl.perm_w_off);
  float* xs = reinterpret_cast<float*>(base + wl.xs_off);
  void* h = base + wl.h_off;
  uint8_t* hq = base + wl.hq_off;
  float* hs = reinterpret_cast<float*>(base + wl.hs_off);
  uint8_t* xq_slot = base + wl.xq_slot_off;

  const int64_t variant = a.variant ? a.variant : 0x75;
  int v1 = int(variant & 15);
  int v2 = int((variant >> 4) & 15);
  if (!v1 && !v2) { v1 = 5; v2 = 7; }
  const bool a16 = is_a16(1, v1);

  try {
    cudaStream_t st = a.call.stream;
    fpr_mpf_detail::g_stream = st;

    fpr_mpf_unpack_routes(st, a.routes, ids, wts, int(T), int(K));
    fpr_mpf_permute(st, ids, wts, int(R), int(K), int(E), meta, perm_w, hist);

    const int64_t t0 = 2 * (E + 1) + META_CTR;
    const int32_t* pos_of = meta + t0 + 2 * R;
    const int32_t* perm_slot = meta + t0 + R;

    GemmArgs g1{};
    g1.w = a.w13;
    g1.s = a.s13;
    g1.act = xq_slot;
    g1.act_scale = a16 ? perm_w : xs;
    g1.off = meta + (E + 1);
    g1.ctr = meta + 2 * (E + 1);
    g1.perm_tok = meta + t0;
    g1.perm_slot = meta + t0 + R;
    g1.perm_w = perm_w;
    g1.out = static_cast<__nv_bfloat16*>(h);
    g1.w_estride = long(2 * I) * (H / 2);
    g1.s_estride = long(2 * I) * (H / 32);
    g1.s_total = long(E) * (2 * I) * (H / 32);
    g1.w_rstride = H / 2;
    g1.s_rstride = H / 32;
    g1.K = int(H);
    g1.E = int(E);
    g1.I = int(I);
    g1.NB = int((2 * I) / 128);
    g1.out_stride = int(I);
    g1.limit = float(a.limit);

    GemmArgs g2{};
    g2.w = a.w2;
    g2.s = a.s2;
    g2.act = a16 ? static_cast<const uint8_t*>(h) : hq;
    g2.act_scale = a16 ? perm_w : hs;
    g2.off = meta + (E + 1);
    g2.ctr = meta + 2 * (E + 1) + 2;
    g2.perm_tok = meta + t0;
    g2.perm_slot = meta + t0 + R;
    g2.perm_w = perm_w;
    g2.w_estride = long(H) * (I / 2);
    g2.s_estride = long(H) * (I / 32);
    g2.s_total = long(E) * H * (I / 32);
    g2.w_rstride = I / 2;
    g2.s_rstride = I / 32;
    g2.K = int(I);
    g2.E = int(E);
    g2.I = 0;
    g2.NB = int(H / 128);
    g2.out_stride = int(H);
    g2.limit = float(a.limit);

    if (a16) {
      fpr_mpf_act_perm16(st, a.x, int(T), int(H), int(K), pos_of, xq_slot);
      dispatch_gemm(1, v1, g1, int(R));
      g2.out = reinterpret_cast<__nv_bfloat16*>(xq_slot);
      dispatch_gemm(2, v2, g2, int(R));
      if (a.sh_ready_event) cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(a.sh_ready_event), 0);
      fpr_mpf_combine(st, xq_slot, ids, int(T), int(K), int(H), int(E), wts, a.sh_addend, a.out);
    } else {
      fpr_mpf_act_quant_perm(st, a.x, int(T), int(H), int(K), pos_of, xq_slot, xs);
      dispatch_gemm(1, v1, g1, int(R));
      if (v2 == 5 || v2 == 9 || v2 == 10) {
        fpr_mpf_h_quant(st, h, int(R), int(I), meta + E, hq, hs, nullptr);
        if (a.sh_ready_event) cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(a.sh_ready_event), 0);
        if (a.sh_addend) {
          cudaMemcpyAsync(a.out, a.sh_addend, static_cast<size_t>(T) * H * 2, cudaMemcpyDeviceToDevice, st);
        } else {
          cudaMemsetAsync(a.out, 0, static_cast<size_t>(T) * H * 2, st);
        }
        g2.out = static_cast<__nv_bfloat16*>(a.out);
        dispatch_gemm(2, v2, g2, int(R));
      } else {
        fpr_mpf_h_quant(st, h, int(R), int(I), meta + E, hq, hs, perm_slot);
        g2.out = reinterpret_cast<__nv_bfloat16*>(xq_slot);
        dispatch_gemm(2, v2, g2, int(R));
        if (a.sh_ready_event) cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(a.sh_ready_event), 0);
        fpr_mpf_combine(st, xq_slot, ids, int(T), int(K), int(H), int(E), hs, a.sh_addend, a.out);
      }
    }
    return (cudaGetLastError() == cudaSuccess) ? FPR_OK : FPR_E_CUDA;
  } catch (...) {
    return FPR_E_CUDA;
  }
}

static const FprFnEntry k_mpf_fns[] = {
  {"moe_prefill.run", c_moe_prefill_run, nullptr, (int64_t)sizeof(FprMoePrefillRunArgs)},
};

static const FprExtTable k_mpf_table = {
  FPR_CABI_VERSION,
  "moe_prefill",
  "pure-cxx-mpf",
  1,
  k_mpf_fns,
};

}  // namespace

extern "C" {

__attribute__((visibility("default"))) int64_t fpr_moe_prefill_ws_bytes(int64_t T, int64_t H, int64_t E, int64_t I, int64_t K) {
  return compute_ws_layout(T, H, E, I, K).total_bytes;
}

__attribute__((visibility("default"))) const FprExtTable* fpr_moe_prefill_table(void) {
  return &k_mpf_table;
}

}  // extern "C"
