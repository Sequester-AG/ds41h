// moe_route_pure.cu -- Pure-CUDA translation unit for ds41h moe_route.cu kernels (ZERO libtorch!).
#define FPR_PURE_CABI 1
#include "moe_prefill_shim/host.cuh"
#include "../../ds41h/kernels/moe_route.cu"

namespace {
__global__ void k_unpack_routes_64(const uint8_t* __restrict__ routes,
                                   int* __restrict__ out_ids,
                                   float* __restrict__ out_wts,
                                   int T, int K) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  const uint8_t* r = routes + static_cast<int64_t>(t) * 64;
  const int* ids = reinterpret_cast<const int*>(r);
  const float* wts = reinterpret_cast<const float*>(r + 24);
  for (int k = 0; k < K; ++k) {
    out_ids[static_cast<int64_t>(t) * K + k] = ids[k];
    out_wts[static_cast<int64_t>(t) * K + k] = wts[k];
  }
}
}  // namespace

extern "C" {

int64_t fpr_mpf_meta_ints(int64_t E, int64_t R) {
  return 2 * (E + 1) + META_CTR + 3 * R;
}

int64_t fpr_mpf_hist_ints(int64_t E, int64_t R) {
  const int64_t G = R > 0 ? cdiv(R, int64_t(PERM_CHUNK)) : 1;
  return G * E;
}

void fpr_mpf_unpack_routes(cudaStream_t stream, const uint8_t* routes, int* ids, float* wts, int T, int K) {
  if (T <= 0) return;
  fpr_mpf_detail::g_stream = stream;
  k_unpack_routes_64<<<(T + 255) / 256, 256, 0, stream>>>(routes, ids, wts, T, K);
}

void fpr_mpf_permute(cudaStream_t stream, const int* topk_ids, const float* topk_w,
                     int R, int K, int E, int* meta, float* perm_w, int* hist) {
  fpr_mpf_detail::g_stream = stream;
  const int G = R > 0 ? cdiv(R, PERM_CHUNK) : 1;
  int* pos_of = meta + 2 * (E + 1) + META_CTR + 2 * R;
  launch_pdl("moe_count", moe_count_kernel, dim3(G), dim3(512), 0, topk_ids, R, E, hist, pos_of);
  launch_pdl("moe_scatter", moe_scatter_kernel, dim3(G), dim3(1024), 0, topk_ids, topk_w, R, K, E, G,
             hist, meta, meta + (E + 1), meta + 2 * (E + 1),
             meta + 2 * (E + 1) + META_CTR, meta + 2 * (E + 1) + META_CTR + R,
             perm_w, pos_of);
}

void fpr_mpf_act_quant_perm(cudaStream_t stream, const void* x, int T, int H, int K,
                            const int* pos_of, uint8_t* xq, float* xs) {
  if (T <= 0) return;
  fpr_mpf_detail::g_stream = stream;
  const auto* xb = static_cast<const __nv_bfloat16*>(x);
  const int bpw = H / 512;
  switch (bpw) {
    case 1:  launch_pdl("act_quant_perm", act_quant_perm_kernel<1>,  dim3(T), dim3(128), 0, xb, H, K, pos_of, xq, xs); break;
    case 2:  launch_pdl("act_quant_perm", act_quant_perm_kernel<2>,  dim3(T), dim3(128), 0, xb, H, K, pos_of, xq, xs); break;
    case 4:  launch_pdl("act_quant_perm", act_quant_perm_kernel<4>,  dim3(T), dim3(128), 0, xb, H, K, pos_of, xq, xs); break;
    case 8:  launch_pdl("act_quant_perm", act_quant_perm_kernel<8>,  dim3(T), dim3(128), 0, xb, H, K, pos_of, xq, xs); break;
    case 10: launch_pdl("act_quant_perm", act_quant_perm_kernel<10>, dim3(T), dim3(128), 0, xb, H, K, pos_of, xq, xs); break;
    case 14: launch_pdl("act_quant_perm", act_quant_perm_kernel<14>, dim3(T), dim3(128), 0, xb, H, K, pos_of, xq, xs); break;
    case 16: launch_pdl("act_quant_perm", act_quant_perm_kernel<16>, dim3(T), dim3(128), 0, xb, H, K, pos_of, xq, xs); break;
    default: TORCH_CHECK(false, "act_quant_perm unsupported H");
  }
}

void fpr_mpf_act_perm16(cudaStream_t stream, const void* x, int T, int H, int K,
                        const int* pos_of, void* xp) {
  if (T <= 0) return;
  fpr_mpf_detail::g_stream = stream;
  launch_pdl("act_perm16", act_perm16_kernel, dim3(T), dim3(128), 0,
             static_cast<const __nv_bfloat16*>(x), H, K, pos_of, static_cast<__nv_bfloat16*>(xp));
}

void fpr_mpf_h_quant(cudaStream_t stream, const void* h, int R, int I,
                     const int* nrows, uint8_t* hq, float* hs, const int* hs_idx) {
  if (R <= 0) return;
  fpr_mpf_detail::g_stream = stream;
  static const int nsm = [] {
    int dev = 0, v = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
    return v > 0 ? v : 132;
  }();
  const int grid = std::min(cdiv(R, 8), nsm * 8);
  launch_pdl("h_quant", h_quant_kernel, dim3(grid), dim3(256), 0,
             static_cast<const __nv_bfloat16*>(h), I, nrows, R, hq, hs, hs_idx);
}

void fpr_mpf_combine(cudaStream_t stream, const void* slot, const int* topk_ids,
                     int T, int K, int H, int E, const float* sscale, const void* addend, void* out) {
  if (T <= 0) return;
  fpr_mpf_detail::g_stream = stream;
  const int64_t n = static_cast<int64_t>(T) * (H / 8);
  launch_pdl("moe_combine", moe_combine_kernel, dim3(unsigned((n + 255) / 256)), dim3(256), 0,
             static_cast<const __nv_bfloat16*>(slot), topk_ids, T, K, H, E, sscale,
             static_cast<const __nv_bfloat16*>(addend), static_cast<__nv_bfloat16*>(out));
}

}  // extern "C"
