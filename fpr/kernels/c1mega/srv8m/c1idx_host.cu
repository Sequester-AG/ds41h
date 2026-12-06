// c1idx_host.cu: host helpers for the c1idx / c1eng phases. Built from the same
// headers the kernel includes, so the struct layouts match.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#ifndef FPR_PURE_CABI
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#else
#include <string.h>
#include "c1idx_host_cabi.h"
#endif

#include "c1e0.cuh"
#include "c1e0k.cuh"   // E0 as its own launch: k_e0
#include "c1eng.cuh"
#include "c1idx.cuh"

namespace c1ixh {
#ifndef FPR_PURE_CABI
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) == cudaSuccess && p,
                "cuTensorMapEncodeTiled");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static void enc3(CUtensorMap* m, CUtensorMapDataType ty, void* p, cuuint64_t d0, cuuint64_t d1, cuuint64_t d2,
                 cuuint64_t s1, cuuint64_t s2, cuuint32_t b0, cuuint32_t b1, cuuint32_t b2) {
  const cuuint64_t d[3] = {d0, d1, d2}, st[2] = {s1, s2};
  const cuuint32_t b[3] = {b0, b1, b2}, es[3] = {1, 1, 1};
  const CUresult r = encode_fn()(m, ty, 3, p, d, st, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
}

// one index layer's tensor maps -> CPU bytes [5 x 128]: 0 compressor wkv | wgate [rows][5120] bf16 (absent: zeros),
// 1 weights_proj [32][5120] bf16, 2 wq_b [4096][1280] e4m3, 3 / 4 the source's index-K pages (box bs / 8 positions)
// at kpages (16-B aligned), page stride kstride, npages pages
torch::Tensor ix_maps(int64_t comp_w, int64_t comp_rows, int64_t wp, int64_t wq, int64_t kpages, int64_t bs, int64_t kstride,
                      int64_t npages) {
  static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap");
  auto out = torch::zeros({5 * 128}, torch::kUInt8);
  CUtensorMap* m = reinterpret_cast<CUtensorMap*>(out.data_ptr());
  const auto U16 = CU_TENSOR_MAP_DATA_TYPE_UINT16, U8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
  if (comp_w) enc3(m, U16, (void*)comp_w, 64, (cuuint64_t)comp_rows, 80, 10240, 128, 64, 16, 8);
  enc3(m + 1, U16, (void*)wp, 64, 32, 80, 10240, 128, 64, 16, 8);
  enc3(m + 2, U8, (void*)wq, 128, 4096, 10, 1280, 128, 128, 32, 2);
  TORCH_CHECK(kpages % 16 == 0 && kstride % 16 == 0, "index-K pages: 16-B alignment");
  enc3(m + 3, U8, (void*)kpages, 128, (cuuint64_t)bs, (cuuint64_t)npages, 128, (cuuint64_t)kstride, 128, (cuuint32_t)bs, 1);
  enc3(m + 4, U8, (void*)kpages, 128, (cuuint64_t)bs, (cuuint64_t)npages, 128, (cuuint64_t)kstride, 128, 8, 1);
  return out;
}

// IxLayer -> CPU bytes. p (device addresses, 0 = null), in this order:
//  0 q8dbg 1 wodbg 2 lens 3 kpages 4 bt 5 logits 6 bmax 7 cand 8 gout 9 glen 10 cnt 11 tmk 12 slow 13 cand_n 14 cblk
//  15 cblk_n 16 tmk8 17 ain 18 pos 19 cos_sin 20 ks 21 wbuf 22 q 23 wq_s 24 wk 25 cnorm 26 knorm 27 ring 28 rslot
//  29 cslot 30 comp 31 kidx 32 tm 33 itick 34 selflag [35 dbt 36 preq: bt = dbt + preq[0] x dbt_ld when bt is null]
//  [37 tim 38 rowsel 39 dsc (v14: the distributed selection's scratch, DS_WORDS u32, zeroed)]
// v: 0 L 1 ratio 2 bs 3 kstride 4 ldl 5 ldb 6 ldg 7 kind 8 NR 9 ntc 10 ring_stride 11 pstride 12 skip [13 dbt_ld
//    [14 dthr 15 uni (v14)]]; f: 0 eps
torch::Tensor pack_ix(std::vector<int64_t> p, std::vector<int64_t> v, std::vector<double> f) {
  TORCH_CHECK(((p.size() == 35 && v.size() == 13) || (p.size() >= 37 && p.size() <= 39 && v.size() == 14) ||
               (p.size() == 40 && v.size() == 16)) && f.size() == 1,
              "pack_ix: 35 / 37 / 38 / 39 / 40 pointers, 13 / 14 / 16 ints, 1 float");
  c1ix::IxLayer L{};
  c1ix::IdxArgs& a = L.s;
  auto P = [&](int i) { return (void*)(uintptr_t)p[i]; };
  a.L = int(v[0]), a.ratio = int(v[1]), a.bs = int(v[2]);
  a.q8 = (const uint8_t*)P(0), a.wo = (const float*)P(1), a.lens = (const int*)P(2), a.kpages = (const uint8_t*)P(3);
  a.kstride = v[3];
  a.bt = (const int*)P(4), a.logits = (float*)P(5), a.ldl = int(v[4]), a.bmax = (float*)P(6), a.ldb = int(v[5]);
  a.cand = (int*)P(7), a.gout = (int*)P(8), a.ldg = int(v[6]), a.glen = (int*)P(9), a.cnt = (unsigned*)P(10);
  a.tmk = (const CUtensorMap*)P(11), a.slow = (int*)P(12), a.cand_n = (int*)P(13), a.cblk = (const int*)P(14);
  a.cblk_n = (const int*)P(15), a.tmk8 = (const CUtensorMap*)P(16);
  L.kind = int(v[7]), L.NR = int(v[8]), L.ratio = int(v[1]);
  L.ain = (const __nv_bfloat16*)P(17), L.pos = (const long long*)P(18), L.cos_sin = (const float*)P(19);
  L.ntc = int(v[9]), L.nt1 = int(v[9]) + 2;
  L.ks = (float*)P(20), L.wbuf = (__nv_bfloat16*)P(21), L.q = (__nv_bfloat16*)P(22), L.wq_s = (const uint8_t*)P(23);
  L.wk = (const __nv_bfloat16*)P(24), L.cnorm = (const __nv_bfloat16*)P(25), L.knorm = (const __nv_bfloat16*)P(26);
  L.eps = float(f[0]);
  L.ring = (float*)P(27), L.ring_stride = v[10], L.rslot = (const long long*)P(28), L.cslot = (const long long*)P(29);
  L.comp = (uint8_t*)P(30), L.kidx = (uint8_t*)P(31), L.pstride = v[11], L.tm = (const CUtensorMap*)P(32);
  L.skip = int(v[12]), L.itick = (unsigned*)P(33), L.selflag = (unsigned*)P(34);
  if (p.size() >= 37) a.dbt = (const int*)P(35), a.preq = (const long long*)P(36), a.dbt_ld = v[13];
  if (p.size() >= 38) L.tim = (unsigned long long*)P(37);   // (tests: the glue's sub-stamps)
  if (p.size() >= 39) L.rowsel = (unsigned*)P(38);         // (hook 6)
  if (p.size() >= 40) a.dsc = (unsigned*)P(39), a.dthr = int(v[14]), a.uni = int(v[15]);   // (v14)
  TORCH_CHECK(a.dsc == nullptr || (reinterpret_cast<uintptr_t>(a.dsc) & 15) == 0, "pack_ix: dsc 16-B aligned");
  TORCH_CHECK(a.bt != nullptr || (a.dbt != nullptr && a.preq != nullptr), "pack_ix: bt or dbt + preq");
  // 16-B alignment of what the kernels copy with cp.async / cp.async.bulk: q, wbuf (q quant staging), wk / cnorm /
  // knorm / cos_sin rows (X2's ring chunks, kind 2)
  auto al16 = [](const void* q) { return (reinterpret_cast<uintptr_t>(q) & 15) == 0; };
  TORCH_CHECK(al16(L.q) && al16(L.wbuf) && al16(L.cos_sin), "pack_ix: q / wbuf / cos_sin must be 16-B aligned");
  TORCH_CHECK(L.kind != 2 || (al16(L.wk) && al16(L.cnorm) && al16(L.knorm)), "pack_ix: wk / cnorm / knorm 16-B aligned");
  auto out = torch::empty({(int64_t)sizeof(L)}, torch::kUInt8);
  memcpy(out.data_ptr(), &L, sizeof(L));
  return out;
}

// EngArgs -> CPU bytes. p: 0 kv 1 keep 2..5 kvl[4] 6..9 keepl[4] 10..13 kflag[4] 14 qw 15 kw 16 part 17 x1 18 zrow 19 cnt
// 20 tick [21 e0 (layer 0: the E0Args; li = -1) 22 kvloc 23 keeploc 24 kvcnt 25 e0tick (layers 1 / 14, local mode)];
// v: 0 li 1 kv_stride; f: 0 eps 1 clamp
torch::Tensor pack_eg(std::vector<int64_t> p, std::vector<int64_t> v, std::vector<double> f) {
  TORCH_CHECK((p.size() == 21 || p.size() == 26) && v.size() == 2 && f.size() == 2, "pack_eg: 21 / 26 pointers, 2 ints, 2 floats");
  c1eg::EngArgs e{};
  auto P = [&](int i) { return (void*)(uintptr_t)p[i]; };
  e.li = int(v[0]), e.kv_stride = v[1];
  e.kv = (const __nv_bfloat16*)P(0), e.keep = (const unsigned char*)P(1);
  for (int s = 0; s < c1eg::W; ++s) {
    e.kvl[s] = (__nv_bfloat16*)P(2 + s), e.keepl[s] = (unsigned char*)P(6 + s), e.kflag[s] = (unsigned*)P(10 + s);
  }
  e.qw = (const __nv_bfloat16*)P(14), e.kw = (const __nv_bfloat16*)P(15);
  e.eps = f[0], e.clampv = f[1];
  e.part = (double*)P(16), e.x1 = (__nv_bfloat16*)P(17), e.zrow = (const __nv_bfloat16*)P(18);
  e.cnt = (unsigned*)P(19), e.tick = (unsigned*)P(20);
  if (p.size() == 26) {
    e.e0 = P(21), e.kvloc = (const __nv_bfloat16*)P(22), e.keeploc = (const unsigned char*)P(23);
    e.kvcnt = (const unsigned*)P(24), e.e0tick = (const unsigned*)P(25);
  }
  auto out = torch::empty({(int64_t)sizeof(e)}, torch::kUInt8);
  memcpy(out.data_ptr(), &e, sizeof(e));
  return out;
}
// E0Args -> CPU bytes. p: 0 packed0 1 packed1 (EngramPhys.gemm8[l].packed of this GPU) 2 (unused) 3 xo0 4 xo1 5 keepo,
// 6 + 2 s + li xl[s][li], 14 + s keepl[s], 18 + s xcnt[s], 22 + 2 s + li kvd[s][li], 30 + s kvcnt[s], 34 tick;
// v: 0 NR 1 owner 2 cstride (bytes between the packed k-chunks)
torch::Tensor pack_e0(std::vector<int64_t> p, std::vector<int64_t> v) {
  TORCH_CHECK(p.size() == 35 && v.size() == 3, "pack_e0: 35 pointers, 3 ints");
  c1e0::E0Args e{};
  auto P = [&](int i) { return (void*)(uintptr_t)p[i]; };
  e.NR = int(v[0]), e.owner = int(v[1]), e.cstride = v[2];
  e.wp[0] = (const uint8_t*)P(0), e.wp[1] = (const uint8_t*)P(1);
  TORCH_CHECK(e.wp[0] && e.wp[1] && (p[0] % 16) == 0 && (p[1] % 16) == 0 && v[2] % 16 == 0, "pack_e0: packed weights");
  e.xo[0] = (const __nv_bfloat16*)P(3), e.xo[1] = (const __nv_bfloat16*)P(4), e.keepo = (const unsigned char*)P(5);
  for (int s = 0; s < c1e0::W; ++s) {
    for (int li = 0; li < c1e0::NL; ++li) {
      e.xl[s][li] = (__nv_bfloat16*)P(6 + 2 * s + li);
      e.kvd[s][li] = (__nv_bfloat16*)P(22 + 2 * s + li);
    }
    e.keepl[s] = (unsigned char*)P(14 + s), e.xcnt[s] = (unsigned*)P(18 + s), e.kvcnt[s] = (unsigned*)P(30 + s);
  }
  e.tick = (unsigned*)P(34);
  auto out = torch::empty({(int64_t)sizeof(e)}, torch::kUInt8);
  memcpy(out.data_ptr(), &e, sizeof(e));
  return out;
}
int64_t e0_bytes() { return (int64_t)sizeof(c1e0::E0Args); }
// E0 as its own launch on `stream` (a cudaStream_t of e0b's device): e0b = this rank's E0Args bytes
// on its GPU (C1Idx.e0_struct()[1], cached, kept alive), rank = this GPU's TP rank.
static bool e0_attr_set(int dev) {
  static bool done[64] = {};
  if (dev < 0 || dev >= 64) return false;
  if (!done[dev]) {
    TORCH_CHECK(cudaFuncSetAttribute(c1e0k::k_e0, cudaFuncAttributeMaxDynamicSharedMemorySize, c1e0k::SMEM) == cudaSuccess,
                "k_e0: smem attribute");
    done[dev] = true;
  }
  return true;
}
void e0_run(torch::Tensor e0b, int64_t rank, int64_t stream) {
  TORCH_CHECK(e0b.is_cuda() && e0b.dtype() == torch::kUInt8 && e0b.numel() == (int64_t)sizeof(c1e0::E0Args) &&
                  (reinterpret_cast<uintptr_t>(e0b.data_ptr()) & 15) == 0,
              "e0_run: this GPU's E0Args bytes (uint8, 16-B aligned)");
  TORCH_CHECK(rank >= 0 && rank < c1e0::W, "e0_run: rank");
  const c10::cuda::CUDAGuard g(e0b.device());
  TORCH_CHECK(e0_attr_set(e0b.device().index()), "e0_run: device index");
  c1e0k::k_e0<<<c1e0k::GRID, c1e0k::THR, c1e0k::SMEM, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const c1e0::E0Args*>(e0b.data_ptr()), (int)rank);
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "k_e0 launch: ", cudaGetErrorString(e));
}
// Lazy-loading guard: load k_e0 into the current device's context now (init time, nothing spinning), not at the first
// launch, where a module load can synchronize the context while the peers' E0 / c1mega launches spin. -> regs, smem.
std::vector<int64_t> e0_warm() {
  int dev = -1;
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess && e0_attr_set(dev), "e0_warm: device");
  cudaFuncAttributes fa{};
  TORCH_CHECK(cudaFuncGetAttributes(&fa, c1e0k::k_e0) == cudaSuccess, "e0_warm: cudaFuncGetAttributes(k_e0)");
  return {(int64_t)fa.numRegs, (int64_t)c1e0k::SMEM, (int64_t)fa.localSizeBytes, (int64_t)c1e0k::THR};
}
#endif  // !FPR_PURE_CABI
// R11: Fused 3-layer DSpark aux mean (replaces 6 PyTorch reduce+copy kernels = 20 us -> ~2.5 us on C1 L, bit-exact)
__global__ void k_aux3_mean(const __nv_bfloat16* __restrict__ x0, const __nv_bfloat16* __restrict__ x1,
                            const __nv_bfloat16* __restrict__ x2, __nv_bfloat16* __restrict__ dst,
                            int M, long long dst_s0, long long dst_s1) {
  constexpr int D = 5120, PER = D / 8;
  const int row = blockIdx.x / 3, layer = blockIdx.x % 3;
  if (row >= M) return;
  const __nv_bfloat16* src = (layer == 0 ? x0 : (layer == 1 ? x1 : x2)) + (size_t)row * 4 * D;
  __nv_bfloat16* out = dst + (size_t)row * dst_s0 + (size_t)layer * dst_s1;
  for (int q = threadIdx.x; q < PER; q += blockDim.x) {
    const uint4 v0 = reinterpret_cast<const uint4*>(src + 0 * D)[q];
    const uint4 v1 = reinterpret_cast<const uint4*>(src + 1 * D)[q];
    const uint4 v2 = reinterpret_cast<const uint4*>(src + 2 * D)[q];
    const uint4 v3 = reinterpret_cast<const uint4*>(src + 3 * D)[q];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
    const __nv_bfloat162* h3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
    uint4 o;
    __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f0 = __bfloat1622float2(h0[j]), f1 = __bfloat1622float2(h1[j]);
      const float2 f2 = __bfloat1622float2(h2[j]), f3 = __bfloat1622float2(h3[j]);
      ho[j] = __floats2bfloat162_rn((f0.x + f1.x + f2.x + f3.x) * 0.25f,
                                    (f0.y + f1.y + f2.y + f3.y) * 0.25f);
    }
    reinterpret_cast<uint4*>(out)[q] = o;
  }
}
#ifndef FPR_PURE_CABI
void aux3_mean(torch::Tensor x0, torch::Tensor x1, torch::Tensor x2, torch::Tensor dst) {
  const c10::cuda::CUDAGuard g(dst.device());
  const int M = (int)x0.size(0);
  TORCH_CHECK(x0.is_contiguous() && x1.is_contiguous() && x2.is_contiguous() &&
                  x0.scalar_type() == torch::kBFloat16 && dst.scalar_type() == torch::kBFloat16 &&
                  dst.dim() == 3 && dst.size(0) >= M && dst.size(1) == 3 && dst.size(2) == 5120 &&
                  dst.stride(2) == 1 && (dst.stride(0) % 8) == 0 && (dst.stride(1) % 8) == 0,
              "aux3_mean: shapes/strides");
  k_aux3_mean<<<M * 3, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x0.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x1.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()), M, dst.stride(0), dst.stride(1));
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "aux3_mean launch: ", cudaGetErrorString(e));
}
int64_t ix_bytes() { return (int64_t)sizeof(c1ix::IxLayer); }
int64_t eg_bytes() { return (int64_t)sizeof(c1eg::EngArgs); }
int64_t xs_bytes() { return (int64_t)c1ix::XS_BYTES; }
int64_t ds_words() { return (int64_t)c1ix::DS_WORDS; }
int64_t ds_dbg() { return (int64_t)c1ix::DS_DBG; }
}  // namespace c1ixh

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ix_maps", &c1ixh::ix_maps);
  m.def("pack_ix", &c1ixh::pack_ix);
  m.def("pack_eg", &c1ixh::pack_eg);
  m.def("pack_e0", &c1ixh::pack_e0);
  m.def("e0_bytes", &c1ixh::e0_bytes);
  m.def("e0_run", &c1ixh::e0_run);
  m.def("e0_warm", &c1ixh::e0_warm);
  m.def("aux3_mean", &c1ixh::aux3_mean);
  m.def("ix_bytes", &c1ixh::ix_bytes);
  m.def("eg_bytes", &c1ixh::eg_bytes);
  m.def("xs_bytes", &c1ixh::xs_bytes);
  m.def("ds_words", &c1ixh::ds_words);
  m.def("ds_dbg", &c1ixh::ds_dbg);
}
#else  // FPR_PURE_CABI
}  // namespace c1ixh

static PFN_cuTensorMapEncodeTiled_v12000 c_ix_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p)
      fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

static bool c_ix_enc3(CUtensorMap* m, CUtensorMapDataType ty, const void* p, cuuint64_t d0, cuuint64_t d1, cuuint64_t d2,
                      cuuint64_t s1, cuuint64_t s2, cuuint32_t b0, cuuint32_t b1, cuuint32_t b2) {
  auto fn = c_ix_encode_fn();
  if (!fn || !p) return false;
  const cuuint64_t d[3] = {d0, d1, d2}, st[2] = {s1, s2};
  const cuuint32_t b[3] = {b0, b1, b2}, es[3] = {1, 1, 1};
  return fn(m, ty, 3, const_cast<void*>(p), d, st, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

static int c_ix_info(const void* vp) {
  auto* p = const_cast<FprC1ixInfoArgs*>(static_cast<const FprC1ixInfoArgs*>(vp));
  if (!p) return FPR_E_ARG;
  p->ix_bytes = (int64_t)sizeof(c1ix::IxLayer);
  p->eg_bytes = (int64_t)sizeof(c1eg::EngArgs);
  p->e0_bytes = (int64_t)sizeof(c1e0::E0Args);
  p->xs_bytes = (int64_t)c1ix::XS_BYTES;
  p->ds_words = (int64_t)c1ix::DS_WORDS;
  p->nrm = (int64_t)C1M_NRM;
  return FPR_OK;
}

static int c_ix_maps(const void* vp) {
  const auto* p = static_cast<const FprC1ixMapsArgs*>(vp);
  if (!p || !p->out_maps || p->out_bytes < 5 * 128) return FPR_E_ARG;
  memset(p->out_maps, 0, 5 * 128);
  CUtensorMap* m = static_cast<CUtensorMap*>(p->out_maps);
  const auto U16 = CU_TENSOR_MAP_DATA_TYPE_UINT16, U8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
  bool ok = true;
  if (p->comp_w) ok &= c_ix_enc3(m, U16, p->comp_w, 64, (cuuint64_t)p->comp_rows, 80, 10240, 128, 64, 16, 8);
  ok &= c_ix_enc3(m + 1, U16, p->wp, 64, 32, 80, 10240, 128, 64, 16, 8);
  ok &= c_ix_enc3(m + 2, U8, p->wq, 128, 4096, 10, 1280, 128, 128, 32, 2);
  ok &= c_ix_enc3(m + 3, U8, p->kpages, 128, (cuuint64_t)p->bs, (cuuint64_t)p->npages, 128, (cuuint64_t)p->kstride, 128, (cuuint32_t)p->bs, 1);
  ok &= c_ix_enc3(m + 4, U8, p->kpages, 128, (cuuint64_t)p->bs, (cuuint64_t)p->npages, 128, (cuuint64_t)p->kstride, 128, 8, 1);
  return ok ? FPR_OK : FPR_E_CUDA;
}

static int c_ix_pack_ix(const void* vp) {
  const auto* p = static_cast<const FprC1ixPackIxArgs*>(vp);
  if (!p || !p->out_ix || p->out_bytes < (int64_t)sizeof(c1ix::IxLayer) || p->n_p < 35 || p->n_v < 13) return FPR_E_ARG;
  c1ix::IxLayer L{};
  c1ix::IdxArgs& a = L.s;
  auto P = [&](int i) -> void* { return (void*)(uintptr_t)p->p[i]; };
  a.L = int(p->v[0]); a.ratio = int(p->v[1]); a.bs = int(p->v[2]);
  a.q8 = (const uint8_t*)P(0); a.wo = (const float*)P(1); a.lens = (const int*)P(2); a.kpages = (const uint8_t*)P(3);
  a.kstride = p->v[3];
  a.bt = (const int*)P(4); a.logits = (float*)P(5); a.ldl = int(p->v[4]); a.bmax = (float*)P(6); a.ldb = int(p->v[5]);
  a.cand = (int*)P(7); a.gout = (int*)P(8); a.ldg = int(p->v[6]); a.glen = (int*)P(9); a.cnt = (unsigned*)P(10);
  a.tmk = (const CUtensorMap*)P(11); a.slow = (int*)P(12); a.cand_n = (int*)P(13); a.cblk = (const int*)P(14);
  a.cblk_n = (const int*)P(15); a.tmk8 = (const CUtensorMap*)P(16);
  L.kind = int(p->v[7]); L.NR = int(p->v[8]); L.ratio = int(p->v[1]);
  L.ain = (const __nv_bfloat16*)P(17); L.pos = (const long long*)P(18); L.cos_sin = (const float*)P(19);
  L.ntc = int(p->v[9]); L.nt1 = int(p->v[9]) + 2;
  L.ks = (float*)P(20); L.wbuf = (__nv_bfloat16*)P(21); L.q = (__nv_bfloat16*)P(22); L.wq_s = (const uint8_t*)P(23);
  L.wk = (const __nv_bfloat16*)P(24); L.cnorm = (const __nv_bfloat16*)P(25); L.knorm = (const __nv_bfloat16*)P(26);
  L.eps = p->eps;
  L.ring = (float*)P(27); L.ring_stride = p->v[10]; L.rslot = (const long long*)P(28); L.cslot = (const long long*)P(29);
  L.comp = (uint8_t*)P(30); L.kidx = (uint8_t*)P(31); L.pstride = p->v[11]; L.tm = (const CUtensorMap*)P(32);
  L.skip = int(p->v[12]); L.itick = (unsigned*)P(33); L.selflag = (unsigned*)P(34);
  if (p->n_p >= 37 && p->n_v >= 14) { a.dbt = (const int*)P(35); a.preq = (const long long*)P(36); a.dbt_ld = p->v[13]; }
  if (p->n_p >= 38) L.tim = (unsigned long long*)P(37);
  if (p->n_p >= 39) L.rowsel = (unsigned*)P(38);
  if (p->n_p >= 40 && p->n_v >= 16) { a.dsc = (unsigned*)P(39); a.dthr = int(p->v[14]); a.uni = int(p->v[15]); }
  memcpy(p->out_ix, &L, sizeof(L));
  return FPR_OK;
}

static int c_ix_pack_eg(const void* vp) {
  const auto* p = static_cast<const FprC1ixPackEgArgs*>(vp);
  if (!p || !p->out_eg || p->out_bytes < (int64_t)sizeof(c1eg::EngArgs) || (p->n_p != 21 && p->n_p != 26)) return FPR_E_ARG;
  c1eg::EngArgs e{};
  auto P = [&](int i) -> void* { return (void*)(uintptr_t)p->p[i]; };
  e.li = p->li; e.kv_stride = p->kv_stride;
  e.kv = (const __nv_bfloat16*)P(0); e.keep = (const unsigned char*)P(1);
  for (int s = 0; s < c1eg::W; ++s) {
    e.kvl[s] = (__nv_bfloat16*)P(2 + s);
    e.keepl[s] = (unsigned char*)P(6 + s);
    e.kflag[s] = (unsigned*)P(10 + s);
  }
  e.qw = (const __nv_bfloat16*)P(14); e.kw = (const __nv_bfloat16*)P(15);
  e.eps = p->eps; e.clampv = p->clampv;
  e.part = (double*)P(16); e.x1 = (__nv_bfloat16*)P(17); e.zrow = (const __nv_bfloat16*)P(18);
  e.cnt = (unsigned*)P(19); e.tick = (unsigned*)P(20);
  if (p->n_p == 26) {
    e.e0 = P(21); e.kvloc = (const __nv_bfloat16*)P(22); e.keeploc = (const unsigned char*)P(23);
    e.kvcnt = (const unsigned*)P(24); e.e0tick = (const unsigned*)P(25);
  }
  memcpy(p->out_eg, &e, sizeof(e));
  return FPR_OK;
}

static int c_ix_pack_e0(const void* vp) {
  const auto* p = static_cast<const FprC1ixPackE0Args*>(vp);
  if (!p || !p->out_e0 || p->out_bytes < (int64_t)sizeof(c1e0::E0Args)) return FPR_E_ARG;
  c1e0::E0Args e{};
  auto P = [&](int i) -> void* { return (void*)(uintptr_t)p->p[i]; };
  e.NR = p->NR; e.owner = p->owner; e.cstride = p->cstride;
  e.wp[0] = (const uint8_t*)P(0); e.wp[1] = (const uint8_t*)P(1);
  e.xo[0] = (const __nv_bfloat16*)P(3); e.xo[1] = (const __nv_bfloat16*)P(4); e.keepo = (const unsigned char*)P(5);
  for (int s = 0; s < c1e0::W; ++s) {
    for (int li = 0; li < c1e0::NL; ++li) {
      e.xl[s][li] = (__nv_bfloat16*)P(6 + 2 * s + li);
      e.kvd[s][li] = (__nv_bfloat16*)P(22 + 2 * s + li);
    }
    e.keepl[s] = (unsigned char*)P(14 + s);
    e.xcnt[s] = (unsigned*)P(18 + s);
    e.kvcnt[s] = (unsigned*)P(30 + s);
  }
  e.tick = (unsigned*)P(34);
  memcpy(p->out_e0, &e, sizeof(e));
  return FPR_OK;
}

static bool c_e0_attr_set(int dev) {
  static bool done[64] = {};
  if (dev < 0 || dev >= 64) return false;
  if (!done[dev]) {
    if (cudaFuncSetAttribute(c1e0k::k_e0, cudaFuncAttributeMaxDynamicSharedMemorySize, c1e0k::SMEM) != cudaSuccess)
      return false;
    done[dev] = true;
  }
  return true;
}

static int c_ix_e0_run(const void* vp) {
  const auto* p = static_cast<const FprC1ixE0RunArgs*>(vp);
  if (!p || !p->e0b || p->rank < 0 || p->rank >= c1e0::W) return FPR_E_ARG;
  if (!c_e0_attr_set(p->call.device)) return FPR_E_CUDA;
  c1e0k::k_e0<<<c1e0k::GRID, c1e0k::THR, c1e0k::SMEM, static_cast<cudaStream_t>(p->call.stream)>>>(
      static_cast<const c1e0::E0Args*>(p->e0b), p->rank);
  return cudaGetLastError() == cudaSuccess ? FPR_OK : FPR_E_CUDA;
}

static int c_ix_aux3_mean(const void* vp) {
  const auto* p = static_cast<const FprC1ixAux3MeanArgs*>(vp);
  if (!p || !p->x0 || !p->x1 || !p->x2 || !p->dst || p->M <= 0) return FPR_E_ARG;
  c1ixh::k_aux3_mean<<<p->M * 3, 256, 0, static_cast<cudaStream_t>(p->call.stream)>>>(
      static_cast<const __nv_bfloat16*>(p->x0),
      static_cast<const __nv_bfloat16*>(p->x1),
      static_cast<const __nv_bfloat16*>(p->x2),
      static_cast<__nv_bfloat16*>(p->dst), p->M, p->dst_s0, p->dst_s1);
  return cudaGetLastError() == cudaSuccess ? FPR_OK : FPR_E_CUDA;
}

extern "C" {
static const FprFnEntry k_c1ix_fns[] = {
    {"c1ix.info", c_ix_info, nullptr, (int64_t)sizeof(FprC1ixInfoArgs)},
    {"c1ix.ix_maps", c_ix_maps, nullptr, (int64_t)sizeof(FprC1ixMapsArgs)},
    {"c1ix.pack_ix", c_ix_pack_ix, nullptr, (int64_t)sizeof(FprC1ixPackIxArgs)},
    {"c1ix.pack_eg", c_ix_pack_eg, nullptr, (int64_t)sizeof(FprC1ixPackEgArgs)},
    {"c1ix.pack_e0", c_ix_pack_e0, nullptr, (int64_t)sizeof(FprC1ixPackE0Args)},
    {"c1ix.e0_run", c_ix_e0_run, nullptr, (int64_t)sizeof(FprC1ixE0RunArgs)},
    {"c1ix.aux3_mean", c_ix_aux3_mean, nullptr, (int64_t)sizeof(FprC1ixAux3MeanArgs)},
};
static const FprExtTable k_c1ix_table = {FPR_CABI_VERSION, "c1ix", "", 7, k_c1ix_fns};
__attribute__((visibility("default"))) const FprExtTable* fpr_c1ix_table(void) { return &k_c1ix_table; }
}
#endif  // FPR_PURE_CABI
