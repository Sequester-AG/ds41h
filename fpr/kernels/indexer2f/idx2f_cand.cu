// indexer2f: a copy of an earlier ds41h candidate-logits kernel (IDX_CAND v1, not in production's ds41h kernels);
// only the namespace / extension name changed (idx2f_cand).
// Used on owned sequences: each GPU scores only its own sequences' candidate union against its own compact index-K pages.

// IDX_CAND:
// candidate-only indexer scoring for the DeepSeek-V4.1 candidate-consumer layers (24/28/32/36).
//
// Stock (vLLM 0.32.0 sparse_attn_indexer.py:825-876, decode branch) on those layers:
//   logits = DeepGEMM sm90_fp8_paged_mqa_logits over the WHOLE row [0, row_end)   (dense, ~65K positions/row)
//   apply_candidate_mask(logits, row_end, layer-20 candidate blocks)               (-inf outside the <= 2,048 blocks of 8)
//   top-512 over [0, row_end)                                                      (persistent/sampled/cooperative)
// Here:
//   prep   : per request (NEXT_N consecutive rows) the ascending, de-duplicated union of the rows' candidate blocks that lie
//            inside the row ([0, ceil(row_end/8)) -- exactly the blocks the stock mask keeps), each row's ascending block
//            list (cblk) and compact length (clen = #positions the stock mask leaves finite in [0, row_end)).
//   logits : the SAME arithmetic as DeepGEMM's sm90_fp8_paged_mqa_logits<NEXT_N, 32, 128, 64, true, false, 3, 3, 256, 128,
//            512, M> (vllm/third_party/deep_gemm, JIT instantiations in DG_JIT_CACHE_DIR) but only on the union tiles:
//            64-token tiles = 8 candidate blocks gathered by 8 TMA boxes of [8 tokens x 128 B] into one 128B-swizzled
//            [64 x 128] fp8 tile (identical smem layout to the dense 64-token page tile), the identical WGMMA
//            (MMA_64x{32 * min(NEXT_N, 2)}x32 F32E4M3E4M3 SS, 4 k-steps, scale_d = k != 0) with the identical Q / weight
//            layout (rows paired exactly like the dense kernel's 2-CTA cluster split), and the dense epilogue copied verbatim
//            (relu * weight, 4-way intra-thread sums, * kv scale, 2 xor-shuffles). Values go to a compact row per query row:
//            compact[row, 8 * rank_row(block) + offset], i.e. the row's candidate positions in ascending position order.
//            Compiled with DeepGEMM's JIT flags (no --use_fast_math).
//   remap  : after the (stock) top-k over the compact rows: compact index t -> position 8 * cblk[row, t >> 3] + (t & 7).
// Why the selected set is the dense one: every position the dense top-k can see as finite is a compact
// entry with the bit-identical value, all other dense entries are -inf (never selected while >= k finite entries exist), and
// the compaction map is strictly increasing, so key order AND index order are preserved; rows with <= 2,048 blocks give a
// compact row identical to the dense row [0, row_end).
// CUDA-graph safe: no allocation, no host sync; every data-dependent bound is read on the device.
#ifndef FPR_PURE_CABI
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#else
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <mutex>
#include <string>
#endif  // FPR_PURE_CABI
#include <cuda.h>
#include <cudaTypedefs.h>
#ifndef FPR_PURE_CABI
#include <torch/extension.h>
#endif  // FPR_PURE_CABI

#include <cub/block/block_scan.cuh>

// Same DeepGEMM / CUTLASS headers, in the same order, as deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh.
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>

#include "idx2f_cand_cabi.h"

namespace idx2f_cand {

constexpr int kHeads = 32;
constexpr int kHeadDim = 128;     // fp8 bytes per index key
constexpr int kPage = 64;         // indexer K-cache page (ratio-1 layers; DeepGEMM sm90 asserts block_kv == 64)
constexpr int kBlock = 8;         // candidate block size (config candidate_block_size)
constexpr int kTileTok = 64;      // = DeepGEMM kComputeBlockKV
constexpr int kBlkPerTile = kTileTok / kBlock;
constexpr int kMathWG = 4;        // = DeepGEMM kNumMathThreads 512 / 128
constexpr int kMathThreads = kMathWG * 128;
constexpr int kTMAThreads = 128;  // one producer warp per math warpgroup (+ Q on warp 0)
constexpr int kThreads = kMathThreads + kTMAThreads;
constexpr int kQStages = 2;
constexpr int kKVStages = 3;
constexpr int kKVTileBytes = kTileTok * kHeadDim;  // 8 KB
constexpr int kSubKVBytes = kBlock * kHeadDim;     // 1 KB = one TMA box (one 128B-swizzle atom)
constexpr int kScTileBytes = kTileTok * 4;
constexpr int kSubScBytes = kBlock * 4;            // 32 B (cp.async.bulk, 16 B granule)
constexpr int kPageValBytes = kPage * kHeadDim;    // scales follow the 64 x 128 values inside a page
constexpr int kMaxCand = 2048;                     // candidate_topk_blocks
constexpr int kNumTMARegisters = 64;               // = DeepGEMM
constexpr int kNumMathRegisters = 104;             // = DeepGEMM

template <int NEXT_N>
struct Cfg {
  static_assert(NEXT_N == 1 || NEXT_N == 2 || NEXT_N == 4, "NEXT_N in {1, 2, 4} (DeepGEMM sm90 paged MQA)");
  // Rows per WGMMA = DeepGEMM kNextNPerCTA: next_n 1 -> 1 (N 32), next_n 2 -> 2 (N 64, multicast 1),
  // next_n 4 -> 2 (N 64, 2-CTA cluster: CTA rank p takes rows 2p, 2p+1). Here one CTA runs both row pairs on one KV tile.
  static constexpr int RPM = NEXT_N >= 2 ? 2 : 1;
  static constexpr int NPAIR = NEXT_N / RPM;
  static constexpr int N = RPM * kHeads;
  static constexpr int QBytes = NEXT_N * kHeads * kHeadDim;
  static constexpr int PairQBytes = RPM * kHeads * kHeadDim;
  static constexpr int WBytes = NEXT_N * kHeads * 4;
  static constexpr int OffQ = 0;                                           // 1024-aligned TMA (128B swizzle)
  static constexpr int OffKV = OffQ + kQStages * QBytes;                   // [WG][stage] 8 KB tiles, 1024-aligned
  static constexpr int OffW = OffKV + kMathWG * kKVStages * kKVTileBytes;  // [stage] weights (cp.async.bulk)
  static constexpr int OffSc = OffW + kQStages * WBytes;                   // [WG][stage] 64 fp32 kv scales
  static constexpr int OffBar = OffSc + kMathWG * kKVStages * kScTileBytes;
  static constexpr int NumBars = 2 * kQStages + 2 * kMathWG * kKVStages;
  static constexpr int OffTask = OffBar + NumBars * 8;                     // int task_off[B + 1], int nunion[B]
  static_assert(QBytes % 1024 == 0 && PairQBytes % 1024 == 0 && OffKV % 1024 == 0, "swizzle alignment");
  static_assert(OffW % 16 == 0 && WBytes % 16 == 0 && OffSc % 16 == 0 && OffBar % 8 == 0, "alignment");
  static int smem_bytes(int B) { return 1024 + OffTask + (2 * B + 1) * 4; }  // + 1 KB for the manual base alignment
};

// ------------------------------------------------------------------------------------------------ prep (union / compaction)
// One CTA per request. Bitmaps over the request's blocks (smem, NEXT_N x nwords_max words) make the union ascending and
// duplicate-free whatever the candidate order (stock select: descending score; ds41h select_blocks: ascending) and drop
// -1 padding and blocks at or past the row's end, exactly the blocks _mask_candidates_kernel keeps for this row.
template <int NEXT_N>
struct Cnt {
  int v[NEXT_N + 1];  // [0] union, [1 + r] row r
};
template <int NEXT_N>
struct CntSum {
  __device__ __forceinline__ Cnt<NEXT_N> operator()(const Cnt<NEXT_N>& a, const Cnt<NEXT_N>& b) const {
    Cnt<NEXT_N> c;
#pragma unroll
    for (int i = 0; i <= NEXT_N; ++i) c.v[i] = a.v[i] + b.v[i];
    return c;
  }
};

constexpr int kPrepThreads = 512;  // 128 registers per thread: no spills with the 5-int scan of NEXT_N 4

struct PrepArgs {
  const int* cand;   // [rows, K] block ids (any order, -1 padded)
  long cand_stride;
  int K;
  const int* ctx;    // [rows] row ends (= context_lens [B, NEXT_N] flattened)
  int nwords_max;    // bitmap words per row (ceil(ceil(max_model_len / 8) / 32))
  int* ublk;         // [B, ustride] union block ids, ascending
  int* uslot;        // [B, ustride, NEXT_N] rank of the block in row r's list, -1 if not a candidate of row r
  int ustride;       // NEXT_N * K
  int* nunion;       // [B]
  int* cblk;         // [rows, cblk_stride] row's candidate blocks, ascending (first n_r entries valid)
  long cblk_stride;
  int* clen;         // [rows] compact length = #finite positions of the stock-masked row in [0, row_end)
};

template <int NEXT_N>
__global__ void __launch_bounds__(kPrepThreads) cand_prep_kernel(const PrepArgs a) {
  using Scan = cub::BlockScan<Cnt<NEXT_N>, kPrepThreads>;
  __shared__ typename Scan::TempStorage scan_tmp;
  __shared__ Cnt<NEXT_N> total;
  extern __shared__ unsigned bm[];  // [NEXT_N][nwords_max]
  const int b = blockIdx.x, tid = threadIdx.x;
  const int maxblk = a.nwords_max * 32;
  int L[NEXT_N], nb[NEXT_N], nbmax = 0;
#pragma unroll
  for (int r = 0; r < NEXT_N; ++r) {
    L[r] = max(0, __ldg(a.ctx + b * NEXT_N + r));
    nb[r] = min((L[r] + kBlock - 1) / kBlock, maxblk);  // blocks with 8 * blk < row_end (the mask's `valid` columns)
    nbmax = max(nbmax, nb[r]);
  }
  const int nw = (nbmax + 31) / 32;
  for (int i = tid; i < NEXT_N * nw; i += kPrepThreads) bm[(i / nw) * a.nwords_max + (i % nw)] = 0u;
  __syncthreads();
  for (int i = tid; i < NEXT_N * a.K; i += kPrepThreads) {  // NEXT_N * K is a multiple of 32: whole warps iterate
    const int r = i / a.K, j = i - r * a.K;
    const int blk = __ldg(a.cand + long(b * NEXT_N + r) * a.cand_stride + j);
    // stock _candidate_flags_kernel / _mask_candidates_kernel: -1 is ignored; a block keeps columns 8*blk.. only inside
    // [0, row_end); the "edge" clamp (start + 8*blk >= width) needs 8*blk >= width >= row_end: never inside the row.
    int nbr = nb[0];
#pragma unroll
    for (int q = 1; q < NEXT_N; ++q) nbr = r == q ? nb[q] : nbr;
    const bool ok = blk >= 0 && blk < nbr;
    // idx2f: one atomicOr per distinct word per warp. The candidate lists are ascending, so a warp's 32
    // blocks share one or two words and plain atomics serialized 32-way (prep took 45-54 us at 24 requests).
    const unsigned word = ok ? unsigned(r * a.nwords_max + (blk >> 5)) : 0xffffffffu;
    const unsigned peers = __match_any_sync(0xffffffffu, word);
    const unsigned bits = __reduce_or_sync(peers, ok ? 1u << (blk & 31) : 0u);
    if (ok && int(threadIdx.x & 31) == __ffs(peers) - 1) atomicOr(&bm[word], bits);
  }
  __syncthreads();
  const int chunk = (nw + kPrepThreads - 1) / kPrepThreads;
  const int w0 = min(nw, tid * chunk), w1 = min(nw, w0 + chunk);
  Cnt<NEXT_N> c;
#pragma unroll
  for (int i = 0; i <= NEXT_N; ++i) c.v[i] = 0;
  for (int w = w0; w < w1; ++w) {
    unsigned u = 0;
#pragma unroll
    for (int r = 0; r < NEXT_N; ++r) {
      const unsigned m = bm[r * a.nwords_max + w];
      u |= m;
      c.v[1 + r] += __popc(m);
    }
    c.v[0] += __popc(u);
  }
  Cnt<NEXT_N> base, agg;
  Scan(scan_tmp).ExclusiveScan(c, base, Cnt<NEXT_N>{}, CntSum<NEXT_N>(), agg);
  if (tid == 0) total = agg;
  int* ublk = a.ublk + long(b) * a.ustride;
  int* uslot = a.uslot + long(b) * a.ustride * NEXT_N;
  for (int w = w0; w < w1; ++w) {
    unsigned m[NEXT_N], u = 0;
#pragma unroll
    for (int r = 0; r < NEXT_N; ++r) u |= (m[r] = bm[r * a.nwords_max + w]);
    while (u) {
      const int bit = __ffs(u) - 1;
      u &= u - 1;
      const int blk = w * 32 + bit, ui = base.v[0]++;
      ublk[ui] = blk;
#pragma unroll
      for (int r = 0; r < NEXT_N; ++r) {
        int s = -1;
        if ((m[r] >> bit) & 1u) {
          s = base.v[1 + r]++;
          a.cblk[long(b * NEXT_N + r) * a.cblk_stride + s] = blk;
        }
        uslot[long(ui) * NEXT_N + r] = s;
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    a.nunion[b] = total.v[0];
#pragma unroll
    for (int r = 0; r < NEXT_N; ++r) {
      const int n = total.v[1 + r];
      // Only the row's newest block (row_end - 1) / 8 can be partial; every other kept block lies inside [0, row_end).
      const int newest = nb[r] - 1;
      const bool has = n > 0 && ((bm[r * a.nwords_max + (newest >> 5)] >> (newest & 31)) & 1u);
      const int tail = L[r] - kBlock * newest;  // 1..8
      a.clen[b * NEXT_N + r] = n * kBlock - (has ? kBlock - tail : 0);
    }
  }
}

// ------------------------------------------------------------------------------------------------ candidate logits
struct LogitsArgs {
  const int* nunion;       // [B]
  const int* ublk;         // [B, ustride]
  const int* uslot;        // [B, ustride, NEXT_N]
  int ustride;
  const int* ctx;          // [B * NEXT_N] row ends
  const int* block_table;  // [B, bt_stride]
  long bt_stride;
  const float* weights;    // [B * NEXT_N, 32] contiguous
  const uint8_t* kv;       // fused paged index-K cache: page p at kv + p * page_stride: 64 x 128 fp8, then 64 fp32 scales
  long page_stride;
  int num_pages;           // kv.size(0): block-table entries outside [0, num_pages) read zeros (= stock's tensor maps)
  float* out;              // [B * NEXT_N, out_stride] compact logits
  long out_stride;
  int B;
  const int* upk;          // idx2f: optional [B, ustride] packed (page << 3) | (blk & 7) of each union block (prep2), else
                           // the producer reads ublk then the block table (two dependent loads per tile)
  int dense;               // idx2f dense mode (layers 2 / 8 / 14 / 20 instead of DeepGEMM): the union of a request is
                           // all of its blocks [0, ceil(max_r L_r / 8)), position = 8 * block + offset; ublk / uslot /
                           // nunion unused; whole pages per TMA box (tm_kvp)
  int page_tok;            // tokens (compressed positions) per index-K page: 64 (ratio 1) or 32 (ratio 2)
};

using Barrier = cutlass::arch::ClusterTransactionBarrier;

// Task = (request b, chunk t): math warpgroup g scores union tile 4 t + g (64 tokens = 8 candidate blocks), the way the
// dense kernel's 4 math warpgroups score the 4 x 64-token blocks of one 256-token split. Every CTA walks a contiguous,
// equally sized range of the global task list (tasks have equal cost), in request order.
struct TaskIter {
  const int* off;
  int g, hi, b;
  __device__ __forceinline__ bool next(int& tb, int& tt) {
    if (g >= hi) return false;
    while (off[b + 1] <= g) ++b;
    tb = b, tt = g - off[b], ++g;
    return true;
  }
};

template <int NEXT_N>
__global__ void __launch_bounds__(kThreads, 1)
    cand_logits_kernel(const __grid_constant__ LogitsArgs a, const __grid_constant__ CUtensorMap tm_q,
                       const __grid_constant__ CUtensorMap tm_kv, const __grid_constant__ CUtensorMap tm_kvp) {
  using C = Cfg<NEXT_N>;
  using WGMMA = typename deep_gemm::mma::sm90::FP8MMASelector<C::N>::type;
  namespace ptx = deep_gemm::ptx;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int warp_idx = __shfl_sync(0xffffffffu, int(threadIdx.x) / 32, 0);
  const int lane = int(ptx::get_lane_idx());
  int* task_off = reinterpret_cast<int*>(smem + C::OffTask);
  int* s_nu = task_off + a.B + 1;
  Barrier* bars = reinterpret_cast<Barrier*>(smem + C::OffBar);
  Barrier* full_q = bars;
  Barrier* empty_q = bars + kQStages;
  Barrier* full_kv = bars + 2 * kQStages;                         // [WG][stage]
  Barrier* empty_kv = bars + 2 * kQStages + kMathWG * kKVStages;  // [WG][stage]

  // Task prefix over requests (warp 0): ntask_b = ceil(nunion_b / 32) chunks of 4 tiles.
  if (warp_idx == 0) {
    const int per = (a.B + 31) / 32, j0 = min(a.B, lane * per), j1 = min(a.B, j0 + per);
    int s = 0;
    for (int j = j0; j < j1; ++j) {
      int nu;
      if (a.dense) {
        int mx = 0;
#pragma unroll
        for (int r = 0; r < NEXT_N; ++r) mx = max(mx, __ldg(a.ctx + j * NEXT_N + r));
        nu = (mx + kBlock - 1) / kBlock;
      } else {
        nu = __ldg(a.nunion + j);
      }
      s_nu[j] = nu;
      s += (nu + kBlkPerTile * kMathWG - 1) / (kBlkPerTile * kMathWG);
    }
    int inc = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += y;
    }
    int run = inc - s;
    for (int j = j0; j < j1; ++j) {
      task_off[j] = run;
      run += (s_nu[j] + kBlkPerTile * kMathWG - 1) / (kBlkPerTile * kMathWG);
    }
    if (lane == 31) task_off[a.B] = inc;
  }
  if (warp_idx == kMathThreads / 32 && cute::elect_one_sync()) {
    for (int i = 0; i < kQStages; ++i) full_q[i].init(1), empty_q[i].init(kMathThreads);
    for (int i = 0; i < kMathWG * kKVStages; ++i) full_kv[i].init(1), empty_kv[i].init(128);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  const long total = task_off[a.B];
  const int lo = int(total * blockIdx.x / gridDim.x), hi = int(total * (blockIdx.x + 1) / gridDim.x);
  if (lo >= hi) return;
  TaskIter it{task_off, lo, hi, 0};

  if (warp_idx >= kMathThreads / 32) {
    // ------------------------------------------------------------------ producers
    cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();
    const int g = warp_idx - kMathThreads / 32;
    uint32_t kv_iter = 0, q_iter = 0;
    int cur_b = -1, b, t;
    while (it.next(b, t)) {
      if (g == 0 && b != cur_b) {
        const uint32_t qs = q_iter % kQStages, qph = (q_iter / kQStages) & 1;
        ++q_iter;
        empty_q[qs].wait(qph ^ 1);
        if (cute::elect_one_sync()) {
          uint8_t* sq = smem + C::OffQ + qs * C::QBytes;
          cute::SM90_TMA_LOAD_2D::copy(&tm_q, reinterpret_cast<uint64_t*>(&full_q[qs]),
                                       static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL), sq, 0,
                                       b * NEXT_N * kHeads);
          cute::SM90_BULK_COPY_G2S::copy(a.weights + long(b) * NEXT_N * kHeads, reinterpret_cast<uint64_t*>(&full_q[qs]),
                                         smem + C::OffW + qs * C::WBytes, C::WBytes);
          full_q[qs].arrive_and_expect_tx(C::QBytes + C::WBytes);
        }
        __syncwarp();
      }
      cur_b = b;
      const int nu = s_nu[b];
      const int tile = t * kMathWG + g;
      if (tile * kBlkPerTile >= nu) continue;
      if (a.dense) {
        // whole pages: 64 / page_tok boxes of [128 B x page_tok] + their scales; a page past the request's last block
        // (second half of a ratio-2 tile) loads the tile's first page again (values masked by the row ends, as stock's
        // block-0 reads)
        const int P = a.page_tok, npp = kTileTok / P, tok0 = tile * kTileTok;
        int pg = 0;
        if (lane < npp) {
          const int pi = (tok0 + lane * P < nu * kBlock) ? tok0 / P + lane : tok0 / P;
          pg = __ldg(a.block_table + long(b) * a.bt_stride + pi);
        }
        const uint32_t ks = kv_iter % kKVStages, kph = (kv_iter / kKVStages) & 1;
        ++kv_iter;
        Barrier& fb = full_kv[g * kKVStages + ks];
        empty_kv[g * kKVStages + ks].wait(kph ^ 1);
        if (lane < npp) {
          uint8_t* skv = smem + C::OffKV + (g * kKVStages + ks) * kKVTileBytes + lane * P * kHeadDim;
          cute::SM90_TMA_LOAD_3D::copy(&tm_kvp, reinterpret_cast<uint64_t*>(&fb),
                                       static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL), skv, 0, 0, pg);
          uint8_t* ssc = smem + C::OffSc + (g * kKVStages + ks) * kScTileBytes + lane * P * 4;
          cute::SM90_BULK_COPY_G2S::copy(a.kv + long(pg) * a.page_stride + P * kHeadDim, reinterpret_cast<uint64_t*>(&fb),
                                         ssc, P * 4);
        }
        __syncwarp();
        if (lane == 0) fb.arrive_and_expect_tx(kTileTok * (kHeadDim + 4));
        __syncwarp();
        continue;
      }
      const int nvalid = min(kBlkPerTile, nu - tile * kBlkPerTile);
      // idx2f: the tile's page indices are loaded BEFORE the slot wait (their latency overlaps it)
      int page = 0, tip = 0;
      if (lane < nvalid) {
        if (a.upk != nullptr) {
          const int v = __ldg(a.upk + long(b) * a.ustride + tile * kBlkPerTile + lane);
          page = v >> 3, tip = (v & 7) * kBlock;
        } else {
          const int blk = __ldg(a.ublk + long(b) * a.ustride + tile * kBlkPerTile + lane);
          const int tok = blk * kBlock;
          page = __ldg(a.block_table + long(b) * a.bt_stride + tok / kPage);
          tip = tok % kPage;
        }
      }
      const uint32_t ks = kv_iter % kKVStages, kph = (kv_iter / kKVStages) & 1;
      ++kv_iter;
      Barrier& fb = full_kv[g * kKVStages + ks];
      empty_kv[g * kKVStages + ks].wait(kph ^ 1);
      bool scale_copy = false;
      if (lane < nvalid) {
        uint8_t* skv = smem + C::OffKV + (g * kKVStages + ks) * kKVTileBytes + lane * kSubKVBytes;
        // Values: the tensor map zero-fills a page outside [0, num_pages) and still counts the full box (as stock).
        cute::SM90_TMA_LOAD_3D::copy(&tm_kv, reinterpret_cast<uint64_t*>(&fb),
                                     static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL), skv, 0, tip, page);
        uint8_t* ssc = smem + C::OffSc + (g * kKVStages + ks) * kScTileBytes + lane * kSubScBytes;
        scale_copy = page >= 0 && page < a.num_pages;
        if (scale_copy) {
          cute::SM90_BULK_COPY_G2S::copy(a.kv + long(page) * a.page_stride + kPageValBytes + tip * 4,
                                         reinterpret_cast<uint64_t*>(&fb), ssc, kSubScBytes);
        } else {
          // Stock reads the scales through a tensor map too: an out-of-range page gives zeros. Plain shared stores,
          // read by the math warps' plain shared loads after the barrier (the arrive below releases them).
          reinterpret_cast<float4*>(ssc)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
          reinterpret_cast<float4*>(ssc)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      const int ncopies = __popc(__ballot_sync(0xffffffffu, scale_copy));
      __syncwarp();
      if (lane == 0) fb.arrive_and_expect_tx(nvalid * kSubKVBytes + ncopies * kSubScBytes);
      __syncwarp();
    }
  } else {
    // ------------------------------------------------------------------ math warpgroups (DeepGEMM math path)
    cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();
    const int wg = warp_idx / 4;
    float accum[WGMMA::kNumAccum];
    const uint32_t sub_warp_offset = (warp_idx % 4) * 16;
    const uint32_t v_0_offset = lane / 4 + 0;
    const uint32_t v_1_offset = lane / 4 + 8;
    uint32_t kv_iter = 0, q_iter = 0, qs = 0;
    int cur_b = -1, nu = 0, b, t;
    int L[NEXT_N];
    while (it.next(b, t)) {
      if (b != cur_b) {
        if (cur_b >= 0) empty_q[qs].arrive();
        qs = q_iter % kQStages;
        const uint32_t qph = (q_iter / kQStages) & 1;
        ++q_iter;
        full_q[qs].wait(qph);
        cur_b = b;
        nu = s_nu[b];
#pragma unroll
        for (int r = 0; r < NEXT_N; ++r) L[r] = __ldg(a.ctx + b * NEXT_N + r);
      }
      const int tile = t * kMathWG + wg;
      if (tile * kBlkPerTile >= nu) continue;
      // This warp's 16 tile rows are tokens 16 w .. 16 w + 15 = union entries u0 (rows v_0) and u0 + 1 (rows v_1).
      const int u0 = tile * kBlkPerTile + (warp_idx % 4) * 2, u1 = u0 + 1;
      const bool ok0 = u0 < nu, ok1 = u1 < nu;
      int pos0 = -1, pos1 = -1, slot0[NEXT_N], slot1[NEXT_N];
#pragma unroll
      for (int r = 0; r < NEXT_N; ++r) slot0[r] = slot1[r] = -1;
      if (lane % 4 == 0 && a.dense) {
        pos0 = u0 * kBlock + int(v_0_offset);
        pos1 = u1 * kBlock + int(v_0_offset);
#pragma unroll
        for (int r = 0; r < NEXT_N; ++r) {
          slot0[r] = (ok0 && u0 * kBlock < L[r]) ? u0 : -1;
          slot1[r] = (ok1 && u1 * kBlock < L[r]) ? u1 : -1;
        }
      } else if (lane % 4 == 0) {
        if (ok0) pos0 = __ldg(a.ublk + long(b) * a.ustride + u0) * kBlock + int(v_0_offset);
        if (ok1) pos1 = __ldg(a.ublk + long(b) * a.ustride + u1) * kBlock + int(v_0_offset);
#pragma unroll
        for (int r = 0; r < NEXT_N; ++r) {
          if (ok0) slot0[r] = __ldg(a.uslot + (long(b) * a.ustride + u0) * NEXT_N + r);
          if (ok1) slot1[r] = __ldg(a.uslot + (long(b) * a.ustride + u1) * NEXT_N + r);
        }
      }
      const uint32_t ks = kv_iter % kKVStages, kph = (kv_iter / kKVStages) & 1;
      ++kv_iter;
      full_kv[wg * kKVStages + ks].wait(kph);
      uint8_t* skv = smem + C::OffKV + (wg * kKVStages + ks) * kKVTileBytes;
      const float* ssc = reinterpret_cast<const float*>(smem + C::OffSc + (wg * kKVStages + ks) * kScTileBytes);
      const float* sw = reinterpret_cast<const float*>(smem + C::OffW + qs * C::WBytes);
      float scale_kv_0 = 0.f, scale_kv_1 = 0.f;
#pragma unroll
      for (int p = 0; p < C::NPAIR; ++p) {
        uint8_t* sq = smem + C::OffQ + qs * C::QBytes + p * C::PairQBytes;
        // Issue WGMMA (= DeepGEMM sm90_fp8_paged_mqa_logits.cuh: A = KV tile, B = Q of the row pair, K = 128 in 4 steps)
#pragma unroll
        for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
        ptx::warpgroup_arrive();
#pragma unroll
        for (uint32_t k = 0; k < kHeadDim / WGMMA::K; ++k) {
          auto desc_a = deep_gemm::mma::sm90::make_smem_desc(
              reinterpret_cast<__nv_fp8_e4m3*>(skv) + k * WGMMA::K, deep_gemm::mma::sm90::to_swizzle_cute_type<kHeadDim>(),
              0, kHeadDim * 8);
          auto desc_b = deep_gemm::mma::sm90::make_smem_desc(
              reinterpret_cast<__nv_fp8_e4m3*>(sq) + k * WGMMA::K, deep_gemm::mma::sm90::to_swizzle_cute_type<kHeadDim>(),
              0, kHeadDim * 8);
          WGMMA::wgmma(desc_a, desc_b, accum, k);
        }
        ptx::warpgroup_commit_batch();
#pragma unroll
        for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
        if (p == 0) {
          // Read per-KV scales
          scale_kv_0 = ptx::ld_shared(ssc + sub_warp_offset + v_0_offset);
          scale_kv_1 = ptx::ld_shared(ssc + sub_warp_offset + v_1_offset);
        }
        ptx::warpgroup_wait<0>();
        if (p == C::NPAIR - 1) empty_kv[wg * kKVStages + ks].arrive();

        // Reduce over the head dim and store (verbatim DeepGEMM epilogue; weights read from smem per row)
        static constexpr uint32_t kNumAccumPerReduce = kHeads / 2;
        static_assert(WGMMA::kNumAccum % kNumAccumPerReduce == 0, "Invalid accumulation");
        static_assert(WGMMA::kNumAccum / kNumAccumPerReduce == C::RPM, "Invalid accumulation");
#pragma unroll
        for (uint32_t i = 0; i < C::RPM; ++i) {
          const int r = p * C::RPM + int(i);
          float weights[kHeads / 4];
#pragma unroll
          for (uint32_t j = 0; j < kHeads / 4; ++j)
            weights[j] = ptx::ld_shared(sw + r * kHeads + (j / 2) * 8 + (j & 1) + (lane % 4) * 2);
          auto shifted_accum = accum + i * kNumAccumPerReduce;
          const auto transform = [&](const uint32_t& j) { return fmaxf(shifted_accum[j], 0) * weights[(j / 4) * 2 + (j & 1)]; };

          // Intra-thread reduction
          float sum[4] = {transform(0), transform(1), transform(2), transform(3)};
#pragma unroll
          for (uint32_t j = 1; j < kHeads / 8; ++j) {
#pragma unroll
            for (uint32_t k = 0; k < 4; k++) sum[k] += transform(j * 4 + k);
          }
          float v_0 = (sum[0] + sum[1]) * scale_kv_0;
          float v_1 = (sum[2] + sum[3]) * scale_kv_1;

          // Inter-thread reduction
#pragma unroll
          for (uint32_t j = 0; j < 2; ++j) {
            const auto offset = static_cast<int>(1u << j);
            v_0 += __shfl_xor_sync(0xffffffffu, v_0, offset);
            v_1 += __shfl_xor_sync(0xffffffffu, v_1, offset);
          }

          // Store into the compact row (one lane per quad; the dense kernel's 4 redundant writes carry the same value).
          if (lane % 4 == 0) {
            float* orow = a.out + long(b * NEXT_N + r) * a.out_stride;
            if (slot0[r] >= 0 && pos0 < L[r]) orow[slot0[r] * kBlock + int(v_0_offset)] = v_0;
            if (slot1[r] >= 0 && pos1 < L[r]) orow[slot1[r] * kBlock + int(v_0_offset)] = v_1;
          }
        }
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------ remap
// In place: compact index t (< clen of the row) -> request-local position 8 * cblk[row, t >> 3] + (t & 7); -1 stays -1.
__global__ void cand_remap_kernel(int* idx, long idx_stride, int k, const int* __restrict__ cblk, long cblk_stride) {
  const long row = blockIdx.x;
  int* p = idx + row * idx_stride;
  const int* c = cblk + row * cblk_stride;
  for (int j = threadIdx.x; j < k; j += blockDim.x) {
    const int t = p[j];
    if (t >= 0) p[j] = (__ldg(c + (t >> 3)) << 3) | (t & 7);
  }
}

// ------------------------------------------------------------------------------------------------ host
// C ABI: the host work + launch of each
// function is a run_* function on a plain argument struct and an explicit stream, used by the pybind functions (checks,
// messages, CUDAGuard and the lazy SMEM attributes unchanged) and by the C entries of fpr_idx2f_cand_table(). Kernels
// unchanged.
PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult q{};
    cudaError_t ce = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q);
#ifndef FPR_PURE_CABI
    TORCH_CHECK(ce == cudaSuccess && ptr, "cuTensorMapEncodeTiled not available");
#else
    if (ce != cudaSuccess || !ptr) { std::fprintf(stderr, "cuTensorMapEncodeTiled not available\n"); std::abort(); }
#endif
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

CUresult encode_rc(const void* base, int rank, const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,
                   CUtensorMapSwizzle sw, CUtensorMap* m) {
  cuuint32_t es[5] = {1, 1, 1, 1, 1};
  return encode_fn()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void*>(base), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

#ifndef FPR_PURE_CABI
void check_i32(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kInt, name, ": int32 CUDA tensor expected");
}
#endif  // FPR_PURE_CABI

constexpr int kMaxB = 1024;  // requests per call (task prefix in smem)

// One flag per (instantiation, device): raise the dynamic smem limit once per kernel (prep needs > 48 KB past MAXLEN 786K
// at next_n 4; the logits kernel always needs ~140 KB, set at the largest size: a later capture never changes it).
// pybind: on first use (as the old function-local statics); C ABI: init.
template <int NEXT_N>
bool* prep_set() {
  static bool f[64] = {};
  return f;
}
template <int NEXT_N>
bool* logits_set() {
  static bool f[64] = {};
  return f;
}
int cur_dev() {
  int d = 0;
  cudaGetDevice(&d);
  return d;
}

// failures of a run_* function: the pybind path re-raises them with the old messages, the C entries return codes
enum RunErr { RE_OK = 0, RE_ENCODE, RE_PREP_SMEM, RE_LOGITS_SMEM, RE_LAUNCH, RE_INIT };
struct RunRes {
  RunErr e;
  int detail;        // CUresult / cudaError_t / smem bytes
  const char* what;  // tensor-map name
};

template <int NEXT_N>
RunRes launch_prep(const PrepArgs& a, int B, int smem, cudaStream_t st, bool lazy) {
  bool& set = prep_set<NEXT_N>()[cur_dev() & 63];
  if (!set) {
    if (!lazy) return {RE_INIT, 0, nullptr};
    if (cudaFuncSetAttribute(cand_prep_kernel<NEXT_N>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 8192 * 4) != cudaSuccess)
      return {RE_PREP_SMEM, 0, nullptr};
    set = true;
  }
  cand_prep_kernel<NEXT_N><<<B, kPrepThreads, smem, st>>>(a);
  const cudaError_t e = cudaGetLastError();
  return {e == cudaSuccess ? RE_OK : RE_LAUNCH, int(e), nullptr};
}

template <int NEXT_N>
RunRes launch_logits(const LogitsArgs& a, const CUtensorMap& tm_q, const CUtensorMap& tm_kv, const CUtensorMap& tm_kvp,
                     cudaStream_t st, bool lazy) {
  bool& set = logits_set<NEXT_N>()[cur_dev() & 63];
  if (!set) {
    const int mx = Cfg<NEXT_N>::smem_bytes(kMaxB);
    if (!lazy) return {RE_INIT, 0, nullptr};
    if (cudaFuncSetAttribute(cand_logits_kernel<NEXT_N>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx) != cudaSuccess)
      return {RE_LOGITS_SMEM, mx, nullptr};
    set = true;
  }
  const int smem = Cfg<NEXT_N>::smem_bytes(a.B);
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, cur_dev());
  cand_logits_kernel<NEXT_N><<<sms, kThreads, smem, st>>>(a, tm_q, tm_kv, tm_kvp);
  const cudaError_t e = cudaGetLastError();
  return {e == cudaSuccess ? RE_OK : RE_LAUNCH, int(e), nullptr};
}

// ---- the launches (both paths)
RunRes run_prep(const FprIdx2fCandPrepArgs& c, bool lazy) {
  const int B = int(c.rows / c.next_n);
  if (!B) return {RE_OK, 0, nullptr};
  const int K = int(c.k);
  PrepArgs a{c.cand, c.ld_cand, K, c.ctx, int(c.nwords_max), c.ublk, c.uslot, int(c.next_n * K), c.nunion, c.cblk, c.ld_cblk, c.clen};
  const int smem = int(c.next_n * c.nwords_max * 4);
  if (c.next_n == 4) return launch_prep<4>(a, B, smem, c.call.stream, lazy);
  if (c.next_n == 2) return launch_prep<2>(a, B, smem, c.call.stream, lazy);
  return launch_prep<1>(a, B, smem, c.call.stream, lazy);
}

RunRes run_logits(const FprIdx2fCandLogitsArgs& c, bool lazy) {
  const int B = int(c.b), next_n = int(c.next_n);
  if (!B) return {RE_OK, 0, nullptr};
  // Q: 2D [B*next_n*32 rows, 128 B], box [128 B, next_n*32 rows], 128B swizzle (= DeepGEMM tensor_map_q, both row pairs).
  const cuuint64_t qd[2] = {cuuint64_t(kHeadDim), cuuint64_t(B) * next_n * kHeads};
  const cuuint64_t qs[1] = {cuuint64_t(kHeadDim)};
  const cuuint32_t qb[2] = {cuuint32_t(kHeadDim), cuuint32_t(next_n * kHeads)};
  CUtensorMap tm_q, tm_kv;
  CUresult r = encode_rc(c.q, 2, qd, qs, qb, CU_TENSOR_MAP_SWIZZLE_128B, &tm_q);
  if (r != CUDA_SUCCESS) return {RE_ENCODE, int(r), "q"};
  // KV values: 3D [128 B, 64 tokens, pages] (strides 128 B, page bytes), box [128, 8, 1] = one candidate block = one
  // 1 KB swizzle atom; 8 boxes at 1 KB offsets rebuild the dense kernel's [64 x 128] 128B-swizzled tile.
  const cuuint64_t kd[3] = {cuuint64_t(kHeadDim), cuuint64_t(kPage), cuuint64_t(c.num_pages)};
  const cuuint64_t kst[2] = {cuuint64_t(kHeadDim), cuuint64_t(c.page_stride)};
  const cuuint32_t kb[3] = {cuuint32_t(kHeadDim), cuuint32_t(kBlock), 1};
  r = encode_rc(c.kv, 3, kd, kst, kb, CU_TENSOR_MAP_SWIZZLE_128B, &tm_kv);
  if (r != CUDA_SUCCESS) return {RE_ENCODE, int(r), "kv"};
  LogitsArgs a{c.nunion, c.ublk, c.uslot, int(c.ustride), c.ctx, c.block_table, c.ld_bt, c.weights, c.kv, c.page_stride,
               int(c.num_pages), c.out, c.ld_out, B, nullptr, 0, kPage};
  if (c.upk) a.upk = c.upk;
  if (next_n == 4) return launch_logits<4>(a, tm_q, tm_kv, tm_kv, c.call.stream, lazy);
  if (next_n == 2) return launch_logits<2>(a, tm_q, tm_kv, tm_kv, c.call.stream, lazy);
  return launch_logits<1>(a, tm_q, tm_kv, tm_kv, c.call.stream, lazy);
}

RunRes run_logits_dense(const FprIdx2fCandLogitsDenseArgs& c, bool lazy) {
  const int B = int(c.b), next_n = int(c.next_n), P = int(c.page_tok);
  if (!B) return {RE_OK, 0, nullptr};
  const cuuint64_t qd[2] = {cuuint64_t(kHeadDim), cuuint64_t(B) * next_n * kHeads};
  const cuuint64_t qs[1] = {cuuint64_t(kHeadDim)};
  const cuuint32_t qb[2] = {cuuint32_t(kHeadDim), cuuint32_t(next_n * kHeads)};
  CUtensorMap tm_q, tm_kv, tm_kvp;
  CUresult r = encode_rc(c.q, 2, qd, qs, qb, CU_TENSOR_MAP_SWIZZLE_128B, &tm_q);
  if (r != CUDA_SUCCESS) return {RE_ENCODE, int(r), "q"};
  const cuuint64_t kd[3] = {cuuint64_t(kHeadDim), cuuint64_t(P), cuuint64_t(c.num_pages)};
  const cuuint64_t kst[2] = {cuuint64_t(kHeadDim), cuuint64_t(c.page_stride)};
  const cuuint32_t kb8[3] = {cuuint32_t(kHeadDim), cuuint32_t(kBlock), 1};
  const cuuint32_t kbp[3] = {cuuint32_t(kHeadDim), cuuint32_t(P), 1};
  r = encode_rc(c.kv, 3, kd, kst, kb8, CU_TENSOR_MAP_SWIZZLE_128B, &tm_kv);
  if (r != CUDA_SUCCESS) return {RE_ENCODE, int(r), "kv"};
  r = encode_rc(c.kv, 3, kd, kst, kbp, CU_TENSOR_MAP_SWIZZLE_128B, &tm_kvp);
  if (r != CUDA_SUCCESS) return {RE_ENCODE, int(r), "kv page"};
  LogitsArgs a{nullptr, nullptr, nullptr, 0, c.ctx, c.block_table, c.ld_bt, c.weights, c.kv, c.page_stride, int(c.num_pages),
               c.out, c.ld_out, B, nullptr, 1, P};
  if (next_n == 4) return launch_logits<4>(a, tm_q, tm_kv, tm_kvp, c.call.stream, lazy);
  if (next_n == 2) return launch_logits<2>(a, tm_q, tm_kv, tm_kvp, c.call.stream, lazy);
  return launch_logits<1>(a, tm_q, tm_kv, tm_kvp, c.call.stream, lazy);
}

RunRes run_remap(const FprIdx2fCandRemapArgs& c) {
  if (!c.rows || !c.k) return {RE_OK, 0, nullptr};
  cand_remap_kernel<<<int(c.rows), 128, 0, c.call.stream>>>(c.idx, c.ld_idx, int(c.k), c.cblk, c.ld_cblk);
  const cudaError_t e = cudaGetLastError();
  return {e == cudaSuccess ? RE_OK : RE_LAUNCH, int(e), nullptr};
}

// pybind: the old messages
#ifndef FPR_PURE_CABI
void raise_run(const RunRes& r) {
  switch (r.e) {
    case RE_OK: return;
    case RE_ENCODE: TORCH_CHECK(false, "cuTensorMapEncodeTiled(", r.what, ") failed: ", r.detail);
    case RE_PREP_SMEM: TORCH_CHECK(false, "prep smem attribute");
    case RE_LOGITS_SMEM: TORCH_CHECK(false, "logits smem attribute (", r.detail, " B)");
    default: C10_CUDA_CHECK(static_cast<cudaError_t>(r.detail));
  }
}
#endif  // FPR_PURE_CABI

#ifndef FPR_PURE_CABI
FprCall call_of(const at::Tensor& t) {
  FprCall c;
  c.stream = at::cuda::getCurrentCUDAStream();
  c.device = t.get_device();
  c.rank = 0;
  return c;
}
#endif  // FPR_PURE_CABI

// ---- pybind (signatures, checks, messages and behaviour unchanged)
// cand [rows, K] int32 (stride(1) == 1), ctx [rows] int32 contiguous (= context_lens [B, next_n]); outputs preallocated:
// ublk [B, next_n*K], uslot [B, next_n*K, next_n], nunion [B], cblk [rows, >= K], clen [rows] (all int32, contiguous rows).
#ifndef FPR_PURE_CABI
void prep(at::Tensor cand, at::Tensor ctx, int64_t next_n, int64_t nwords_max, at::Tensor ublk, at::Tensor uslot,
          at::Tensor nunion, at::Tensor cblk, at::Tensor clen) {
  for (auto* p : {&cand, &ctx, &ublk, &uslot, &nunion, &cblk, &clen}) check_i32(*p, "prep");
  TORCH_CHECK(cand.dim() == 2 && cand.stride(1) == 1 && ctx.is_contiguous() && nunion.is_contiguous() && clen.is_contiguous(),
              "prep: layout");
  TORCH_CHECK(ublk.is_contiguous() && uslot.is_contiguous() && cblk.dim() == 2 && cblk.stride(1) == 1, "prep: outputs");
  const int rows = int(cand.size(0)), K = int(cand.size(1));
  TORCH_CHECK(next_n == 1 || next_n == 2 || next_n == 4, "prep: next_n in {1, 2, 4}");
  TORCH_CHECK(rows % next_n == 0 && ctx.numel() >= rows && K > 0 && K <= kMaxCand && cblk.size(0) >= rows && cblk.size(1) >= K,
              "prep: shapes");
  TORCH_CHECK((next_n * K) % 32 == 0, "prep: next_n * K must be a multiple of 32 (warp-uniform loop)");
  const int B = rows / int(next_n);
  TORCH_CHECK(ublk.numel() >= long(B) * next_n * K && uslot.numel() >= long(B) * next_n * K * next_n && nunion.numel() >= B &&
                  clen.numel() >= rows, "prep: output sizes");
  TORCH_CHECK(nwords_max > 0 && nwords_max <= 8192, "prep: nwords_max");
  if (!B) return;
  const c10::cuda::CUDAGuard guard(cand.device());
  FprIdx2fCandPrepArgs c{};
  c.call = call_of(cand);
  c.cand = cand.data_ptr<int>();
  c.ld_cand = cand.stride(0);
  c.rows = rows;
  c.k = K;
  c.ctx = ctx.data_ptr<int>();
  c.next_n = next_n;
  c.nwords_max = nwords_max;
  c.ublk = ublk.data_ptr<int>();
  c.uslot = uslot.data_ptr<int>();
  c.nunion = nunion.data_ptr<int>();
  c.cblk = cblk.data_ptr<int>();
  c.ld_cblk = cblk.stride(0);
  c.clen = clen.data_ptr<int>();
  raise_run(run_prep(c, true));
}
#endif  // FPR_PURE_CABI

// q [B, next_n, 32, 128] float8_e4m3fn contiguous; kv uint8 [num_pages, 64, 1, 132] (DeepGEMM fused layout, stride(0) =
// page bytes); weights [>= B*next_n, 32] fp32 rows contiguous; ctx [B*next_n] int32; block_table [B, P] int32 stride(1) 1;
// ublk / uslot / nunion from prep; out [B*next_n, cw] fp32 (stride(1) 1). Writes out[row, s] for s < clen[row] only.
#ifndef FPR_PURE_CABI
void logits(at::Tensor q, at::Tensor kv, at::Tensor weights, at::Tensor ctx, at::Tensor block_table, at::Tensor ublk,
            at::Tensor uslot, at::Tensor nunion, at::Tensor out, std::optional<at::Tensor> upk) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kFloat8_e4m3fn && q.dim() == 4 && q.is_contiguous(), "q: [B, next_n, 32, 128] fp8");
  const int B = int(q.size(0)), next_n = int(q.size(1));
  TORCH_CHECK(q.size(2) == kHeads && q.size(3) == kHeadDim, "q: 32 heads x 128");
  TORCH_CHECK(next_n == 1 || next_n == 2 || next_n == 4, "next_n in {1, 2, 4}");
  if (!B) return;
  TORCH_CHECK(kv.is_cuda() && kv.scalar_type() == at::kByte && kv.dim() == 4 && kv.size(1) == kPage && kv.size(2) == 1 &&
                  kv.size(3) == kHeadDim + 4 && kv.stride(0) % 16 == 0 && kv.stride(0) >= kPage * (kHeadDim + 4) &&
                  reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0, "kv: fused fp8 index-K pages [n, 64, 1, 132]");
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == at::kFloat && weights.dim() == 2 && weights.size(1) == kHeads &&
                  weights.stride(1) == 1 && weights.stride(0) == kHeads && weights.size(0) >= long(B) * next_n &&
                  reinterpret_cast<uintptr_t>(weights.data_ptr()) % 16 == 0, "weights: [rows, 32] fp32 contiguous rows");
  for (auto* p : {&ctx, &block_table, &ublk, &uslot, &nunion}) check_i32(*p, "logits");
  TORCH_CHECK(ctx.is_contiguous() && ctx.numel() >= long(B) * next_n && block_table.dim() == 2 && block_table.stride(1) == 1 &&
                  block_table.size(0) >= B && nunion.numel() >= B && ublk.is_contiguous() && uslot.is_contiguous(), "logits: metadata");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kFloat && out.dim() == 2 && out.stride(1) == 1 && out.size(0) >= long(B) * next_n,
              "out: [rows, cw] fp32");
  TORCH_CHECK(ublk.numel() % B == 0 && uslot.numel() == ublk.numel() * next_n, "ublk / uslot shapes");
  TORCH_CHECK(B <= kMaxB, "logits: at most ", kMaxB, " requests per call");
  const c10::cuda::CUDAGuard guard(q.device());
  const long ustride = ublk.numel() / B;
  TORCH_CHECK(out.size(1) >= ustride / next_n * kBlock, "out width < 8 * K");
  if (upk) {
    check_i32(*upk, "upk");
    TORCH_CHECK(upk->is_contiguous() && upk->numel() >= ublk.numel(), "upk [B, ustride]");
  }
  FprIdx2fCandLogitsArgs c{};
  c.call = call_of(q);
  c.q = q.data_ptr();
  c.b = B;
  c.next_n = next_n;
  c.kv = reinterpret_cast<const uint8_t*>(kv.data_ptr());
  c.num_pages = kv.size(0);
  c.page_stride = kv.stride(0);
  c.weights = weights.data_ptr<float>();
  c.ctx = ctx.data_ptr<int>();
  c.block_table = block_table.data_ptr<int>();
  c.ld_bt = block_table.stride(0);
  c.ublk = ublk.data_ptr<int>();
  c.uslot = uslot.data_ptr<int>();
  c.nunion = nunion.data_ptr<int>();
  c.ustride = ustride;
  c.out = out.data_ptr<float>();
  c.ld_out = out.stride(0);
  c.out_cols = out.size(1);
  c.upk = upk ? upk->data_ptr<int>() : nullptr;
  raise_run(run_logits(c, true));
}
#endif  // FPR_PURE_CABI

// idx2f DENSE logits (layers 2 / 8 / 14 / 20, in place of DeepGEMM sm90_fp8_paged_mqa_logits, same arithmetic): every
// position [0, ctx[row]) of every row. q [B, next_n, 32, 128] e4m3; kv [num_pages, P, 1, 132] u8 with P = 64 (ratio 1) or
// 32 (ratio 2), stride(0) = the page stride; weights [rows, 32] f32; ctx [rows] i32; block_table [B, >= ceil(max ctx / P)]
// i32 (entries past a row's pages are never used for values that are kept); out [rows, >= max ctx] f32 (positions >= a
// row's ctx are not written). Unlike DeepGEMM's JIT this is a torch extension: works on every device of one process.
#ifndef FPR_PURE_CABI
void logits_dense(at::Tensor q, at::Tensor kv, at::Tensor weights, at::Tensor ctx, at::Tensor block_table, at::Tensor out) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kFloat8_e4m3fn && q.dim() == 4 && q.is_contiguous(), "q: [B, next_n, 32, 128] fp8");
  const int B = int(q.size(0)), next_n = int(q.size(1));
  TORCH_CHECK(q.size(2) == kHeads && q.size(3) == kHeadDim && (next_n == 1 || next_n == 2 || next_n == 4), "q shape");
  if (!B) return;
  const int P = int(kv.size(1));
  TORCH_CHECK(kv.is_cuda() && kv.scalar_type() == at::kByte && kv.dim() == 4 && (P == 64 || P == 32) && kv.size(2) == 1 &&
                  kv.size(3) == kHeadDim + 4 && kv.stride(0) % 16 == 0 && kv.stride(0) >= P * (kHeadDim + 4) &&
                  reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0, "kv: fused fp8 index-K pages [n, 64 or 32, 1, 132]");
  TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == at::kFloat && weights.dim() == 2 && weights.size(1) == kHeads &&
                  weights.stride(1) == 1 && weights.stride(0) == kHeads && weights.size(0) >= long(B) * next_n &&
                  reinterpret_cast<uintptr_t>(weights.data_ptr()) % 16 == 0, "weights: [rows, 32] fp32 contiguous rows");
  check_i32(ctx, "ctx");
  check_i32(block_table, "block_table");
  TORCH_CHECK(ctx.is_contiguous() && ctx.numel() >= long(B) * next_n && block_table.dim() == 2 && block_table.stride(1) == 1 &&
                  block_table.size(0) >= B, "logits_dense: metadata");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kFloat && out.dim() == 2 && out.stride(1) == 1 && out.size(0) >= long(B) * next_n &&
                  out.stride(0) % 4 == 0, "out: [rows, width] fp32");
  TORCH_CHECK(B <= kMaxB, "logits_dense: at most ", kMaxB, " requests per call");
  const c10::cuda::CUDAGuard guard(q.device());
  FprIdx2fCandLogitsDenseArgs c{};
  c.call = call_of(q);
  c.q = q.data_ptr();
  c.b = B;
  c.next_n = next_n;
  c.kv = reinterpret_cast<const uint8_t*>(kv.data_ptr());
  c.num_pages = kv.size(0);
  c.page_stride = kv.stride(0);
  c.page_tok = P;
  c.weights = weights.data_ptr<float>();
  c.ctx = ctx.data_ptr<int>();
  c.block_table = block_table.data_ptr<int>();
  c.ld_bt = block_table.stride(0);
  c.bt_cols = block_table.size(1);
  c.out = out.data_ptr<float>();
  c.ld_out = out.stride(0);
  raise_run(run_logits_dense(c, true));
}
#endif  // FPR_PURE_CABI

// idx [rows, k] int32 (stride(1) == 1), in place; cblk [rows, >= ceil(max index / 8)] int32 from prep.
#ifndef FPR_PURE_CABI
void remap(at::Tensor idx, at::Tensor cblk) {
  check_i32(idx, "remap idx");
  check_i32(cblk, "remap cblk");
  TORCH_CHECK(idx.dim() == 2 && idx.stride(1) == 1 && cblk.dim() == 2 && cblk.stride(1) == 1 && cblk.size(0) >= idx.size(0), "remap: layout");
  if (!idx.size(0) || !idx.size(1)) return;
  const c10::cuda::CUDAGuard guard(idx.device());
  FprIdx2fCandRemapArgs c{};
  c.call = call_of(idx);
  c.idx = idx.data_ptr<int>();
  c.ld_idx = idx.stride(0);
  c.rows = idx.size(0);
  c.k = idx.size(1);
  c.cblk = cblk.data_ptr<int>();
  c.ld_cblk = cblk.stride(0);
  raise_run(run_remap(c));
}
#endif  // FPR_PURE_CABI

int64_t max_cand() { return kMaxCand; }
int64_t block_size() { return kBlock; }
int64_t page_size() { return kPage; }

// ---- C ABI entries
int rc_of(const RunRes& r) {
  switch (r.e) {
    case RE_OK: return FPR_OK;
    case RE_INIT: return FPR_E_INIT;
    default: return FPR_E_CUDA;
  }
}
#ifdef FPR_CABI_DEBUG
#define DEV_CHECK(a) \
  if (cur_dev() != (a).call.device) return FPR_E_ARG;
#else
#define DEV_CHECK(a)
#endif

int c_init(const void* p) {
  if (p == nullptr) return FPR_E_ARG;
  const int dev = cur_dev();
  if (dev != static_cast<const FprIdx2fCandInitArgs*>(p)->call.device) return FPR_E_ARG;
  try {
    (void)encode_fn();
  } catch (...) {
    return FPR_E_INIT;
  }
  cudaError_t e = cudaSuccess;
#define F8_SET(NN)                                                                                                         \
  if (e == cudaSuccess && !prep_set<NN>()[dev & 63]) {                                                                     \
    e = cudaFuncSetAttribute(cand_prep_kernel<NN>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 8192 * 4);             \
    if (e == cudaSuccess) prep_set<NN>()[dev & 63] = true;                                                                 \
  }                                                                                                                        \
  if (e == cudaSuccess && !logits_set<NN>()[dev & 63]) {                                                                   \
    e = cudaFuncSetAttribute(cand_logits_kernel<NN>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<NN>::smem_bytes(kMaxB)); \
    if (e == cudaSuccess) logits_set<NN>()[dev & 63] = true;                                                               \
  }
  F8_SET(1)
  F8_SET(2)
  F8_SET(4)
#undef F8_SET
  return e == cudaSuccess ? FPR_OK : FPR_E_CUDA;
}

int c_prep(const void* p) {
  if (p == nullptr) return FPR_E_ARG;
  const auto& a = *static_cast<const FprIdx2fCandPrepArgs*>(p);
  DEV_CHECK(a)
  if (!(a.next_n == 1 || a.next_n == 2 || a.next_n == 4) || a.rows < 0 || a.rows % a.next_n || a.k <= 0 || a.k > kMaxCand ||
      (a.next_n * a.k) % 32 || a.nwords_max <= 0 || a.nwords_max > 8192)
    return FPR_E_ARG;
  return rc_of(run_prep(a, false));
}

int c_logits(const void* p) {
  if (p == nullptr) return FPR_E_ARG;
  const auto& a = *static_cast<const FprIdx2fCandLogitsArgs*>(p);
  DEV_CHECK(a)
  if (!(a.next_n == 1 || a.next_n == 2 || a.next_n == 4) || a.b < 0 || a.b > kMaxB) return FPR_E_ARG;
  if (a.b && (a.page_stride % 16 || a.page_stride < kPage * (kHeadDim + 4) || reinterpret_cast<uintptr_t>(a.kv) % 16 ||
              reinterpret_cast<uintptr_t>(a.weights) % 16 || a.out_cols < a.ustride / a.next_n * kBlock))
    return FPR_E_ARG;
  return rc_of(run_logits(a, false));
}

int c_logits_dense(const void* p) {
  if (p == nullptr) return FPR_E_ARG;
  const auto& a = *static_cast<const FprIdx2fCandLogitsDenseArgs*>(p);
  DEV_CHECK(a)
  if (!(a.next_n == 1 || a.next_n == 2 || a.next_n == 4) || a.b < 0 || a.b > kMaxB) return FPR_E_ARG;
  if (a.b && (!(a.page_tok == 64 || a.page_tok == 32) || a.page_stride % 16 || a.page_stride < a.page_tok * (kHeadDim + 4) ||
              reinterpret_cast<uintptr_t>(a.kv) % 16 || reinterpret_cast<uintptr_t>(a.weights) % 16 || a.ld_out % 4))
    return FPR_E_ARG;
  return rc_of(run_logits_dense(a, false));
}

int c_remap(const void* p) {
  if (p == nullptr) return FPR_E_ARG;
  const auto& a = *static_cast<const FprIdx2fCandRemapArgs*>(p);
  DEV_CHECK(a)
  if (a.rows < 0 || a.k < 0) return FPR_E_ARG;
  return rc_of(run_remap(a));
}

}  // namespace idx2f_cand

extern "C" __attribute__((visibility("default"))) const FprExtTable* fpr_idx2f_cand_table(void) {
  using namespace idx2f_cand;
  static const FprFnEntry fns[] = {
      {"idx2f_cand.init", c_init, nullptr, static_cast<int64_t>(sizeof(FprIdx2fCandInitArgs))},
      {"idx2f_cand.prep", c_prep, nullptr, static_cast<int64_t>(sizeof(FprIdx2fCandPrepArgs))},
      {"idx2f_cand.logits", c_logits, nullptr, static_cast<int64_t>(sizeof(FprIdx2fCandLogitsArgs))},
      {"idx2f_cand.logits_dense", c_logits_dense, nullptr, static_cast<int64_t>(sizeof(FprIdx2fCandLogitsDenseArgs))},
      {"idx2f_cand.remap", c_remap, nullptr, static_cast<int64_t>(sizeof(FprIdx2fCandRemapArgs))},
  };
  static const FprExtTable t = {FPR_CABI_VERSION, "idx2f_cand", "92bab6c53c53c96251e9d4356ccc6eb7", 5, fns};
  return &t;
}

#ifndef FPR_PURE_CABI
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prep", &idx2f_cand::prep, "union / per-row compaction of the candidate blocks (DS41H_IDX_CAND)");
  m.def("logits", &idx2f_cand::logits, "candidate-only paged MQA logits (= DeepGEMM sm90_fp8_paged_mqa_logits arithmetic)");
  m.def("logits_dense", &idx2f_cand::logits_dense, "dense paged MQA logits (= DeepGEMM sm90 arithmetic), any device");
  m.def("remap", &idx2f_cand::remap, "compact top-k index -> request-local position, in place");
  m.def("max_cand", &idx2f_cand::max_cand);
  m.def("block_size", &idx2f_cand::block_size);
  m.def("page_size", &idx2f_cand::page_size);
}
#endif  // FPR_PURE_CABI
