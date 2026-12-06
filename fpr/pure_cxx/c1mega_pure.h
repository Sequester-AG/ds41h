// c1mega_pure.h -- Pure Zero-Python/Zero-libtorch Hopper C1 megakernel state (c1mega_k7 + c1d_k7 + c1idx_host).
// Included inside engine_pure.cpp anonymous/Impl scope after DevBuf, LayerWeights, RankState, SafetensorsReader.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../kernels/c1mega/srv8m/c1mega_cabi.h"
#include "../kernels/c1mega/srv8m/c1idx_host_cabi.h"

namespace fpr::pure::c1m_detail {

constexpr int kC1Nrm = 8;
constexpr int kC1W = 4;
constexpr int kC1D = 5120;
constexpr int kC1Hc = 4;
constexpr int kC1Lmax = 262144;
constexpr int kC1IdxLayers[8] = {2, 8, 14, 20, 24, 28, 32, 36};

inline int idx_slot_of_layer(int L) {
    for (int i = 0; i < 8; ++i) if (kC1IdxLayers[i] == L) return i;
    return -1;
}

inline int idx_src_slot_of_layer(int L) {
    if (L < 2) return -1;
    if (L < 8) return 0;
    if (L < 14) return 1;
    if (L < 20) return 2;
    if (L < 24) return 3;
    if (L < 28) return 4;
    if (L < 32) return 5;
    if (L < 36) return 6;
    return 7;
}

inline void fn_slices_cpu(const float* fn_96x5120, float* out_132x96x48) {
    std::memset(out_132x96x48, 0, 132ULL * 96 * 48 * sizeof(float));
    for (int c = 0; c < 132; ++c) {
        const int ftb = (c < 56) ? (3 * c) : (168 + 2 * (c - 56));
        const int nt = (c < 56) ? 3 : 2;
        const int cols = 16 * nt;
        const int col0 = 16 * ftb;
        for (int row = 0; row < 96; ++row) {
            std::memcpy(out_132x96x48 + (static_cast<size_t>(c) * 96 + row) * 48,
                        fn_96x5120 + static_cast<size_t>(row) * kC1D + col0,
                        static_cast<size_t>(cols) * sizeof(float));
        }
    }
}

template <typename DevBufT>
inline bool fill_dev_u32(int dev, cudaStream_t st, DevBufT& b, uint32_t pat) {
    if (!b.ptr || b.bytes == 0) return true;
    const size_t n32 = b.bytes / 4;
    std::vector<uint32_t> h(n32, pat);
    return cudaMemcpyAsync(b.ptr, h.data(), n32 * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
}

template <typename DevBufT>
inline bool fill_dev_u16(int dev, cudaStream_t st, DevBufT& b, uint16_t pat) {
    (void)dev;
    if (!b.ptr || b.bytes == 0) return true;
    const size_t n16 = b.bytes / 2;
    std::vector<uint16_t> h(n16, pat);
    return cudaMemcpyAsync(b.ptr, h.data(), n16 * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
}

template <typename DevBufT>
struct C1mLayerRawW {
    DevBufT wqkv, wqkv_s;
    DevBufT sw13, sw13_s;
    DevBufT sw2, sw2_s;
    DevBufT tm;  // [tm_n * 128] u8 on GPU
};

template <typename DevBufT>
struct C1mIdxLayerRawW {
    DevBufT wq, wq_s;  // [4096, 1280] u8, [128, 48] u8
    DevBufT tm;        // [5 * 128] u8 on GPU
};

template <typename DevBufT>
struct C1dBlockRawW {
    DevBufT woa, woa_s;
    DevBufT wob, wob_s;
    DevBufT wqkv, wqkv_s;
    DevBufT wqb, wqb_s;
    DevBufT sw13, sw13_s;
    DevBufT sw2, sw2_s;
    DevBufT fn, afn;   // [132, 96, 48] f32
    DevBufT tm;        // [tm_n * 128] u8 on GPU
};

template <typename DevBufT>
struct C1mScratchSet {
    DevBufT chain[11];
    DevBufT side[11];
    DevBufT Xo_aux[3];
    DevBufT Xo0, ain, apre, apost, acomb, qakv, qrout, kvout, q, o;
    DevBufT scr[11];
    DevBufT fscr[4];
    DevBufT qall, ogl, ar1, ar2, rdy, stg, ti0, tl0;

    bool alloc_all(int dev, cudaStream_t st, int M, const FprC1mInfoArgs& info, bool alloc_side_and_aux) {
        auto alloc_outs = [&](DevBufT out[11]) -> bool {
            return out[0].alloc(dev, (size_t)M * kC1D * 2, true) &&
                   out[1].alloc(dev, (size_t)M * kC1Hc * kC1D * 2, true) &&
                   out[2].alloc(dev, (size_t)M * kC1D * 2, true) &&
                   out[3].alloc(dev, (size_t)M * 4, true) &&
                   out[4].alloc(dev, (size_t)M * 4 * 4, true) &&
                   out[5].alloc(dev, (size_t)M * 4 * 4, true) &&
                   out[6].alloc(dev, (size_t)M * 16 * 4, true) &&
                   out[7].alloc(dev, (size_t)M * 384 * 4, true) &&
                   out[8].alloc(dev, (size_t)M * 6 * 4, true) &&
                   out[9].alloc(dev, (size_t)M * 6 * 4, true) &&
                   out[10].alloc(dev, (size_t)M * kC1D * 2, true);
        };
        if (!alloc_outs(chain)) return false;
        if (alloc_side_and_aux) {
            if (!alloc_outs(side)) return false;
            for (int i = 0; i < 3; ++i)
                if (!Xo_aux[i].alloc(dev, (size_t)M * kC1Hc * kC1D * 2, true)) return false;
        }
        if (!Xo0.alloc(dev, (size_t)M * kC1Hc * kC1D * 2, true) ||
            !ain.alloc(dev, (size_t)M * kC1D * 2, true) ||
            !apre.alloc(dev, (size_t)M * 4 * 4, true) ||
            !apost.alloc(dev, (size_t)M * 4 * 4, true) ||
            !acomb.alloc(dev, (size_t)M * 16 * 4, true) ||
            !qakv.alloc(dev, (size_t)2 * M * 1792 * 2, true) ||
            !qrout.alloc(dev, (size_t)M * 1280 * 2, true) ||
            !kvout.alloc(dev, (size_t)M * 512 * 2, true) ||
            !q.alloc(dev, (size_t)M * 16 * 512 * 2, true) ||
            !o.alloc(dev, (size_t)M * 16 * 512 * 2, true)) return false;

        if (!scr[0].alloc(dev, (size_t)2 * M * 2048 * 2, true) ||
            !scr[1].alloc(dev, (size_t)M * kC1D * 2, true) ||
            !scr[2].alloc(dev, (size_t)132 * M * 4, true) ||
            !scr[3].alloc(dev, (size_t)132 * M * 25 * 2 * 4, true) ||
            !scr[4].alloc(dev, (size_t)4 * M * 384 * 4, true) ||
            !scr[5].alloc(dev, (size_t)72 * 32 * M * 4, true) ||
            !scr[6].alloc(dev, (size_t)M * 576 * 2, true) ||
            !scr[7].alloc(dev, (size_t)36 * M * 4, true) ||
            !scr[8].alloc(dev, (size_t)6 * M * M * 608 * 2, true) ||
            !scr[9].alloc(dev, (size_t)info.cnt_n * 4, true) ||
            !scr[10].alloc(dev, 132ULL * 4, true)) return false;

        if (!fscr[0].alloc(dev, (size_t)132 * M * 4, true) ||
            !fscr[1].alloc(dev, (size_t)132 * M * 25 * 2 * 4, true) ||
            !fscr[2].alloc(dev, (size_t)M * 4 * 20 * 16 * 512 * 4, true) ||
            !fscr[3].alloc(dev, (size_t)M * 4 * 20 * 32 * 4, true)) return false;

        if (!qall.alloc(dev, (size_t)2 * M * 64 * 512 * 2, true) ||
            !ogl.alloc(dev, (size_t)2 * M * 8192 * 2, true) ||
            !ar1.alloc(dev, (size_t)2 * kC1W * M * kC1D * 4, true) ||
            !ar2.alloc(dev, (size_t)2 * kC1W * M * kC1D * 2, true) ||
            !rdy.alloc(dev, (size_t)(132 + M + 1) * 4, true) ||
            !stg.alloc(dev, (size_t)info.stg_bytes, true) ||
            !ti0.alloc(dev, (size_t)M * 512 * 4, true) ||
            !tl0.alloc(dev, (size_t)M * 4, true)) return false;

        // Lamport / sentinel initialization
        if (!fill_dev_u16(dev, st, qall, 0x8000u) ||
            !fill_dev_u16(dev, st, ogl, 0x8000u) ||
            !fill_dev_u32(dev, st, ar1, 0x80000000u) ||
            !fill_dev_u16(dev, st, ar2, 0x8000u) ||
            !fill_dev_u32(dev, st, ti0, 0xFFFFFFFFu)) return false;
        if ((info.lamport & 1) && !fill_dev_u32(dev, st, scr[4], 0x7fc0deadu)) return false;
        if ((info.lamport & 2) && !fill_dev_u16(dev, st, qakv, 0xFFFFu)) return false;
        if ((info.lamport & 4) && !fill_dev_u16(dev, st, scr[0], 0xFFFFu)) return false;
        if (info.lamport & 16) {
            if (!fill_dev_u32(dev, st, fscr[2], 0x7fc0beefu) ||
                !fill_dev_u32(dev, st, fscr[3], 0x7fc0beefu)) return false;
        }
        return true;
    }
};

template <typename DevBufT>
struct C1ixScratchSet {
    DevBufT ks, wbuf, q, logits, bmax, cand, cand_n, cnt, itick, selflag, rowsel, slow, aout;
    DevBufT ti[8], tl[8];
    // Engram E0 (in-kernel TP4 Layer 0) + non-E0 buffers
    DevBufT eg_kv[2];
    DevBufT e0_xo[2], e0xl[2], e0keep, e0xcnt, e0kv[2], e0kvcnt, e0tick;
    DevBufT kvl, keepl, kflag, part, x1, zrow, ecnt, etick;

    bool alloc_all(int dev, cudaStream_t st, int M) {
        if (!ks.alloc(dev, (size_t)M * 1024 * 4, true) ||
            !wbuf.alloc(dev, (size_t)M * 32 * 2, true) ||
            !q.alloc(dev, (size_t)M * 4096 * 2, true) ||
            !logits.alloc(dev, (size_t)M * kC1Lmax * 4, true) ||
            !bmax.alloc(dev, (size_t)M * (kC1Lmax / 8) * 4, true) ||
            !cand.alloc(dev, (size_t)M * 2048 * 4, true) ||
            !cand_n.alloc(dev, (size_t)M * 4, true) ||
            !cnt.alloc(dev, 8ULL * 4, true) ||
            !itick.alloc(dev, 132ULL * 4, true) ||
            !selflag.alloc(dev, 132ULL * 4, true) ||
            !rowsel.alloc(dev, (size_t)M * 4, true) ||
            !slow.alloc(dev, 4ULL, true) ||
            !aout.alloc(dev, (size_t)M * kC1D * 2, true)) return false;
        if (!fill_dev_u32(dev, st, cand, 0xFFFFFFFFu)) return false;
        for (int i = 0; i < 8; ++i) {
            if (!ti[i].alloc(dev, (size_t)M * 512 * 4, true) ||
                !tl[i].alloc(dev, (size_t)M * 4, true) ||
                !fill_dev_u32(dev, st, ti[i], 0xFFFFFFFFu)) return false;
        }
        if (!eg_kv[0].alloc(dev, (size_t)M * 25600 * 2, true) ||
            !eg_kv[1].alloc(dev, (size_t)M * 25600 * 2, true) ||
            !e0_xo[0].alloc(dev, (size_t)M * 6144 * 2, true) ||
            !e0_xo[1].alloc(dev, (size_t)M * 6144 * 2, true) ||
            !e0xl[0].alloc(dev, (size_t)M * 6144 * 2, true) ||
            !e0xl[1].alloc(dev, (size_t)M * 6144 * 2, true) ||
            !e0keep.alloc(dev, (size_t)M, true) ||
            !e0xcnt.alloc(dev, 4ULL, true) ||
            !e0kv[0].alloc(dev, (size_t)M * 25600 * 2, true) ||
            !e0kv[1].alloc(dev, (size_t)M * 25600 * 2, true) ||
            !e0kvcnt.alloc(dev, 8ULL, true) ||
            !e0tick.alloc(dev, 132ULL * 4, true) ||
            !kvl.alloc(dev, (size_t)M * 5 * kC1D * 2, true) ||
            !keepl.alloc(dev, (size_t)132 * M, true) ||
            !kflag.alloc(dev, 132ULL * 4, true) ||
            !part.alloc(dev, (size_t)132 * M * 12 * 8, true) ||
            !x1.alloc(dev, (size_t)M * kC1Hc * kC1D * 2, true) ||
            !zrow.alloc(dev, (size_t)M * kC1D * 2, true) ||
            !ecnt.alloc(dev, 4ULL * 4, true) ||
            !etick.alloc(dev, 132ULL * 4, true)) return false;
        return true;
    }
};

template <typename DevBufT>
struct C1RankData {
    C1mLayerRawW<DevBufT> c1m_w[40];
    C1mIdxLayerRawW<DevBufT> c1ix_w[8];
    C1dBlockRawW<DevBufT> c1d_w[3];
    C1mScratchSet<DevBufT> c1m_s;
    C1ixScratchSet<DevBufT> c1ix_s;
    C1mScratchSet<DevBufT> c1d_s;
    // Pre-built device Args packs per owner (0..3) — 0 host copies during C1 steps!
    DevBufT c1m_pack[4];         // [40 * c1m_info.args_bytes] on GPU
    DevBufT c1ix_pack[4][8];     // owner-only IxLayer bytes on GPU
    DevBufT c1e0_pack[4];        // per-rank E0Args bytes on GPU
    DevBufT c1eg0_pack[4];       // per-rank Layer-0 EngArgs (li=-1, e0=c1e0_pack) on GPU
    DevBufT c1eg_pack[4][2];     // per-rank EngArgs bytes for L1 & L14 on GPU
    DevBufT c1d_pack[4];         // [3 * c1d_info.args_bytes] on GPU
    // dtail persistent C1 verify/draft head + 7-step Markov scratch
    DevBufT dtail_part, dtail_bar_v, dtail_bar_d, dtail_xloc;
};

}  // namespace fpr::pure::c1m_detail
