#include "cuda_ops_pure.h"
#include "ptx_fused_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace fpr::pure;

static float frand_s(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return (static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
}

static void check_cuda(cudaError_t ce, const char* msg) {
    if (ce != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(ce));
        std::exit(1);
    }
}

int main() {
    constexpr int H = 5120, I = 576, N13 = 1152, KP2 = 640, E = 384;
    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreate(&st), "stream");

    CublasLtPure lt;
    if (!lt.init(0)) {
        std::fprintf(stderr, "CublasLtPure::init failed\n");
        return 1;
    }

    uint32_t rng = 0x12345678u;
    const int M_max = 2048;

    auto alloc_bf16 = [&](size_t n, std::vector<__nv_bfloat16>* h_out = nullptr) -> __nv_bfloat16* {
        std::vector<__nv_bfloat16> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16_rn(frand_s(rng));
        __nv_bfloat16* d = nullptr;
        check_cuda(cudaMalloc(&d, n * sizeof(__nv_bfloat16)), "malloc bf16");
        check_cuda(cudaMemcpy(d, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "h2d bf16");
        if (h_out) *h_out = std::move(h);
        return d;
    };

    __nv_bfloat16* x_d = alloc_bf16(static_cast<size_t>(M_max) * H);
    __nv_bfloat16* sw13_d = alloc_bf16(static_cast<size_t>(N13) * H);
    __nv_bfloat16* sw2_d = alloc_bf16(static_cast<size_t>(H) * I);
    __nv_bfloat16* gate_w_d = alloc_bf16(static_cast<size_t>(E) * H);

    std::vector<float> h_gb(E);
    for (int i = 0; i < E; ++i) h_gb[i] = frand_s(rng) * 0.2f;
    float* gate_b_d = nullptr;
    check_cuda(cudaMalloc(&gate_b_d, E * sizeof(float)), "malloc gb");
    check_cuda(cudaMemcpy(gate_b_d, h_gb.data(), E * sizeof(float), cudaMemcpyHostToDevice), "h2d gb");

    // Quantize sw13 & sw2 with exact production quantizers
    uint8_t *sw13_q = nullptr, *sw2_q = nullptr;
    float *sw13_s = nullptr, *sw2_s = nullptr;
    check_cuda(cudaMalloc(&sw13_q, static_cast<size_t>(N13) * H), "sw13_q");
    check_cuda(cudaMalloc(&sw13_s, (N13 / 128) * (H / 128) * sizeof(float)), "sw13_s");
    check_cuda(cudaMalloc(&sw2_q, static_cast<size_t>(H) * KP2), "sw2_q");
    check_cuda(cudaMalloc(&sw2_s, (H / 128) * (KP2 / 128) * sizeof(float)), "sw2_s");
    check_cuda(launch_fp8_weight_quant_128x128(st, sw13_d, sw13_q, sw13_s, N13, H), "q sw13");
    check_cuda(launch_fp8_weight_quant_pad_k(st, sw2_d, sw2_q, sw2_s, H, I, KP2), "q sw2");

    __nv_bfloat16 *sh_gu = nullptr, *sh_h = nullptr, *sh_ref = nullptr, *sh_ptx = nullptr;
    check_cuda(cudaMalloc(&sh_gu, static_cast<size_t>(M_max) * N13 * 2), "sh_gu");
    check_cuda(cudaMalloc(&sh_h, static_cast<size_t>(M_max) * I * 2), "sh_h");
    check_cuda(cudaMalloc(&sh_ref, static_cast<size_t>(M_max) * H * 2), "sh_ref");
    check_cuda(cudaMalloc(&sh_ptx, static_cast<size_t>(M_max) * H * 2), "sh_ptx");

    float* gl_ref = nullptr;
    uint8_t *rr_ref = nullptr, *rr_ptx = nullptr;
    check_cuda(cudaMalloc(&gl_ref, static_cast<size_t>(M_max) * E * sizeof(float)), "gl_ref");
    check_cuda(cudaMalloc(&rr_ref, static_cast<size_t>(M_max) * 64), "rr_ref");
    check_cuda(cudaMalloc(&rr_ptx, static_cast<size_t>(M_max) * 64), "rr_ptx");

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    std::printf("=== 1. Fused Hopper PTX Shared Expert (sw13 + SwiGLU + sw2) ===\n");
    for (int M : {64, 512, 1024, 2048}) {
        // Reference: cublasLt sw13 -> swiglu -> cublasLt sw2
        lt.gemm_bf16_tn(st, M, N13, H, x_d, H, sw13_d, H, sh_gu, N13);
        launch_swiglu_bf16(st, sh_gu, sh_h, M, I, 10.0f);
        lt.gemm_bf16_tn(st, M, H, I, sh_h, I, sw2_d, I, sh_ref, H);

        // Fused PTX
        check_cuda(launch_ptx_shared_expert_fused(st, x_d, sw13_q, sw13_s, sw2_q, sw2_s, sh_ptx, M), "ptx_sh");
        check_cuda(cudaStreamSynchronize(st), "sync sh");

        std::vector<__nv_bfloat16> h_ref(static_cast<size_t>(M) * H), h_ptx(static_cast<size_t>(M) * H);
        cudaMemcpy(h_ref.data(), sh_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ptx.data(), sh_ptx, h_ptx.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0.0, nr = 0.0, np = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            float a = __bfloat162float(h_ref[i]), b = __bfloat162float(h_ptx[i]);
            dot += double(a) * double(b);
            nr += double(a) * double(a);
            np += double(b) * double(b);
            max_abs = fmaxf(max_abs, fabsf(a - b));
        }
        double cos_sim = dot / (std::sqrt(nr * np) + 1e-12);

        const int iters = 40;
        cudaEventRecord(ev0, st);
        for (int it = 0; it < iters; ++it) {
            lt.gemm_bf16_tn(st, M, N13, H, x_d, H, sw13_d, H, sh_gu, N13);
            launch_swiglu_bf16(st, sh_gu, sh_h, M, I, 10.0f);
            lt.gemm_bf16_tn(st, M, H, I, sh_h, I, sw2_d, I, sh_ref, H);
        }
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms_ref = 0.0f;
        cudaEventElapsedTime(&ms_ref, ev0, ev1);

        cudaEventRecord(ev0, st);
        for (int it = 0; it < iters; ++it) {
            launch_ptx_shared_expert_fused(st, x_d, sw13_q, sw13_s, sw2_q, sw2_s, sh_ptx, M);
        }
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms_ptx = 0.0f;
        cudaEventElapsedTime(&ms_ptx, ev0, ev1);

        std::printf("  M=%4d | cos=%.6f max_abs=%.4f | ref=%.1f us  ptx=%.1f us  (%.2fx)\n",
                    M, cos_sim, max_abs, ms_ref * 1000.0f / iters, ms_ptx * 1000.0f / iters, ms_ref / ms_ptx);
    }

    std::printf("\n=== 2. Fused Hopper PTX Gate GEMM + Top-6 Router ===\n");
    for (int R : {32, 128, 256, 512}) {
        lt.gemm_bf16_tn_f32out(st, R, E, H, x_d, H, gate_w_d, H, gl_ref, E);
        launch_router_top6(st, gl_ref, gate_b_d, rr_ref, R, 2.5f, nullptr, nullptr);
        check_cuda(launch_ptx_gate_router_top6(st, x_d, gate_w_d, gate_b_d, rr_ptx, nullptr, nullptr, nullptr, R, 2.5f),
                   "ptx_gate");
        check_cuda(cudaStreamSynchronize(st), "sync gate");

        std::vector<uint8_t> h_rr(static_cast<size_t>(R) * 64), h_rp(static_cast<size_t>(R) * 64);
        cudaMemcpy(h_rr.data(), rr_ref, h_rr.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rp.data(), rr_ptx, h_rp.size(), cudaMemcpyDeviceToHost);
        int id_match = 0, id_tot = R * 6;
        float max_dw = 0.0f;
        for (int r = 0; r < R; ++r) {
            const int32_t* ir = reinterpret_cast<const int32_t*>(h_rr.data() + r * 64);
            const int32_t* ip = reinterpret_cast<const int32_t*>(h_rp.data() + r * 64);
            const float* wr = reinterpret_cast<const float*>(h_rr.data() + r * 64 + 24);
            const float* wp = reinterpret_cast<const float*>(h_rp.data() + r * 64 + 24);
            for (int k = 0; k < 6; ++k) {
                if (ir[k] == ip[k]) ++id_match;
                max_dw = fmaxf(max_dw, fabsf(wr[k] - wp[k]));
            }
        }

        const int iters = 60;
        cudaEventRecord(ev0, st);
        for (int it = 0; it < iters; ++it) {
            lt.gemm_bf16_tn_f32out(st, R, E, H, x_d, H, gate_w_d, H, gl_ref, E);
            launch_router_top6(st, gl_ref, gate_b_d, rr_ref, R, 2.5f, nullptr, nullptr);
        }
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms_ref = 0.0f;
        cudaEventElapsedTime(&ms_ref, ev0, ev1);

        cudaEventRecord(ev0, st);
        for (int it = 0; it < iters; ++it) {
            launch_ptx_gate_router_top6(st, x_d, gate_w_d, gate_b_d, rr_ptx, nullptr, nullptr, nullptr, R, 2.5f);
        }
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms_ptx = 0.0f;
        cudaEventElapsedTime(&ms_ptx, ev0, ev1);

        std::printf("  R=%4d | top6_match=%d/%d max_dw=%.2e | ref=%.1f us  ptx=%.1f us  (%.2fx)\n",
                    R, id_match, id_tot, max_dw, ms_ref * 1000.0f / iters, ms_ptx * 1000.0f / iters, ms_ref / ms_ptx);
    }

    return 0;
}
