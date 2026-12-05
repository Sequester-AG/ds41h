#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>

namespace fpr::pure {

struct VisionConfig {
    int hidden_size = 1024;
    int num_heads = 16;
    int head_dim = 64;
    int inter_dim = 2816;
    int num_layers = 32;
    int patch_size = 14;
    int downsample_ratio = 3;
    int llm_hidden_size = 5120;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-6f;
};

// Pure C++20 + CUDA 13 + cuBLASLt implementation of DeepSeek-V4.1 Vision Tower
// (DeepseekV4ViT + DeepseekV4Aligner + delimiter scatter).
// Zero Python, zero libtorch, zero vLLM dependencies.
class VisionTower {
public:
    VisionTower(const std::string& model_dir, int device_id = 0, VisionConfig cfg = {});
    ~VisionTower();

    VisionTower(const VisionTower&) = delete;
    VisionTower& operator=(const VisionTower&) = delete;

    // Encode one image from preprocessed patches on host or device.
    // patches_bf16: [n_vit_h * n_vit_w, 588] BF16 (row-major; device pointer if patches_on_device else host).
    // out_bf16:     [num_out_tokens, 5120] BF16 on device, where
    //               num_out_tokens = n_llm_h * (n_llm_w + 1) + 2,
    //               n_llm_h = ceil(n_vit_h / 3), n_llm_w = ceil(n_vit_w / 3).
    //               Layout matches DeepSeek-V4.1 vision.py delimiter scatter:
    //               [IMAGE_START, row0_tokens..., IMAGE_NEWLINE, row1_tokens..., IMAGE_NEWLINE, ..., IMAGE_END]
    void encode_one(const void* patches_bf16, bool patches_on_device,
                    int n_vit_h, int n_vit_w,
                    void* out_bf16_device,
                    cudaStream_t stream = nullptr);

    // Same as encode_one, but returns the raw aligned image tokens [n_llm_h * n_llm_w, 5120] BF16
    // without delimiter scatter (useful for custom token layouts / unit parity checks).
    void encode_aligned(const void* patches_bf16, bool patches_on_device,
                        int n_vit_h, int n_vit_w,
                        void* aligned_bf16_device,
                        cudaStream_t stream = nullptr);

    int device_id() const { return device_id_; }
    const VisionConfig& config() const { return cfg_; }
    size_t weight_bytes() const { return weight_bytes_; }

    static int num_output_tokens(int n_vit_h, int n_vit_w, int r = 3) {
        int lh = (n_vit_h + r - 1) / r;
        int lw = (n_vit_w + r - 1) / r;
        return lh * (lw + 1) + 2;
    }

private:
    struct Impl;
    VisionConfig cfg_;
    int device_id_ = 0;
    size_t weight_bytes_ = 0;
    std::unique_ptr<Impl> impl_;
};

}  // namespace fpr::pure

// Plain C ABI for direct integration into mixed_cxx / fpr_core_cxx.
extern "C" {

typedef struct fpr_vision_handle fpr_vision_handle_t;

fpr_vision_handle_t* fpr_vision_create(const char* model_dir, int device_id);
void fpr_vision_destroy(fpr_vision_handle_t* h);

// Returns 0 on success, non-zero on error.
int fpr_vision_encode_one(fpr_vision_handle_t* h,
                          const void* patches_bf16,
                          int patches_on_device,
                          int n_vit_h,
                          int n_vit_w,
                          void* out_bf16_device,
                          void* cuda_stream);

int fpr_vision_num_output_tokens(int n_vit_h, int n_vit_w);

}  // extern "C"
