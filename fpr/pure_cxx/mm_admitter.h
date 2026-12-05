// mm_admitter.h -- 100% Pure C++20 multimodal image admitter for DeepSeek-V4.1.
// Decodes frontend_cxx's V1 ZMQ frames ([ADD, payload, aux...]) into raw BF16 patches,
// grid dims, delimiter types, and fpr::Image spans for VisionTower + prefix caching.
// ZERO Python, ZERO PIL, ZERO torch!
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "../core/include/common.h"
#include "../core/src/v1wire/v1wire.h"

namespace fpr::pure {

struct AdmittedImage {
    int64_t offset = 0;           // token offset in prompt
    int64_t length = 0;           // number of image tokens (= types.size())
    std::string mm_hash;          // content hash for prefix caching & vision cache
    int64_t vit_h = 0;            // ViT patch grid height
    int64_t vit_w = 0;            // ViT patch grid width
    int64_t llm_h = 0;            // Aligner LLM grid height
    int64_t llm_w = 0;            // Aligner LLM grid width
    int64_t n_patches = 0;        // vit_h * vit_w
    std::vector<uint16_t> patches_bf16;  // [n_patches * 3 * 14 * 14] raw BF16
    std::vector<int64_t> types;          // [length] (0=patch, 1=start, 2=newline, 3=end)
};

// Thread-safe store holding pending & cached image payloads for active requests.
class MmImageStore {
public:
    void put_request_images(const fpr::Rid& rid, std::vector<AdmittedImage> imgs);
    bool take_request_images(const fpr::Rid& rid, std::vector<AdmittedImage>* out);
    bool get_request_images(const fpr::Rid& rid, std::vector<AdmittedImage>* out) const;
    void erase_request(const fpr::Rid& rid);
    size_t num_requests() const;

private:
    mutable std::mutex mu_;
    std::unordered_map<fpr::Rid, std::vector<AdmittedImage>> by_rid_;
};

// Parse `req.mm_features_raw` + ZMQ `frames` (where frames[0]=type, frames[1]=body, frames[2..]=aux)
// into `out_images` (for fpr::ICore::add_mm) and `out_payloads` (for VisionTower).
// Returns true on success; on failure sets *err (to pass as mm_reject).
bool parse_deepseek_v41_mm_features(const fpr::v1::EngineCoreRequest& req,
                                    const std::vector<std::string>& frames,
                                    std::vector<fpr::Image>* out_images,
                                    std::vector<AdmittedImage>* out_payloads,
                                    std::string* err);

}  // namespace fpr::pure
