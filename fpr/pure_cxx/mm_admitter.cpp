// mm_admitter.cpp -- 100% Pure C++20 multimodal image admitter for DeepSeek-V4.1.
// ZERO Python, ZERO PIL, ZERO torch.

#include "mm_admitter.h"

#include <cstring>

namespace fpr::pure {

void MmImageStore::put_request_images(const fpr::Rid& rid, std::vector<AdmittedImage> imgs) {
    std::lock_guard<std::mutex> lk(mu_);
    by_rid_[rid] = std::move(imgs);
}

bool MmImageStore::take_request_images(const fpr::Rid& rid, std::vector<AdmittedImage>* out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_rid_.find(rid);
    if (it == by_rid_.end()) return false;
    if (out) *out = std::move(it->second);
    by_rid_.erase(it);
    return true;
}

bool MmImageStore::get_request_images(const fpr::Rid& rid, std::vector<AdmittedImage>* out) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_rid_.find(rid);
    if (it == by_rid_.end()) return false;
    if (out) *out = it->second;
    return true;
}

void MmImageStore::erase_request(const fpr::Rid& rid) {
    std::lock_guard<std::mutex> lk(mu_);
    by_rid_.erase(rid);
}

size_t MmImageStore::num_requests() const {
    std::lock_guard<std::mutex> lk(mu_);
    return by_rid_.size();
}

namespace {

// Decode a packed MmTensor: [dtype_str, [shape...], ext3_bytes OR aux_idx (1-based into [body, aux...])]
bool extract_tensor_bytes(const fpr::mp::Val& tv,
                          const std::vector<std::string>& frames,
                          std::string* out_dtype,
                          std::vector<int64_t>* out_shape,
                          const char** out_ptr,
                          size_t* out_len,
                          std::string* err) {
    if (tv.kind != fpr::mp::Val::ARR || tv.a.size() != 3) {
        if (err) *err = "mm_admitter: tensor is not 3-element array";
        return false;
    }
    if (tv.a[0].kind != fpr::mp::Val::STR || tv.a[1].kind != fpr::mp::Val::ARR) {
        if (err) *err = "mm_admitter: malformed tensor dtype/shape";
        return false;
    }
    *out_dtype = tv.a[0].s;
    out_shape->clear();
    for (const auto& d : tv.a[1].a) {
        if (!d.is_int()) {
            if (err) *err = "mm_admitter: non-int shape dim";
            return false;
        }
        out_shape->push_back(d.as_int());
    }
    const auto& payload = tv.a[2];
    if (payload.kind == fpr::mp::Val::EXT || payload.kind == fpr::mp::Val::BIN || payload.kind == fpr::mp::Val::STR) {
        *out_ptr = payload.s.data();
        *out_len = payload.s.size();
        return true;
    }
    if (payload.is_int()) {
        // frontend_cxx packs `aux.size() + 1` where frames = [type, body, aux[0], aux[1], ...]
        // So index 1 -> frames[2], index k -> frames[1 + k]
        const int64_t idx = payload.as_int();
        const size_t frame_idx = static_cast<size_t>(idx + 1);
        if (idx < 1 || frame_idx >= frames.size()) {
            if (err) *err = "mm_admitter: aux frame index out of range (" + std::to_string(idx) + ")";
            return false;
        }
        *out_ptr = frames[frame_idx].data();
        *out_len = frames[frame_idx].size();
        return true;
    }
    if (err) *err = "mm_admitter: unsupported tensor payload kind";
    return false;
}

}  // namespace

bool parse_deepseek_v41_mm_features(const fpr::v1::EngineCoreRequest& req,
                                    const std::vector<std::string>& frames,
                                    std::vector<fpr::Image>* out_images,
                                    std::vector<AdmittedImage>* out_payloads,
                                    std::string* err) {
    out_images->clear();
    out_payloads->clear();
    if (!req.has_mm_features) return true;
    if (req.mm_features_raw.kind != fpr::mp::Val::ARR) {
        if (err) *err = "mm_admitter: mm_features is not an array";
        return false;
    }

    for (size_t i = 0; i < req.mm_features_raw.a.size(); ++i) {
        const auto& f = req.mm_features_raw.a[i];
        if (f.kind != fpr::mp::Val::MAP) {
            if (err) *err = "mm_admitter: feature is not a map";
            return false;
        }
        const auto* mod = f.get("modality");
        if (!mod || mod->kind != fpr::mp::Val::STR || mod->s != "image") {
            if (err) *err = "mm_admitter: unsupported modality (only image supported)";
            return false;
        }
        const auto* pos = f.get("mm_position");
        if (!pos || pos->kind != fpr::mp::Val::MAP) {
            if (err) *err = "mm_admitter: missing mm_position";
            return false;
        }
        const auto* v_off = pos->get("offset");
        const auto* v_len = pos->get("length");
        if (!v_off || !v_off->is_int() || !v_len || !v_len->is_int()) {
            if (err) *err = "mm_admitter: missing offset/length";
            return false;
        }

        AdmittedImage img;
        img.offset = v_off->as_int();
        img.length = v_len->as_int();

        const auto* v_hash = f.get("mm_hash");
        if (v_hash && v_hash->kind == fpr::mp::Val::STR) {
            img.mm_hash = v_hash->s;
        } else {
            const auto* v_id = f.get("identifier");
            img.mm_hash = (v_id && v_id->kind == fpr::mp::Val::STR) ? v_id->s : ("img_" + std::to_string(i));
        }

        const auto* data = f.get("data");
        if (!data || data->kind != fpr::mp::Val::MAP) {
            if (err) *err = "mm_admitter: missing data map";
            return false;
        }

        // 1. patches: bfloat16 [n_patches, 3, 14, 14]
        {
            const auto* pe = data->get("patches");
            const auto* pd = (pe && pe->kind == fpr::mp::Val::MAP) ? pe->get("data") : nullptr;
            if (!pd) {
                if (err) *err = "mm_admitter: missing patches tensor";
                return false;
            }
            std::string dt;
            std::vector<int64_t> shp;
            const char* ptr = nullptr;
            size_t len = 0;
            if (!extract_tensor_bytes(*pd, frames, &dt, &shp, &ptr, &len, err)) return false;
            if (dt != "bfloat16" || shp.size() != 4 || shp[1] != 3 || shp[2] != 14 || shp[3] != 14) {
                if (err) *err = "mm_admitter: unexpected patches dtype/shape (" + dt + ")";
                return false;
            }
            img.n_patches = shp[0];
            const size_t expected = static_cast<size_t>(img.n_patches) * 3 * 14 * 14 * 2;
            if (len != expected) {
                if (err) *err = "mm_admitter: patches byte size mismatch";
                return false;
            }
            img.patches_bf16.resize(expected / 2);
            std::memcpy(img.patches_bf16.data(), ptr, expected);
        }

        // 2. vit_grid: int64 [2]
        {
            const auto* ge = data->get("vit_grid");
            const auto* gd = (ge && ge->kind == fpr::mp::Val::MAP) ? ge->get("data") : nullptr;
            if (!gd) {
                if (err) *err = "mm_admitter: missing vit_grid tensor";
                return false;
            }
            std::string dt;
            std::vector<int64_t> shp;
            const char* ptr = nullptr;
            size_t len = 0;
            if (!extract_tensor_bytes(*gd, frames, &dt, &shp, &ptr, &len, err)) return false;
            if (len < 16) {
                if (err) *err = "mm_admitter: vit_grid too short";
                return false;
            }
            int64_t g[2] = {0, 0};
            std::memcpy(g, ptr, 16);
            img.vit_h = g[0];
            img.vit_w = g[1];
            if (img.vit_h * img.vit_w != img.n_patches) {
                if (err) *err = "mm_admitter: vit_h * vit_w != n_patches";
                return false;
            }
        }

        // 3. llm_grid: int64 [2] (optional, derived from vit_grid / 3)
        {
            const auto* ge = data->get("llm_grid");
            const auto* gd = (ge && ge->kind == fpr::mp::Val::MAP) ? ge->get("data") : nullptr;
            if (gd) {
                std::string dt;
                std::vector<int64_t> shp;
                const char* ptr = nullptr;
                size_t len = 0;
                if (extract_tensor_bytes(*gd, frames, &dt, &shp, &ptr, &len, nullptr) && len >= 16) {
                    int64_t g[2] = {0, 0};
                    std::memcpy(g, ptr, 16);
                    img.llm_h = g[0];
                    img.llm_w = g[1];
                }
            } else {
                img.llm_h = img.vit_h / 3;
                img.llm_w = img.vit_w / 3;
            }
        }

        // 4. types: int64 [length]
        {
            const auto* te = data->get("types");
            const auto* td = (te && te->kind == fpr::mp::Val::MAP) ? te->get("data") : nullptr;
            if (!td) {
                if (err) *err = "mm_admitter: missing types tensor";
                return false;
            }
            std::string dt;
            std::vector<int64_t> shp;
            const char* ptr = nullptr;
            size_t len = 0;
            if (!extract_tensor_bytes(*td, frames, &dt, &shp, &ptr, &len, err)) return false;
            const size_t expected = static_cast<size_t>(img.length) * sizeof(int64_t);
            if (len != expected) {
                if (err) *err = "mm_admitter: types byte size mismatch";
                return false;
            }
            img.types.resize(static_cast<size_t>(img.length));
            std::memcpy(img.types.data(), ptr, expected);
        }

        fpr::Image span{};
        span.offset = img.offset;
        span.length = img.length;
        span.key = img.mm_hash;
        out_images->push_back(span);
        out_payloads->push_back(std::move(img));
    }
    return true;
}

}  // namespace fpr::pure
