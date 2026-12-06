// fpr_core_pure_main.cpp -- 100% Pure C++20 + CUDA 13 standalone Engine Core binary.
// ZERO Python, ZERO libtorch, ZERO Triton, ZERO vLLM!
//
// Full zero-Python serving stack:
//   fpr_launch (C++20) -> frontend_cxx (C++20) <--- ZMQ IPC ---> fpr_core_cxx (C++20 + CUDA 13)
//
// Supports:
//   - Text & multimodal (image) chat/completions/responses via pure-C++ MmAdmitter + VisionTower
//   - 4-GPU DeepSeek-V4.1-Flash via FprEnginePure (WCacheIndexer + 27 M3 C-ABI kernels + DeepGemmPure + FlashMLAPure + EngramPure)
//   - Structured outputs via pure-C++ xgrammar static library
//   - --dry-run-cpu mode for offline CPU-only end-to-end validation (zero GPU touch)

#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "blockhash.h"
#include "core.h"
#include "geometry.h"
#include "kv.h"
#include "sched_config.h"
#include "server.h"
#include "tables.h"
#include "../core/src/kv/kv_manager.h"
#include "../core/src/scheduler/rank_scheduler.h"
#include "../core/src/v1wire/msgpack.h"
#include "../core/src/v1wire/v1wire.h"
#include "engine_pure.h"
#include "mm_admitter.h"

namespace {

std::atomic<int> g_sig{0};
void on_sig(int s) { g_sig.store(s); }

std::string env_or(const char* k, const std::string& def = "") {
    const char* v = std::getenv(k);
    return (v && *v) ? std::string(v) : def;
}

double mono_s() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

std::string encode_ready_response(int64_t max_model_len, int64_t num_gpu_blocks, int64_t block_size,
                                  int64_t world_size, int64_t max_num_seqs, int64_t max_batched_tokens) {
    fpr::mp::Writer w;
    w.map(15);
    auto kv_i = [&](const char* k, int64_t v) { w.str(k); w.i64(v); };
    auto kv_s = [&](const char* k, const char* v) { w.str(k); w.str(v); };
    kv_i("max_model_len", max_model_len);
    kv_i("num_gpu_blocks", num_gpu_blocks);
    kv_i("block_size", block_size);
    kv_s("dtype", "bfloat16");
    kv_s("vllm_version", "0.32.0-fpr-pure-cxx");
    kv_i("world_size", world_size);
    kv_i("data_parallel_size", 1);
    kv_i("tensor_parallel_size", 1);
    kv_i("pipeline_parallel_size", 1);
    kv_i("decode_context_parallel_size", 1);
    kv_i("data_parallel_rank", 0);
    kv_i("max_num_seqs", max_num_seqs);
    kv_i("max_num_batched_tokens", max_batched_tokens);
    kv_i("kv_cache_size_tokens", num_gpu_blocks * block_size);
    kv_i("effective_attention_block_size", block_size);
    return std::move(w.buf);
}

// Pure-C++ ICore wrapper that decodes multimodal image frames ([ADD, body, aux...])
// directly from frontend_cxx and routes them to inner_->add_mm() + MmImageStore (ZERO Python!).
class PureMmCoreProxy final : public fpr::ICore {
public:
    PureMmCoreProxy(std::unique_ptr<fpr::ICore> inner, std::shared_ptr<fpr::pure::MmImageStore> mm_store)
        : inner_(std::move(inner)), mm_store_(std::move(mm_store)) {}

    fpr::Status add(const fpr::v1::EngineCoreRequest& r, std::string* err) override { return inner_->add(r, err); }
    void abort(const std::vector<fpr::Rid>& rids) override { inner_->abort(rids); }
    fpr::Status utility(const fpr::v1::UtilityCall& call, std::string* err) override { return inner_->utility(call, err); }
    fpr::Status input(uint8_t type, const std::string& payload, std::string* err) override { return inner_->input(type, payload, err); }
    void start() override { inner_->start(); }
    bool step_once() override { return inner_->step_once(); }
    void stop() override { inner_->stop(); }
    bool pop_outputs(std::vector<fpr::WireOut>* batch, double timeout_s) override { return inner_->pop_outputs(batch, timeout_s); }
    std::string fatal() const override { return inner_->fatal(); }
    bool has_work() const override { return inner_->has_work(); }
    fpr::Status add_mm(const fpr::v1::EngineCoreRequest& r, const std::vector<fpr::Image>& images,
                       const std::string& mm_reject, std::string* err) override {
        return inner_->add_mm(r, images, mm_reject, err);
    }

    fpr::Status input_frames(const std::vector<std::string>& frames, std::string* err) override {
        if (frames.size() < 2 || frames[0].empty()) {
            if (err) *err = "malformed frames";
            return fpr::Status::BAD_ARG;
        }
        const uint8_t type = static_cast<uint8_t>(frames[0][0]);
        if (type != fpr::v1::ADD || frames.size() == 2) {
            return inner_->input(type, frames[1], err);
        }
        fpr::v1::EngineCoreRequest req;
        std::string dec_err;
        if (!fpr::v1::decode_request(frames[1], &req, &dec_err)) {
            if (err) *err = "decode_request: " + dec_err;
            return fpr::Status::BAD_ARG;
        }
        if (!req.has_mm_features) {
            return inner_->add(req, err);
        }
        std::vector<fpr::Image> images;
        std::vector<fpr::pure::AdmittedImage> payloads;
        std::string mm_err;
        if (fpr::pure::parse_deepseek_v41_mm_features(req, frames, &images, &payloads, &mm_err)) {
            mm_store_->put_request_images(req.request_id, std::move(payloads));
            return inner_->add_mm(req, images, "", err);
        }
        return inner_->add_mm(req, {}, mm_err, err);
    }

private:
    std::unique_ptr<fpr::ICore> inner_;
    std::shared_ptr<fpr::pure::MmImageStore> mm_store_;
};

}  // namespace

int main(int argc, char** argv) {
    const double t0 = mono_s();

    fpr::pure::EnginePureConfig ecfg;
    ecfg.model_dir = env_or("FPR_MODEL", env_or("MODEL", "/home/dachtuer/claude-ds/model"));
    ecfg.wcache_dir = env_or("PHYS_WCACHE", "/data/claude-ds/r8_stage/wcache_official");
    ecfg.kernel_dir = env_or("FPR_PURE_KERNEL_DIR", ".");
    ecfg.dg_cache_dir = env_or("FPR_DG_CACHE_DIR", "/data/claude-ds/r8_stage/cache/deepgemm/cache");
    ecfg.max_model_len = std::atoll(env_or("FPR_MAX_MODEL_LEN", "655360").c_str());
    ecfg.max_seqs = std::atoi(env_or("NATIVE_SEATS", env_or("MAX_SEQS", "256")).c_str());
    ecfg.spec_k = std::atoi(env_or("FPR_SPEC_K", "3").c_str());
    const int64_t prefill_cap = std::atoll(env_or("PREFILL_CAP", "8192").c_str());
    ecfg.max_rows_per_rank = static_cast<int32_t>(prefill_cap + 512);
    int64_t max_batched_tokens = std::atoll(env_or("MAX_BATCHED_TOKENS", "34048").c_str());
    bool self_check = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dry-run-cpu") ecfg.dry_run_cpu = true;
        else if (a == "--self-check") { ecfg.dry_run_cpu = true; self_check = true; }
        else if (a == "--model" && i + 1 < argc) ecfg.model_dir = argv[++i];
        else if (a == "--wcache" && i + 1 < argc) ecfg.wcache_dir = argv[++i];
        else if ((a == "--kernel-dir" || a == "--kernels") && i + 1 < argc) ecfg.kernel_dir = argv[++i];
        else if (a == "--dg-cache" && i + 1 < argc) ecfg.dg_cache_dir = argv[++i];
        else if (a == "--help" || a == "-h") {
            std::fprintf(stderr, "Usage: fpr_core_cxx --model DIR --wcache DIR --kernel-dir DIR [--dg-cache DIR] [--dry-run-cpu] [--self-check]\n");
            return 0;
        }
        else if (a == "--token-map" && i + 1 < argc) ecfg.engram_token_map = argv[++i];
        else if (a == "--max-model-len" && i + 1 < argc) ecfg.max_model_len = std::atoll(argv[++i]);
        else if (a == "--max-seqs" && i + 1 < argc) ecfg.max_seqs = std::atoi(argv[++i]);
        else if (a == "--spec-k" && i + 1 < argc) ecfg.spec_k = std::atoi(argv[++i]);
    }

    auto mm_store = std::make_shared<fpr::pure::MmImageStore>();
    auto engine = std::make_unique<fpr::pure::FprEnginePure>(ecfg, mm_store);

    std::string err;
    if (!engine->init(&err)) {
        std::fprintf(stderr, "[fpr_core_cxx] FprEnginePure::init failed: %s\n", err.c_str());
        return 1;
    }

    if (self_check) {
        std::string summary;
        bool ok = engine->verify_loaded_weights(&summary);
        std::fprintf(stderr, "[fpr_core_cxx] SELF-CHECK %s: %s (%.3f s)\n",
                     ok ? "PASSED" : "FAILED", summary.c_str(), mono_s() - t0);
        return ok ? 0 : 1;
    }

    const std::string ipc_in = env_or("FPR_IPC_IN");
    const std::string ipc_out = env_or("FPR_IPC_OUT");
    if (ipc_in.empty() || ipc_out.empty()) {
        std::fprintf(stderr, "[fpr_core_cxx] ERROR: FPR_IPC_IN and FPR_IPC_OUT must be set\n");
        return 2;
    }

    // 1. OwnedKVManager + RankScheduler sized identically to GPU allocation
    fpr::Geometry geom;
    geom.n_ranks = ecfg.world_size;
    geom.max_model_len = ecfg.max_model_len;
    geom.spec_k = ecfg.spec_k;
    geom.draft_window_tokens = ecfg.spec_k;
    geom.max_seqs = ecfg.max_seqs;
    geom.max_seqs_per_rank = (ecfg.max_seqs + ecfg.world_size - 1) / ecfg.world_size;
    geom.state_pool_slots = std::atoll(env_or("STATE_SLOTS", "320").c_str());
    geom.max_prefill_tokens_per_rank = prefill_cap;
    geom.max_rows_per_rank = ecfg.max_rows_per_rank;
    geom.max_tail_rows_per_rank = std::atoll(env_or("ENG_MAX_TAIL_ROWS", "1536").c_str());
    geom.window_pool_bytes = engine->win_pages_per_rank() * 817344LL;
    geom.kv_bytes_per_rank = engine->kv_pages_per_rank() * 116928LL +
                             geom.window_pool_bytes +
                             geom.state_pool_slots * 98304LL;
    const fpr::KVGeometry kvg = fpr::kv_geometry(geom);
    const int64_t num_gpu_blocks = kvg.paged.num_pages;
    const int32_t vocab = engine->vocab_size();

    auto kv = std::make_unique<fpr::kvimpl::OwnedKVManager>(kvg);
    auto* kv_raw = kv.get();

    fpr::CostParams cost;
    fpr::SchedConfig scfg;
    scfg.max_waiting_admit_per_step = std::max<int64_t>(64, ecfg.max_seqs);
    scfg.prefill_floor_us = 600000.0;
    scfg.cp_prefill = (env_or("FPR_CP_PREFILL", "1") != "0");
    scfg.cp_min = std::atoll(env_or("FPR_CP_MIN", "2048").c_str());
    scfg.cp_force_min = std::atoll(env_or("FPR_CP_FORCE_MIN", "16384").c_str());
    scfg.cp_force_room_frac = 1.0;
    scfg.cp_force_decode_steps = 0;
    scfg.cp_force_order = "tiered";
    scfg.cp_force_srpt_min_left = 131072;
    scfg.mixed_target_tokens = prefill_cap * ecfg.world_size;
    scfg.mixed_target_fill = true;
    scfg.mixed_target_wait_s = 0.0;
    scfg.mixed_target_full_wait_s = 0.0;
    scfg.mixed_min_decode_steps = 6;
    scfg.backlog_drain_wait_s = 10.0;
    scfg.bucket_aware = true;
    scfg.decode_buckets = env_or("FPR_DECODE_BUCKETS", "4:8:16:32:48:64:96:112:128:160:192:224:256:320:384:512");
    auto rs = std::make_unique<fpr::RankScheduler>(geom, cost, scfg, std::move(kv));

    // 2. Core + PureMmCoreProxy + ZMQ Server
    fpr::CoreConfig ccfg;
    ccfg.lifecycle.num_spec_tokens = ecfg.spec_k;
    ccfg.lifecycle.async_mode = false;  // FprEnginePure::dispatch is synchronous; resolve tokens/positions on host
    ccfg.lifecycle.max_model_len = ecfg.max_model_len;
    ccfg.lifecycle.page_tokens = static_cast<int32_t>(geom.page_tokens);
    ccfg.lifecycle.vocab_size = vocab;
    ccfg.lifecycle.images_supported = ecfg.enable_vision;
    ccfg.lifecycle.t0_mono = t0;
    ccfg.lifecycle.log_stats = true;
    ccfg.check_for_draft_tokens = (ecfg.spec_k > 0);
    ccfg.structured_outputs = false;
    ccfg.engine_index = 0;

    {
        fpr::mp::Val tasks = fpr::mp::Val::arr_();
        tasks.a.push_back(fpr::mp::Val::str_("generate"));
        ccfg.static_utilities["get_supported_tasks"] = std::move(tasks);
        fpr::mp::Val caps = fpr::mp::Val::arr_();
        caps.a.push_back(fpr::mp::Val::str_("top_k"));
        caps.a.push_back(fpr::mp::Val::str_("top_p"));
        ccfg.static_utilities["phys_sampling_caps"] = std::move(caps);
    }

    auto bb = [kv_raw](const fpr::StepPlan& plan, int rank, fpr::StepBatch* out) -> fpr::Status {
        return fpr::build_step_batch(plan, *kv_raw, rank, out);
    };
    const int32_t blk_toks = static_cast<int32_t>(geom.page_tokens);
    fpr::core::BlockHasher hasher = [blk_toks](const fpr::core::VReq& r, std::vector<fpr::Hash>* keys) {
        fpr::core::BlockKeyCtx ctx;
        ctx.salt = r.cache_salt;
        if (r.skip_reading_prefix_cache) ctx.private_rid = r.rid;
        ctx.block_tokens = blk_toks;
        fpr::core::extend_block_keys(ctx, r.all, keys);
    };

    auto core_inner = fpr::make_core(ccfg, std::move(rs), bb, std::move(engine),
                                     fpr::core::kv_facade_of([kv_raw]() -> const fpr::IKVManager* { return kv_raw; }),
                                     hasher, &err);
    if (!core_inner) {
        std::fprintf(stderr, "[fpr_core_cxx] make_core failed: %s\n", err.c_str());
        return 1;
    }
    auto core = std::make_unique<PureMmCoreProxy>(std::move(core_inner), mm_store);

    fpr::core2b::ServerConfig sc;
    sc.inputs = {ipc_in};
    sc.outputs = {ipc_out};
    sc.identity = std::string("\x00\x00", 2);
    sc.ready_payload = encode_ready_response(ecfg.max_model_len, num_gpu_blocks, geom.page_tokens,
                                             geom.n_ranks, ecfg.max_seqs, max_batched_tokens);
    sc.poll_ms = 50;

    fpr::core2b::Server srv;
    if (!srv.start(sc, &err)) {
        std::fprintf(stderr, "[fpr_core_cxx] Server::start failed: %s\n", err.c_str());
        return 1;
    }
    srv.attach(core.get());
    core->start();

    std::fprintf(stderr, "[fpr_core_cxx] 100%% pure-C++ DeepSeek-V4.1 engine UP in %.3f s "
                         "(0 Python, 0 libtorch, 0 vLLM! vocab=%d k=%d pages=%lld vision=%d)\n",
                 mono_s() - t0, vocab, ecfg.spec_k, (long long)num_gpu_blocks, (int)ecfg.enable_vision);
    std::fflush(stderr);

    struct sigaction sa{};
    sa.sa_handler = on_sig;
    ::sigaction(SIGTERM, &sa, nullptr);
    ::sigaction(SIGINT, &sa, nullptr);
    ::signal(SIGPIPE, SIG_IGN);

    int rc = 0;
    while (g_sig.load() == 0) {
        std::string why = core->fatal();
        if (!why.empty()) {
            std::fprintf(stderr, "[fpr_core_cxx] fatal: %s\n", why.c_str());
            srv.dead();
            rc = 1;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    core->stop();
    srv.stop();
    std::fprintf(stderr, "[fpr_core_cxx] clean shutdown (in_msgs=%lld out_msgs=%lld)\n",
                 (long long)srv.stats().in_msgs.load(), (long long)srv.stats().out_msgs.load());
    return rc;
}
