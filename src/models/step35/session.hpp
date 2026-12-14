// src/models/step35/session.hpp - the Step-3.7-Flash session: KV caches and the forward, one window at a time.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/step35/forward.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace basalt::models::step35 {

class StepModel;

class StepSession final : public model::ModelSession {
public:
    StepSession(StepModel& model, std::string pack_path, int max_context, std::vector<int> layer_devices = {});
    ~StepSession() override;

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result prepare() override;
    int prefill_window_rows() const override { return 8; }
    int prefill_beside_rows() const override { return 8; }
    // The MTP/NextN sidecar is packed, but there is no Step35 drafter yet: one-row windows, no speculative decoding.
    int max_window() const override { return 1; }
    // Teacher-forced quality-gate windows may hold up to a full step (decode_window takes 1..8 rows).
    int max_verify_window() const override { return 8; }
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    int64_t kv_bytes() const override { return kv_bytes_; }
    std::string info_words() const override { return "kv=fp16"; }

private:
    bool ensure_kv(std::string& err);
    bool ensure_experts(std::string& err);
    bool ensure_scratch(std::string& err);
    bool ensure_tier(std::string& err);
    model::Result run_tokens(const int32_t* tokens, int n, int64_t pos, bool want_logits = true,
                             const DeviceSample* sample = nullptr);
    /// Pipelined prefill (BASALT_STEP35_PIPELINE): chunk k stage A (card 0) overlaps chunk k-1 stage B (card 1).
    /// Returns nullopt to fall through to the synchronous loop. See design/step35-pipeline-design.md.
    std::optional<model::Result> prefill_pipelined(const model::PrefillRequest& r);
    model::Result prepare_sampler(const model::DecodeRequest& r, int& hist_n);

    StepModel& model_;
    std::string path_;
    int max_context_ = 0;
    std::vector<int> layer_devices_;
    KvCache kv_;
    ForwardWorkspace workspace_;
    int64_t kv_bytes_ = 0;
    int64_t pos_ = 0;
    std::vector<float> logits_;      ///< the last step's rows, [logits_rows_][n_vocab]
    int logits_rows_ = 0;
    std::vector<float> bias_;        ///< the request's logit bias, empty when none
    bool logits_on_device_ = false;
    bool bias_on_ = false;
    void* d_logits_ = nullptr;       ///< the last row on the device, for the sampler
    int32_t* d_pick_ = nullptr;
    int32_t* d_hist_ = nullptr;
    int hist_cap_ = 0;
};

}  // namespace basalt::models::step35