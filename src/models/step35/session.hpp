// src/models/step35/session.hpp - the Step-3.7-Flash session: KV caches and the forward, one window at a time.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/step35/forward.hpp"
#include "models/step35/mtp_draft.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::step35 {

class StepModel;

class StepSession final : public model::ModelSession {
public:
    StepSession(StepModel& model, std::string pack_path, int max_context, std::vector<int> layer_devices = {},
                int spec_len = 0);
    ~StepSession() override;

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result prepare() override;
    int prefill_window_rows() const override { return 8; }
    int prefill_beside_rows() const override { return 8; }
    // MTP speculative decoding (greedy-only; sampled requests take the plain path): the session drafts the next
    // tokens after each window (draft_begin/draft_end) and verifies the window it is handed (drawn_drafts).
    int max_window() const override;
    bool copy_drafts() const override;
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* tokens, float* conf, int max_n, int& n_out,
                            const std::function<bool(const float*, int, int)>& need) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override;
    model::Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n) override;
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
                             const DeviceSample* sample = nullptr, std::vector<float>* hidden = nullptr);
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
    // MTP draft state (greedy spec only). Draft weights live on the main card; the ring is per-session.
    int spec_len_ = 0;                    ///< drafts per window (0 = off)
    bool draft_sidecar_ = false;        ///< the pack carries a usable MTP sidecar (parsed at construction)
    MtpPack draft_mtp_;                 ///< the parsed sidecar (weights copied lazily)
    std::unique_ptr<MtpDraft> draft_;   ///< loaded lazily at the first draft_begin
    std::vector<float> last_hidden_;    ///< host copy of the frontier row (D floats)
    std::vector<int32_t> draft_toks_;   ///< drafts left for the next window
    std::vector<float> draft_conf_;     ///< their confidences (max softmax prob)
    void* d_h_ = nullptr;               ///< draft chain device scratch (h, emb, h_out, logits, one token id)
    void* d_emb_ = nullptr;
    void* d_hout_ = nullptr;
    void* d_lg_ = nullptr;
    int32_t* d_tid_ = nullptr;
    void* d_dtoks_ = nullptr;   ///< chain output tokens (8 int32, device)
    void* d_dconfs_ = nullptr;  ///< chain output confidences (8 floats, device)
    void* draft_stream_ = nullptr;  ///< persistent draft chain stream (created once with the draft)
    const std::function<void()>* draft_hook_ = nullptr;
    int draft_err_count_ = 0;
    int64_t last_wpos_ = 0;      ///< start position of the last decode window (decode_kept rewinds pos_ from it)
    bool last_greedy_ = true;    ///< the last request was greedy (drafts only follow greedy windows)
    bool ensure_draft(std::string& err);
};

}  // namespace basalt::models::step35