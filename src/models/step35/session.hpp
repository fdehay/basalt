// src/models/step35/session.hpp - the Step-3.7-Flash session: KV caches and the forward, one window at a time.
#pragma once

#include "basalt/core/conversation_buffer.hpp"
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
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& count,
                               model::ImageGrid& grid) override;
    model::Result prefill_embeddings(const float* rows, int count, int64_t pos, model::ImageGrid grid) override;
    int prefill_window_rows() const override { return 8; }
    int prefill_beside_rows() const override { return 8; }
    // The MTP/NextN sidecar is packed, but there is no Step35 drafter yet: one-row windows, no speculative decoding.
    int max_window() const override { return 1; }
    // Teacher-forced quality-gate windows may hold up to a full step (decode_window takes 1..8 rows).
    int max_verify_window() const override { return 8; }
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    // Conversation checkpoint/restore (serve's conversation cache): KV cells per layer + card-split running state.
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    int64_t trim_kv(int64_t keep) override;
    bool kv_above_base() const override;
    int64_t kv_ceiling() override;
    uint64_t kv_room_wanted(int64_t positions) override;
    void kv_room_take() override;
    int64_t kv_bytes() const override { return kv_bytes_; }
    std::string info_words() const override { return "kv=fp16"; }

private:
    bool ensure_kv(std::string& err);
    bool ensure_kv_positions(int64_t positions, std::string& err);
    void recount_kv_bytes();
    bool trim_kv_to(int64_t positions);
    bool kv_card_room(int device, uint64_t& spare, uint64_t& backed, uint64_t& per_position) const;
    bool ensure_experts(std::string& err);
    /// Cell count one layer stores for positions < positions: full layers hold max_context cells in the alloc, SWA
    /// layers a cap-cell ring (only already-alive cells are worth saving).
    int64_t layer_cells(int l, int64_t positions) const {
        const auto& g = model_.pack().geo;
        if (!g.is_swa[(size_t) l]) return positions;
        return std::min<int64_t>(positions, kv_.cap ? kv_.cap : positions);
    }
    size_t layer_cell_bytes(int l) const {
        const auto& g = model_.pack().geo;
        return (size_t) g.n_head_kv[(size_t) l] * (size_t) g.head_dim * 2;  // one fp16 row
    }
    void* card_stream(int device);
    /// Arena ownership. `sync=true` (every synchronous forward): workspace_ owns one arena per card.
    /// `sync=false` (prepare, before the tier sizes): with the pipeline on, workspace_ keeps card d0's arena and
    /// card d1's moves to pipe_ws_b_, so the tier sizes against exactly the synchronous footprint (1 arena/card).
    bool ensure_scratch(int rows, std::string& err);
    int prefill_cap(int rows) const;
    bool ensure_tier(std::string& err);
    model::Result run_tokens(const int32_t* tokens, int n, int64_t pos, bool want_logits = true,
                              const DeviceSample* sample = nullptr, const std::vector<float>* embeddings = nullptr);
    /// Pipelined split prefill: chunk k stage A (card 0) overlaps chunk k-1 stage B (card 1).
    /// Returns nullopt to fall through to the synchronous loop. See design/step35-pipeline-design.md.
    std::optional<model::Result> prefill_pipelined(const model::PrefillRequest& r, int cap);
    model::Result prepare_sampler(const model::DecodeRequest& r, int& hist_n);

    StepModel& model_;
    std::string path_;
    int max_context_ = 0;
    std::vector<int> layer_devices_;
    KvCache kv_;
    ForwardWorkspace workspace_;
    ForwardWorkspace pipe_ws_b_;  ///< stage-B workspace: owns card d1's arena while the pipeline is armed
    int64_t kv_bytes_ = 0;
    bool kv_grow_failed_ = false;
    bool kv_tier_released_ = false;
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
    std::map<int, void*> card_streams_;  ///< checkpoint copy streams, one per card (created lazily, on their card)
};

}  // namespace basalt::models::step35
