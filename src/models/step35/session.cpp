// src/models/step35/session.cpp - the Step-3.7-Flash session: KV caches and the forward, one window at a time.
#include "models/step35/session.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "models/step35/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace basalt::models::step35 {
namespace {

/// The rows one forward takes. 8 is the historical value; a wider step stops the layers re-fetching their experts
/// (see docs/step35-journal.md). BASALT_STEP35_CHUNK overrides it for an experiment.
int chunk_rows() {
    static const int rows = [] {
        const char* e = std::getenv("BASALT_STEP35_CHUNK");
        const int want = e ? std::atoi(e) : 8;
        return std::max(1, std::min(want, kStep35MaxStep));
    }();
    return rows;
}

/// The scratch one card needs for a step of `rows`. The arena is reserved before the expert tier sizes itself from
/// free VRAM, so a wider step costs the tier some slots rather than failing to allocate. A 512-row step measured
/// 1.17 GiB in the dense layers alone (pp512 at 1 GiB failed with "need 1260789760 bytes").
size_t arena_bytes_for(int rows) {
    return rows <= 8 ? size_t(320) << 20 : size_t(1536) << 20;
}

}  // namespace

StepSession::StepSession(StepModel& model, std::string pack_path, int max_context, std::vector<int> layer_devices)
    : model_(model), path_(std::move(pack_path)), max_context_(max_context), layer_devices_(std::move(layer_devices)) {
    if (layer_devices_.empty()) layer_devices_ = model_.layer_devices();
    if (layer_devices_.empty()) layer_devices_.assign((size_t) model_.pack().geo.n_layers, 0);
}

StepSession::~StepSession() {
    kv_free(kv_);
    if (d_logits_) cudaFree(d_logits_);
    if (d_pick_) cudaFree(d_pick_);
    if (d_hist_) cudaFree(d_hist_);
}

bool StepSession::ensure_kv(std::string& err) {
    if (kv_.max_context > 0) return true;
    if (layer_devices_.size() != (size_t) model_.pack().geo.n_layers) {
        layer_devices_ = model_.layer_devices();
        if (layer_devices_.size() != (size_t) model_.pack().geo.n_layers)
            layer_devices_.assign((size_t) model_.pack().geo.n_layers, 0);
    }
    if (!kv_alloc(model_.pack(), max_context_, kv_, err, &layer_devices_, chunk_rows())) return false;
    const Pack& p = model_.pack();
    int64_t bytes = 0;
    for (int l = 0; l < p.geo.n_layers; ++l) {
        const int64_t cells = p.geo.is_swa[(size_t) l] ? kv_.cap : kv_.max_context;
        bytes += 2 * cells * p.geo.n_head_kv[(size_t) l] * 128 * (int64_t) sizeof(uint16_t);
    }
    kv_bytes_ = bytes;
    return true;
}

bool StepSession::ensure_experts(std::string& err) {
    return model_.ensure_experts(err);
}

bool StepSession::ensure_tier(std::string& err) {
    return model_.ensure_tier(err);
}

bool StepSession::ensure_scratch(std::string& err) {
    // At the historical 8-row step the arena is small enough to be allocated lazily, as before, so the expert tier
    // still sizes itself from all of free VRAM. Reserving it up front is only needed for a wide step, whose scratch
    // (1.5 GiB) would not fit in what the tier leaves behind.
    if (chunk_rows() <= 8) return true;
    const size_t bytes = arena_bytes_for(chunk_rows());
    std::vector<int> devices;
    for (int d : layer_devices_)
        if (std::find(devices.begin(), devices.end(), d) == devices.end()) devices.push_back(d);
    for (int d : devices)
        if (!workspace_.reserve(d, bytes, err)) return false;
    return true;
}

model::Result StepSession::prepare() {
    std::string err;
    if (!ensure_kv(err) || !ensure_experts(err) || !ensure_scratch(err) || !ensure_tier(err))
        return {model::Status::Error, "step35: " + err};
    return {};
}

model::Result StepSession::run_tokens(const int32_t* tokens, int n, int64_t pos, bool want_logits, const DeviceSample* sample) {
    if (n < 1 || n > chunk_rows())
        return {model::Status::Error, "step35: a step takes 1.." + std::to_string(chunk_rows()) + " tokens"};
    if (pos < 0 || pos + n > max_context_) return {model::Status::Refused, "step35: the context is full"};
    const auto started = std::chrono::steady_clock::now();
    const auto elapsed_ms = [&] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    };
    {
        std::string err;
        if (!ensure_kv(err) || !ensure_experts(err) || !ensure_scratch(err) || !ensure_tier(err))
            return {model::Status::Error, "step35: " + err};
        if (basalt::core::diagnostics().profile)
            basalt::log::info("basalt step35", "after ensure experts/kv/tier T=%d wall_ms=%.3f", n, elapsed_ms());
        std::vector<float> logits;
        {
            std::vector<Step35ExpertTier*> tiers((size_t) model_.pack().geo.n_layers, nullptr);
            for (int l = 0; l < model_.pack().geo.n_layers; ++l)
                if (model_.pack().geo.is_moe(l)) tiers[(size_t) l] = model_.tier_for_device(layer_devices_[(size_t) l]);
            if (!forward_step(model_.pack(), model_.dense(), kv_, model_.experts().data(), tokens, n, pos, logits, err,
                              model_.tier(), &layer_devices_, &tiers, &workspace_, want_logits, sample))
                return {model::Status::Error, "step35: " + err};
        }
        logits_ = std::move(logits);
        logits_rows_ = want_logits && model_.pack().geo.n_vocab > 0
                            ? (int) (logits_.size() / (size_t) model_.pack().geo.n_vocab)
                            : 0;
        logits_on_device_ = sample != nullptr;
        pos_ = pos + n;
        if (basalt::core::diagnostics().profile)
            basalt::log::info("basalt step35", "forward T=%d pos=%lld wall_ms=%.3f", n, (long long) pos, elapsed_ms());
    }
    if (basalt::core::diagnostics().profile)
        basalt::log::info("basalt step35", "run_tokens after destructors T=%d wall_ms=%.3f", n, elapsed_ms());
    return {};
}

model::Result StepSession::prefill_chunk(const model::PrefillRequest& r) {
    const auto prefill_started = std::chrono::steady_clock::now();
    const auto prefill_ms = [&] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prefill_started).count();
    };
    if (r.n_tokens < 0) return {model::Status::Error, "step35: negative prefill length"};
    if (r.n_tokens == 0) return {};
    // A new conversation starts at position 0 in the same session: the KV cells are overwritten as it reads, so only the
    // logical position needs rewinding.
    if (r.pos == 0 && pos_ != 0) {
        pos_ = 0;
        logits_rows_ = 0;
    }
    if (r.pos != pos_) return {model::Status::Error, "step35: prefill out of order"};
    int done = 0;
    while (done < r.n_tokens) {
        const int n = std::min(chunk_rows(), r.n_tokens - done);
        {
            model::Result res = run_tokens(r.tokens + done, n, r.pos + done, done + n == r.n_tokens);
            if (!res.ok()) return res;
        }
        done += n;
        if (basalt::core::diagnostics().profile)
            basalt::log::info("basalt step35", "prefill after run_tokens T=%d wall_ms=%.3f", n, prefill_ms());
        if (r.progress) r.progress(done);
        if (r.stop && r.stop()) return {model::Status::Error, "step35: prefill stopped"};
        if (basalt::core::diagnostics().profile)
            basalt::log::info("basalt step35", "prefill after callbacks T=%d wall_ms=%.3f", n, prefill_ms());
    }
    return {};
}

model::Result StepSession::prepare_sampler(const model::DecodeRequest& r, int& hist_n) {
    const int64_t vocab = model_.pack().geo.n_vocab;
    if ((!d_logits_ && cudaMalloc(&d_logits_, (size_t) vocab * sizeof(float)) != cudaSuccess) ||
        (!d_pick_ && cudaMalloc(&d_pick_, sizeof(int32_t)) != cudaSuccess))
        return {model::Status::Error, "step35: sampler memory"};
    hist_n = 0;
    if (r.sampling->penalty_last_n <= 0 || !r.history || r.history_len <= 0) return {};
    hist_n = std::min(r.sampling->penalty_last_n, r.history_len);
    if (hist_n > hist_cap_) {
        if (d_hist_) cudaFree(d_hist_);
        d_hist_ = nullptr;
        hist_cap_ = 0;
        if (cudaMalloc(&d_hist_, (size_t) hist_n * sizeof(int32_t)) != cudaSuccess)
            return {model::Status::Error, "step35: sampler history"};
        hist_cap_ = hist_n;
    }
    if (cudaMemcpy(d_hist_, r.history + (r.history_len - hist_n), (size_t) hist_n * sizeof(int32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess)
        return {model::Status::Error, "step35: sampler history upload"};
    return {};
}

model::Result StepSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "step35: an empty decode window"};
    if (r.pos == 0 && pos_ != 0) {
        pos_ = 0;
        logits_rows_ = 0;
    }
    if (r.pos != pos_) return {model::Status::Error, "step35: decode out of order"};
    const bool greedy = !r.sampling || r.sampling->greedy || r.sampling->temperature <= 0.0f;
    if (r.n_tokens == 1 && r.next_token && !greedy && !bias_on_ && !r.logits && !r.row_tokens) {
        core::OnDevice head(0);
        int hist_n = 0;
        auto res = prepare_sampler(r, hist_n);
        if (!res.ok()) return res;
        const DeviceSample sample{static_cast<float*>(d_logits_), d_pick_, r.next_token, *r.sampling,
                                  hist_n ? d_hist_ : nullptr, hist_n};
        return run_tokens(r.tokens, r.n_tokens, r.pos, true, &sample);
    }
    model::Result res = run_tokens(r.tokens, r.n_tokens, r.pos);
    if (!res.ok()) return res;
    const int64_t vocab = model_.pack().geo.n_vocab;
    if (r.logits) {
        const float* last = logits_.data() + (size_t) (r.n_tokens - 1) * vocab;
        std::memcpy(r.logits, last, (size_t) vocab * sizeof(float));
    }
    if (r.next_token) {
        const float* last = logits_.data() + (size_t) (r.n_tokens - 1) * vocab;
        if (greedy) {
            if (!bias_on_) {
                *r.next_token = (int32_t) (std::max_element(last, last + vocab) - last);
            } else {
                int best = 0;
                for (int64_t i = 1; i < vocab; ++i) if (last[i] + bias_[(size_t) i] > last[best] + bias_[(size_t) best]) best = (int) i;
                *r.next_token = best;
            }
        } else {
            int hist_n = 0;
            auto prep = prepare_sampler(r, hist_n);
            if (!prep.ok()) return prep;
            if (!bias_on_) {
                if (cudaMemcpy(d_logits_, last, (size_t) vocab * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                    return {model::Status::Error, "step35: sampler upload"};
            } else {
                std::vector<float> biased((size_t) vocab);
                for (int64_t i = 0; i < vocab; ++i) biased[(size_t) i] = last[i] + bias_[(size_t) i];
                if (cudaMemcpy(d_logits_, biased.data(), (size_t) vocab * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                    return {model::Status::Error, "step35: sampler upload"};
            }
            basalt::kernels::sample_tokens(static_cast<const float*>(d_logits_), 1, (int) vocab,
                                           hist_n ? d_hist_ : nullptr, hist_n, *r.sampling, d_pick_, nullptr);
            if (cudaMemcpy(r.next_token, d_pick_, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
                return {model::Status::Error, "step35: sampler readback"};
        }
    }
    if (r.row_tokens) {
        for (int t = 0; t < r.n_tokens; ++t) {
            const float* row = logits_.data() + (size_t) t * vocab;
            if (!bias_on_) {
                r.row_tokens[t] = (int32_t) (std::max_element(row, row + vocab) - row);
            } else {
                int best = 0;
                for (int64_t i = 1; i < vocab; ++i)
                    if (row[i] + bias_[(size_t) i] > row[best] + bias_[(size_t) best]) best = (int) i;
                r.row_tokens[t] = best;
            }
        }
    }
    return {};
}

model::Result StepSession::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (bias_on_) {
        const int64_t vocab = model_.pack().geo.n_vocab;
        bias_.assign(bias, bias + vocab);
    } else {
        bias_.clear();
    }
    return {};
}

model::Result StepSession::copy_logits(int row, float* out) {
    if (row < 0 || row >= logits_rows_) return {model::Status::Error, "step35: logits row out of range"};
    if (logits_on_device_) {
        core::OnDevice head(0);
        const size_t bytes = (size_t) model_.pack().geo.n_vocab * sizeof(float);
        if (cudaMemcpy(out, d_logits_, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "step35: logits readback"};
        return {};
    }
    const int64_t vocab = model_.pack().geo.n_vocab;
    std::memcpy(out, logits_.data() + (size_t) row * vocab, (size_t) vocab * sizeof(float));
    return {};
}

}  // namespace basalt::models::step35