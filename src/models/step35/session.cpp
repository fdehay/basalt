// src/models/step35/session.cpp - the Step-3.7-Flash session: KV caches and the forward, one window at a time.
#include "models/step35/session.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/iq_kernels.hpp"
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

/// The scratch one card needs for a step of `rows`: one layer's peak live buffer set (attention projections +
/// MoE grouped buffers coexist inside a layer; `x` persists across layers), from the pack geometry with SWA
/// worst-case heads, plus 15% headroom. At 512 rows this is ~290 MB (the historical 320 MiB floor); at 2048 it
/// is ~1 GB. The workspace is reserved before the tier sizes itself, so a bigger arena directly costs tier slots
/// (measured in the chunk-raise A/B, design/step35-chunk-raise-design.md).
size_t arena_bytes_for(int rows, const Pack& p) {
    const int64_t T = rows, D = p.geo.n_embd, hd = p.geo.head_dim;
    const int64_t qdim = 96ll * hd;  // SWA layers have the most query heads
    const int64_t kvdim = 8ll * hd;
    const auto f = [&](int64_t n) { return (size_t) (T * n * 4); };  // fp32 rows
    const auto q8 = [&](int64_t cols) { return (size_t) (T * (cols / 32) * 36); };  // Q8_1 rows
    const int64_t FF = p.geo.n_ff_exp, K = p.geo.n_used;
    const int64_t S = 512;  // MoE compute is token-sliced at 512 rows inside the forward (see forward.cpp)
    size_t attn = f(D) + f(D) + 3 * f(qdim) + 2 * f(kvdim) + f(D) + q8(D) + q8(qdim) + f(96);
    size_t moe = f(288) + 2 * f(FF) + q8(FF) + 2 * f(D) + f(FF) + (size_t) (S * K * D * 4) +
                 (size_t) (S * K * FF * 4 * 2) + q8(FF);  // slice-sized grouped y_entries + acc/probs scratch
    size_t peak = f(D) + attn + moe;  // x persists over the whole forward
    size_t bytes = peak + peak / 7;   // ~15% headroom
    return std::max(bytes, size_t(320) << 20);
}

}  // namespace

StepSession::StepSession(StepModel& model, std::string pack_path, int max_context, std::vector<int> layer_devices,
                         int spec_len)
    : model_(model), path_(std::move(pack_path)), max_context_(max_context), layer_devices_(std::move(layer_devices)),
      spec_len_(spec_len) {
    if (layer_devices_.empty()) layer_devices_ = model_.layer_devices();
    if (layer_devices_.empty()) layer_devices_.assign((size_t) model_.pack().geo.n_layers, 0);
    if (spec_len_ > 0) {
        std::string err;
        MtpPack mtp;
        draft_sidecar_ = load_mtp(path_, model_.pack(), mtp, err);
        if (draft_sidecar_) {
            spec_len_ = std::min(spec_len_, mtp.n_predict);
            draft_mtp_ = std::move(mtp);
        } else {
            basalt::log::warn("basalt step35", "mtp sidecar unusable (%s); speculative decoding off", err.c_str());
            spec_len_ = 0;
        }
    }
}

StepSession::~StepSession() {
    kv_free(kv_);
    if (draft_) {
        mtp_draft_free(*draft_);
        draft_.reset();
    }
    if (d_logits_) cudaFree(d_logits_);
    if (d_pick_) cudaFree(d_pick_);
    if (d_hist_) cudaFree(d_hist_);
    if (d_h_) cudaFree(d_h_);
    if (d_emb_) cudaFree(d_emb_);
    if (d_hout_) cudaFree(d_hout_);
    if (d_lg_) cudaFree(d_lg_);
    if (d_tid_) cudaFree(d_tid_);
}

bool StepSession::ensure_kv(std::string& err) {
    if (kv_.max_context > 0) return true;
    if (layer_devices_.size() != (size_t) model_.pack().geo.n_layers) {
        layer_devices_ = model_.layer_devices();
        if (layer_devices_.size() != (size_t) model_.pack().geo.n_layers)
            layer_devices_.assign((size_t) model_.pack().geo.n_layers, 0);
    }
    // Attention runs in row groups of at most kStep35MmvqCols, so the SWA ring only has to hold one group.
    if (!kv_alloc(model_.pack(), max_context_, kv_, err, &layer_devices_, std::min(chunk_rows(), kStep35MmvqCols)))
        return false;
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
    // The arena is small enough to be allocated lazily, as before, so the expert tier still sizes itself from all of
    // free VRAM. Reserving it up front is only needed if a step's scratch would not fit in what the tier leaves.
    if (chunk_rows() <= 8) return true;
    const size_t bytes = arena_bytes_for(chunk_rows(), model_.pack());
    std::vector<int> devices;
    for (int d : layer_devices_)
        if (std::find(devices.begin(), devices.end(), d) == devices.end()) devices.push_back(d);
    for (int d : devices)
        if (!workspace_.reserve(d, bytes, err)) return false;
    return true;
}

model::Result StepSession::prepare() {
    std::string err;
    // Draft weights are resident on the main card (3.45 GiB): load before the tier sizes itself, so it reserves
    // them by coming first (the tier then has ~480 fewer slots — the speculative tradeoff).
    if (draft_sidecar_ && spec_len_ > 0 && !ensure_draft(err)) {
        basalt::log::warn("basalt step35", "draft load failed (%s); speculative decoding off", err.c_str());
        spec_len_ = 0;
    }
    if (!ensure_kv(err) || !ensure_experts(err) || !ensure_scratch(err) || !ensure_tier(err))
        return {model::Status::Error, "step35: " + err};
    return {};
}

model::Result StepSession::run_tokens(const int32_t* tokens, int n, int64_t pos, bool want_logits, const DeviceSample* sample,
                                 std::vector<float>* hidden) {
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
                              model_.tier(), &layer_devices_, &tiers, &workspace_, want_logits, sample, model_.cpu_pool(),
                              hidden))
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
    last_greedy_ = greedy;
    last_wpos_ = r.pos;
    // Speculative verify window (greedy): the window's drafts are OURS (drawn_drafts). The forward over all rows
    // gives per-row picks; the accepted prefix is the longest draft run matching picks, the bonus is the next pick.
    // KV needs no trim: rejected rows' cells are overwritten by the next forward at the same positions.
    const bool verify = draft_sidecar_ && spec_len_ > 0 && greedy && r.drawn_drafts && r.n_tokens >= 2 &&
                        !bias_on_;
    std::vector<float> hidden;
    const bool want_hidden = draft_sidecar_ && spec_len_ > 0;
    if (verify) {
        hidden.assign((size_t) r.n_tokens * model_.pack().geo.n_embd, 0.0f);
    } else if (want_hidden && r.n_tokens == 1) {
        hidden.assign((size_t) model_.pack().geo.n_embd, 0.0f);
    }
    if (r.n_tokens == 1 && r.next_token && !greedy && !bias_on_ && !r.logits && !r.row_tokens) {
        core::OnDevice head(0);
        int hist_n = 0;
        auto res = prepare_sampler(r, hist_n);
        if (!res.ok()) return res;
        const DeviceSample sample{static_cast<float*>(d_logits_), d_pick_, r.next_token, *r.sampling,
                                  hist_n ? d_hist_ : nullptr, hist_n};
        return run_tokens(r.tokens, r.n_tokens, r.pos, true, &sample);
    }
    model::Result res = run_tokens(r.tokens, r.n_tokens, r.pos, true, nullptr, hidden.empty() ? nullptr : &hidden);
    if (!res.ok()) return res;
    const int64_t vocab = model_.pack().geo.n_vocab;
    if (verify) {
        // Picks per row, then the longest accepted prefix: draft at row L+1 matching row L's pick.
        int L = 0;
        std::vector<int32_t> picks((size_t) r.n_tokens, -1);
        for (int t = 0; t < r.n_tokens; ++t) {
            const float* row = logits_.data() + (size_t) t * vocab;
            picks[(size_t) t] = (int32_t) (std::max_element(row, row + vocab) - row);
        }
        while (L < r.n_tokens - 1 && r.tokens[L + 1] == picks[(size_t) L]) ++L;
        for (int t = 0; t < L; ++t) r.row_tokens[t] = r.tokens[t + 1];
        r.row_tokens[L] = picks[(size_t) L];
        if (r.tree_accepted) *r.tree_accepted = L;
        pos_ = r.pos + L + 1;
        const int D = model_.pack().geo.n_embd;
        last_hidden_.assign(hidden.begin() + (size_t) L * D, hidden.begin() + (size_t) (L + 1) * D);
        return {};
    }
    if (want_hidden && !hidden.empty() && r.n_tokens == 1)
        last_hidden_ = hidden;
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

int StepSession::max_window() const { return draft_sidecar_ && spec_len_ > 0 ? 1 + spec_len_ : 1; }

bool StepSession::copy_drafts() const { return max_window() > 1; }

void StepSession::set_draft_launch_hook(const std::function<void()>* hook) { draft_hook_ = hook; }

bool StepSession::ensure_draft(std::string& err) {
    if (draft_) return true;
    if (!draft_sidecar_ || spec_len_ <= 0) {
        err = "step35: speculative decoding is off";
        return false;
    }
    core::OnDevice here(0);
    draft_ = std::make_unique<MtpDraft>();
    const int D = model_.pack().geo.n_embd, V = model_.pack().geo.n_vocab;
    if (!mtp_draft_load(path_, draft_mtp_, model_.pack().geo, 0, *draft_, err)) {
        draft_.reset();
        cudaGetLastError();  // clear the sticky load failure so later kernels do not trip on it
        return false;
    }
    auto alloc = [&](void** p, size_t bytes) {
        *p = nullptr;
        cudaMalloc(p, bytes);
        return *p != nullptr;
    };
    if (!alloc(&d_h_, (size_t) D * 4) || !alloc(&d_emb_, (size_t) D * 4) || !alloc(&d_hout_, (size_t) D * 4) ||
        !alloc(&d_lg_, (size_t) V * 4) || !alloc((void**) &d_tid_, 4)) {
        cudaGetLastError();
        err = "step35: draft scratch out of memory";
        return false;
    }
    return true;
}

model::Result StepSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    // Greedy-only drafting: a sampled window's picks are draws, not argmax, and Step35's verify path is exact
    // only for greedy acceptance. Drafts after a sampled request would mislead the engine's prefix compare.
    if (!last_greedy_) return {model::Status::NotImplemented, "step35: no drafter after sampling"};
    if (!draft_sidecar_ || spec_len_ <= 0) return {model::Status::NotImplemented, "step35: no drafter"};
    std::string err;
    if (!ensure_draft(err)) {
        if (++draft_err_count_ == 1)
            basalt::log::warn("basalt step35", "drafter unavailable (%s); plain decode", err.c_str());
        return {model::Status::NotImplemented, "step35: drafter unavailable"};
    }
    if (last_hidden_.empty()) return {model::Status::NotImplemented, "step35: no hidden state for drafting"};
    const int D = model_.pack().geo.n_embd;
    core::OnDevice here(0);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    draft_toks_.clear();
    draft_conf_.clear();
    const int count = std::min({n, spec_len_, draft_->n_predict});
    // Chain: block k takes (previous hidden, embedding of the token feeding it) and predicts the next token.
    if (cudaMemcpyAsync(d_h_, last_hidden_.data(), (size_t) D * 4, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_tid_, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        cudaStreamDestroy(st);
        return {model::Status::Error, "step35: draft upload"};
    }
    const uint32_t emb_type = draft_mtp_.token_embd.type;
    std::vector<float> lg((size_t) model_.pack().geo.n_vocab);
    for (int k = 0; k < count; ++k) {
        basalt::kernels::iq_embed_rows((int) emb_type, draft_->emb_dev,
                                       basalt::kernels::iq_row_bytes((int) emb_type, D), d_tid_, 1, D,
                                       (float*) d_emb_, st);
        if (!mtp_draft_step(*draft_, k, (const float*) d_h_, (const float*) d_emb_, pos + 1 + k, (float*) d_hout_,
                            (float*) d_lg_, st, err)) {
            cudaStreamDestroy(st);
            return {model::Status::Error, "step35: " + err};
        }
        if (cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(lg.data(), d_lg_, lg.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpyAsync(d_h_, d_hout_, (size_t) D * 4, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            cudaStreamDestroy(st);
            return {model::Status::Error, "step35: draft readback"};
        }
        const auto best = std::max_element(lg.begin(), lg.end());
        const float m = *best;
        double sum = 0.0;
        for (float v : lg) sum += std::exp((double) (v - m));
        draft_toks_.push_back((int32_t) (best - lg.begin()));
        draft_conf_.push_back((float) (1.0 / sum));
        if (cudaMemcpyAsync(d_tid_, &draft_toks_.back(), sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            cudaStreamDestroy(st);
            return {model::Status::Error, "step35: draft token upload"};
        }
    }
    cudaStreamSynchronize(st);
    cudaStreamDestroy(st);
    if (draft_hook_ && *draft_hook_) (*draft_hook_)();
    return {};
}

model::Result StepSession::draft_end(int32_t* tokens, float* conf, int max_n, int& n_out,
                                     const std::function<bool(const float*, int, int)>& need) {
    (void) need;
    n_out = std::min<int>({(int) draft_toks_.size(), max_n, spec_len_});
    for (int i = 0; i < n_out; ++i) {
        tokens[i] = draft_toks_[(size_t) i];
        if (conf) conf[i] = draft_conf_[(size_t) i];
    }
    return {};
}

model::Result StepSession::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    for (int i = 0; i < n; ++i) {
        if (const StepSession* s = dynamic_cast<const StepSession*>(sessions[i]))
            const_cast<StepSession*>(s)->pos_ = const_cast<StepSession*>(s)->last_wpos_ + kept[i];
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
    if (logits_on_device_) {
        // The device sampler stages exactly one row (the sampled step's logits).
        if (row != 0) return {model::Status::Error, "step35: logits row out of range"};
        core::OnDevice head(0);
        const size_t bytes = (size_t) model_.pack().geo.n_vocab * sizeof(float);
        if (cudaMemcpy(out, d_logits_, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "step35: logits readback"};
        return {};
    }
    if (row < 0 || row >= logits_rows_) return {model::Status::Error, "step35: logits row out of range"};
    const int64_t vocab = model_.pack().geo.n_vocab;
    std::memcpy(out, logits_.data() + (size_t) row * vocab, (size_t) vocab * sizeof(float));
    return {};
}

}  // namespace basalt::models::step35