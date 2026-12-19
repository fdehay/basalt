// src/models/step35/session.cpp - the Step-3.7-Flash session: KV caches and the forward, one window at a time.
#include "models/step35/session.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/conversation_buffer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "models/step35/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <set>

namespace basalt::models::step35 {
namespace {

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
    const int64_t S = 512;  // MoE + attention compute are token-sliced at 512 rows inside the forward (see forward.cpp)
    // Attention transient is slice-sized (C3); only the no-KV bench path keeps full-T kc/vc buffers.
    const size_t attn = (size_t) (S * (3 * qdim + 2 * kvdim + D + 96) * 4) +
                        (size_t) (S * (qdim / 32) * 36);
    size_t moe = f(288) + 2 * f(FF) + q8(FF) + 2 * f(D) + f(FF) + (size_t) (S * K * D * 4) +
                 (size_t) (S * K * FF * 4 * 2) + q8(FF);  // slice-sized grouped y_entries + acc/probs scratch
    const size_t dense = 3 * f(kStep35DenseFf) + q8(kStep35DenseFf) + f(D);
    size_t peak = 2 * f(D) + q8(D) + attn + std::max(moe, dense);  // hidden, normalized and quantized rows
    size_t bytes = peak + peak / 7;   // ~15% headroom
    return std::max(bytes, size_t(320) << 20);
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
    for (auto& [device, st] : card_streams_) {
        if (!st) continue;
        core::OnDevice here(device);
        cudaStreamSynchronize((cudaStream_t) st);
        cudaStreamDestroy((cudaStream_t) st);
    }
}

bool StepSession::ensure_kv(std::string& err) {
    if (kv_.max_context > 0) return true;
    if (layer_devices_.size() != (size_t) model_.pack().geo.n_layers) {
        layer_devices_ = model_.layer_devices();
        if (layer_devices_.size() != (size_t) model_.pack().geo.n_layers)
            layer_devices_.assign((size_t) model_.pack().geo.n_layers, 0);
    }
    std::map<int, uint64_t> keep;
    for (int d : layer_devices_) keep[d] = model_.kv_keep_free(d);
    // Attention runs in row groups of at most kStep35MmvqCols, so the SWA ring only has to hold one group.
    if (!kv_alloc(model_.pack(), max_context_, kv_, err, &layer_devices_, std::min(model_.chunk_rows(), kStep35MmvqCols),
                  kStep35KvBasePositions, &keep)) {
        // A shared expert tier may have been sized to leave only the configured reserve, which is smaller than
        // kv_keep_free()'s reserve plus the minimum tier arena. Reclaim that arena and retry the initial allocation;
        // the normal prepare/run path will rebuild the tier with the memory left after this KV cache is in place.
        bool released = false;
        for (int d : std::set<int>(layer_devices_.begin(), layer_devices_.end())) {
            if (!model_.tier_for_device(d)) continue;
            if (!model_.release_tier(d, err)) return false;
            kv_tier_released_ = true;
            released = true;
        }
        if (!released) return false;
        if (!kv_alloc(model_.pack(), max_context_, kv_, err, &layer_devices_,
                      std::min(model_.chunk_rows(), kStep35MmvqCols), kStep35KvBasePositions, &keep))
            return false;
    }
    recount_kv_bytes();
    return true;
}

void StepSession::recount_kv_bytes() {
    const Pack& p = model_.pack();
    int64_t bytes = 0;
    for (int l = 0; l < p.geo.n_layers; ++l) {
        const size_t row = (size_t) p.geo.n_head_kv[(size_t) l] * 128 * sizeof(uint16_t);
        if (p.geo.is_swa[(size_t) l]) {
            bytes += 2 * (int64_t) kv_.cap * row;
        } else if (l < (int) kv_.elastic_k.size() && kv_.elastic_k[(size_t) l]) {
            bytes += (int64_t) (kv_.elastic_k[(size_t) l]->backed() + kv_.elastic_v[(size_t) l]->backed());
        } else {
            bytes += 2 * (int64_t) kv_.max_context * row;
        }
    }
    kv_bytes_ = bytes;
}

bool StepSession::ensure_kv_positions(int64_t positions, std::string& err) {
    kv_grow_failed_ = false;
    if (positions < 0 || positions > max_context_) {
        err = "step35: the context is full";
        return false;
    }
    if (!ensure_kv(err)) return false;
    if (positions <= kv_.backed_positions) return true;
    if (!kv_.elastic) {
        err = "step35: the full KV allocation is not elastic";
        return false;
    }
    const int64_t target = std::min<int64_t>(max_context_,
        (positions + kStep35KvGrowPositions - 1) / kStep35KvGrowPositions * kStep35KvGrowPositions);
    if (target <= kv_.backed_positions) return true;

    // The custom tier is a fixed arena. Release it before mapping so the new extents can use its slots; the normal
    // prepare/run path recreates it afterwards with whatever room remains.
    for (int d : std::set<int>(layer_devices_.begin(), layer_devices_.end())) {
        if (!model_.tier_for_device(d)) continue;
        if (!model_.release_tier(d, err)) return false;
        kv_tier_released_ = true;
    }

    const int n = model_.pack().geo.n_layers;
    std::vector<uint64_t> old_k((size_t) n, 0), old_v((size_t) n, 0);
    for (int l = 0; l < n; ++l) {
        if (model_.pack().geo.is_swa[(size_t) l] || !kv_.elastic_k[(size_t) l]) continue;
        old_k[(size_t) l] = kv_.elastic_k[(size_t) l]->backed();
        old_v[(size_t) l] = kv_.elastic_v[(size_t) l]->backed();
    }
    const int64_t old_positions = kv_.backed_positions;
    bool ok = true, refused = false;
    for (int l = 0; l < n && ok; ++l) {
        if (model_.pack().geo.is_swa[(size_t) l] || !kv_.elastic_k[(size_t) l]) continue;
        core::OnDevice here(kv_.device[(size_t) l]);
        const size_t row = (size_t) model_.pack().geo.n_head_kv[(size_t) l] * 128 * sizeof(uint16_t);
        const uint64_t want = (uint64_t) target * row;
        const uint64_t keep = model_.kv_keep_free(kv_.device[(size_t) l]);
        ok = kv_.elastic_k[(size_t) l]->ensure(want, keep, err) && kv_.elastic_v[(size_t) l]->ensure(want, keep, err);
        if (!ok)
            refused = kv_.elastic_k[(size_t) l]->out_of_memory() || kv_.elastic_v[(size_t) l]->out_of_memory() ||
                      err.find("VRAM reserve") != std::string::npos || err.find("out of device memory") != std::string::npos;
    }
    if (!ok) {
        // A grow is transactional from the session's point of view: unmap any extents added before the failure.
        for (int l = 0; l < n; ++l) {
            if (model_.pack().geo.is_swa[(size_t) l] || !kv_.elastic_k[(size_t) l]) continue;
            core::OnDevice here(kv_.device[(size_t) l]);
            kv_.elastic_k[(size_t) l]->trim(old_k[(size_t) l]);
            kv_.elastic_v[(size_t) l]->trim(old_v[(size_t) l]);
        }
        kv_.backed_positions = old_positions;
        recount_kv_bytes();
        kv_grow_failed_ = refused;
        return false;
    }
    kv_.backed_positions = target;
    recount_kv_bytes();
    return true;
}

bool StepSession::trim_kv_to(int64_t positions) {
    if (!kv_.elastic || positions >= kv_.backed_positions) return true;
    positions = std::max<int64_t>(positions, 0);
    const int n = model_.pack().geo.n_layers;
    for (int l = 0; l < n; ++l) {
        if (model_.pack().geo.is_swa[(size_t) l] || !kv_.elastic_k[(size_t) l]) continue;
        core::OnDevice here(kv_.device[(size_t) l]);
        const size_t row = (size_t) model_.pack().geo.n_head_kv[(size_t) l] * 128 * sizeof(uint16_t);
        const uint64_t want = (uint64_t) positions * row;
        kv_.elastic_k[(size_t) l]->trim(want);
        kv_.elastic_v[(size_t) l]->trim(want);
    }
    // trim() releases whole extents and may leave physical backing beyond `positions`. That is safe: the logical
    // position remains the requested one, and a later ensure() reuses any already-backed extent instead of mapping it
    // twice. Keeping the logical value also makes base/above-base reporting independent of allocation granularity.
    kv_.backed_positions = positions;
    recount_kv_bytes();
    return true;
}

model::Result StepSession::kv_back(int64_t positions) {
    if (positions < 0) return {model::Status::Refused, "step35: negative KV position"};
    positions = std::min<int64_t>(positions, max_context_);
    std::string err;
    if (!ensure_kv_positions(positions, err))
        return {kv_grow_failed_ ? model::Status::Refused : model::Status::Error, "step35: " + err};
    return {};
}

void StepSession::kv_trim(int64_t positions) {
    (void) trim_kv_to(positions);
}

int64_t StepSession::trim_kv(int64_t keep) {
    if (!kv_.elastic) return 0;
    const int64_t old = kv_.backed_positions;
    int64_t target = std::max<int64_t>(keep, kv_.base_positions);
    if (target > kv_.base_positions)
        target = std::min<int64_t>(max_context_,
            (target + kStep35KvGrowPositions - 1) / kStep35KvGrowPositions * kStep35KvGrowPositions);
    target = std::min(target, old);
    if (!trim_kv_to(target)) return 0;
    const int64_t freed = old - kv_.backed_positions;
    if (kv_tier_released_) {
        std::string tier_err;
        if (!ensure_tier(tier_err))
            basalt::log::warn("basalt step35", "could not restore the expert tier after KV trim: %s", tier_err.c_str());
    }
    return freed;
}

bool StepSession::kv_above_base() const {
    return kv_.elastic && kv_.backed_positions > kv_.base_positions;
}

bool StepSession::kv_card_room(int device, uint64_t& spare, uint64_t& backed, uint64_t& per_position) const {
    spare = backed = per_position = 0;
    const auto* tier = model_.tier_for_device(device);
    if (!tier) return false;
    core::OnDevice here(device);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    uint64_t max_blob = 0;
    for (const auto& layer : model_.pack().experts) max_blob = std::max<uint64_t>(max_blob, layer.blob_bytes);
    const uint64_t keep = model_.kv_keep_free(device);
    const uint64_t available = (uint64_t) free_b + (uint64_t) tier->slots() * max_blob;
    spare = available > keep ? available - keep : 0;
    const auto& g = model_.pack().geo;
    for (int l = 0; l < g.n_layers; ++l) {
        if (g.is_swa[(size_t) l] || kv_.device[(size_t) l] != device) continue;
        const size_t row = (size_t) g.n_head_kv[(size_t) l] * 128 * sizeof(uint16_t);
        per_position += 2 * row;
        if (l < (int) kv_.elastic_k.size() && kv_.elastic_k[(size_t) l]) {
            backed += kv_.elastic_k[(size_t) l]->backed() + kv_.elastic_v[(size_t) l]->backed();
        } else {
            backed += 2 * (uint64_t) kv_.max_context * row;
        }
    }
    return true;
}

int64_t StepSession::kv_ceiling() {
    if (!kv_.elastic) return -1;
    int64_t result = max_context_;
    bool any = false;
    for (int d : std::set<int>(layer_devices_.begin(), layer_devices_.end())) {
        uint64_t spare = 0, backed = 0, per_position = 0;
        if (!kv_card_room(d, spare, backed, per_position)) return -1;
        if (per_position == 0) continue;
        any = true;
        const uint64_t total = backed + spare;
        const int64_t fit = (int64_t) std::min<uint64_t>(total / per_position, (uint64_t) max_context_);
        result = std::min(result, fit);
    }
    return any ? result : -1;
}

uint64_t StepSession::kv_room_wanted(int64_t positions) {
    if (!kv_.elastic || positions <= kv_.backed_positions) return 0;
    positions = std::min<int64_t>(positions, max_context_);
    const int64_t target = std::min<int64_t>(max_context_,
        (positions + kStep35KvGrowPositions - 1) / kStep35KvGrowPositions * kStep35KvGrowPositions);
    uint64_t wanted = 0;
    for (int d : std::set<int>(layer_devices_.begin(), layer_devices_.end())) {
        uint64_t spare = 0, backed = 0, per_position = 0;
        if (!kv_card_room(d, spare, backed, per_position) || per_position == 0) continue;
        const uint64_t target_bytes = (uint64_t) target * per_position;
        const uint64_t grow = target_bytes > backed ? target_bytes - backed : 0;
        if (grow > spare) wanted += grow - spare;
    }
    return wanted;
}

void StepSession::kv_room_take() {
    std::string err;
    if (!ensure_tier(err)) basalt::log::warn("basalt step35", "could not restore the expert tier: %s", err.c_str());
}

bool StepSession::ensure_experts(std::string& err) {
    return model_.ensure_experts(err);
}

bool StepSession::ensure_tier(std::string& err) {
    if (!model_.ensure_tier(err)) return false;
    kv_tier_released_ = false;
    return true;
}

int StepSession::prefill_cap(int rows) const {
    int hi = std::min(rows, model_.chunk_rows());
    if (!model_.auto_prefill()) return hi;
    size_t budget = SIZE_MAX;
    for (int d : std::set<int>(layer_devices_.begin(), layer_devices_.end())) {
        if (const auto* tier = model_.tier_for_device(d); tier && tier->slots() < model_.pack().geo.n_expert)
            hi = std::min(hi, 8);
        budget = std::min(budget, model_.scratch_budget(d, true) + workspace_.reserved(d));
    }
    int lo = 0;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (arena_bytes_for(mid, model_.pack()) <= budget) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

bool StepSession::ensure_scratch(int rows, std::string& err) {
    const size_t bytes = arena_bytes_for(rows, model_.pack());
    for (int d : std::set<int>(layer_devices_.begin(), layer_devices_.end())) {
        const size_t reserved = workspace_.reserved(d);
        if (bytes <= reserved) continue;
        if (model_.tier_for_device(d) && bytes - reserved > model_.scratch_budget(d, false)) {
            if (bytes - reserved > model_.scratch_budget(d, true)) {
                err = "step35 workspace: prefill chunk does not fit on device " + std::to_string(d);
                return false;
            }
            if (!model_.release_tier(d, err)) return false;
            kv_tier_released_ = true;
        }
        if (!workspace_.reserve(d, bytes, err)) return false;
    }
    return true;
}

model::Result StepSession::prepare() {
    std::string err;
    if (!ensure_kv(err) || !ensure_experts(err) || !ensure_scratch(8, err) || !ensure_tier(err))
        return {model::Status::Error, "step35: " + err};
    return {};
}

model::Result StepSession::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& count,
                                      model::ImageGrid& grid) {
    return model_.encode_image(data, bytes, rows, count, grid);
}

model::Result StepSession::prefill_embeddings(const float* rows, int count, int64_t pos, model::ImageGrid) {
    if (!rows || count <= 0 || pos != pos_) return {model::Status::Error, "step35: invalid image embedding span"};
    if (pos < 0 || count > max_context_ - pos) return {model::Status::Refused, "step35: the context is full"};
    const size_t width = (size_t) model_.pack().geo.n_embd;
    // The forward's boundary split also advances the token pointer, even when using supplied embeddings.
    std::string kv_err;
    if (!ensure_kv_positions(pos + count, kv_err))
        return {kv_grow_failed_ ? model::Status::Refused : model::Status::Error, "step35: " + kv_err};
    auto ready = prepare();
    if (!ready.ok()) return ready;
    const int chunk = prefill_cap(count);
    if (!chunk) return {model::Status::Refused, "step35: no VRAM for image prefill scratch"};
    const std::vector<int32_t> placeholders((size_t) std::min(count, chunk));
    for (int done = 0; done < count;) {
        const int n = std::min(count - done, chunk);
        const std::vector<float> block(rows + (size_t) done * width, rows + (size_t) (done + n) * width);
        const auto result = run_tokens(placeholders.data(), n, pos + done, false, nullptr, &block);
        if (!result.ok()) return result;
        done += n;
    }
    return {};
}

model::Result StepSession::run_tokens(const int32_t* tokens, int n, int64_t pos, bool want_logits,
                                     const DeviceSample* sample, const std::vector<float>* embeddings) {
    if (n < 1 || n > model_.chunk_rows())
        return {model::Status::Error, "step35: a step takes 1.." + std::to_string(model_.chunk_rows()) + " tokens"};
    if (pos < 0 || pos > max_context_ || n > max_context_ - pos)
        return {model::Status::Refused, "step35: the context is full"};
    const auto started = std::chrono::steady_clock::now();
    const auto elapsed_ms = [&] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    };
    {
        std::string err;
        if (!ensure_kv_positions(pos + n, err))
            return {kv_grow_failed_ ? model::Status::Refused : model::Status::Error, "step35: " + err};
        if (!ensure_experts(err) || !ensure_scratch(n, err) || !ensure_tier(err))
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
                              0, -1, embeddings))
                return {model::Status::Error, "step35: " + err};
        }
        logits_ = std::move(logits);
        logits_rows_ = want_logits && model_.pack().geo.n_vocab > 0
                            ? (sample ? 1 : (int) (logits_.size() / (size_t) model_.pack().geo.n_vocab))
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
    if (r.pos < 0 || r.pos > max_context_ || r.n_tokens > max_context_ - r.pos)
        return {model::Status::Refused, "step35: the context is full"};
    // A new conversation starts at position 0 in the same session: the KV cells are overwritten as it reads, so only the
    // logical position needs rewinding.
    if (r.pos == 0 && pos_ != 0) {
        pos_ = 0;
        logits_rows_ = 0;
    }
    if (r.pos != pos_) return {model::Status::Error, "step35: prefill out of order"};
    std::string kv_err;
    if (!ensure_kv_positions(r.pos + r.n_tokens, kv_err))
        return {kv_grow_failed_ ? model::Status::Refused : model::Status::Error, "step35: " + kv_err};
    auto ready = prepare();
    if (!ready.ok()) return ready;
    const int cap = prefill_cap(r.n_tokens);
    if (!cap) return {model::Status::Refused, "step35: no VRAM for prefill scratch"};
    if (auto res = prefill_pipelined(r, cap); res) return *res;
    int done = 0;
    while (done < r.n_tokens) {
        const int n = std::min(cap, r.n_tokens - done);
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

std::optional<model::Result> StepSession::prefill_pipelined(const model::PrefillRequest& r, int cap) {
    const int min_overlap_rows = 768;
    // Tiny caps cannot amortize the extra transfer and scheduling work of the pipeline.
    if (cap < min_overlap_rows || r.n_tokens < 2 * min_overlap_rows) return std::nullopt;
    // Applicability: exactly two cards with one contiguous layer boundary (the standard 2-card split),
    // at least two chunks (nothing to overlap with one), and no single-row chunk (CPU-pool dispatch from
    // two threads is unproven). Anything else falls through to the synchronous loop.
    const int n_layers = model_.pack().geo.n_layers;
    std::vector<int> devices;
    for (int d : layer_devices_)
        if (std::find(devices.begin(), devices.end(), d) == devices.end()) devices.push_back(d);
    if (devices.size() != 2) return std::nullopt;
    const int d0 = layer_devices_[0], d1 = layer_devices_[(size_t) n_layers - 1];
    int splitL = -1;
    for (int l = 0; l < n_layers; ++l) {
        const int d = layer_devices_[(size_t) l];
        if (d != d0) {
            splitL = l;
            break;
        }
    }
    if (splitL <= 0 || d1 == d0) return std::nullopt;
    for (int l = splitL; l < n_layers; ++l)
        if (layer_devices_[(size_t) l] != d1) return std::nullopt;
    // Balance the pipeline stages' input chunks instead of leaving a tiny final chunk. For a request
    // that fits in one configured step, split it only when both chunks have enough work to overlap.
    int count = 1 + (r.n_tokens - 1) / cap;
    count = std::max(count, 2);
    struct Chunk {
        int done, n;
    };
    std::vector<Chunk> chunks;
    int done = 0;
    for (int remaining = count; remaining > 0; --remaining) {
        const int n = 1 + (r.n_tokens - done - 1) / remaining;
        if (n <= 1) return std::nullopt;
        chunks.push_back({done, n});
        done += n;
    }
    std::string err;
    if (!ensure_scratch(chunks.front().n, err) || !ensure_tier(err))
        return model::Result{model::Status::Error, "step35: " + err};
    workspace_.transfer_to(d1, pipe_ws_b_);
    // Stage-filtered tier tables: only the stage's layers, so begin_token/begin_layer state never crosses threads.
    const auto stage_tiers = [&](int lo, int hi) {
        std::vector<Step35ExpertTier*> t((size_t) n_layers, nullptr);
        for (int l = lo; l < hi; ++l)
            if (model_.pack().geo.is_moe(l)) t[(size_t) l] = model_.tier_for_device(layer_devices_[(size_t) l]);
        return t;
    };
    const auto tiers_a = stage_tiers(0, splitL), tiers_b = stage_tiers(splitL, n_layers);
    struct State {
        std::mutex m;
        std::condition_variable cv;
        std::vector<int> a_done;   // 0 pending, 1 ok, -1 error
        std::vector<float> hidden; // stage A outputs (concatenated per chunk below)
        std::vector<std::vector<float>> hiddens;
        std::vector<std::string> errs;
        std::vector<float> logits;
        bool stop = false;
    };
    auto state = std::make_shared<State>();
    state->a_done.assign(chunks.size(), 0);
    state->hiddens.resize(chunks.size());
    state->errs.assign(chunks.size(), "");
    const int nc = (int) chunks.size();
    const bool last_want = true;  // prefill_chunk semantics: logits for the final chunk only (matches run_tokens)
    std::thread thread_a([&, state] {
        for (int i = 0; i < nc; ++i) {
            {
                std::lock_guard<std::mutex> lk(state->m);
                if (state->stop) return;
            }
            std::vector<float> dummy;
            std::string err;
            // Stage A reuses workspace_: run_forward resets it per call, but only A's swaps land on card d0
            // (KV-only path syncs before return, so the next stage call starts clean in stream order).
            if (!forward_step(model_.pack(), model_.dense(), kv_, model_.experts().data(),
                              r.tokens + chunks[(size_t) i].done, chunks[(size_t) i].n,
                              r.pos + chunks[(size_t) i].done, dummy, err, model_.tier(), &layer_devices_,
                              &tiers_a, &workspace_, /*want_logits=*/false, nullptr, model_.cpu_pool(), 0, splitL,
                              nullptr, &state->hiddens[(size_t) i])) {
                std::lock_guard<std::mutex> lk(state->m);
                state->errs[(size_t) i] = err;
                state->a_done[(size_t) i] = -1;
                state->stop = true;
                state->cv.notify_all();
                return;
            }
            {
                std::lock_guard<std::mutex> lk(state->m);
                state->a_done[(size_t) i] = 1;
            }
            state->cv.notify_all();
        }
    });
    std::thread thread_b([&, state] {
        for (int i = 0; i < nc; ++i) {
            {
                std::unique_lock<std::mutex> lk(state->m);
                state->cv.wait(lk, [&] { return state->stop || state->a_done[(size_t) i] != 0; });
                if (state->stop) return;
            }
            // The final head runs on card d0. Stage A has finished that card before publishing the last chunk.
            if (i == nc - 1) workspace_.transfer_to(d0, pipe_ws_b_);
            std::string err;
            if (!forward_step(model_.pack(), model_.dense(), kv_, model_.experts().data(),
                              r.tokens + chunks[(size_t) i].done, chunks[(size_t) i].n,
                              r.pos + chunks[(size_t) i].done, state->logits, err, model_.tier(),
                              &layer_devices_, &tiers_b, &pipe_ws_b_, /*want_logits=*/(i == nc - 1) && last_want, nullptr,
                              model_.cpu_pool(), splitL, n_layers, &state->hiddens[(size_t) i], nullptr)) {
                std::lock_guard<std::mutex> lk(state->m);
                state->errs[(size_t) i] = err;
                state->stop = true;
                return;
            }
            // Engine progress callbacks from the worker thread (bench/serve callbacks are counters and flags).
            if (r.progress) {
                int done = 0;
                for (int j = 0; j <= i; ++j) done += chunks[(size_t) j].n;
                r.progress(done);
            }
            if (r.stop && r.stop()) {
                std::lock_guard<std::mutex> lk(state->m);
                state->stop = true;
                state->errs[(size_t) i] = "step35: prefill stopped";
                state->cv.notify_all();
                return;
            }
        }
    });
    thread_a.join();
    thread_b.join();
    pipe_ws_b_.transfer_to(d0, workspace_);
    pipe_ws_b_.transfer_to(d1, workspace_);
    for (int i = 0; i < nc; ++i)
        if (!state->errs[(size_t) i].empty())
            return model::Result{model::Status::Error, "step35: " + state->errs[(size_t) i]};
    logits_ = std::move(state->logits);
    logits_rows_ = logits_.size() / (size_t) model_.pack().geo.n_vocab;
    logits_on_device_ = false;
    pos_ = r.pos + r.n_tokens;
    basalt::log::info("basalt step35", "prefill pipelined: %d rows in %d chunks on 2 cards (largest %d rows)",
                      r.n_tokens, nc, chunks.front().n);
    return model::Result{};
}

namespace {

// Device buffer of one KV layer, in logical order: rows [0, rows] of the buffer (caller asserts rows valid), copied
// to host in <= 2 contiguous runs (SWA rings store pos at slot pos % cap).
bool copy_cells_out(void* dev, core::ConversationBuffer& host, size_t cell_bytes, int64_t rows, bool swa, int64_t cap,
                    cudaStream_t st, std::string& err) {
    const size_t bytes = (size_t) rows * cell_bytes;
    host.resize(bytes);
    const auto runs = swa ? std::vector<std::pair<int64_t, int64_t>>{
                             {(rows > 0 ? ((rows - 1) % cap) + 1 : 0), rows}}  // last contiguous logical window edge
                        : std::vector<std::pair<int64_t, int64_t>>{{0, rows}};
    // Walk logical order in device-ring runs: from position max(0, rows - cap) to rows, slots are contiguous.
    int64_t begin = swa && rows > cap ? rows - cap : 0;
    for (int64_t pos = begin; pos < rows;) {
        const int64_t slot = swa ? (pos % cap) : pos;
        const int64_t run = swa ? std::min(rows, pos + (cap - slot)) - pos : rows - pos;
        if (run <= 0) break;
        const uint8_t* src = (const uint8_t*) dev + (size_t) slot * cell_bytes;
        const size_t off = (size_t) (pos - begin) * cell_bytes;
        if (!host.visit(off, (size_t) run * cell_bytes, [&](uint8_t* p, size_t n, size_t at) {
                (void) at;
                return cudaMemcpyAsync(p, src, n, cudaMemcpyDeviceToHost, st) == cudaSuccess;
            })) {
            err = "step35: saving cells";
            return false;
        }
        pos += run;
    }
    // caller-visible rows count is `rows` logical cells at positions [rows - stored, rows): we copied the trailing
    // window. For the ring case the earliest logical rows are genuinely gone downstream of may_save guards.
    (void) runs;
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        err = "step35: cells sync";
        return false;
    }
    return true;
}

bool copy_cells_in(void* dev, const core::ConversationBuffer& host, size_t cell_bytes, int64_t rows, bool swa,
                   int64_t cap, cudaStream_t st, std::string& err) {
    // Host rows are the logical rows [0, rows] as save_cells wrote (ring window aligned at the end).
    int64_t begin = swa && rows > cap ? rows - cap : 0;
    for (int64_t pos = begin; pos < rows;) {
        const int64_t slot = swa ? (pos % cap) : pos;
        const int64_t run = swa ? std::min(rows, pos + (cap - slot)) - pos : rows - pos;
        if (run <= 0) break;
        const size_t off = (size_t) (pos - begin) * cell_bytes;
        uint8_t* dst = (uint8_t*) dev + (size_t) slot * cell_bytes;
        const size_t bytes = (size_t) run * cell_bytes;
        if (!host.visit(off, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                (void) at;
                return cudaMemcpyAsync(dst, p, n, cudaMemcpyHostToDevice, st) == cudaSuccess;
            })) {
            err = "step35: restoring cells";
            return false;
        }
        pos += run;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        err = "step35: cells sync";
        return false;
    }
    return true;
}
}  // namespace

model::Result StepSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (kv_.k.empty() || (int64_t) kv_.k.size() != model_.pack().geo.n_layers)
        return {model::Status::Error, "step35: save before KV allocation"};
    if (positions < 0 || positions > max_context_ || positions > pos_)
        return {model::Status::Error, "step35: cells past the session position"};
    std::string kv_err;
    if (!ensure_kv_positions(positions, kv_err))
        return {kv_grow_failed_ ? model::Status::Refused : model::Status::Error, "step35: " + kv_err};
    const std::string err_ref;
    for (int l = 0; l < model_.pack().geo.n_layers; ++l) {
        if (!kv_.k[(size_t) l]) continue;
        const int64_t rows = layer_cells(l, positions);
        if (rows <= 0) continue;
        core::ConversationKv e;
        e.format = 1;  // our fp16 cell store; restore checks it back
        e.cells = rows;
        e.heads = model_.pack().geo.n_head_kv[(size_t) l];
        e.head_dim = model_.pack().geo.head_dim;
        e.page_size = 1;
        e.pooled_rows = 0;
        e.idx_dim = 0;
        const bool swa = model_.pack().geo.is_swa[(size_t) l];
        const size_t cb = layer_cell_bytes(l);
        const int64_t cap = swa ? kv_.cap : 0;
        const int d = kv_.device.empty() ? 0 : kv_.device[(size_t) l];
        std::string err;
        {
            core::OnDevice here(d);
            if (!copy_cells_out(kv_.k[(size_t) l], e.k, cb, rows, swa, cap,
                                (cudaStream_t) card_stream(d), err) ||
                !copy_cells_out(kv_.v[(size_t) l], e.v, cb, rows, swa, cap,
                                (cudaStream_t) card_stream(d), err))
                return {model::Status::Error, err.empty() ? err_ref : err};
        }
        kv.push_back(std::move(e));
    }
    return {};
}

model::Result StepSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > max_context_)
        return {model::Status::Error, "step35: invalid cell count"};
    std::string err;
    if (!ensure_kv_positions(positions, err))
        return {kv_grow_failed_ ? model::Status::Refused : model::Status::Error, "step35: " + err};
    if (kv_.k.empty() || (int64_t) kv_.k.size() != model_.pack().geo.n_layers)
        return {model::Status::Error, "step35: restore before KV allocation"};
    size_t idx = 0;
    for (int l = 0; l < model_.pack().geo.n_layers; ++l) {
        if (!kv_.k[(size_t) l]) continue;
        const int64_t rows = layer_cells(l, positions);
        if (rows <= 0) continue;
        if (idx >= kv.size()) return {model::Status::Error, "step35: checkpoint carries too few caches"};
        const auto& e = kv[idx++];
        if (e.format != 1 || e.head_dim != model_.pack().geo.head_dim)
            return {model::Status::Error, "step35: a parked conversation has other caches"};
        if ((int64_t) (e.k.size() / std::max<size_t>(layer_cell_bytes(l), 1)) != rows)
            return {model::Status::Error, "step35: a parked conversation has other caches"};
        const bool swa = model_.pack().geo.is_swa[(size_t) l];
        const size_t cb = layer_cell_bytes(l);
        const int64_t cap = swa ? kv_.cap : 0;
        const int d = kv_.device.empty() ? 0 : kv_.device[(size_t) l];
        {
            core::OnDevice here(d);
            if (!copy_cells_in(kv_.k[(size_t) l], e.k, cb, rows, swa, cap,
                               (cudaStream_t) card_stream(d), err) ||
                !copy_cells_in(kv_.v[(size_t) l], e.v, cb, rows, swa, cap,
                               (cudaStream_t) card_stream(d), err))
                return {model::Status::Error, err};
        }
    }
    if (idx != kv.size()) return {model::Status::Error, "step35: checkpoint carries too many caches"};
    pos_ = positions;
    logits_rows_ = 0;
    return {};
}

void* StepSession::card_stream(int device) {
    auto it = card_streams_.find(device);
    if (it != card_streams_.end() && it->second) return it->second;
    core::OnDevice here(device);
    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess || !st) return nullptr;
    card_streams_[device] = st;
    return st;
}

size_t StepSession::running_bytes() const {
    size_t n = 0;
    for (int l = 0; l < model_.pack().geo.n_layers; ++l) {
        if (!kv_.k.empty() && kv_.k[(size_t) l]) {
            const int cells = model_.pack().geo.is_swa[(size_t) l] ? kv_.cap : kv_.max_context;
            n += layer_cell_bytes(l) * (size_t) cells * 2;
        }
    }
    return n;
}

model::Result StepSession::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (kv_.k.empty() || (int64_t) kv_.k.size() != model_.pack().geo.n_layers)
        return {model::Status::NotImplemented, "step35: KV not allocated yet"};
    if (pos < 0 || pos > max_context_) return {model::Status::Error, "step35: invalid checkpoint position"};
    if (save && pos > pos_) return {model::Status::Error, "step35: checkpoint past the session position"};
    std::string err;
    if (!ensure_kv_positions(pos, err))
        return {kv_grow_failed_ ? model::Status::Refused : model::Status::Error, "step35: " + err};
    // Whole KV cell buffers per layer, split by card exactly as the forward does. Only the positions needed by this
    // checkpoint are copied; full-attention extents are backed by ensure_kv_positions above.
    std::vector<core::DeviceRegion> main, peer;
    int d0 = -1, d1 = -1;
    for (int l = 0; l < model_.pack().geo.n_layers; ++l) {
        if (!kv_.k[(size_t) l]) continue;
        const int64_t cells = layer_cells(l, pos);
        const size_t row = layer_cell_bytes(l);
        core::DeviceRegion k{kv_.k[(size_t) l], (size_t) cells * row};
        core::DeviceRegion v{kv_.v[(size_t) l], (size_t) cells * row};
        const int d = kv_.device.empty() ? 0 : kv_.device[(size_t) l];
        if (d0 < 0) d0 = d;
        if (d != d0 && d1 < 0) d1 = d;
        if (d != d0 && d != d1) return {model::Status::Error, "step35: checkpoint spans more than two devices"};
        auto& regions = d == d0 ? main : peer;
        regions.push_back(k);
        regions.push_back(v);
    }
    s.regions = std::move(main);
    s.peer_regions = std::move(peer);
    s.peer_device = d1;
    s.stream = card_stream(d0 >= 0 ? d0 : 0);
    s.peer_stream = d1 >= 0 ? card_stream(d1) : nullptr;
    return {};
}

model::Result StepSession::running_restored(int64_t pos, const uint8_t* head) {
    (void) head;
    pos_ = pos;
    logits_rows_ = 0;
    return {};
}

size_t StepSession::cells_bytes(int64_t positions) const {
    if (positions < 0 || positions > max_context_) return 0;
    size_t n = 0;
    for (int l = 0; l < model_.pack().geo.n_layers; ++l) {
        const int64_t rows = layer_cells(l, positions);
        if (rows <= 0) continue;
        n += (size_t) rows * layer_cell_bytes(l) * 2;
        if (!model_.pack().geo.is_swa[(size_t) l] && positions > kv_.max_context) return 0;
    }
    return n;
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
