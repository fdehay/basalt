// src/models/step35/expert_tier.cpp - the Step-3.7-Flash expert tier: host RAM backing, a VRAM LRU cache.
#include "models/step35/expert_tier.hpp"

#include "basalt/core/tier_policy.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::models::step35 {

Step35ExpertTier::Step35ExpertTier(const Pack& pack, const std::vector<uint8_t>& host, int slots, std::string& err)
    : pack_(pack), host_(host) {
    if (const char* p = std::getenv("BASALT_STEP35_TIER_LFU")) lfu_ = std::atoi(p) != 0;
    // Promotion + pool admission are default-on (measured: cumulative 1.96x decode locally); env can opt out.
    promote_ = true;
    if (const char* p = std::getenv("BASALT_STEP35_PROMOTE")) promote_ = std::atoi(p) != 0;
    if (const char* p = std::getenv("BASALT_STEP35_TIER_FLOOR")) floor_ = std::max(0, std::atoi(p));
    cudaGetDevice(&device_);
    uint64_t blob = 0;
    for (const ExpertLayer& e : pack.experts) blob = std::max(blob, e.blob_bytes);
    if (slots < 64 || blob == 0) {
        err = "step35 tier: need at least 64 slots and a non-empty expert layout";
        return;
    }
    slots_.resize((size_t) slots);
    const size_t arena_bytes = (size_t) blob * (size_t) slots;
    if (cudaMalloc(&arena_, arena_bytes) != cudaSuccess) {
        err = "step35 tier: out of device memory for " + std::to_string(slots) + " expert slots";
        slots_.clear();
        return;
    }
    for (size_t i = 0; i < slots_.size(); ++i) slots_[i].ptr = arena_ + i * (size_t) blob;
    index_.assign((size_t) pack.geo.n_layers * (size_t) pack.geo.n_expert, -1);
    layer_hits_.assign((size_t) pack.geo.n_layers, 0);
    layer_misses_.assign((size_t) pack.geo.n_layers, 0);
    layer_cpu_misses_.assign((size_t) pack.geo.n_layers, 0);
    layer_slots_.assign((size_t) pack.geo.n_layers, 0);
    cpu_uses_.assign((size_t) pack.geo.n_layers * (size_t) pack.geo.n_expert, 0);
    last_miss_.assign((size_t) pack.geo.n_layers * (size_t) pack.geo.n_expert, 0);
    if (cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&sync_event_, cudaEventDisableTiming) != cudaSuccess) {
        err = "step35 tier: cannot create the copy stream";
        return;
    }
    slot_event_.resize(slots_.size(), nullptr);
    for (cudaEvent_t& event : slot_event_) {
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
            err = "step35 tier: cannot create a copy event";
            return;
        }
    }
    ok_ = true;
}

Step35ExpertTier::~Step35ExpertTier() {
    report_layers();
    for (cudaEvent_t event : slot_event_) {
        if (event) cudaEventDestroy(event);
    }
    if (sync_event_) cudaEventDestroy(sync_event_);
    if (copy_stream_) cudaStreamDestroy(copy_stream_);
    if (arena_) cudaFree(arena_);
}

void Step35ExpertTier::begin_token() {
    for (Slot& s : slots_) s.pinned = false;
    ++clock_;
    ++token_;
    if (promote_ && token_ % core::policy::kUseHalfLife == 0) {
        for (uint16_t& u : cpu_uses_) u >>= 1;
    }
    if (lfu_ && ++steps_ % 16 == 0) {
        for (Slot& s : slots_) s.uses >>= 1;
    }
}

void Step35ExpertTier::report_layers() const {
    if (layer_hits_.empty()) return;
    uint64_t hits = 0, misses = 0, cpu = 0;
    for (uint64_t v : layer_hits_) hits += v;
    for (uint64_t v : layer_misses_) misses += v;
    for (uint64_t v : layer_cpu_misses_) cpu += v;
    if (hits + misses + cpu == 0) return;
    std::vector<int> resident(layer_hits_.size(), 0);
    for (size_t l = 0; l < layer_hits_.size(); ++l)
        for (int e = 0; e < pack_.geo.n_expert; ++e)
            if (index_[l * (size_t) pack_.geo.n_expert + (size_t) e] >= 0) ++resident[l];
    for (size_t l = 0; l < layer_hits_.size(); ++l) {
        basalt::log::info("basalt step35",
                          "tier layer %zu: hits %llu misses %llu cpu_misses %llu resident %d/%d", l,
                          (unsigned long long) layer_hits_[l], (unsigned long long) layer_misses_[l],
                          (unsigned long long) layer_cpu_misses_[l], resident[l], pack_.geo.n_expert);
    }
}

void Step35ExpertTier::end_layer() {
    for (Slot& s : slots_) s.pinned = false;
}

bool Step35ExpertTier::begin_layer(int layer, const int32_t* ids, int k, const uint8_t** out, void* stream,
                                   std::string& err) {
    if (!ok_) {
        err = "step35 tier: not open";
        return false;
    }
    if (k < 0) {
        err = "step35 tier: a negative expert count";
        return false;
    }
    // A wide step lists the same expert once per token that selected it, so the slots only have to cover the
    // distinct ones: one layer holds at most n_expert of them however many rows the step has.
    {
        std::vector<char> seen((size_t) pack_.geo.n_expert, 0);
        int distinct = 0;
        for (int i = 0; i < k; ++i) {
            const int e = ids[i];
            if (e < 0 || e >= pack_.geo.n_expert) {
                err = "step35 tier: expert id out of range";
                return false;
            }
            if (!seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                ++distinct;
            }
        }
        if (distinct > (int) slots_.size()) {
            err = "step35 tier: a layer needs more experts than the tier has slots";
            return false;
        }
    }
    // The copy stream may recycle slots only after the compute stream has finished the previous layer's experts.
    if (cudaEventRecord(sync_event_, (cudaStream_t) stream) != cudaSuccess ||
        cudaStreamWaitEvent(copy_stream_, sync_event_, 0) != cudaSuccess) {
        err = "step35 tier: cannot order the copy stream";
        return false;
    }
    out_slot_.assign((size_t) k, -1);
    for (Slot& s : slots_) s.pinned = false;
    const ExpertLayer* el = nullptr;
    for (const ExpertLayer& e : pack_.experts) {
        if (e.layer == layer) {
            el = &e;
            break;
        }
    }
    if (!el) {
        err = "step35 tier: no layout for layer " + std::to_string(layer);
        return false;
    }
    // Protect every resident expert needed by this layer before admitting any misses.
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= pack_.geo.n_expert) {
            err = "step35 tier: expert id out of range";
            return false;
        }
        const size_t key = (size_t) layer * (size_t) pack_.geo.n_expert + (size_t) e;
        const int slot = index_[key];
        if (slot >= 0) slots_[(size_t) slot].pinned = true;
    }
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        const size_t key = (size_t) layer * (size_t) pack_.geo.n_expert + (size_t) e;
        int slot = index_[key];
        if (slot >= 0) {
            Slot& s = slots_[(size_t) slot];
            s.pinned = true;
            s.last = ++clock_;
            ++s.uses;
            ++stats_.hits;
            ++layer_hits_[(size_t) layer];
            out[i] = s.ptr;
            out_slot_[(size_t) i] = slot;
            continue;
        }
        const int victim = admit_miss(layer, e, el, err);
        if (victim < 0) return false;
        out[i] = slots_[(size_t) victim].ptr;
        out_slot_[(size_t) i] = victim;
    }
    return true;
}

int Step35ExpertTier::admit_miss(int layer, int e, const ExpertLayer* el, std::string& err) {
    const size_t key = (size_t) layer * (size_t) pack_.geo.n_expert + (size_t) e;
    int victim = -1;
    for (size_t j = 0; j < slots_.size(); ++j) {
        if (slots_[j].layer < 0) {
            victim = (int) j;
            break;
        }
    }
    if (victim < 0) {
        const auto colder = [&](size_t j, size_t v) {
            if (lfu_ && slots_[j].uses != slots_[v].uses) return slots_[j].uses < slots_[v].uses;
            return slots_[j].last < slots_[v].last;
        };
        // Floors first: prefer victims from layers holding more than their floor, so a layer keeps at least
        // `floor_` slots against a burst of admissions from other layers.
        if (floor_ > 0) {
            for (size_t j = 0; j < slots_.size(); ++j) {
                if (slots_[j].pinned || slots_[j].layer < 0 ||
                    layer_slots_[(size_t) slots_[j].layer] <= floor_)
                    continue;
                if (victim < 0 || colder(j, (size_t) victim)) victim = (int) j;
            }
        }
        if (victim < 0) {
            for (size_t j = 0; j < slots_.size(); ++j) {
                if (slots_[j].pinned) continue;
                if (victim < 0 || colder(j, (size_t) victim)) victim = (int) j;
            }
        }
    }
    if (victim < 0) {
        err = "step35 tier: no evictable slot for the layer's experts";
        return -1;
    }
    Slot& s = slots_[(size_t) victim];
    if (s.layer >= 0) {
        index_[(size_t) s.layer * (size_t) pack_.geo.n_expert + (size_t) s.expert] = -1;
        --layer_slots_[(size_t) s.layer];
    }
    const uint64_t off = el->offset + (uint64_t) e * el->blob_bytes;
    if (off > host_.size() || el->blob_bytes > host_.size() - off) {
        err = "step35 tier: expert blob outside the experts section";
        return -1;
    }
    if (cudaMemcpyAsync(s.ptr, host_.data() + off, (size_t) el->blob_bytes, cudaMemcpyHostToDevice,
                        copy_stream_) != cudaSuccess ||
        cudaEventRecord(slot_event_[(size_t) victim], copy_stream_) != cudaSuccess) {
        err = "step35 tier: expert copy failed";
        return -1;
    }
    s.layer = layer;
    s.expert = e;
    s.pinned = true;
    s.last = ++clock_;
    s.uses = 1;
    index_[key] = victim;
    ++layer_slots_[(size_t) layer];
    ++stats_.misses;
    ++layer_misses_[(size_t) layer];
    stats_.bytes_copied += el->blob_bytes;
    return victim;
}

bool Step35ExpertTier::begin_layer_cpu(int layer, const int32_t* ids, int k, const uint8_t** out, uint8_t* is_cpu,
                                       void* stream, std::string& err) {
    if (!ok_) {
        err = "step35 tier: not open";
        return false;
    }
    if (k < 0) {
        err = "step35 tier: a negative expert count";
        return false;
    }
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= pack_.geo.n_expert) {
            err = "step35 tier: expert id out of range";
            return false;
        }
    }
    if (cudaEventRecord(sync_event_, (cudaStream_t) stream) != cudaSuccess ||
        cudaStreamWaitEvent(copy_stream_, sync_event_, 0) != cudaSuccess) {
        err = "step35 tier: cannot order the copy stream";
        return false;
    }
    out_slot_.assign((size_t) k, -1);
    for (Slot& s : slots_) s.pinned = false;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        const size_t key = (size_t) layer * (size_t) pack_.geo.n_expert + (size_t) e;
        const int slot = index_[key];
        if (slot >= 0) {
            Slot& s = slots_[(size_t) slot];
            s.pinned = true;
            s.last = ++clock_;
            ++s.uses;
            ++stats_.hits;
            ++layer_hits_[(size_t) layer];
            out[i] = s.ptr;
            out_slot_[(size_t) i] = slot;
            is_cpu[i] = 0;
        } else {
            out[i] = nullptr;
            is_cpu[i] = 1;
            ++stats_.cpu_misses;
            ++layer_cpu_misses_[(size_t) layer];
        }
    }
    return true;
}

bool Step35ExpertTier::admit_cpu(int layer, const int32_t* ids, int k, const uint8_t* is_cpu, void* stream,
                                 std::string& err) {
    if (!ok_) {
        err = "step35 tier: not open";
        return false;
    }
    if (cudaEventRecord(sync_event_, (cudaStream_t) stream) != cudaSuccess ||
        cudaStreamWaitEvent(copy_stream_, sync_event_, 0) != cudaSuccess) {
        err = "step35 tier: cannot order the copy stream";
        return false;
    }
    const ExpertLayer* el = nullptr;
    for (const ExpertLayer& e : pack_.experts) {
        if (e.layer == layer) {
            el = &e;
            break;
        }
    }
    if (!el) {
        err = "step35 tier: no layout for layer " + std::to_string(layer);
        return false;
    }
    for (int i = 0; i < k; ++i) {
        if (!is_cpu[i]) continue;
        const int e = ids[i];
        const size_t key = (size_t) layer * (size_t) pack_.geo.n_expert + (size_t) e;
        if (index_[key] >= 0) continue;  // admitted by an earlier entry of this layer, or already resident
        if (promote_) {
            const bool earn = core::policy::count_use(cpu_uses_[key]);
            const uint64_t last = last_miss_[key];
            last_miss_[key] = token_ + 1;
            if (!earn && !core::policy::repeat_miss(last, token_, core::policy::kPromoteWindow)) {
                ++stats_.deferred;  // stays CPU-only: no copy, no eviction
                continue;
            }
        }
        if (admit_miss(layer, e, el, err) < 0) return false;
    }
    return true;
}

void Step35ExpertTier::wait_expert(int i, void* stream) {
    if (i < 0 || i >= (int) out_slot_.size()) return;
    const int slot = out_slot_[(size_t) i];
    if (slot < 0 || slot >= (int) slot_event_.size() || !slot_event_[(size_t) slot]) return;
    (void) cudaStreamWaitEvent((cudaStream_t) stream, slot_event_[(size_t) slot], 0);
}

}  // namespace basalt::models::step35