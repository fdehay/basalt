// src/models/step35/expert_tier.cpp - the Step-3.7-Flash expert tier: host RAM backing, a VRAM LRU cache.
#include "models/step35/expert_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::step35 {

Step35ExpertTier::Step35ExpertTier(const Pack& pack, const std::vector<uint8_t>& host, int slots, std::string& err)
    : pack_(pack), host_(host) {
    cudaGetDevice(&device_);
    uint64_t blob = 0;
    for (const ExpertLayer& e : pack.experts) blob = std::max(blob, e.blob_bytes);
    if (slots < 64 || blob == 0) {
        err = "step35 tier: need at least 64 slots and a non-empty expert layout";
        return;
    }
    slots_.resize((size_t) slots);
    for (Slot& s : slots_) {
        if (cudaMalloc(&s.ptr, blob) != cudaSuccess) {
            err = "step35 tier: out of device memory for " + std::to_string(slots) + " expert slots";
            for (Slot& undo : slots_) {
                if (undo.ptr) cudaFree(undo.ptr);
                undo.ptr = nullptr;
            }
            slots_.clear();
            return;
        }
    }
    index_.assign((size_t) pack.geo.n_layers * (size_t) pack.geo.n_expert, -1);
    ok_ = true;
}

Step35ExpertTier::~Step35ExpertTier() {
    for (Slot& s : slots_) {
        if (s.ptr) cudaFree(s.ptr);
    }
}

void Step35ExpertTier::begin_token() {
    for (Slot& s : slots_) s.pinned = false;
    ++clock_;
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
    if (k < 0 || k > (int) slots_.size()) {
        err = "step35 tier: a layer needs more experts than the tier has slots";
        return false;
    }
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
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= pack_.geo.n_expert) {
            err = "step35 tier: expert id out of range";
            return false;
        }
        const size_t key = (size_t) layer * (size_t) pack_.geo.n_expert + (size_t) e;
        int slot = index_[key];
        if (slot >= 0) {
            Slot& s = slots_[(size_t) slot];
            s.pinned = true;
            s.last = ++clock_;
            ++stats_.hits;
            out[i] = s.ptr;
            continue;
        }
        int victim = -1;
        for (size_t j = 0; j < slots_.size(); ++j) {
            if (slots_[j].layer < 0) {
                victim = (int) j;
                break;
            }
        }
        if (victim < 0) {
            for (size_t j = 0; j < slots_.size(); ++j) {
                if (slots_[j].pinned) continue;
                if (victim < 0 || slots_[j].last < slots_[(size_t) victim].last) victim = (int) j;
            }
        }
        if (victim < 0) {
            err = "step35 tier: no evictable slot for the layer's experts";
            return false;
        }
        Slot& s = slots_[(size_t) victim];
        if (s.layer >= 0) index_[(size_t) s.layer * (size_t) pack_.geo.n_expert + (size_t) s.expert] = -1;
        const uint64_t off = el->offset + (uint64_t) e * el->blob_bytes;
        if (off > host_.size() || el->blob_bytes > host_.size() - off) {
            err = "step35 tier: expert blob outside the experts section";
            return false;
        }
        if (cudaMemcpyAsync(s.ptr, host_.data() + off, (size_t) el->blob_bytes, cudaMemcpyHostToDevice,
                            (cudaStream_t) stream) != cudaSuccess) {
            err = "step35 tier: expert copy failed";
            return false;
        }
        s.layer = layer;
        s.expert = e;
        s.pinned = true;
        s.last = ++clock_;
        index_[key] = victim;
        ++stats_.misses;
        stats_.bytes_copied += el->blob_bytes;
        out[i] = s.ptr;
    }
    return true;
}

}  // namespace basalt::models::step35