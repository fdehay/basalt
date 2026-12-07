// src/models/step35/expert_tier.hpp - the Step-3.7-Flash expert tier: the pack's experts in host RAM, a VRAM LRU cache.
//
// The model's experts section is read once into host memory (StepModel::ensure_experts). The tier keeps a fixed set of
// VRAM slots, each one expert blob, and fills them on demand: a layer's routed experts are pinned for the layer, so a
// lookup never evicts an expert the same layer is about to use. Slots are reused least-recently-used across layers and
// tokens. Copies go out on the caller's stream, in order with the layer's compute.
#pragma once

#include "models/step35/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::step35 {

class Step35ExpertTier {
public:
    struct Stats {
        uint64_t hits = 0;          ///< lookups served from a VRAM slot
        uint64_t misses = 0;        ///< lookups that copied the blob from host RAM
        uint64_t bytes_copied = 0;  ///< host -> VRAM bytes
    };

    /// `host` is the pack's experts section in host memory (it must outlive the tier). `slots` is the number of VRAM
    /// blobs; at least 64 (one 8-row step's experts) are needed. False with `err` when the slots cannot be allocated.
    Step35ExpertTier(const Pack& pack, const std::vector<uint8_t>& host, int slots, std::string& err);
    ~Step35ExpertTier();
    Step35ExpertTier(const Step35ExpertTier&) = delete;
    Step35ExpertTier& operator=(const Step35ExpertTier&) = delete;

    bool ok() const { return ok_; }
    int device() const { return device_; }
    int slots() const { return (int) slots_.size(); }
    const Stats& stats() const { return stats_; }

    /// A new step: every slot becomes evictable.
    void begin_token();
    /// Makes `ids[0..k)` of `layer` resident and returns their device blobs in `out` (k <= 64). The pointers stay valid
    /// until the next begin_layer/begin_token. False with `err` when a slot cannot be found or a copy fails.
    bool begin_layer(int layer, const int32_t* ids, int k, const uint8_t** out, void* stream, std::string& err);
    /// Makes the compute stream wait until output `i` of the last begin_layer has landed. Copies for later outputs
    /// continue on the tier's own stream while the caller computes this one.
    void wait_expert(int i, void* stream);
    /// The layer's experts are computed: their slots may be reused.
    void end_layer();

private:
    struct Slot {
        int layer = -1;
        int expert = -1;
        uint64_t last = 0;
        uint64_t uses = 0;
        bool pinned = false;
        uint8_t* ptr = nullptr;
    };

    const Pack& pack_;
    const std::vector<uint8_t>& host_;
    int device_ = 0;               ///< the card the slots were allocated on
    uint8_t* arena_ = nullptr;     ///< one allocation for every slot, so a blob is not rounded up per slot
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t sync_event_ = nullptr;
    std::vector<cudaEvent_t> slot_event_;
    std::vector<Slot> slots_;
    std::vector<int> out_slot_; ///< begin_layer's outputs -> slot, for wait_expert
    std::vector<int> index_;   ///< layer * n_expert + expert -> slot, -1 when not resident
    uint64_t clock_ = 0;
    uint64_t steps_ = 0;
    bool lfu_ = true;          ///< frequency-with-aging replacement instead of LRU
    bool ok_ = false;
    Stats stats_;
};

}  // namespace basalt::models::step35