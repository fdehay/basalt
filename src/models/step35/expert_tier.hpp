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
        uint64_t cpu_misses = 0;    ///< lookups left for the CPU pool (no copy on the critical path)
        uint64_t deferred = 0;      ///< CPU misses the promotion policy left out of the tier (no copy at all)
        uint64_t bytes_copied = 0;  ///< host -> VRAM bytes
    };

    /// `host` is the pack's experts section in host memory (it must outlive the tier). `slots` is the number of VRAM
    /// blobs; at least 64 (one 8-row step's experts) are needed. False with `err` when the slots cannot be allocated.
    Step35ExpertTier(const Pack& pack, const std::vector<uint8_t>& host, int slots, std::string& err, bool promote = true);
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
    /// Like begin_layer, but a miss is flagged in `is_cpu` (1) instead of copied: the caller computes it on the CPU
    /// pool while the GPU computes the hits. `out` is null for a miss. No slot is evicted or filled here.
    bool begin_layer_cpu(int layer, const int32_t* ids, int k, const uint8_t** out, uint8_t* is_cpu, void* stream,
                         std::string& err);
    /// After the CPU pool computed a layer's misses (and end_layer unpinned the slots): copy those blobs into the
    /// tier on the copy stream, so a later token may hit them. Misses that are already resident are skipped. With
    /// BASALT_STEP35_PROMOTE=1, only a miss that earned a slot (12 CPU uses, halved every 128 tokens, or a repeat
    /// miss within 64 tokens) is copied; the rest stays CPU-only and evicts nothing.
    bool admit_cpu(int layer, const int32_t* ids, int k, const uint8_t* is_cpu, void* stream, std::string& err);
    /// Makes the compute stream wait until output `i` of the last begin_layer has landed. Copies for later outputs
    /// continue on the tier's own stream while the caller computes this one.
    void wait_expert(int i, void* stream);
    /// The layer's experts are computed: their slots may be reused.
    void end_layer();

    /// One-line-per-layer residency/lookup table (hits, misses, CPU misses, resident slots), for the floors design
    /// (F0): logged once per tier lifetime. Resident counts are scanned from index_ at call time.
    void report_layers() const;

private:
    struct Slot {
        int layer = -1;
        int expert = -1;
        uint64_t last = 0;
        uint64_t uses = 0;
        bool pinned = false;
        uint8_t* ptr = nullptr;
    };

    /// Evict one slot and copy expert `e` of `layer` into it. Shared by begin_layer (critical path) and admit_cpu
    /// (after CPU compute). Returns the slot, or -1 with `err` when no slot can be freed or the copy fails.
    /// With a floor set, victims whose layer holds more than the floor are preferred.
    int admit_miss(int layer, int e, const ExpertLayer* el, std::string& err);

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
    std::vector<uint64_t> layer_hits_, layer_misses_, layer_cpu_misses_;  ///< [layer] lookups by outcome (F0 stats)
    uint64_t clock_ = 0;
    uint64_t steps_ = 0;
    uint64_t token_ = 0;              ///< forwards begun (== tokens at decode, where the CPU path runs)
    bool promote_ = false;            ///< BASALT_STEP35_PROMOTE: admit CPU misses only after they earn a slot
    int floor_ = 0;                   ///< BASALT_STEP35_TIER_FLOOR: per-layer residency floor (0 = off)
    std::vector<int> layer_slots_;    ///< [layer] resident slots (floors victim selection)
    std::vector<uint16_t> cpu_uses_;  ///< [layer * n_expert + expert] CPU uses since the last earn (promotion)
    std::vector<uint64_t> last_miss_; ///< [layer * n_expert + expert] token + 1 of the previous miss (0 = never)
    bool lfu_ = true;          ///< frequency-with-aging replacement instead of LRU
    bool ok_ = false;
    Stats stats_;
};

}  // namespace basalt::models::step35