// src/models/step35/model.hpp - the Step-3.7-Flash model at its load.
//
// Milestone 1 (T2.3 step A): plan() puts the dense, non-expert tensors on the GPU and queues their reads from the pack;
// attach() checks what landed and keeps the device pointers. The router and the shared expert are dense and load here;
// the routed experts live in the experts section and are the tier's (milestone 3). The session refuses decode and
// prefill until the forward exists (milestone 2).
#pragma once

#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "models/step35/expert_tier.hpp"
#include "models/step35/pack.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::step35 {

/// The byte budget of a load, computed from the pack and nothing else.
struct LoadBudget {
    uint64_t dense_bytes = 0;      ///< non-expert tensors (sum of meta.tensors bytes)
    uint64_t experts_bytes = 0;    ///< routed expert blobs (sum over experts.layout, each layer's blob x n_expert)
    uint64_t kv_bytes_full = 0;    ///< fp16 K and V of the full-attention layers at the given context
    uint64_t kv_bytes_ring = 0;    ///< the sliding-window layers' rings (window cells each)
};

/// The budget of `p` at context `ctx` (fp16 cache), from the geometry's real per-layer layout.
LoadBudget budget_of(const Pack& p, int64_t ctx);

/// A dense tensor on the GPU: its device pointer and what the pack says it is.
struct DevTensor {
    void* ptr = nullptr;
    int type = 0;                  ///< ggml type id
    uint64_t bytes = 0;
    int device = 0;                ///< the card it lives on (its memory is freed on that card)
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
};

/// Whether `name` is loaded by the dense load (not a routed expert, not the identity rope_freqs). The MoE router and
/// shared expert are dense and load. Layer `l` is the tensor's layer, or -1 for a global tensor.
bool is_dense_tensor(const std::string& name, int& layer);

class StepModel final : public model::LoadedModel, public model::SplitHooks {
public:
    StepModel() = default;
    ~StepModel() override;
    StepModel(const StepModel&) = delete;
    StepModel& operator=(const StepModel&) = delete;

    /// Opens the pack at `path` (its metadata, its tensor table, a descriptor for reading its tensors) and computes the
    /// budget. Keeps the descriptor open until the model is destroyed.
    bool open(const std::string& path, std::string& err);

    const model::ModelDesc& desc() const override { return desc_; }
    std::string gpu_report(int card) const override { return split_report((size_t) card); }

    /// Puts every dense tensor on the device (its bytes queued in `reads`, its device memory allocated here).
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    /// Once the reads landed: checks each tensor's bytes, keeps the registry, and makes the session.
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const Pack& pack() const { return pack_; }
    const LoadBudget& budget() const { return budget_; }
    /// The experts section in host memory, read once on the first request.
    bool ensure_experts(std::string& err);
    const std::vector<uint8_t>& experts() const { return experts_; }
    /// The VRAM expert caches over the host section, one per card that holds MoE layers, made on the first request
    /// (after the KV caches, so they size from the memory left). `slots` <= 0: pick from free VRAM; otherwise the
    /// exact count per card (tests).
    void set_tier_slots(int slots) { tier_slots_ = slots; }
    bool ensure_tier(std::string& err);
    size_t scratch_budget(int device, bool reclaim) const;
    bool release_tier(int device, std::string& err);
    /// VRAM that elastic KV growth must leave free: the configured reserve plus the minimum expert-tier arena.
    uint64_t kv_keep_free(int device) const;
    Step35ExpertTier* tier() const { return tiers_.empty() ? nullptr : tiers_.begin()->second.get(); }
    Step35ExpertTier* tier_for_device(int device) const {
        auto it = tiers_.find(device);
        return it == tiers_.end() ? nullptr : it->second.get();
    }
    /// The CPU expert pool for misses the tier does not hold (null: misses are copied to the GPU as before).
    /// Created in ensure_tier() with the resolved CPU expert worker count.
    basalt::kernels::cpu::ExpertPool* cpu_pool() const { return cpu_pool_.get(); }
    /// The card each layer runs on (a two-card split; all zero on one card).
    const std::vector<int>& layer_devices() const { return layer_device_; }
    /// The loaded dense tensors by GGUF name (empty until plan()).
    const std::map<std::string, DevTensor>& dense() const { return dense_; }
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& count, model::ImageGrid& grid);
    /// A loaded dense tensor, or nullptr.
    const DevTensor* dense_tensor(const std::string& name) const {
        auto it = dense_.find(name);
        return it == dense_.end() ? nullptr : &it->second;
    }

    int chunk_rows() const { return chunk_rows_; }
    bool auto_prefill() const { return auto_prefill_; }

protected:
    // ---- gpu-mode split: the layer bytes (weights + KV) and the cards' room; the cut comes from the shares.
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override { (void) card; return {}; }

private:
    int chunk_rows_ = 8, pool_workers_ = 0;
    bool auto_prefill_ = true;
    int vision_gpu_ = -1;
    std::unique_ptr<vision::Mmproj> vision_projector_;
    vision::CpuEncoder vision_encoder_;
    Pack pack_;
    LoadBudget budget_;
    model::ModelDesc desc_;
    std::string path_;
    int fd_ = -1;                       ///< the pack, open for the tensors' reads
    std::map<std::string, DevTensor> dense_;
    std::vector<uint8_t> experts_;      ///< the whole experts section, host memory
    bool experts_pinned_ = false;       ///< experts_ is page-locked for asynchronous DMA
    std::map<int, std::unique_ptr<Step35ExpertTier>> tiers_;   ///< by CUDA device
    int tier_slots_ = -1;
    std::vector<int> layer_device_;     ///< [layer] the card that runs it
    int split_context_ = 4096;            ///< the context split_spec sizes KV for
    int split_reserve_mib_ = 0;           ///< the main card reserve split_spec leaves
    int secondary_reserve_mib_ = 0;
    int dense_file_ = -1;               ///< the plan's index for fd_ (set by plan)
    std::unique_ptr<basalt::kernels::cpu::ExpertPool> cpu_pool_;  ///< last: destroyed first, before experts_/tiers_
};

}  // namespace basalt::models::step35
