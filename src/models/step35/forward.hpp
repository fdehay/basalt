// src/models/step35/forward.hpp - the Step-3.7-Flash forward, built up a few layers at a time.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "models/step35/model.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::step35 {

class Step35ExpertTier;

/// The most rows one forward takes. The expert tier is sized in expert blobs and a layer holds 288 of them, so a
/// forward only stops re-fetching them once the rows are many: at 8 rows a layer needs ~57 distinct experts and
/// misses most of them, at 512 it needs all 288 exactly once, at 6144 the per-token delivery cost drops 12x versus
/// 512 (the MoE compute is token-sliced inside the forward; the workspace arena grows to fit attention - see
/// session.cpp arena_bytes_for). Capped at 6144: single forwards above ~6150 rows produce frozen output
/// (prompt-independent), a pre-existing kernel limit under investigation - chunking above it is safe.
inline constexpr int kStep35MaxStep = 6144;
inline constexpr int kStep35DenseFf = 11264;

/// native_mmvq's activation columns per call. A wider row batch is run in slices of this many columns.
inline constexpr int kStep35MmvqCols = 8;

// Full-attention KV starts with a small physical backing and grows in larger steps. The address range always
// covers max_context; these values only control how much VRAM is mapped at once.
inline constexpr int64_t kStep35KvBasePositions = 4096;
inline constexpr int64_t kStep35KvGrowPositions = 32768;

/// Persistent device scratch for the forward. One fixed arena per card; consecutive steps never free or reallocate it.
class ForwardWorkspace {
public:
    ForwardWorkspace();
    ~ForwardWorkspace();
    ForwardWorkspace(const ForwardWorkspace&) = delete;
    ForwardWorkspace& operator=(const ForwardWorkspace&) = delete;
    bool allocate(size_t bytes, void** out, std::string& err);
    /// Allocates the card's arena up front at `bytes`, so a caller that sizes something else from free VRAM afterwards
    /// (the expert tier) leaves room for it.
    bool reserve(int device, size_t bytes, std::string& err);
    size_t reserved(int device) const;
    /// Moves an idle card arena between stage workspaces without reallocating its device memory.
    void transfer_to(int device, ForwardWorkspace& target);
    void reset();
    size_t mark(int device) const;
    void rewind(int device, size_t mark);
    struct Arena;
private:
    std::map<int, std::unique_ptr<Arena>> arenas_;
};

/// The layer-3 boundary of the prefix: the residual into the FFN, the FFN's input, the routed and shared outputs, and
/// the layer output (residual + routed + shared). Token-major [T][4096] float each.
struct PrefixOutput {
    std::vector<float> ffn_inp;
    std::vector<float> ffn_norm;
    std::vector<float> moe;
    std::vector<float> shared;
    std::vector<float> lout;
};

/// Embedding + layers 0..3, with layer 3's 288 routed experts supplied as one device blob (experts.layout order).
/// `dense` holds the pack's non-expert tensors by GGUF name, on the device. T <= 8. False with `err` on a missing
/// tensor, an unsupported shape or a CUDA error.
bool forward_prefix(const Pack& p, const std::map<std::string, DevTensor>& dense, const int32_t* tokens, int T,
                    const uint8_t* layer3_experts, PrefixOutput& out, std::string& err);

/// The full model: embedding + every layer + output norm and head. `experts_host` is the pack's whole experts section
/// in host memory (the simple correctness-first expert source; the tier replaces it). `logits` receives T rows of
/// n_vocab floats. `layer_lo`/`layer_hi` slice the forward for pipelined stages (`in_hidden` seeds the first
/// layer, skipping the embedding; `out_hidden` captures the last layer's output, skipping the head). Defaults
/// reproduce the whole forward. T <= 8. False with `err` on a missing tensor, an unsupported shape or a CUDA error.
bool forward_full(const Pack& p, const std::map<std::string, DevTensor>& dense, const int32_t* tokens, int T,
                  const uint8_t* experts_host, std::vector<float>& logits, std::string& err,
                  Step35ExpertTier* tier = nullptr, const std::vector<int>* layer_devices = nullptr,
                  const std::vector<Step35ExpertTier*>* layer_tiers = nullptr,
                  ForwardWorkspace* workspace = nullptr,
                  basalt::kernels::cpu::ExpertPool* cpu_pool = nullptr, int layer_lo = 0, int layer_hi = -1,
                  const std::vector<float>* in_hidden = nullptr, std::vector<float>* out_hidden = nullptr);

/// The session's KV caches: full-attention layers reserve `max_context` cells and back them as the conversation
/// grows; sliding-window layers a `cap`-cell ring (window + the largest step, so a chunk's future tokens never
/// overwrite the past its earlier rows still read). K and V are fp16 [cells][n_head_kv][128] per layer.
struct KvCache {
    int max_context = 0;
    int window = 0;                 ///< the attention bound
    int cap = 0;                    ///< the SWA ring's cells (>= window + 8)
    std::vector<int> device;        ///< [layer] the card holding the cache
    std::vector<void*> k, v;
    std::vector<std::unique_ptr<core::ElasticArray>> elastic_k, elastic_v;  ///< full layers on the VMM path; null for SWA/no-VMM
    int64_t backed_positions = 0;   ///< positions backed in every full layer
    int64_t base_positions = 0;     ///< initial physical backing
    bool elastic = false;           ///< false for the whole-allocation fallback
};

/// Allocates the caches on the current device. False with `err` on failure (nothing left allocated).
/// `max_step` is the largest row batch a forward will take: the SWA ring holds window + max_step cells.
/// `base_positions` and `keep_free` control the initial physical backing; keep_free is keyed by CUDA device.
bool kv_alloc(const Pack& p, int max_context, KvCache& kv, std::string& err,
              const std::vector<int>* layer_devices = nullptr, int max_step = 8,
              int64_t base_positions = kStep35KvBasePositions,
              const std::map<int, uint64_t>* keep_free = nullptr);
void kv_free(KvCache& kv);

/// Optional single-row decode sink. The logits and pick buffers belong to the session on the head GPU.
struct DeviceSample {
    float* logits;
    int32_t* pick;
    int32_t* host_pick;
    const kernels::SamplerParams& params;
    const int32_t* history;
    int history_len;
};

/// One step of the session: T tokens at positions pos0..pos0+T-1 (T <= 8), writing their K/V into `kv` and reading
/// the past from it, then the output norm and head. `logits` receives T rows of n_vocab floats. `experts_host` is the
/// pack's whole experts section in host memory. With `want_logits` false, only update KV and clear `logits`.
/// `layer_lo`/`layer_hi`/`in_hidden`/`out_hidden` slice the step for pipelined stages (see `forward_full`).
bool forward_step(const Pack& p, const std::map<std::string, DevTensor>& dense, KvCache& kv,
                  const uint8_t* experts_host, const int32_t* tokens, int T, int64_t pos0,
                  std::vector<float>& logits, std::string& err, Step35ExpertTier* tier = nullptr,
                  const std::vector<int>* layer_devices = nullptr,
                  const std::vector<Step35ExpertTier*>* layer_tiers = nullptr,
                  ForwardWorkspace* workspace = nullptr, bool want_logits = true, const DeviceSample* sample = nullptr,
                  basalt::kernels::cpu::ExpertPool* cpu_pool = nullptr, int layer_lo = 0, int layer_hi = -1,
                  const std::vector<float>* in_hidden = nullptr, std::vector<float>* out_hidden = nullptr);

}  // namespace basalt::models::step35
