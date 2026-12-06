// src/models/step35/forward.hpp - the Step-3.7-Flash forward, built up a few layers at a time.
#pragma once

#include "models/step35/model.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::step35 {

class Step35ExpertTier;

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
/// n_vocab floats. T <= 8. False with `err` on a missing tensor, an unsupported shape or a CUDA error.
bool forward_full(const Pack& p, const std::map<std::string, DevTensor>& dense, const int32_t* tokens, int T,
                  const uint8_t* experts_host, std::vector<float>& logits, std::string& err,
                  Step35ExpertTier* tier = nullptr, const std::vector<int>* layer_devices = nullptr,
                  const std::vector<Step35ExpertTier*>* layer_tiers = nullptr);

/// The session's KV caches: full-attention layers hold `max_context` cells; sliding-window layers a `cap`-cell ring
/// (window + the largest step, so a chunk's future tokens never overwrite the past its earlier rows still read).
/// K and V are fp16 [cells][n_head_kv][128] per layer.
struct KvCache {
    int max_context = 0;
    int window = 0;                 ///< the attention bound
    int cap = 0;                    ///< the SWA ring's cells (>= window + 8)
    std::vector<int> device;        ///< [layer] the card holding the cache
    std::vector<void*> k, v;
};

/// Allocates the caches on the current device. False with `err` on failure (nothing left allocated).
bool kv_alloc(const Pack& p, int max_context, KvCache& kv, std::string& err,
              const std::vector<int>* layer_devices = nullptr);
void kv_free(KvCache& kv);

/// One step of the session: T tokens at positions pos0..pos0+T-1 (T <= 8), writing their K/V into `kv` and reading
/// the past from it, then the output norm and head. `logits` receives T rows of n_vocab floats. `experts_host` is the
/// pack's whole experts section in host memory. False with `err` on a missing tensor or a CUDA error.
bool forward_step(const Pack& p, const std::map<std::string, DevTensor>& dense, KvCache& kv,
                  const uint8_t* experts_host, const int32_t* tokens, int T, int64_t pos0,
                  std::vector<float>& logits, std::string& err, Step35ExpertTier* tier = nullptr,
                  const std::vector<int>* layer_devices = nullptr,
                  const std::vector<Step35ExpertTier*>* layer_tiers = nullptr);

}  // namespace basalt::models::step35