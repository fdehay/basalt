// src/models/step35/pack.hpp - the Step-3.7-Flash .basalt pack as the loader sees it: geometry, the tensor table and the
// experts layout, all from the pack's meta section and its experts.layout. No weights are read or placed here.
//
// The meta section lists the non-expert tensors (`tensors`, 628 for the Q3_K_M pack). The routed experts are not in it:
// they are one blob per expert per layer, described by `experts.layout` (one line per MoE layer).
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::step35 {

/// The model's scalar geometry and its per-layer arrays (one entry per layer, read in full and checked against
/// block_count before use).
struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0;
    int head_dim = 128;                 ///< attention.key_length == value_length (128 for every layer)
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    int n_dense_leading = 0;            ///< leading_dense_block_count: the first layers are dense FFN blocks
    int window = 0;                     ///< attention.sliding_window (512)
    float weight_scale = 1.0f;          ///< expert_weights_scale (3.0)
    bool weight_norm = true;            ///< expert_weights_norm
    float rms_eps = 1e-5f;
    float rope_base_full = 5e6f, rope_base_swa = 1e4f;
    int64_t context_length = 0;
    std::vector<int> n_head;            ///< [layer] query heads: 64 on full layers, 96 on SWA layers
    std::vector<int> n_head_kv;         ///< [layer] key/value heads (8 on every layer)
    std::vector<bool> is_swa;           ///< [layer] true for a sliding-window layer
    std::vector<float> clamp_exp, clamp_shexp;   ///< [layer] SwiGLU clamp (0: none; 7.0 / 16.0 on layers 43-44)

    bool is_moe(int layer) const { return layer >= n_dense_leading; }
};

struct TensorRef {
    std::string name;
    int type = 0;                       ///< ggml type id: 0 F32, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K
    std::vector<uint64_t> shape;        ///< GGUF order, innermost first
    uint64_t offset = 0;                ///< absolute file offset
    uint64_t bytes = 0;
};

/// One MoE layer's expert blobs: expert e's blob sits at `offset + e * blob_bytes` inside the experts section.
struct ExpertLayer {
    int layer = 0;
    int gu_type = 0, d_type = 0;       ///< gate/up and down ggml types (11 Q3_K, 12 Q4_K in the Q3_K_M pack)
    uint64_t offset = 0;               ///< inside the experts section
    uint64_t blob_bytes = 0;           ///< one expert's blob: gate, up and down
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;   ///< the non-expert tensors, by GGUF name
    std::vector<ExpertLayer> experts;           ///< one per MoE layer, in layer order
    core::FileRange experts_range;              ///< the experts section
    core::FileRange mtp_range;                  ///< the mtp/gguf NextN sidecar (meta.mtp), empty without one
    core::FileRange vision_range;               ///< the vision/mmproj projector (meta.vision), empty without one

    const TensorRef* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a step35 pack or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::step35
