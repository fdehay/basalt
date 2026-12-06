// src/models/step35/meta.hpp - what the file's metadata says about Step-3.7-Flash: free of the runtime, so a CPU test can
// check it without linking the model. Per-layer arrays are read in full and must match block_count.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::step35 {

inline constexpr const char* kArch = "step35";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

/// Empty when the file's metadata describes a step35 model this build can read; else the first problem found.
inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "expert_count", "expert_used_count",
                          "expert_feed_forward_length", "leading_dense_block_count", "attention.sliding_window"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    const uint64_t n_layer = key_u(g, "block_count");
    for (const char* k : {"attention.head_count", "attention.head_count_kv", "attention.sliding_window_pattern",
                          "swiglu_clamp_exp", "swiglu_clamp_shexp"}) {
        const MetaValue* v = g.get(std::string(kArch) + "." + k);
        if (!v) return std::string("missing ") + kArch + "." + k;
        if (v->count != n_layer)
            return std::string(kArch) + "." + k + " has " + std::to_string(v->count) + " entries, block_count is " +
                   std::to_string(n_layer);
    }
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::step35
