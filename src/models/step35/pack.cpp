// src/models/step35/pack.cpp - reads the Step-3.7-Flash pack's meta section and experts.layout.
#include "models/step35/pack.hpp"

#include <climits>
#include <cstdlib>
#include <sstream>

namespace basalt::models::step35 {
namespace {

using core::Json;

double num_or(const Json* j, double d) { return j && j->is_number() ? j->num() : d; }

bool int_array(const Json* j, std::vector<int>& out) {
    out.clear();
    if (!j || !j->is_array()) return false;
    if (j->count != j->items.size()) return false;   // the parser kept only the head: the array is not whole here
    for (const Json& x : j->items) out.push_back((int) x.i64());
    return true;
}

// Per-layer arrays are checked by their real length (`count`), never by how many entries the parser kept.
bool per_layer(const Json* j, int n_layers, const char* what, std::string& err) {
    if (!j || !j->is_array()) {
        err = std::string("meta.geometry has no ") + what;
        return false;
    }
    if (j->count != (uint64_t) n_layers) {
        err = std::string("meta.geometry ") + what + " has " + std::to_string(j->count) + " entries, block_count is " +
              std::to_string(n_layers);
        return false;
    }
    return true;
}

bool read_geometry(const Json& gj, Geometry& g, std::string& err) {
    // the geometry keys are the GGUF keys without their `step35.` prefix (tools/convert/arch/step35.py)
    auto key = [&](const char* k) { return gj.get(k); };
    auto u = [&](const char* k) -> uint64_t { const Json* j = key(k); return j && j->is_number() ? j->u64() : 0; };

    g.n_layers = (int) u("block_count");
    g.n_embd = (int) u("embedding_length");
    g.n_expert = (int) u("expert_count");
    g.n_used = (int) u("expert_used_count");
    g.n_ff_exp = (int) u("expert_feed_forward_length");
    g.n_ff_shexp = (int) u("expert_shared_feed_forward_length");
    g.n_dense_leading = (int) u("leading_dense_block_count");
    g.window = (int) u("attention.sliding_window");
    g.context_length = (int64_t) u("context_length");
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_expert <= 0 || g.n_used <= 0 || g.n_ff_exp <= 0) {
        err = "meta.geometry is incomplete (block_count, embedding_length, expert_count, expert_used_count, expert_feed_forward_length)";
        return false;
    }
    if (g.n_dense_leading < 0 || g.n_dense_leading > g.n_layers) {
        err = "meta.geometry leading_dense_block_count is outside 0..block_count";
        return false;
    }
    if (const Json* j = key("expert_weights_scale"); j && j->is_number()) g.weight_scale = (float) j->num();
    if (const Json* j = key("expert_weights_norm"); j && j->type == Json::Type::Bool) g.weight_norm = j->b;
    if (const Json* j = key("attention.layer_norm_rms_epsilon"); j && j->is_number()) g.rms_eps = (float) j->num();
    if (const Json* j = key("rope.freq_base"); j && j->is_number()) g.rope_base_full = (float) j->num();
    if (const Json* j = key("rope.freq_base_swa"); j && j->is_number()) g.rope_base_swa = (float) j->num();

    // per-layer arrays: all of them, with the real length checked first
    if (!per_layer(key("attention.head_count"), g.n_layers, "attention.head_count", err)) return false;
    if (!per_layer(key("attention.head_count_kv"), g.n_layers, "attention.head_count_kv", err)) return false;
    if (!per_layer(key("attention.sliding_window_pattern"), g.n_layers, "attention.sliding_window_pattern", err)) return false;
    if (!per_layer(key("swiglu_clamp_exp"), g.n_layers, "swiglu_clamp_exp", err)) return false;
    if (!per_layer(key("swiglu_clamp_shexp"), g.n_layers, "swiglu_clamp_shexp", err)) return false;

    if (!int_array(key("attention.head_count"), g.n_head) || !int_array(key("attention.head_count_kv"), g.n_head_kv)) {
        err = "meta.geometry head counts are not whole arrays";
        return false;
    }
    g.is_swa.clear();
    for (const Json& x : key("attention.sliding_window_pattern")->items) g.is_swa.push_back(x.type == Json::Type::Bool && x.b);
    if ((int) g.is_swa.size() != g.n_layers) {
        err = "meta.geometry sliding_window_pattern is not a whole array";
        return false;
    }
    g.clamp_exp.clear();
    g.clamp_shexp.clear();
    for (const Json& x : key("swiglu_clamp_exp")->items) g.clamp_exp.push_back((float) num_or(&x, 0.0));
    for (const Json& x : key("swiglu_clamp_shexp")->items) g.clamp_shexp.push_back((float) num_or(&x, 0.0));

    // the layer pattern the model is built on: full attention on every fourth layer, sliding window elsewhere
    // (audit of 2026-06-22, read from the GGUF). A pack that says otherwise is not this model.
    for (int l = 0; l < g.n_layers; ++l) {
        const bool full = (l % 4 == 0);
        if (g.is_swa[(size_t) l] == full) {
            err = "meta.geometry sliding_window_pattern at layer " + std::to_string(l) + " does not match the Step-3.7 pattern";
            return false;
        }
        const int want = full ? 64 : 96;
        if (g.n_head[(size_t) l] != want) {
            err = "meta.geometry attention.head_count at layer " + std::to_string(l) + " is " +
                  std::to_string(g.n_head[(size_t) l]) + ", expected " + std::to_string(want);
            return false;
        }
    }
    return true;
}

bool read_layout(const std::string& text, const Geometry& g, std::vector<ExpertLayer>& out, std::string& err) {
    out.clear();
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        ExpertLayer e;
        unsigned long long off = 0, bytes = 0;
        if (!(ls >> e.layer >> e.gu_type >> e.d_type >> off >> bytes)) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        e.offset = off;
        e.blob_bytes = bytes;
        out.push_back(e);
    }
    // exactly the MoE layers, once each, in order: layers leading_dense_block_count .. block_count - 1
    const int want = g.n_layers - g.n_dense_leading;
    if ((int) out.size() != want) {
        err = "experts.layout lists " + std::to_string(out.size()) + " layers, the model has " + std::to_string(want) +
              " MoE layers";
        return false;
    }
    for (int i = 0; i < want; ++i) {
        const ExpertLayer& e = out[(size_t) i];
        if (e.layer != g.n_dense_leading + i) {
            err = "experts.layout layer " + std::to_string(e.layer) + " where " + std::to_string(g.n_dense_leading + i) +
                  " was expected (layers must be consecutive MoE layers)";
            return false;
        }
        if (e.blob_bytes == 0) {
            err = "experts.layout layer " + std::to_string(e.layer) + " has an empty blob";
            return false;
        }
    }
    return true;
}

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    p.geo = {};
    p.tensors.clear();
    p.experts.clear();
    p.experts_range = {};
    p.mtp_range = {};
    p.vision_range = {};
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();

    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "step35") {
        err = path + ": not a step35 pack";
        return false;
    }
    // Optional sidecars. Their bytes are not read here; the section table and the meta entry must agree, and the
    // runtime that uses one parses its own GGUF.
    auto sidecar = [&](const char* key, const char* section_key, const char* bytes_key, const char* fallback,
                       core::FileRange& out) {
        const Json* j = meta.get(key);
        if (!j || j->type == Json::Type::Null) return true;
        if (!j->is_object()) {
            err = path + ": meta." + key + " is not an object";
            return false;
        }
        std::string section = fallback;
        if (const Json* s = j->get(section_key); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": meta." + key + " names the missing section " + section;
            return false;
        }
        if (const Json* b = j->get(bytes_key); b && b->is_number() && b->u64() != sec->bytes) {
            err = path + ": meta." + key + " size does not match section " + section;
            return false;
        }
        out = p.file.range(section);
        return true;
    };
    if (!sidecar("mtp", "section", "bytes", "mtp/gguf", p.mtp_range) ||
        !sidecar("vision", "mmproj", "mmproj_bytes", "vision/mmproj", p.vision_range))
        return false;
    const Json* gj = meta.get("geometry");
    const Json* tj = meta.get("tensors");
    if (!gj || !gj->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no geometry / tensors";
        return false;
    }
    if (!read_geometry(*gj, p.geo, err)) {
        err = path + ": " + err;
        return false;
    }

    // tensors; offsets are relative to the section a tensor names (the GGUF section by default), and must lie inside it
    for (const auto& [name, t] : tj->members) {
        if (!t.is_object()) {
            err = path + ": tensor " + name + " is not an object";
            return false;
        }
        const Json* off_j = t.get("offset");
        if (!off_j || off_j->type != Json::Type::Int || off_j->neg) {
            err = path + ": tensor " + name + " has no valid offset";
            return false;
        }
        TensorRef r;
        r.name = name;
        r.type = (int) num_or(t.get("type_id"), 0);
        if (const Json* sh = t.get("shape"); sh && sh->is_array())
            for (const Json& d : sh->items) r.shape.push_back(d.u64());
        const Json* bytes_j = t.get("bytes");
        if (!bytes_j || bytes_j->type != Json::Type::Int || bytes_j->neg) {
            err = path + ": tensor " + name + " has an invalid byte size";
            return false;
        }
        r.bytes = bytes_j->u64();
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        const uint64_t rel_off = off_j->u64();
        if (rel_off > sec->bytes || r.bytes > sec->bytes - rel_off) {
            err = path + ": tensor " + name + " runs past the end of section " + section;
            return false;
        }
        r.offset = sec->offset + rel_off;
        p.tensors.emplace(name, std::move(r));
    }

    // the vocabulary is the embedding's row count (the geometry keys carry no vocab size)
    if (const TensorRef* e = p.find("token_embd.weight"); e && e->shape.size() == 2) p.geo.n_vocab = (int) e->shape[1];

    // the experts section and its per-layer layout (the routed experts are not in meta.tensors)
    const core::ModelFile::Section* ex = p.file.find("experts");
    if (!ex) {
        err = path + ": no experts section";
        return false;
    }
    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> raw;
    std::string text;
    if (!p.file.read("experts.layout", raw, err)) return false;
    text.assign(raw.begin(), raw.end());
    if (!read_layout(text, p.geo, p.experts, err)) {
        err = path + ": " + err;
        return false;
    }
    // every layer's blobs must lie inside the experts section
    for (const ExpertLayer& e : p.experts) {
        const uint64_t span = e.blob_bytes * (uint64_t) p.geo.n_expert;
        if (e.offset > ex->bytes || span > ex->bytes - e.offset) {
            err = path + ": experts of layer " + std::to_string(e.layer) + " run past the experts section";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::step35
