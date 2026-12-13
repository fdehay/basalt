// src/models/step35/mtp.cpp - parse the Step-3.7-Flash MTP/NextN sidecar (whole GGUF in the mtp/gguf range).
#include "models/step35/mtp.hpp"

#include <basalt/log.hpp>

namespace basalt::models::step35 {
namespace {

bool ref(const GgufFile& f, const std::string& name, TensorInfo& out, std::string& err) {
    const TensorInfo* t = f.find(name);
    if (!t) {
        err = "step35 mtp: the sidecar has no tensor " + name;
        return false;
    }
    out = *t;
    return true;
}

bool block_refs(const GgufFile& f, int layer, const char* suffix, TensorInfo& out, std::string& err) {
    return ref(f, "blk." + std::to_string(layer) + "." + suffix, out, err);
}

}  // namespace

bool load_mtp(const std::string& path, const Pack& pack, MtpPack& out, std::string& err) {
    out = {};
    if (pack.mtp_range.bytes == 0) {
        err = "step35 mtp: the pack has no mtp/gguf sidecar";
        return false;
    }
    GgufFile f(path, pack.mtp_range.offset, pack.mtp_range.bytes);
    out.range_offset = pack.mtp_range.offset;
    out.range_bytes = pack.mtp_range.bytes;
    out.data_off = pack.mtp_range.offset + f.data_start();
    if (!ref(f, "token_embd.weight", out.token_embd, err) || !ref(f, "output.weight", out.output, err) ||
        !ref(f, "output_norm.weight", out.output_norm, err) || !ref(f, "rope_freqs.weight", out.rope_freqs, err))
        return false;
    // n_predict_layers comes from the sidecar metadata (3 on the published pack); block numbers are contiguous
    // from block_count - n_predict (the NextN blocks trail the target's 45 layers).
    const auto& meta = f.metadata();
    auto it = meta.find("step35.nextn_predict_layers");
    if (it == meta.end() || !it->second.is_num() || it->second.num() < 1) {
        err = "step35 mtp: the sidecar has no step35.nextn_predict_layers metadata";
        return false;
    }
    out.n_predict = (int) it->second.num();
    const int first = pack.geo.n_layers;
    for (int k = 0; k < out.n_predict; ++k) {
        MtpBlock b;
        b.layer = first + k;
        const std::string p = "nextn.";
        if (!block_refs(f, b.layer, (p + "eh_proj.weight").c_str(), b.eh_proj, err) ||
            !block_refs(f, b.layer, (p + "enorm.weight").c_str(), b.enorm, err) ||
            !block_refs(f, b.layer, (p + "hnorm.weight").c_str(), b.hnorm, err) ||
            !block_refs(f, b.layer, (p + "shared_head_norm.weight").c_str(), b.shared_head_norm, err) ||
            !block_refs(f, b.layer, (p + "shared_head_head.weight").c_str(), b.shared_head_head, err) ||
            !block_refs(f, b.layer, "attn_norm.weight", b.attn_norm, err) ||
            !block_refs(f, b.layer, "attn_q.weight", b.attn_q, err) ||
            !block_refs(f, b.layer, "attn_k.weight", b.attn_k, err) ||
            !block_refs(f, b.layer, "attn_v.weight", b.attn_v, err) ||
            !block_refs(f, b.layer, "attn_gate.weight", b.attn_gate, err) ||
            !block_refs(f, b.layer, "attn_output.weight", b.attn_output, err) ||
            !block_refs(f, b.layer, "attn_q_norm.weight", b.attn_q_norm, err) ||
            !block_refs(f, b.layer, "attn_k_norm.weight", b.attn_k_norm, err) ||
            !block_refs(f, b.layer, "ffn_norm.weight", b.ffn_norm, err) ||
            !block_refs(f, b.layer, "ffn_gate.weight", b.ffn_gate, err) ||
            !block_refs(f, b.layer, "ffn_up.weight", b.ffn_up, err) ||
            !block_refs(f, b.layer, "ffn_down.weight", b.ffn_down, err))
            return false;
        out.blocks.push_back(std::move(b));
    }
    basalt::log::info("basalt step35", "mtp sidecar: %d NextN blocks (blk.%d-%d), %.2f GiB",
                      out.n_predict, out.blocks.front().layer, out.blocks.back().layer,
                      (double) out.range_bytes / (1ull << 30));
    return true;
}

}  // namespace basalt::models::step35
