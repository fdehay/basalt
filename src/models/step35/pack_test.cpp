// src/models/step35/pack_test.cpp - CPU tests for the Step-3.7-Flash pack reader (no GPU).
//
// 1. The real pack (tools/convert): geometry, the 628 non-expert tensors, the 42 MoE layers of experts.layout.
//    Skipped (exit 77) when the pack is absent.
// 2. Synthetic packs, written with the project's own format (basalt/core/model_format.hpp), that open_pack must REFUSE
//    with the exact message: a layout that misses a MoE layer, and a layout whose layers are out of order.
#include "models/step35/pack.hpp"

#include "basalt/core/model_format.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::models::step35;

namespace {

int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail = {}) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s%s%s\n", what, detail.empty() ? "" : " - ", detail.c_str());
    }
}

const char* kPack = "/home/fdehay/basalt/packs/Step-3.7-Flash-Q3_K_M.basalt";

// ---- synthetic packs (the same layout deepseek41's pack tests write) ------------------------------------------------

using SectionSpec = std::pair<std::string, std::vector<uint8_t>>;

struct TempPack {
    std::filesystem::path path;
    ~TempPack() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    std::string str() const {
        const std::u8string u = path.u8string();
        return std::string(reinterpret_cast<const char*>(u.data()), u.size());
    }
};

bool write_pack(const std::filesystem::path& path, const std::vector<SectionSpec>& secs) {
    using namespace basalt::core;
    std::vector<uint8_t> head((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, sizeof kModelMagic);
    h.version = kModelVersion;
    h.n_sections = (uint32_t) secs.size();
    uint64_t off = kSectionAlign;
    std::vector<uint64_t> offs;
    for (size_t i = 0; i < secs.size(); ++i) {
        SectionEntry e{};
        const size_t nlen = secs[i].first.size() < sizeof e.name ? secs[i].first.size() : sizeof e.name;
        std::memcpy(e.name, secs[i].first.data(), nlen);
        e.offset = off;
        e.bytes = secs[i].second.size();
        std::memcpy(head.data() + sizeof(FileHeader) + i * sizeof(SectionEntry), &e, sizeof e);
        offs.push_back(off);
        const uint64_t end = off + e.bytes;
        off = ((end + kSectionAlign - 1) / kSectionAlign) * kSectionAlign;
        if (off == offs.back()) off += kSectionAlign;
    }
    h.file_bytes = off;
    std::memcpy(head.data(), &h, sizeof h);
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write((const char*) head.data(), (std::streamsize) head.size());
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t pos = (uint64_t) f.tellp();
        std::vector<char> pad((size_t) (offs[i] - pos), 0);
        f.write(pad.data(), (std::streamsize) pad.size());
        f.write((const char*) secs[i].second.data(), (std::streamsize) secs[i].second.size());
    }
    const uint64_t end = (uint64_t) f.tellp();
    std::vector<char> tail((size_t) (h.file_bytes - end), 0);
    f.write(tail.data(), (std::streamsize) tail.size());
    return (bool) f;
}

// The step35 geometry block of the real pack, with per-layer arrays of 45 entries.
std::string meta_json(const std::string& layers_override_unused) {
    (void) layers_override_unused;
    std::string heads, kv, swa, ce, cs;
    for (int l = 0; l < 45; ++l) {
        const bool full = (l % 4 == 0);
        const char* sep = l ? "," : "";
        heads += std::string(sep) + (full ? "64" : "96");
        kv += std::string(sep) + "8";
        swa += std::string(sep) + (full ? "false" : "true");
        ce += std::string(sep) + "0.0";
        cs += std::string(sep) + "0.0";
    }
    return "{\"arch\":\"step35\",\"geometry\":{"
           "\"block_count\":45,\"embedding_length\":4096,\"expert_count\":288,\"expert_used_count\":8,"
           "\"expert_feed_forward_length\":1280,\"leading_dense_block_count\":3,\"attention.sliding_window\":512,"
           "\"attention.head_count\":[" + heads + "],"
           "\"attention.head_count_kv\":[" + kv + "],"
           "\"attention.sliding_window_pattern\":[" + swa + "],"
           "\"swiglu_clamp_exp\":[" + ce + "],\"swiglu_clamp_shexp\":[" + cs + "]},"
           "\"tensors\":{}}";
}

std::vector<uint8_t> bytes_of(const std::string& s) { return std::vector<uint8_t>(s.begin(), s.end()); }

// experts.layout with one line per (layer, offset): the layers in the order given
std::string layout_of(const std::vector<int>& layers) {
    std::string s = "# experts v5: layer gu_type d_type offset blob_bytes\n";
    uint64_t off = 0;
    for (int l : layers) {
        s += std::to_string(l) + " 11 12 " + std::to_string(off) + " 64\n";
        off += 64 * 288;
    }
    return s;
}

// Writes a synthetic pack with the given layout and opens it. Returns open_pack's outcome and error.
bool open_synthetic(const std::string& name, const std::string& layout, std::string& err) {
    TempPack tp{std::filesystem::temp_directory_path() / name};
    std::vector<SectionSpec> secs = {
        {"meta", bytes_of(meta_json(""))},
        {"gguf", std::vector<uint8_t>(64, 0)},
        {"experts", std::vector<uint8_t>(64ull * 288 * 45, 0)},
        {"experts.layout", bytes_of(layout)},
    };
    if (!write_pack(tp.path, secs)) {
        err = "could not write the synthetic pack";
        return false;
    }
    Pack p;
    return open_pack(tp.str(), p, err);
}

void expect_refused(const std::string& name, const std::string& layout, const char* needle, const char* label) {
    std::string err;
    const bool ok = open_synthetic(name, layout, err);
    check(!ok && err.find(needle) != std::string::npos, label, ok ? "unexpectedly accepted" : err);
}

std::vector<int> moe_layers(int skip = -1) {
    std::vector<int> v;
    for (int l = 3; l < 45; ++l)
        if (l != skip) v.push_back(l);
    return v;
}

// ---- the real pack ---------------------------------------------------------------------------------------------------

int test_real_pack() {
    std::ifstream probe(kPack, std::ios::binary);
    if (!probe) {
        std::printf("SKIP: pack not present (%s)\n", kPack);
        return 77;
    }
    Pack p;
    std::string err;
    if (!open_pack(kPack, p, err)) {
        check(false, "the real pack opens", err);
        return 1;
    }
    const Geometry& g = p.geo;
    check(g.n_layers == 45 && g.n_embd == 4096 && g.n_expert == 288 && g.n_used == 8, "scalars: 45 layers, 4096, 288/8");
    check(g.n_ff_exp == 1280 && g.n_dense_leading == 3 && g.window == 512, "expert width 1280, 3 dense layers, window 512");
    check(g.context_length == 262144, "context 262144");
    check(g.weight_scale == 3.0f && g.weight_norm, "router scale 3.0, renormalized");
    check((int) g.n_head.size() == 45 && (int) g.is_swa.size() == 45 && (int) g.clamp_exp.size() == 45,
          "every per-layer array has 45 entries");

    int full = 0;
    for (int l = 0; l < 45; ++l) full += !g.is_swa[(size_t) l];
    check(full == 12 && !g.is_swa[0] && !g.is_swa[44] && g.is_swa[1], "12 full layers (0,4,...,44), the rest SWA");
    check(g.n_head[0] == 64 && g.n_head[1] == 96 && g.n_head[44] == 64, "heads 64 on full, 96 on SWA");
    bool kv_ok = true;
    for (int l = 0; l < 45; ++l) kv_ok = kv_ok && g.n_head_kv[(size_t) l] == 8;
    check(kv_ok, "8 KV heads on every layer");
    check(g.clamp_exp[43] == 7.0f && g.clamp_shexp[44] == 16.0f && g.clamp_exp[0] == 0.0f, "SwiGLU clamp on layers 43-44 only");

    check(p.tensors.size() == 628, "628 non-expert tensors", std::to_string(p.tensors.size()));
    const TensorRef* q = p.find(0, "attn_q.weight");
    check(q && q->type == 11 && q->shape.size() == 2 && q->shape[0] == 4096 && q->shape[1] == 8192,
          "blk.0.attn_q.weight is Q3_K [4096, 8192]");
    const TensorRef* emb = p.find("token_embd.weight");
    check(emb && emb->type == 11 && emb->shape[1] == 128896, "token_embd.weight is Q3_K over 128896 rows");
    check(p.find(3, "ffn_gate_exps.weight") == nullptr, "routed expert blobs are not in the tensor table");

    check(p.experts.size() == 42, "42 MoE layers in experts.layout", std::to_string(p.experts.size()));
    if (p.experts.size() == 42) {
        check(p.experts.front().layer == 3 && p.experts.back().layer == 44, "MoE layers run 3..44");
        const ExpertLayer& e = p.experts.front();
        check(e.gu_type == 11 && e.d_type == 12, "gate/up Q3_K, down Q4_K");
        check(e.blob_bytes == 7454720ull, "blob = 288 experts x 25920 bytes", std::to_string(e.blob_bytes));
    }
    check(p.experts_range.bytes > 0, "the experts section is present");
    const auto* mtp_meta = p.file.meta().get("mtp");
    if (mtp_meta && mtp_meta->type != basalt::core::Json::Type::Null)
        check(!p.mtp_range.empty() && p.mtp_range.bytes == 3707276416ull, "the MTP NextN sidecar",
              p.mtp_range.empty() ? "missing" : std::to_string(p.mtp_range.bytes));
    const auto* vision_meta = p.file.meta().get("vision");
    if (vision_meta && vision_meta->type != basalt::core::Json::Type::Null)
        check(!p.vision_range.empty() && p.vision_range.bytes == 3972828768ull, "the Step3VL projector sidecar",
              p.vision_range.empty() ? "missing" : std::to_string(p.vision_range.bytes));
    return g_fail ? 1 : 0;
}

// ---- refusals (synthetic) ----------------------------------------------------------------------------------------------

void test_refusals() {
    // a layout that misses one MoE layer (44): 41 lines where 42 are required
    expect_refused("s35_missing_layer.basalt", layout_of(moe_layers(44)), "experts.layout lists 41 layers, the model has 42",
                   "a layout missing layer 44 is refused");
    // the right count, but layer 10 appears where 9 was expected: 42 lines, not consecutive
    std::vector<int> swapped = moe_layers();
    std::swap(swapped[6], swapped[7]);
    expect_refused("s35_out_of_order.basalt", layout_of(swapped), "experts.layout layer 10 where 9 was expected",
                   "a layout out of order is refused");
}

}  // namespace

int main() {
    const int real = test_real_pack();
    test_refusals();
    if (real == 77 && g_fail == 0) return 77;
    if (g_fail == 0) std::printf("step35 pack: all checks passed\n");
    return g_fail ? 1 : 0;
}
