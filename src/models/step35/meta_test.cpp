// src/models/step35/meta_test.cpp - CPU tests for the Step-3.7-Flash metadata rules (no GPU).
//
// 1. The real Q3_K_M shard 1, when present: its scalars, per-layer arrays and derived layouts.
//    Skipped (exit 77) when the file is absent, so the test runs only where the pack is downloaded.
// 2. A synthetic GGUF with a truncated per-layer array: validate_meta must refuse it with the exact message.
#include "models/step35/meta.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using basalt::GgufFile;
using basalt::MetaValue;
using namespace basalt::models::step35;

namespace {

int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail = {}) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s%s%s\n", what, detail.empty() ? "" : " - ", detail.c_str());
    }
}

const char* kRealShard =
    "/home/fdehay/.cache/huggingface/hub/models--stepfun-ai--Step-3.7-Flash-GGUF/snapshots/"
    "0b69336d2fd2adfdef9c66e425f7778196c31482/Q3_K_M/Step-3.7-flash-Q3_K_M-00001-of-00003.gguf";

// ---- a minimal GGUF v3 writer: metadata only, no tensors -----------------------------------------------------------

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
// GGUF value types used here: 4 = u32, 8 = string, 9 = array.  Element types: 4 = u32, 7 = bool, 8 = string.
void kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
    put_str(b, k);
    put<uint32_t>(b, 8);
    put_str(b, v);
}
void kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
    put_str(b, k);
    put<uint32_t>(b, 4);
    put<uint32_t>(b, v);
}
void kv_u32_array(std::vector<uint8_t>& b, const std::string& k, uint32_t n, uint32_t v) {
    put_str(b, k);
    put<uint32_t>(b, 9);
    put<uint32_t>(b, 4);
    put<uint64_t>(b, n);
    for (uint32_t i = 0; i < n; ++i) put<uint32_t>(b, v);
}
void kv_bool_array(std::vector<uint8_t>& b, const std::string& k, uint32_t n) {
    put_str(b, k);
    put<uint32_t>(b, 9);
    put<uint32_t>(b, 7);
    put<uint64_t>(b, n);
    for (uint32_t i = 0; i < n; ++i) put<uint8_t>(b, (uint8_t) (i % 4 != 0));
}

// A valid step35 header with `layers` layers; `head_entries` sets the length of attention.head_count (the rule under test).
std::string write_synthetic(const std::string& path, uint32_t layers, uint32_t head_entries) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 0);             // tensors
    put<uint64_t>(b, 13);            // metadata entries
    kv_str(b, "general.architecture", "step35");
    kv_u32(b, "step35.block_count", layers);
    kv_u32(b, "step35.embedding_length", 4096);
    kv_u32(b, "step35.expert_count", 288);
    kv_u32(b, "step35.expert_used_count", 8);
    kv_u32(b, "step35.expert_feed_forward_length", 1280);
    kv_u32(b, "step35.leading_dense_block_count", 3);
    kv_u32(b, "step35.attention.sliding_window", 512);
    kv_u32_array(b, "step35.attention.head_count", head_entries, 96);
    kv_u32_array(b, "step35.attention.head_count_kv", layers, 8);
    kv_bool_array(b, "step35.attention.sliding_window_pattern", layers);
    kv_u32_array(b, "step35.swiglu_clamp_exp", layers, 0);
    kv_u32_array(b, "step35.swiglu_clamp_shexp", layers, 0);
    b.resize((b.size() + 31) / 32 * 32);   // the data section starts at the next 32-byte boundary (GGUF default alignment)
    std::ofstream(path, std::ios::binary).write((const char*) b.data(), (std::streamsize) b.size());
    return path;
}

void test_synthetic_truncated_array() {
    const std::string path = "/tmp/step35_meta_selftest.gguf";
    // 45 layers declared, but the head count array carries only 44 entries.
    write_synthetic(path, 45, 44);
    GgufFile g(path);
    const std::string err = validate_meta(g);
    const std::string want =
        "step35.attention.head_count has 44 entries, block_count is 45";
    check(err == want, "truncated head_count refused with the exact message", "got: '" + err + "'");
    std::remove(path.c_str());
}

void test_synthetic_valid() {
    const std::string path = "/tmp/step35_meta_selftest_ok.gguf";
    write_synthetic(path, 45, 45);
    GgufFile g(path);
    check(validate_meta(g).empty(), "a complete synthetic header validates", "got: '" + validate_meta(g) + "'");
    const auto d = describe_meta(g);
    check(d.arch == "step35" && d.n_layers == 45 && d.n_expert == 288 && d.n_expert_used == 8 && d.n_ff_exp == 1280,
          "describe_meta reads the scalars of the synthetic header");
    std::remove(path.c_str());
}

// The real shard: the values the design document fixes (audited on 2026-06-22).
int test_real_shard() {
    std::ifstream probe(kRealShard, std::ios::binary);
    if (!probe) {
        std::printf("SKIP: real shard not present (%s)\n", kRealShard);
        return 77;
    }
    GgufFile g(kRealShard);
    check(validate_meta(g).empty(), "real shard validates", "got: '" + validate_meta(g) + "'");

    const auto d = describe_meta(g);
    check(d.n_layers == 45, "block_count = 45");
    check(d.n_embd == 4096, "embedding_length = 4096");
    check(d.n_expert == 288 && d.n_expert_used == 8, "288 experts, top-8");
    check(d.n_ff_exp == 1280, "expert feed-forward = 1280");
    check(d.context_length == 262144, "context_length = 262144");
    check(d.n_vocab == 128896, "vocabulary = 128896");

    const MetaValue* hc = g.get("step35.attention.head_count");
    const MetaValue* hkv = g.get("step35.attention.head_count_kv");
    const MetaValue* swa = g.get("step35.attention.sliding_window_pattern");
    const MetaValue* ce = g.get("step35.swiglu_clamp_exp");
    const MetaValue* cs = g.get("step35.swiglu_clamp_shexp");
    if (!hc || !hkv || !swa || !ce || !cs) {
        check(false, "per-layer arrays present");
        return 1;
    }
    bool full_ok = true, kv_ok = true, clamp_ok = true;
    int full = 0;
    for (int il = 0; il < 45; ++il) {
        const bool is_full = (il % 4 == 0);   // audit: layers 0,4,...,44 are full, the rest SWA
        full += is_full;
        const uint64_t heads = hc->items[(size_t) il].u;
        if (heads != (is_full ? 64u : 96u)) full_ok = false;
        if (hkv->items[(size_t) il].u != 8) kv_ok = false;
        if (swa->items[(size_t) il].is_num() && (swa->items[(size_t) il].u != 0) == is_full) full_ok = false;
        // clamp non-zero only on the last two layers (audit: exp 7.0, shexp 16.0)
        const bool clamped = il >= 43;
        const double e = ce->items[(size_t) il].f, s = cs->items[(size_t) il].f;
        if (clamped ? (e != 7.0 || s != 16.0) : (e != 0.0 || s != 0.0)) clamp_ok = false;
    }
    check(full == 12, "12 full layers (0,4,...,44)", "got " + std::to_string(full));
    check(full_ok, "head_count is 64 on full layers and 96 on SWA layers, sliding_window_pattern matches");
    check(kv_ok, "head_count_kv = 8 on every layer");
    check(clamp_ok, "SwiGLU clamp = 7.0 / 16.0 on layers 43-44 only");
    return g_fail ? 1 : 0;
}

}  // namespace

int main() {
    test_synthetic_valid();
    test_synthetic_truncated_array();
    const int real = test_real_shard();
    if (real == 77 && g_fail == 0) return 77;
    if (g_fail == 0) std::printf("step35 meta: all checks passed\n");
    return g_fail ? 1 : 0;
}
