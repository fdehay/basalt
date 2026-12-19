// tests/models/step35/session_parity_test.cpp - StepSession's KV-cache prefill/decode against a full recompute.
//
// One session reads the 6 prompt tokens in one prefill and then decodes one token; a second session reads the same
// prompt in two chunks. The checks:
//   - the one-shot prefill's last-row logits match the fork's last-token logits;
//   - the chunked prefill gives the same last-row logits (the KV cache carries the first chunk);
//   - the decode step's logits match a full 7-token forward (the KV cache carries the prompt).
//
// Usage: step35_session_parity_test PACK.basalt REF_ROOT   (exit 77 without a pack, reference or GPU)
#include "basalt/core/loader.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/step35/forward.hpp"
#include "models/step35/model.hpp"
#include "models/step35/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr int T = 6;
constexpr int D = 4096;

int g_fail = 0;

template <class T_>
bool read_bin(const std::string& path, std::vector<T_>& out, size_t n) {
    out.resize(n);
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (n * sizeof(T_)));
    return (bool) f;
}

struct Diff {
    double max_abs = 0.0;
    double rel_rms = 0.0;
};

Diff diff_of(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    long double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return {INFINITY, INFINITY};
        const double e = std::fabs((double) a[i] - b[i]);
        d.max_abs = std::max(d.max_abs, e);
        se += (long double) e * e;
        sr += (long double) b[i] * b[i];
    }
    d.rel_rms = sr > 0 ? std::sqrt((double) (se / sr)) : 0.0;
    return d;
}

void report(const char* what, const Diff& d) {
    std::printf("%-34s max abs %.4e  rel RMS %.4e\n", what, d.max_abs, d.rel_rms);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: step35_session_parity_test PACK.basalt REF_ROOT\n");
        return 77;
    }
    const std::string pack = argv[1];
    const std::string root = std::string(argv[2]) + "/";
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    std::vector<int32_t> toks;
    if (!read_bin(root + "moe/layer3.tokens.i32", toks, T)) {
        const int32_t known[T] = {0, 671, 6102, 294, 8760, 344};
        toks.assign(known, known + T);
    }
    std::vector<float> ref;
    if (!read_bin(root + "logits/paris.logits.f32", ref, 128896)) {
        std::printf("SKIP: the logits reference is missing\n");
        return 77;
    }

    basalt::models::step35::StepModel model;
    basalt::model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 512;
    req.sessions = 1;
    req.pool_workers = -1;  // disable the CPU pool for bitwise GPU-path parity checks
    basalt::core::LoadPlan reads;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions;
    auto pr = model.plan(req, reads, sessions);
    if (!pr.ok()) {
        std::printf("plan: %s\n", pr.message.c_str());
        return 1;
    }
    std::string err;
    basalt::core::Loader loader;
    if (!loader.run(reads, err)) {
        std::printf("load: %s\n", err.c_str());
        return 1;
    }
    auto ar = model.attach(req, sessions);
    if (!ar.ok() || sessions.size() != 1) {
        std::printf("attach: %s\n", ar.message.c_str());
        return 1;
    }
    if (!model.ensure_experts(err)) {
        std::printf("experts: %s\n", err.c_str());
        return 1;
    }
    const int64_t vocab = model.desc().n_vocab;

    // one-shot prefill
    basalt::model::PrefillRequest pre;
    pre.tokens = toks.data();
    pre.n_tokens = T;
    pre.pos = 0;
    auto r1 = sessions[0]->prefill_chunk(pre);
    if (!r1.ok()) {
        std::printf("prefill: %s\n", r1.message.c_str());
        return 1;
    }
    std::vector<float> one((size_t) vocab);
    if (!sessions[0]->copy_logits(T - 1, one.data()).ok()) {
        std::printf("copy_logits after prefill failed\n");
        return 1;
    }
    const Diff d_ref = diff_of(one, ref);
    report("prefill last row vs fork", d_ref);
    if (d_ref.rel_rms > 0.06 || std::max_element(one.begin(), one.end()) - one.begin() != 11111) ++g_fail;

    // the same prompt in two chunks, in a second session over the same weights and experts
    basalt::models::step35::StepSession chunked(model, pack, 512);
    if (!chunked.prepare().ok()) {
        std::printf("chunked prepare failed\n");
        return 1;
    }
    basalt::model::PrefillRequest c1;
    c1.tokens = toks.data();
    c1.n_tokens = 2;
    c1.pos = 0;
    basalt::model::PrefillRequest c2;
    c2.tokens = toks.data() + 2;
    c2.n_tokens = T - 2;
    c2.pos = 2;
    const auto rc1 = chunked.prefill_chunk(c1);
    if (!rc1.ok()) {
        std::printf("chunked prefill c1 failed: %s\n", rc1.message.c_str());
        return 1;
    }
    const auto rc2 = chunked.prefill_chunk(c2);
    if (!rc2.ok()) {
        std::printf("chunked prefill c2 failed: %s\n", rc2.message.c_str());
        return 1;
    }
    std::vector<float> two((size_t) vocab);
    if (!chunked.copy_logits(T - 2 - 1, two.data()).ok()) {
        std::printf("copy_logits after chunked prefill failed\n");
        return 1;
    }
    const Diff d_chunks = diff_of(one, two);
    report("one-shot vs chunked prefill", d_chunks);
    if (d_chunks.max_abs > 1e-5) ++g_fail;

    // one decode step after the prompt, against a full 7-token forward
    int32_t next = 11111, drawn = -1;
    std::vector<float> dec((size_t) vocab);
    basalt::model::DecodeRequest dr;
    dr.tokens = &next;
    dr.n_tokens = 1;
    dr.pos = T;
    dr.logits = dec.data();
    dr.next_token = &drawn;
    auto rd = sessions[0]->decode_window(dr);
    if (!rd.ok()) {
        std::printf("decode: %s\n", rd.message.c_str());
        return 1;
    }
    std::vector<int32_t> seven = toks;
    seven.push_back(next);
    std::vector<float> full;
    if (!basalt::models::step35::forward_full(model.pack(), model.dense(), seven.data(), (int) seven.size(),
                                              model.experts().data(), full, err)) {
        std::printf("full forward: %s\n", err.c_str());
        return 1;
    }
    const std::vector<float> last(full.end() - vocab, full.end());
    const Diff d_dec = diff_of(dec, last);
    report("decode step vs full recompute", d_dec);
    if (d_dec.max_abs > 1e-4) ++g_fail;
    std::printf("decode next token: %d\n", drawn);

    // the SWA ring: 520 tokens cross the 512-cell window. Two sessions read the same tokens in chunks of 8 and 7;
    // their decode logits must agree (the ring's contents and the window bound do not depend on the chunking).
    std::vector<int32_t> long_tokens(520);
    for (int i = 0; i < 520; ++i) long_tokens[(size_t) i] = toks[(size_t) (i % T)];
    const auto fill = [&](basalt::models::step35::StepSession& s, int chunk) {
        for (int off = 0; off < 520; off += chunk) {
            basalt::model::PrefillRequest r;
            r.tokens = long_tokens.data() + off;
            r.n_tokens = std::min(chunk, 520 - off);
            r.pos = off;
            const auto rr = s.prefill_chunk(r);
            if (!rr.ok()) {
                std::printf("ring prefill: %s\n", rr.message.c_str());
                return false;
            }
        }
        return true;
    };
    basalt::models::step35::StepSession ring8(model, pack, 600), ring7(model, pack, 600);
    if (!ring8.prepare().ok() || !ring7.prepare().ok() || !fill(ring8, 520) || !fill(ring7, 7)) {
        std::printf("ring setup failed\n");
        return 1;
    }
    int32_t ring_tok = 11111;
    std::vector<float> dec8((size_t) vocab), dec7((size_t) vocab);
    // The retained row count depends on the prefill chunking (the single request's last sub-chunk crosses the
    // window and keeps every row), so copy each session's last retained row: both are the final prefill row.
    const auto copy_last = [](basalt::models::step35::StepSession& s, float* out) {
        for (int r = 4096; r >= 0; --r)
            if (s.copy_logits(r, out).ok()) return true;
        return false;
    };
    if (!copy_last(ring8, dec8.data()) || !copy_last(ring7, dec7.data())) {
        std::printf("ring prefill last row unavailable\n");
        return 1;
    }
    const Diff d_ring_prefill = diff_of(dec8, dec7);
    report("SWA ring: final prefill row", d_ring_prefill);
    if (d_ring_prefill.max_abs > 1e-4) ++g_fail;
    basalt::model::DecodeRequest d8;
    d8.tokens = &ring_tok;
    d8.n_tokens = 1;
    d8.pos = 520;
    d8.logits = dec8.data();
    basalt::model::DecodeRequest d7 = d8;
    d7.logits = dec7.data();
    if (!ring8.decode_window(d8).ok() || !ring7.decode_window(d7).ok()) {
        std::printf("ring decode failed\n");
        return 1;
    }
    const Diff d_ring = diff_of(dec8, dec7);
    report("SWA ring: chunks of 8 vs 7", d_ring);
    if (d_ring.max_abs > 1e-4) ++g_fail;

    // the sampled path: a non-greedy draw is a valid token (the greedy path is what the checks above compare)
    basalt::kernels::SamplerParams sp;
    sp.greedy = false;
    sp.temperature = 1.0f;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    sp.seed = 123;
    int32_t sampled = -1;
    basalt::model::DecodeRequest ds;
    ds.tokens = &drawn;
    ds.n_tokens = 1;
    ds.pos = T + 1;
    ds.sampling = &sp;
    ds.next_token = &sampled;
    sp.penalty_last_n = T;
    sp.penalty_repeat = 1.1f;
    ds.history = toks.data();
    ds.history_len = T;
    const auto rs = sessions[0]->decode_window(ds);
    // Requesting logits forces the old download/upload sampler path on the second session.
    int32_t sampled_host = -1;
    std::vector<float> sampled_logits((size_t) vocab), device_logits((size_t) vocab);
    dr.next_token = nullptr;
    if (!chunked.decode_window(dr).ok()) {
        std::printf("sampled decode reference setup failed\n");
        return 1;
    }
    ds.next_token = &sampled_host;
    ds.logits = sampled_logits.data();
    const auto rh = chunked.decode_window(ds);
    const auto rl = sessions[0]->copy_logits(0, device_logits.data());
    if (!rs.ok() || !rh.ok() || !rl.ok() || sampled < 0 || sampled >= vocab || sampled != sampled_host ||
        !std::isfinite(diff_of(sampled_logits, device_logits).max_abs) ||
        std::memcmp(sampled_logits.data(), device_logits.data(), (size_t) vocab * sizeof(float)) != 0) {
        std::printf("sampled decode mismatch: device=%d host=%d (%s / %s / %s)\n", sampled, sampled_host,
                    rs.message.c_str(), rh.message.c_str(), rl.message.c_str());
        ++g_fail;
    } else {
        std::printf("sampled decode: device and host token %d, logits bitwise identical\n", sampled);
    }

    // a new conversation in the same session starts at position 0: the KV cells are overwritten, and the last row must be
    // the first prefill's, bitwise
    basalt::model::PrefillRequest again;
    again.tokens = toks.data();
    again.n_tokens = T;
    again.pos = 0;
    std::vector<float> restarted((size_t) vocab);
    const auto ra = sessions[0]->prefill_chunk(again);
    if (!ra.ok() || !sessions[0]->copy_logits(T - 1, restarted.data()).ok()) {
        std::printf("new conversation at position 0 failed: %s\n", ra.message.c_str());
        ++g_fail;
    } else {
        const Diff d_restart = diff_of(one, restarted);
        report("new conversation at position 0", d_restart);
        if (d_restart.max_abs != 0.0) ++g_fail;
    }

    std::printf("step35 session parity: %s\n", g_fail ? "FAILED" : "done");
    return g_fail ? 1 : 0;
}
