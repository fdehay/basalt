// tests/models/step35/restore_test.cpp - Step35 conversation checkpoint/restore roundtrip (serve cache job).
//
// Session A runs prompt -> more continuously. Session B runs the prompt, saves cells + running state at N,
// runs a different tail (overwriting KV), restores cells + pos, then continues with the same `more`:
// its logits at the anchor row must match A's (grouped tolerance stream extension, as in the spec test).
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "models/step35/model.hpp"
#include "models/step35/session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using basalt::models::step35::StepModel;
using basalt::models::step35::StepSession;
namespace model = basalt::model;

std::vector<int32_t> make_tokens(int n, int seed) {
    std::vector<int32_t> t((size_t) n);
    for (int i = 0; i < n; ++i) t[(size_t) i] = (int32_t) ((i * 37 + seed * 11) % 50000);
    return t;
}

bool prefill(StepSession& s, const int32_t* toks, int64_t pos, int n, int chunk) {
    for (int done = 0; done < n;) {
        const int take = std::min(chunk, n - done);
        model::PrefillRequest r;
        r.tokens = toks + done;
        r.n_tokens = take;
        r.pos = pos + done;
        if (!s.prefill_chunk(r).ok()) return false;
        done += take;
    }
    return true;
}

int main(int argc, char** argv) {
    const std::string pack = argc >= 2 ? argv[1] : "/home/fdehay/basalt/packs/Step-3.7-Flash-Q3_K_M.basalt";
    const bool split = argc >= 3 && std::string(argv[2]) == "--split";
    StepModel model;
    basalt::model::LoadRequest req;
    req.paths = {pack};
    req.max_context = split ? 2048 : 16384;
    req.sessions = 1;
    if (split) {
        req.gpus.mode = basalt::program::GpuMode::Split;
        req.gpus.cards.resize(2);
        req.gpus.cards[0].device = req.gpus.cards[0].index = 0;
        req.gpus.cards[1].device = req.gpus.cards[1].index = 1;
        req.gpus.diag_cut = 29;
    }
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

    const int N = split ? 1024 : 8192;
    const int CHUNK = split ? 512 : 2048;
    const auto prompt = make_tokens(N, 7);
    const auto more = make_tokens(384, 42);
    const auto junk = make_tokens(1024, 999);
    const int64_t vocab = model.pack().geo.n_vocab;

    StepSession sess_a(model, pack, req.max_context), sess_b(model, pack, req.max_context);
    if (!prefill(sess_a, prompt.data(), 0, N, CHUNK) || !prefill(sess_a, more.data(), N, 384, 384)) {
        std::printf("A failed\n");
        return 1;
    }
    // B: prefix, checkpoint, scramble, restore, continue identically.
    if (!prefill(sess_b, prompt.data(), 0, N, CHUNK)) {
        std::printf("B prefix failed\n");
        return 1;
    }
    std::vector<basalt::core::ConversationKv> saved;
    if (!sess_b.save_cells(saved, N).ok()) {
        std::printf("save_cells failed\n");
        return 1;
    }
    basalt::core::RunningState rs;
    if (!sess_b.running_state(N, true, rs).ok()) {
        std::printf("running_state failed\n");
        return 1;
    }
    std::printf("saved %zu cells entries; running_state %zu regions (peer %zu), %zu bytes\n", saved.size(),
                rs.regions.size(), rs.peer_regions.size(), rs.bytes());
    if (split) {
        const auto on_device = [](const auto& regions, int device) {
            return !regions.empty() && std::all_of(regions.begin(), regions.end(), [device](const auto& region) {
                cudaPointerAttributes attributes{};
                return cudaPointerGetAttributes(&attributes, region.dev) == cudaSuccess && attributes.device == device;
            });
        };
        if (rs.peer_device != 1 || !on_device(rs.regions, 0) || !on_device(rs.peer_regions, 1)) {
            std::printf("running regions assigned to the wrong GPU\n");
            return 1;
        }
    }
    std::vector<uint8_t> running(rs.bytes());
    std::memcpy(running.data(), rs.head.data(), rs.head.size());
    if (!basalt::core::running_copy_out(rs, running.data(), err)) {
        std::printf("running checkpoint save failed: %s\n", err.c_str());
        return 1;
    }
    model::PrefillRequest scr;
    scr.tokens = junk.data();
    scr.n_tokens = 1024;
    scr.pos = 0;
    if (!sess_b.prefill_chunk(scr).ok() || !sess_b.restore_cells(saved, N).ok() ||
        !basalt::core::running_copy_in(rs, running.data(), err) ||
        !sess_b.running_restored(N, running.data()).ok() || !prefill(sess_b, more.data(), N, 384, 384)) {
        std::printf("restore or continuation failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> la((size_t) vocab), lb((size_t) vocab);
    if (!sess_a.copy_logits(0, la.data()).ok() || !sess_b.copy_logits(0, lb.data()).ok()) {
        std::printf("copy_logits failed\n");
        return 1;
    }
    double num = 0, den = 0;
    int64_t argmax_a = -1, argmax_b = -1;
    for (size_t i = 0; i < la.size(); ++i) {
        if (!std::isfinite(la[i]) || !std::isfinite(lb[i])) {
            std::printf("non-finite restored logit at %zu\n", i);
            return 1;
        }
        num += (double) (la[i] - lb[i]) * (la[i] - lb[i]);
        den += (double) la[i] * la[i];
        if (argmax_a < 0 || la[i] > la[(size_t) argmax_a]) argmax_a = (int64_t) i;
        if (argmax_b < 0 || lb[i] > lb[(size_t) argmax_b]) argmax_b = (int64_t) i;
    }
    const double rel_rms = den > 0 ? std::sqrt(num / den) : 0.0;
    std::printf("logits rel RMS = %.6f, argmax A=%lld B=%lld (match=%d)\n", rel_rms, (long long) argmax_a,
                (long long) argmax_b, (int) (argmax_a == argmax_b));
    const bool ok = split ? std::memcmp(la.data(), lb.data(), la.size() * sizeof(float)) == 0
                          : !saved.empty() && !rs.regions.empty() && argmax_a == argmax_b && rel_rms < 0.01;
    std::printf("step35 restore test: %s\n", ok ? "done" : "FAILED");
    return ok ? 0 : 1;
}
