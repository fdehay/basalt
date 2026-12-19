// tests/models/step35/split_parity_test.cpp - a two-card layer split against the one-card forward.
//
// The one-card run reads its experts straight from the host section. The split runs layers [0, cut) on card 0 and
// [cut, n_layers) on card 1, with a tier per card, and must produce bitwise identical logits: the split only moves the
// same rows between cards. A session over the split checks the adapter path too.
// Usage: step35_split_parity_test PACK.basalt [CUT] (exit 77 without a pack or two GPUs)
#include "basalt/core/loader.hpp"
#include "models/step35/expert_tier.hpp"
#include "models/step35/forward.hpp"
#include "models/step35/model.hpp"
#include "models/step35/session.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace basalt;
using namespace basalt::models::step35;

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: step35_split_parity_test PACK.basalt [CUT]\n");
        return 77;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("SKIP: needs two GPUs\n");
        return 77;
    }
    const std::string pack = argv[1];
    const int cut = argc > 2 ? std::atoi(argv[2]) : 0;   // 0: the standard split cut from the layer bytes and free VRAM
    const int T = 8;
    const int32_t tokens[T] = {0, 671, 6102, 294, 8760, 344, 11111, 16};
    const int32_t next = 11111;

    std::vector<float> ref_prefill, ref_decode;
    {
        StepModel model;
        model::LoadRequest req;
        req.paths = {pack};
        req.max_context = 16;
        req.sessions = 1;
        req.pool_workers = -1;  // disable the CPU pool for bitwise GPU-path parity checks
        core::LoadPlan reads;
        std::vector<std::unique_ptr<model::ModelSession>> sessions;
        auto pr = model.plan(req, reads, sessions);
        if (!pr.ok()) {
            std::printf("one-card plan: %s\n", pr.message.c_str());
            return 1;
        }
        std::string err;
        core::Loader loader;
        if (!loader.run(reads, err) || !model.ensure_experts(err)) {
            std::printf("one-card load: %s\n", err.c_str());
            return 1;
        }
        KvCache kv;
        if (!kv_alloc(model.pack(), 16, kv, err)) {
            std::printf("one-card kv: %s\n", err.c_str());
            return 1;
        }
        if (!forward_step(model.pack(), model.dense(), kv, model.experts().data(), tokens, T, 0, ref_prefill, err) ||
            !forward_step(model.pack(), model.dense(), kv, model.experts().data(), &next, 1, T, ref_decode, err)) {
            std::printf("one-card forward: %s\n", err.c_str());
            return 1;
        }
        kv_free(kv);
        std::printf("one-card reference: %zu logits per row\n", ref_prefill.size() / T);
    }

    StepModel model;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 16;
    req.sessions = 1;
    req.pool_workers = -1;  // disable the CPU pool for bitwise GPU-path parity checks
    req.gpus.mode = program::GpuMode::Split;
    req.gpus.cards.resize(2);
    req.gpus.cards[0].device = 0;
    req.gpus.cards[0].index = 0;
    req.gpus.cards[1].device = 1;
    req.gpus.cards[1].index = 1;
    if (cut > 0) req.gpus.diag_cut = cut;
    core::LoadPlan reads;
    std::vector<std::unique_ptr<model::ModelSession>> sessions;
    auto pr = model.plan(req, reads, sessions);
    if (!pr.ok()) {
        std::printf("split plan: %s\n", pr.message.c_str());
        return 1;
    }
    std::printf("split: %s; %s\n", model.gpu_report(0).c_str(), model.gpu_report(1).c_str());
    std::string err;
    core::Loader loader;
    if (!loader.run(reads, err) || !model.ensure_experts(err)) {
        std::printf("split load: %s\n", err.c_str());
        return 1;
    }
    model.set_tier_slots(64);
    if (!model.ensure_tier(err)) {
        std::printf("split tiers: %s\n", err.c_str());
        return 1;
    }
    for (int d = 0; d < 2; ++d) {
        Step35ExpertTier* t = model.tier_for_device(d);
        std::printf("card %d: tier %s\n", d, t ? std::to_string(t->slots()).c_str() : "MISSING");
        if (!t) return 1;
    }
    std::vector<Step35ExpertTier*> tiers((size_t) model.pack().geo.n_layers, nullptr);
    for (int l = 0; l < model.pack().geo.n_layers; ++l)
        if (model.pack().geo.is_moe(l)) tiers[(size_t) l] = model.tier_for_device(model.layer_devices()[(size_t) l]);

    KvCache kv;
    if (!kv_alloc(model.pack(), 16, kv, err, &model.layer_devices())) {
        std::printf("split kv: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> split_prefill, split_decode;
    if (!forward_step(model.pack(), model.dense(), kv, model.experts().data(), tokens, T, 0, split_prefill, err,
                      model.tier(), &model.layer_devices(), &tiers) ||
        !forward_step(model.pack(), model.dense(), kv, model.experts().data(), &next, 1, T, split_decode, err,
                      model.tier(), &model.layer_devices(), &tiers)) {
        std::printf("split forward: %s\n", err.c_str());
        return 1;
    }
    kv_free(kv);
    const bool fwd_ok = same(ref_prefill, split_prefill) && same(ref_decode, split_decode);
    std::printf("split forward vs one card: prefill %s, decode %s\n", same(ref_prefill, split_prefill) ? "bitwise" : "DIFF",
                same(ref_decode, split_decode) ? "bitwise" : "DIFF");

    StepSession session(model, pack, 16, model.layer_devices());
    auto sr = session.prepare();
    if (!sr.ok()) {
        std::printf("split session prepare: %s\n", sr.message.c_str());
        return 1;
    }
    model::PrefillRequest pre;
    pre.tokens = tokens;
    pre.n_tokens = T;
    pre.pos = 0;
    auto rr = session.prefill_chunk(pre);
    if (!rr.ok()) {
        std::printf("split session prefill: %s\n", rr.message.c_str());
        return 1;
    }
    std::vector<float> session_prefill((size_t) model.pack().geo.n_vocab);
    if (!session.copy_logits(T - 1, session_prefill.data()).ok()) {
        std::printf("split session copy_logits failed\n");
        return 1;
    }
    model::DecodeRequest dec;
    dec.tokens = &next;
    dec.n_tokens = 1;
    dec.pos = T;
    auto dr = session.decode_window(dec);
    std::vector<float> session_decode((size_t) model.pack().geo.n_vocab);
    if (!dr.ok() || !session.copy_logits(0, session_decode.data()).ok()) {
        std::printf("split session decode: %s\n", dr.message.c_str());
        return 1;
    }
    const std::vector<float> ref_pre_last(ref_prefill.end() - model.pack().geo.n_vocab, ref_prefill.end());
    const bool session_ok = same(ref_pre_last, session_prefill) && same(ref_decode, session_decode);
    std::printf("split session vs one card: prefill %s, decode %s\n",
                same(ref_pre_last, session_prefill) ? "bitwise" : "DIFF",
                same(ref_decode, session_decode) ? "bitwise" : "DIFF");

    const bool ok = fwd_ok && session_ok;
    std::printf("step35 split parity: %s\n", ok ? "done" : "FAILED");
    return ok ? 0 : 1;
}