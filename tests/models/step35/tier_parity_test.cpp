// tests/models/step35/tier_parity_test.cpp - the VRAM expert tier against the host-memory expert source.
//
// The same tokens run through forward_step with the experts copied straight from the host section and through the
// tier's VRAM slots. The bytes are the same, so the logits must be bitwise identical. A second identical step shows
// the cache serving lookups. Usage: step35_tier_parity_test PACK.basalt (exit 77 without a pack or GPU)
#include "basalt/core/loader.hpp"
#include "models/step35/expert_tier.hpp"
#include "models/step35/forward.hpp"
#include "models/step35/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: step35_tier_parity_test PACK.basalt\n");
        return 77;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    const std::string pack = argv[1];
    basalt::models::step35::StepModel model;
    basalt::model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 16;
    req.sessions = 1;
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
    if (!model.ensure_experts(err)) {
        std::printf("experts: %s\n", err.c_str());
        return 1;
    }
    model.set_tier_slots(128);
    if (!model.ensure_tier(err) || !model.tier()) {
        std::printf("tier: %s\n", err.c_str());
        return 1;
    }
    std::printf("tier: %d VRAM slots\n", model.tier()->slots());

    const int T = 8;
    const int32_t tokens[T] = {0, 671, 6102, 294, 8760, 344, 11111, 16};
    basalt::models::step35::KvCache host_kv, tier_kv;
    if (!basalt::models::step35::kv_alloc(model.pack(), 16, host_kv, err) ||
        !basalt::models::step35::kv_alloc(model.pack(), 16, tier_kv, err)) {
        std::printf("kv: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> host_logits, tier_logits;
    if (!basalt::models::step35::forward_step(model.pack(), model.dense(), host_kv, model.experts().data(), tokens, T, 0,
                                              host_logits, err)) {
        std::printf("host forward: %s\n", err.c_str());
        return 1;
    }
    if (!basalt::models::step35::forward_step(model.pack(), model.dense(), tier_kv, model.experts().data(), tokens, T, 0,
                                              tier_logits, err, model.tier())) {
        std::printf("tier forward: %s\n", err.c_str());
        return 1;
    }
    const bool same = host_logits.size() == tier_logits.size() &&
                      std::memcmp(host_logits.data(), tier_logits.data(), host_logits.size() * sizeof(float)) == 0;
    std::printf("host vs tier logits: %s\n", same ? "bitwise identical" : "DIFFERENT");

    const auto before = model.tier()->stats();
    std::vector<float> again;
    basalt::models::step35::KvCache again_kv;
    if (!basalt::models::step35::kv_alloc(model.pack(), 16, again_kv, err)) return 1;
    if (!basalt::models::step35::forward_step(model.pack(), model.dense(), again_kv, model.experts().data(), tokens, T, 0,
                                              again, err, model.tier())) {
        std::printf("second tier forward: %s\n", err.c_str());
        return 1;
    }
    const auto after = model.tier()->stats();
    const bool same_again = again.size() == host_logits.size() &&
                            std::memcmp(again.data(), host_logits.data(), again.size() * sizeof(float)) == 0;
    std::printf("second tier pass: %s; hits +%llu, misses +%llu, %.2f GiB copied\n",
                same_again ? "bitwise identical" : "DIFFERENT", (unsigned long long) (after.hits - before.hits),
                (unsigned long long) (after.misses - before.misses),
                (double) (after.bytes_copied - before.bytes_copied) / (1ull << 30));

    basalt::models::step35::kv_free(host_kv);
    basalt::models::step35::kv_free(tier_kv);
    basalt::models::step35::kv_free(again_kv);
    const bool ok = same && same_again && after.hits > before.hits;
    std::printf("step35 tier parity: %s\n", ok ? "done" : "FAILED");
    return ok ? 0 : 1;
}