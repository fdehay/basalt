// tests/models/step35/longprompt_parity_test.cpp - a 8192-token prompt prefilled through one StepSession at the
// process's BASALT_STEP35_CHUNK size, printing a last-row logit checksum. Run twice with different chunk sizes
// (512 vs 2048 vs 8192) and compare: chunk-size invariance must hold bitwise (identical kernels per row/entry
// regardless of chunking; boundaries are multiples of the 8-row attention group). Single session per process by
// design: the session parity test holds several live sessions and cannot fit large-chunk workspaces.
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "models/step35/model.hpp"
#include "models/step35/session.hpp"

#include <memory>
#include <string>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s PACK.basalt\n", argv[0]);
        return 77;
    }
    const char* pack = argv[1];
    basalt::models::step35::StepModel model;
    basalt::model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 512;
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
    auto ar = model.attach(req, sessions);
    if (!ar.ok() || sessions.size() != 1) {
        std::printf("attach: %s\n", ar.message.c_str());
        return 1;
    }
    if (!model.ensure_experts(err)) {
        std::printf("experts: %s\n", err.c_str());
        return 1;
    }
    const char* pn = std::getenv("PROMPT_N");
    const int prompt_n = pn ? std::max(1, std::atoi(pn)) : 8192;
    const char* ps = std::getenv("PROMPT_SEED");
    const int prompt_seed = ps ? std::atoi(ps) : 37;
    std::vector<int32_t> lp((size_t) prompt_n);
    for (int i = 0; i < prompt_n; ++i) lp[(size_t) i] = (int32_t) (((i + prompt_seed) * 37) % 50000);
    basalt::models::step35::StepSession ls(model, pack, prompt_n + 512);
    const auto prep = ls.prepare();
    if (!prep.ok()) {
        std::printf("longprompt prepare failed: %s\n", prep.message.c_str());
        return 1;
    }
    const char* ce = std::getenv("BASALT_STEP35_CHUNK");
    const int lchunk = std::max(1, std::min(ce ? std::atoi(ce) : 512, 8192));
    std::printf("longprompt chunk size: %d\n", lchunk);
    for (int off = 0; off < prompt_n; off += lchunk) {
        basalt::model::PrefillRequest r;
        r.tokens = lp.data() + off;
        r.n_tokens = std::min(lchunk, prompt_n - off);
        r.pos = off;
        const auto rr = ls.prefill_chunk(r);
        if (!rr.ok()) {
            std::printf("longprompt prefill at %d failed: %s\n", off, rr.message.c_str());
            return 1;
        }
    }
    std::vector<float> ll((size_t) model.desc().n_vocab);
    // On-device head: d_logits_ holds the last row; copy_logits(0) reads it back.
    if (!ls.copy_logits(0, ll.data()).ok()) {
        std::printf("longprompt copy_logits failed\n");
        return 1;
    }
    double sum = 0.0;
    for (float v : ll) sum += (double) v;
    const long argmax = (long) (std::max_element(ll.begin(), ll.end()) - ll.begin());
    std::printf("longprompt checksum: sum=%.10f argmax=%ld\n", sum, argmax);
    if (const char* out_path = std::getenv("LONGPROMPT_OUT")) {
        FILE* f = std::fopen(out_path, "wb");
        if (f) {
            std::fwrite(ll.data(), sizeof(float), ll.size(), f);
            std::fclose(f);
        }
    }
    return 0;
}
