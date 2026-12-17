// Run one session per process to fit large workspaces. Use PROMPT_N=513 or 6144 to exercise C3.
// Save a reference with LONGPROMPT_OUT, then rerun with LONGPROMPT_REF and a different chunk size.
// The fixture contains full logit rows after prefill and after one continuation token.
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "models/step35/model.hpp"
#include "models/step35/session.hpp"

#include <memory>
#include <string>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s PACK.basalt\n", argv[0]);
        return 77;
    }
    const char* pack = argv[1];
    basalt::models::step35::StepModel model;
    basalt::model::LoadRequest req;
    const char* ce = std::getenv("PREFILL_ROWS");
    const int lchunk = std::clamp(ce ? std::atoi(ce) : 8,
                                  1, basalt::models::step35::kStep35MaxStep);
    req.step35_prefill_rows = lchunk;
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
    const size_t vocab = (size_t) model.desc().n_vocab;
    std::vector<float> ll(2 * vocab);
    const int last_step = (prompt_n - 1) % lchunk + 1;
    const auto head_rows = [](int rows) { return rows <= basalt::models::step35::kStep35MmvqCols ? rows : 1; };
    const int window = model.pack().geo.window;
    const int before_window = window - (prompt_n - last_step);
    // A step crossing the SWA boundary returns logit rows from both sub-steps.
    const int last_row = before_window > 0 && before_window < last_step
                             ? head_rows(before_window) + head_rows(last_step - before_window) - 1
                             : head_rows(last_step) - 1;
    if (!ls.copy_logits(last_row, ll.data()).ok()) {
        std::printf("longprompt copy_logits failed\n");
        return 1;
    }
    const int32_t next = 42;
    basalt::model::DecodeRequest continuation;
    continuation.tokens = &next;
    continuation.n_tokens = 1;
    continuation.pos = prompt_n;
    const auto decoded = ls.decode_window(continuation);
    if (!decoded.ok() || !ls.copy_logits(0, ll.data() + vocab).ok()) {
        std::printf("longprompt continuation failed: %s\n", decoded.message.c_str());
        return 1;
    }
    for (size_t i = 0; i < ll.size(); ++i) {
        if (!std::isfinite(ll[i])) {
            std::printf("longprompt non-finite logit at row %zu token %zu\n", i / vocab, i % vocab);
            return 1;
        }
    }
    if (const char* path = std::getenv("LONGPROMPT_REF")) {
        std::vector<float> ref(ll.size());
        FILE* f = std::fopen(path, "rb");
        if (!f) {
            std::perror(path);
            return 1;
        }
        const bool valid = std::fread(ref.data(), sizeof(float), ref.size(), f) == ref.size() &&
                           std::fgetc(f) == EOF && !std::ferror(f);
        std::fclose(f);
        if (!valid) {
            std::printf("longprompt invalid reference: %s\n", path);
            return 1;
        }
        for (size_t i = 0; i < ll.size(); ++i) {
            if (std::memcmp(&ll[i], &ref[i], sizeof(float)) != 0) {
                std::printf("longprompt mismatch at row %zu token %zu: %.9g vs %.9g\n",
                            i / vocab, i % vocab, ll[i], ref[i]);
                return 1;
            }
        }
        std::printf("longprompt prefill and continuation match bitwise\n");
    }
    if (const char* out_path = std::getenv("LONGPROMPT_OUT")) {
        FILE* f = std::fopen(out_path, "wb");
        if (!f) {
            std::perror(out_path);
            return 1;
        }
        const size_t written = std::fwrite(ll.data(), sizeof(float), ll.size(), f);
        if (std::fclose(f) != 0 || written != ll.size()) {
            std::printf("longprompt failed writing %s\n", out_path);
            return 1;
        }
    }
    return 0;
}
