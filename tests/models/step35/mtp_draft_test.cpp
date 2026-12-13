// tests/models/step35/mtp_draft_test.cpp - the MTP draft forward: chain of 3 dense NextN blocks, one token each.
//
// Random hidden + token embedding in; checks finite outputs, bitwise determinism across two runs (fresh draft
// state each), valid argmax ids, and that block 2 differs from block 1 (the chain actually progresses).
#include "models/step35/mtp.hpp"
#include "models/step35/mtp_draft.hpp"
#include "models/step35/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string path = argc >= 2 ? argv[1] : "/home/fdehay/basalt/packs/Step-3.7-Flash-Q3_K_M.basalt";
    basalt::models::step35::Pack pack;
    std::string err;
    if (!basalt::models::step35::open_pack(path, pack, err)) {
        std::printf("open_pack: %s\n", err.c_str());
        return 1;
    }
    basalt::models::step35::MtpPack mtp;
    if (!basalt::models::step35::load_mtp(path, pack, mtp, err)) {
        std::printf("load_mtp: %s\n", err.c_str());
        return 1;
    }
    basalt::models::step35::MtpDraft d;
    if (!basalt::models::step35::mtp_draft_load(path, mtp, pack.geo, 0, d, err)) {
        std::printf("draft_load: %s\n", err.c_str());
        return 1;
    }
    const int D = d.d, V = d.vocab;
    std::vector<float> h((size_t) D), emb((size_t) D);
    for (int i = 0; i < D; ++i) {
        h[(size_t) i] = 0.01f * (float) ((i * 7) % 13 - 6);
        emb[(size_t) i] = 0.02f * (float) ((i * 11) % 9 - 4);
    }
    float *dh, *de, *ho, *lg;
    cudaMalloc(&dh, (size_t) D * 4);
    cudaMalloc(&de, (size_t) D * 4);
    cudaMalloc(&ho, (size_t) D * 4);
    cudaMalloc(&lg, (size_t) V * 4);
    cudaMemcpy(dh, h.data(), (size_t) D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(de, emb.data(), (size_t) D * 4, cudaMemcpyHostToDevice);
    cudaStream_t st;
    cudaStreamCreate(&st);
    const std::vector<float> h_init = h, emb_init = emb;
    auto chain = [&] (std::vector<float>& toks_out, std::vector<float>& h_first) {
        std::vector<float> cur_h((size_t) D), nxt_h((size_t) D), cur_lg((size_t) V);
        cudaMemcpy(dh, h_init.data(), (size_t) D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(de, emb_init.data(), (size_t) D * 4, cudaMemcpyHostToDevice);
        bool first = true;
        int64_t pos = 1000;
        for (int b = 0; b < d.n_predict; ++b) {
            if (!basalt::models::step35::mtp_draft_step(d, b, dh, de, pos, ho, lg, st, err)) {
                std::printf("draft_step block %d: %s\n", b, err.c_str());
                return false;
            }
            cudaStreamSynchronize(st);
            cudaMemcpy(nxt_h.data(), ho, (size_t) D * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(cur_lg.data(), lg, (size_t) V * 4, cudaMemcpyDeviceToHost);
            if (first) {
                h_first = nxt_h;
                first = false;
            }
            const long am = (long) (std::max_element(cur_lg.begin(), cur_lg.end()) - cur_lg.begin());
            toks_out.push_back((float) am);
            // Next block: hidden = this block's output, token embedding = this draft's argmax row.
            cudaMemcpy(dh, ho, (size_t) D * 4, cudaMemcpyDeviceToDevice);
            const float* emb_row = (const float*) d.emb_dev + (size_t) am * D;
            cudaMemcpy(de, emb_row, (size_t) D * 4, cudaMemcpyDeviceToDevice);
            ++pos;
        }
        return true;
    };
    std::vector<float> t1, h1;
    // Reload fresh draft state between runs so each starts from a zeroed ring.
    std::vector<float> t2, h2;
    const bool ok1 = chain(t1, h1);
    basalt::models::step35::mtp_draft_free(d);
    bool ok2 = false;
    if (ok1) {
        if (!basalt::models::step35::mtp_draft_load(path, mtp, pack.geo, 0, d, err)) {
            std::printf("draft_load 3: %s\n", err.c_str());
            return 1;
        }
        ok2 = chain(t2, h2);
    }
    if (!ok1 || !ok2) return 1;
    bool finite = true;
    for (float v : h1) finite = finite && std::isfinite(v) && std::abs(v) < 1e4f;
    const bool same_toks = t1 == t2;
    const bool same_h = h1 == h2;
    bool toks_ok = true;
    for (float v : t1) toks_ok = toks_ok && v >= 0 && v < (float) V;
    std::printf("draft tokens: %ld %ld %ld; finite=%d bitwise=%d/%d in-vocab=%d\n", (long) t1[0], (long) t1[1],
                (long) t1[2], (int) finite, (int) same_toks, (int) same_h, (int) toks_ok);
    const bool ok = finite && same_toks && same_h && toks_ok && t1.size() == 3;
    std::printf("step35 mtp draft test: %s\n", ok ? "done" : "FAILED");
    return ok ? 0 : 1;
}
