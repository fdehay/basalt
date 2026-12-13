// src/models/step35/mtp_test.cpp - the MTP sidecar parser against the real pack (CPU only, no GPU).
#include "models/step35/mtp.hpp"
#include "models/step35/pack.hpp"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    const std::string path = argc >= 2 ? argv[1] : "/home/fdehay/basalt/packs/Step-3.7-Flash-Q3_K_M.basalt";
    basalt::models::step35::Pack pack;
    std::string err;
    if (!basalt::models::step35::open_pack(path, pack, err)) {
        std::printf("load_pack: %s\n", err.c_str());
        return 1;
    }
    basalt::models::step35::MtpPack mtp;
    if (!basalt::models::step35::load_mtp(path, pack, mtp, err)) {
        std::printf("load_mtp: %s\n", err.c_str());
        return 1;
    }
    if (mtp.n_predict != 3 || mtp.blocks.size() != 3) {
        std::printf("FAIL: n_predict=%d blocks=%zu\n", mtp.n_predict, mtp.blocks.size());
        return 1;
    }
    for (const auto& b : mtp.blocks) {
        if (b.layer < pack.geo.n_layers || b.eh_proj.shape.empty() || b.attn_q.shape.empty() ||
            b.ffn_gate.shape.empty() || b.shared_head_head.shape.empty()) {
            std::printf("FAIL: block %d refs incomplete\n", b.layer);
            return 1;
        }
    }
    if (mtp.token_embd.shape.empty() || mtp.output.shape.empty()) {
        std::printf("FAIL: shared tensors incomplete\n");
        return 1;
    }
    std::printf("step35 mtp_test: %d NextN blocks, eh_proj [", mtp.n_predict);
    for (uint64_t d : mtp.blocks[0].eh_proj.shape) std::printf("%llu ", (unsigned long long) d);
    std::printf("] - ok\n");
    return 0;
}
