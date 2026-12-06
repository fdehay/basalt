// tests/models/step35/prefix_parity_test.cpp - the Step-3.7-Flash prefix (embedding + layers 0..3) against the fork.
//
// The reference is the llama.cpp step3.7 fork's eval-callback capture in design/reference/moe, for 6 tokens of
// "The capital of France is": the residual into layer 3's FFN (ffn_inp-3), the FFN input (ffn_norm-3), the routed and
// shared outputs, and the layer output (l_out-3 = ffn_inp + moe + shared).
//
// The engine path quantizes activations to Q8_1 for every projection, so the F32 reference differs by the measured
// activation-quantization cost. The MoE outputs are also checked against the Q8_1-aware references, which isolate the
// kernel math from that cost.
//
// Usage: step35_prefix_parity_test PACK.basalt REF_DIR   (exit 77 without a pack, reference or GPU)
#include "basalt/core/model_file.hpp"
#include "models/step35/forward.hpp"
#include "models/step35/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr int T = 6;
constexpr int D = 4096;

int g_fail = 0;

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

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
    double ref_max = 0.0;
};

Diff diff_of(const std::vector<float>& got, const std::vector<float>& ref) {
    Diff d;
    long double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = std::fabs((double) got[i] - ref[i]);
        d.max_abs = std::max(d.max_abs, e);
        d.ref_max = std::max(d.ref_max, std::fabs((double) ref[i]));
        se += (long double) e * e;
        sr += (long double) ref[i] * ref[i];
    }
    d.rel_rms = sr > 0 ? std::sqrt((double) (se / sr)) : 0.0;
    return d;
}

void report(const char* what, const Diff& d) {
    std::printf("%-24s max abs %.4e  rel RMS %.4e  (max |ref| %.4e)\n", what, d.max_abs, d.rel_rms, d.ref_max);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: step35_prefix_parity_test PACK.basalt REF_DIR\n");
        return 77;
    }
    const std::string pack_path = argv[1];
    const std::string ref = std::string(argv[2]) + "/";
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }

    std::vector<int32_t> tokens;
    if (!read_bin(ref + "layer3.tokens.i32", tokens, T)) {
        const int32_t known[T] = {0, 671, 6102, 294, 8760, 344};
        tokens.assign(known, known + T);
    }
    std::vector<float> ref_ffninp, ref_in, ref_moe, ref_shared, ref_lout, ref_moe_q81, ref_shared_q81;
    if (!read_bin(ref + "layer3.ffninp.f32", ref_ffninp, T * D) || !read_bin(ref + "layer3.in.f32", ref_in, T * D) ||
        !read_bin(ref + "layer3.moe.f32", ref_moe, T * D) || !read_bin(ref + "layer3.shared.f32", ref_shared, T * D) ||
        !read_bin(ref + "layer3.lout.f32", ref_lout, T * D)) {
        std::printf("SKIP: the layer-3 reference is incomplete in %s\n", ref.c_str());
        return 77;
    }
    const bool have_q81 = read_bin(ref + "layer3.moe.q8_1.f32", ref_moe_q81, T * D) &&
                          read_bin(ref + "layer3.shared.q8_1.f32", ref_shared_q81, T * D);

    basalt::models::step35::Pack p;
    std::string err;
    if (!basalt::models::step35::open_pack(pack_path, p, err)) {
        std::printf("open: %s\n", err.c_str());
        return 77;
    }
    // The router and shared expert are dense and load with the rest; the routed experts stay in the experts section.
    {
        int l = -1;
        if (!basalt::models::step35::is_dense_tensor("blk.3.ffn_gate_inp.weight", l) || l != 3 ||
            !basalt::models::step35::is_dense_tensor("blk.3.exp_probs_b.bias", l) ||
            !basalt::models::step35::is_dense_tensor("blk.3.ffn_gate_shexp.weight", l) ||
            basalt::models::step35::is_dense_tensor("blk.3.ffn_gate_exps.weight", l)) {
            std::printf("the dense load selection is wrong\n");
            ++g_fail;
        }
    }
    const basalt::models::step35::ExpertLayer* el = nullptr;
    for (const auto& e : p.experts) if (e.layer == 3) el = &e;
    if (!el) {
        std::printf("no layer-3 experts in the pack\n");
        return 1;
    }

    // the tensors of layers 0..3 and the embedding, on the device
    std::map<std::string, basalt::models::step35::DevTensor> dense;
    for (const auto& [name, t] : p.tensors) {
        bool want = name == "token_embd.weight";
        if (name.rfind("blk.", 0) == 0) {
            const size_t dot = name.find('.', 4);
            const int l = dot == std::string::npos ? -1 : std::atoi(name.substr(4, dot - 4).c_str());
            want = want || (l >= 0 && l <= 3);
        }
        if (!want) continue;
        std::vector<uint8_t> bytes;
        if (!basalt::core::read_range(basalt::core::FileRange(pack_path, t.offset, t.bytes), bytes, err)) {
            std::printf("read %s: %s\n", name.c_str(), err.c_str());
            return 1;
        }
        basalt::models::step35::DevTensor d;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        d.device = 0;
        CK(cudaMalloc(&d.ptr, d.bytes));
        CK(cudaMemcpy(d.ptr, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        dense.emplace(name, std::move(d));
    }

    const uint64_t expert_span = el->blob_bytes * (uint64_t) p.geo.n_expert;
    std::vector<uint8_t> experts((size_t) expert_span);
    if (!basalt::core::read_range_at(p.experts_range, el->offset, experts.data(), expert_span, err)) {
        std::printf("experts read: %s\n", err.c_str());
        return 1;
    }
    void* d_experts = nullptr;
    CK(cudaMalloc(&d_experts, (size_t) expert_span));
    CK(cudaMemcpy(d_experts, experts.data(), (size_t) expert_span, cudaMemcpyHostToDevice));

    basalt::models::step35::PrefixOutput out;
    if (!basalt::models::step35::forward_prefix(p, dense, tokens.data(), T, (const uint8_t*) d_experts, out, err)) {
        std::printf("forward: %s\n", err.c_str());
        return 1;
    }

    const Diff d_inp = diff_of(out.ffn_inp, ref_ffninp);
    const Diff d_norm = diff_of(out.ffn_norm, ref_in);
    const Diff d_lout = diff_of(out.lout, ref_lout);
    report("ffn_inp vs fork F32", d_inp);
    report("ffn_norm vs fork F32", d_norm);
    report("l_out vs fork F32", d_lout);
    const Diff d_moe = diff_of(out.moe, ref_moe), d_shared = diff_of(out.shared, ref_shared);
    report("routed vs fork F32", d_moe);
    report("shared vs fork F32", d_shared);
    Diff d_moe_q, d_shared_q;
    if (have_q81) {
        // These references were built from the fork's ffn_norm; the prefix's own ffn_norm carries the attention's
        // activation-quantization cost, so they are reported, not gated here (step35_moe_parity_test gates the MoE
        // math on the same input).
        d_moe_q = diff_of(out.moe, ref_moe_q81);
        d_shared_q = diff_of(out.shared, ref_shared_q81);
        report("routed vs Q8_1 ref*", d_moe_q);
        report("shared vs Q8_1 ref*", d_shared_q);
    }
    // The F32 references include the activation-quantization cost of every projection; the bars are the measured ones.
    if (d_inp.rel_rms > 5e-3 || d_norm.rel_rms > 3e-2 || d_lout.rel_rms > 5e-3) ++g_fail;

    std::printf("step35 prefix parity: %s\n", g_fail ? "FAILED" : "done");
    return g_fail ? 1 : 0;
}