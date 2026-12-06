// tests/models/step35/moe_parity_test.cpp - one MoE layer of Step-3.7-Flash against the fork's captured reference.
//
// Layer 3, the first MoE layer, with its real pack tensors: the router and shared expert from the dense section, and the
// 288 routed experts' native Q3_K/Q4_K blobs from the experts section (one layer on the card). The reference is the
// llama.cpp step3.7 fork's eval-callback capture in design/reference/moe (6 tokens of "The capital of France is").
//
// Checks:
//   - the router logits, sigmoid probabilities, top-8 ids and weights against the capture;
//   - the routed output (8 experts per token, weighted) against ffn_moe_out-3;
//   - the shared expert against ffn_shared_out-3.
//
// Usage: step35_moe_parity_test PACK.basalt REF_DIR [LAYER]   (exit 77 without a pack, reference or GPU)
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "models/step35/kernels/ops.hpp"
#include "models/step35/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int T = 6;
constexpr int D = 4096;
constexpr int NE = 288;
constexpr int K = 8;
constexpr int FF = 1280;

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

bool read_tensor(const std::string& pack, const basalt::models::step35::TensorRef& t, std::vector<uint8_t>& out,
                 std::string& err) {
    return basalt::core::read_range(basalt::core::FileRange(pack, t.offset, t.bytes), out, err);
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
    std::printf("%-22s max abs %.4e  rel RMS %.4e  (max |ref| %.4e)\n", what, d.max_abs, d.rel_rms, d.ref_max);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: step35_moe_parity_test PACK.basalt REF_DIR [LAYER]\n");
        return 77;
    }
    const std::string pack_path = argv[1];
    const std::string ref = std::string(argv[2]) + "/";
    const int kLayer = argc > 3 ? std::atoi(argv[3]) : 3;
    const std::string lp = "layer" + std::to_string(kLayer) + ".";

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }

    std::vector<float> x, ref_logits, ref_probs, ref_probsb, ref_moe, ref_shared;
    std::vector<int32_t> ref_topk;
    if (!read_bin(ref + lp + "in.f32", x, T * D) || !read_bin(ref + lp + "logits.f32", ref_logits, T * NE) ||
        !read_bin(ref + lp + "probs.f32", ref_probs, T * NE) ||
        !read_bin(ref + lp + "probsb.f32", ref_probsb, T * NE) ||
        !read_bin(ref + lp + "topk.i32", ref_topk, T * K) ||
        !read_bin(ref + lp + "moe.f32", ref_moe, T * D) ||
        !read_bin(ref + lp + "shared.f32", ref_shared, T * D)) {
        std::printf("SKIP: the layer-3 reference is incomplete in %s\n", ref.c_str());
        return 77;
    }
    // A Q8_1-aware reference: the same dequantized weights and the kernel's activation quantization, accumulated in
    // double. It separates the kernel's correctness from the activation-quantization cost against the fork's F32 capture.
    std::vector<float> ref_moe_q81, ref_shared_q81;
    const bool have_q81 = read_bin(ref + lp + "moe.q8_1.f32", ref_moe_q81, T * D) &&
                          read_bin(ref + lp + "shared.q8_1.f32", ref_shared_q81, T * D);
    std::vector<std::vector<float>> ref_exp(K);
    bool have_exp = true;
    for (int k = 0; k < K; ++k)
        have_exp = have_exp && read_bin(ref + lp + "tok0.expert" + std::to_string(k) + ".q8_1.f32", ref_exp[k], D);

    basalt::models::step35::Pack p;
    std::string err;
    if (!basalt::models::step35::open_pack(pack_path, p, err)) {
        std::printf("open: %s\n", err.c_str());
        return 77;
    }
    const auto& g = p.geo;
    if (g.n_layers <= kLayer || g.n_embd != D || g.n_expert != NE || g.n_used != K || g.n_ff_exp != FF) {
        std::printf("unexpected geometry\n");
        return 1;
    }
    const basalt::models::step35::ExpertLayer* el = nullptr;
    for (const auto& e : p.experts) if (e.layer == kLayer) el = &e;
    if (!el) {
        std::printf("no experts.layout entry for layer %d\n", kLayer);
        return 1;
    }
    const float clamp_exp = g.clamp_exp[(size_t) kLayer];
    const float clamp_shexp = g.clamp_shexp[(size_t) kLayer];
    const size_t gate_bytes = basalt::kernels::native_mmvq_weight_bytes(el->gu_type, D, FF);
    const size_t up_bytes = gate_bytes;
    const size_t down_bytes = basalt::kernels::native_mmvq_weight_bytes(el->d_type, FF, D);
    if (gate_bytes + up_bytes + down_bytes != el->blob_bytes) {
        std::printf("blob layout mismatch: %zu + %zu + %zu != %llu\n", gate_bytes, up_bytes, down_bytes,
                    (unsigned long long) el->blob_bytes);
        return 1;
    }

    const auto need = [&](int layer, const char* suffix) -> const basalt::models::step35::TensorRef* {
        const auto* t = p.find(layer, suffix);
        if (!t) std::printf("missing tensor blk.%d.%s\n", layer, suffix);
        return t;
    };
    const auto* t_router = need(kLayer, "ffn_gate_inp.weight");
    const auto* t_bias = need(kLayer, "exp_probs_b.bias");
    const auto* t_sg = need(kLayer, "ffn_gate_shexp.weight");
    const auto* t_su = need(kLayer, "ffn_up_shexp.weight");
    const auto* t_sd = need(kLayer, "ffn_down_shexp.weight");
    if (!t_router || !t_bias || !t_sg || !t_su || !t_sd) return 1;

    std::vector<uint8_t> router_w, bias_w, sg_w, su_w, sd_w;
    if (!read_tensor(pack_path, *t_router, router_w, err) || !read_tensor(pack_path, *t_bias, bias_w, err) ||
        !read_tensor(pack_path, *t_sg, sg_w, err) || !read_tensor(pack_path, *t_su, su_w, err) ||
        !read_tensor(pack_path, *t_sd, sd_w, err)) {
        std::printf("read: %s\n", err.c_str());
        return 1;
    }
    if (t_router->type != 0 || t_bias->type != 0 || router_w.size() != (size_t) D * NE * 4 ||
        bias_w.size() != (size_t) NE * 4) {
        std::printf("unexpected router tensor types or sizes\n");
        return 1;
    }

    const uint64_t expert_span = el->blob_bytes * (uint64_t) NE;
    std::vector<uint8_t> experts((size_t) expert_span);
    if (!basalt::core::read_range_at(p.experts_range, el->offset, experts.data(), expert_span, err)) {
        std::printf("experts read: %s\n", err.c_str());
        return 1;
    }

    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    float *dx = nullptr, *d_logits = nullptr, *d_w = nullptr, *d_shared = nullptr;
    int32_t* d_ids = nullptr;
    CK(cudaMalloc(&dx, (size_t) T * D * sizeof(float)));
    CK(cudaMalloc(&d_logits, (size_t) T * NE * sizeof(float)));
    CK(cudaMalloc(&d_w, (size_t) T * K * sizeof(float)));
    CK(cudaMalloc(&d_ids, (size_t) T * K * sizeof(int32_t)));
    CK(cudaMalloc(&d_shared, (size_t) T * D * sizeof(float)));
    CK(cudaMemcpyAsync(dx, x.data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice, st));

    void *d_router = nullptr, *d_bias = nullptr;
    CK(cudaMalloc(&d_router, router_w.size()));
    CK(cudaMalloc(&d_bias, bias_w.size()));
    CK(cudaMemcpyAsync(d_router, router_w.data(), router_w.size(), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_bias, bias_w.data(), bias_w.size(), cudaMemcpyHostToDevice, st));

    uint8_t* d_experts = nullptr;
    CK(cudaMalloc(&d_experts, (size_t) expert_span));
    CK(cudaMemcpyAsync(d_experts, experts.data(), (size_t) expert_span, cudaMemcpyHostToDevice, st));

    const auto upload = [&](const std::vector<uint8_t>& h, void** d) {
        if (cudaMalloc(d, h.size()) != cudaSuccess) return false;
        if (cudaMemcpyAsync(*d, h.data(), h.size(), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        return true;
    };
    void *d_sg = nullptr, *d_su = nullptr, *d_sd = nullptr;
    if (!upload(sg_w, &d_sg) || !upload(su_w, &d_su) || !upload(sd_w, &d_sd)) {
        std::printf("upload of the shared expert failed\n");
        return 1;
    }

    basalt::kernels::RouterArgs ra;
    ra.n_expert = NE;
    ra.n_embd = D;
    ra.k = K;
    ra.weight_scale = g.weight_scale;
    ra.gate = basalt::kernels::RouterGate::Sigmoid;
    basalt::kernels::router(dx, (const float*) d_router, (const float*) d_bias, T, ra, d_logits, d_ids, d_w, st);

    std::vector<float> logits((size_t) T * NE), weights((size_t) T * K);
    std::vector<int32_t> ids((size_t) T * K);
    CK(cudaMemcpyAsync(logits.data(), d_logits, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(weights.data(), d_w, weights.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));

    std::vector<float> probs((size_t) T * NE);
    for (size_t i = 0; i < probs.size(); ++i) probs[i] = 1.0f / (1.0f + std::exp(-logits[i]));
    int id_bad = 0;
    double w_err = 0.0;
    for (int t = 0; t < T; ++t) {
        double sum = 0.0;
        for (int k = 0; k < K; ++k) {
            const int e = ids[(size_t) t * K + k];
            if (e != ref_topk[(size_t) t * K + k]) ++id_bad;
            sum += ref_probs[(size_t) t * NE + e];
        }
        for (int k = 0; k < K; ++k) {
            const int e = ids[(size_t) t * K + k];
            const double want = ref_probs[(size_t) t * NE + e] / (sum + 1e-20) * g.weight_scale;
            w_err = std::max(w_err, std::fabs(want - weights[(size_t) t * K + k]));
        }
    }
    int bias_bad = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<int> order(NE);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return ref_probsb[(size_t) t * NE + a] > ref_probsb[(size_t) t * NE + b];
        });
        for (int k = 0; k < K; ++k)
            if (order[(size_t) k] != ids[(size_t) t * K + k]) ++bias_bad;
    }
    report("router logits", diff_of(logits, ref_logits));
    report("router probs", diff_of(probs, ref_probs));
    std::printf("%-22s %d of %d differ\n", "router top-8 ids", id_bad, T * K);
    std::printf("%-22s %d of %d differ\n", "ids vs biased probs", bias_bad, T * K);
    std::printf("%-22s max abs %.4e\n", "router weights", w_err);
    if (id_bad || bias_bad) ++g_fail;

    const size_t xq_bytes = basalt::kernels::native_q8_1_bytes(D, 1);
    const size_t hq_bytes = basalt::kernels::native_q8_1_bytes(FF, 1);
    void *xq = nullptr, *hq = nullptr;
    float *d_gate = nullptr, *d_up = nullptr, *d_y = nullptr, *d_h = nullptr;
    CK(cudaMalloc(&xq, xq_bytes));
    CK(cudaMalloc(&hq, hq_bytes));
    CK(cudaMalloc(&d_gate, FF * sizeof(float)));
    CK(cudaMalloc(&d_up, FF * sizeof(float)));
    CK(cudaMalloc(&d_y, D * sizeof(float)));
    if ((clamp_exp > 0.0f || clamp_shexp > 0.0f) && cudaMalloc(&d_h, (size_t) T * FF * sizeof(float)) != cudaSuccess) {
        std::printf("clamp scratch alloc failed\n");
        return 1;
    }

    std::vector<float> moe((size_t) T * D, 0.0f), y((size_t) D);
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < T; ++t) {
        basalt::kernels::native_quantize_q8_1(dx + (size_t) t * D, xq, D, 1, st);
        // the shared expert
        basalt::kernels::native_mmvq(t_sg->type, d_sg, xq, d_gate, D, FF, 1, st);
        basalt::kernels::native_mmvq(t_su->type, d_su, xq, d_up, D, FF, 1, st);
        if (clamp_shexp > 0.0f) {
            basalt::models::step35::kernels::swiglu_postclamp(d_gate, d_up, clamp_shexp, d_h, FF, st);
            basalt::kernels::native_quantize_q8_1(d_h, hq, FF, 1, st);
        } else {
            basalt::kernels::native_swiglu_quantize_q8_1(d_gate, d_up, hq, FF, 1, st);
        }
        basalt::kernels::native_mmvq(t_sd->type, d_sd, hq, d_shared + (size_t) t * D, FF, D, 1, st);
        // the routed experts
        for (int k = 0; k < K; ++k) {
            const int e = ids[(size_t) t * K + k];
            const float w = weights[(size_t) t * K + k];
            const uint8_t* blob = d_experts + (size_t) e * el->blob_bytes;
            basalt::kernels::native_mmvq(el->gu_type, blob, xq, d_gate, D, FF, 1, st);
            basalt::kernels::native_mmvq(el->gu_type, blob + gate_bytes, xq, d_up, D, FF, 1, st);
            if (clamp_exp > 0.0f) {
                basalt::models::step35::kernels::swiglu_postclamp(d_gate, d_up, clamp_exp, d_h, FF, st);
                basalt::kernels::native_quantize_q8_1(d_h, hq, FF, 1, st);
            } else {
                basalt::kernels::native_swiglu_quantize_q8_1(d_gate, d_up, hq, FF, 1, st);
            }
            basalt::kernels::native_mmvq(el->d_type, blob + gate_bytes + up_bytes, hq, d_y, FF, D, 1, st);
            CK(cudaMemcpyAsync(y.data(), d_y, D * sizeof(float), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (t == 0 && have_exp) {
                const Diff de = diff_of(y, ref_exp[k]);
                std::printf("token 0 expert %d (id %3d): max abs %.3e rel %.3e\n", k, e, de.max_abs, de.rel_rms);
                if (de.rel_rms > 1e-3) ++g_fail;
            }
            for (int d = 0; d < D; ++d) moe[(size_t) t * D + d] += w * y[(size_t) d];
        }
    }
    CK(cudaStreamSynchronize(st));
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> shared((size_t) T * D);
    CK(cudaMemcpy(shared.data(), d_shared, shared.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const Diff dm = diff_of(moe, ref_moe), ds = diff_of(shared, ref_shared);
    report("routed vs fork F32", dm);
    report("shared vs fork F32", ds);
    Diff dmq, dsq;
    if (have_q81) {
        dmq = diff_of(moe, ref_moe_q81);
        dsq = diff_of(shared, ref_shared_q81);
        report("routed vs Q8_1 ref", dmq);
        report("shared vs Q8_1 ref", dsq);
    } else {
        std::printf("no Q8_1-aware reference in %s: only the F32 comparison is made\n", ref.c_str());
    }
    for (int t = 0; t < T; ++t) {
        const std::vector<float> gm(moe.begin() + (size_t) t * D, moe.begin() + (size_t) (t + 1) * D);
        const std::vector<float> rm(ref_moe.begin() + (size_t) t * D, ref_moe.begin() + (size_t) (t + 1) * D);
        const std::vector<float> gs(shared.begin() + (size_t) t * D, shared.begin() + (size_t) (t + 1) * D);
        const std::vector<float> rs(ref_shared.begin() + (size_t) t * D, ref_shared.begin() + (size_t) (t + 1) * D);
        const Diff a = diff_of(gm, rm), b = diff_of(gs, rs);
        std::printf("token %d: routed max %.3e rel %.3e | shared max %.3e rel %.3e\n", t, a.max_abs, a.rel_rms,
                    b.max_abs, b.rel_rms);
    }
    std::printf("layer %d MoE + shared, %d tokens: %.1f ms\n", kLayer, T, ms);
    if (have_q81) {
        if (dmq.rel_rms > 1e-3 || dsq.rel_rms > 1e-3) ++g_fail;
    } else if (dm.rel_rms > 2e-2 || ds.rel_rms > 2e-2) {
        ++g_fail;
    }

    std::printf("step35 MoE parity: %s\n", g_fail ? "FAILED" : "done");
    return g_fail ? 1 : 0;
}