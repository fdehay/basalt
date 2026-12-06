// tests/models/step35/full_parity_test.cpp - the full Step-3.7-Flash forward against the fork's last-token logits.
//
// All 45 layers, the dense FFNs of layers 0-2 and the 42 MoE layers, with the routed experts read from the pack's
// experts section in host memory (the correctness-first expert source; the tier replaces it). The reference is the
// llama.cpp step3.7 fork's logits for "The capital of France is" (design/reference/logits/paris.logits.f32).
//
// Usage: step35_full_parity_test PACK.basalt REF_ROOT   (exit 77 without a pack, reference or GPU)
#include "basalt/core/model_file.hpp"
#include "models/step35/forward.hpp"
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: step35_full_parity_test PACK.basalt REF_ROOT\n");
        return 77;
    }
    const std::string pack_path = argv[1];
    const std::string root = std::string(argv[2]) + "/";
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }

    std::vector<int32_t> tokens;
    if (!read_bin(root + "moe/layer3.tokens.i32", tokens, T)) {
        const int32_t known[T] = {0, 671, 6102, 294, 8760, 344};
        tokens.assign(known, known + T);
    }
    std::vector<float> ref;
    if (!read_bin(root + "logits/paris.logits.f32", ref, 128896)) {
        std::printf("SKIP: the logits reference is missing in %s\n", root.c_str());
        return 77;
    }

    basalt::models::step35::Pack p;
    std::string err;
    if (!basalt::models::step35::open_pack(pack_path, p, err)) {
        std::printf("open: %s\n", err.c_str());
        return 77;
    }

    std::map<std::string, basalt::models::step35::DevTensor> dense;
    for (const auto& [name, t] : p.tensors) {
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
    std::printf("loaded %zu dense tensors (%.2f GiB)\n", dense.size(),
                [&] { size_t n = 0; for (const auto& [_, d] : dense) n += d.bytes; return (double) n / (1ull << 30); }());

    std::vector<uint8_t> experts((size_t) p.experts_range.bytes);
    if (!basalt::core::read_range(p.experts_range, experts, err)) {
        std::printf("experts read: %s\n", err.c_str());
        return 1;
    }
    std::printf("loaded the experts section (%.2f GiB)\n", (double) experts.size() / (1ull << 30));

    std::vector<float> logits;
    const auto t0 = std::chrono::steady_clock::now();
    if (!basalt::models::step35::forward_full(p, dense, tokens.data(), T, experts.data(), logits, err)) {
        std::printf("forward: %s\n", err.c_str());
        return 1;
    }
    const double fwd_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("forward: %.2f s for %d tokens\n", fwd_s, T);
    const float* last = logits.data() + (size_t) (T - 1) * p.geo.n_vocab;
    double se = 0.0, sr = 0.0, max_abs = 0.0;
    for (int i = 0; i < p.geo.n_vocab; ++i) {
        const double d = (double) last[i] - ref[(size_t) i];
        se += d * d;
        sr += (double) ref[(size_t) i] * ref[(size_t) i];
        max_abs = std::max(max_abs, std::fabs(d));
    }
    const double rel = std::sqrt(se / sr);
    std::vector<int> order((size_t) p.geo.n_vocab);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](int a, int b) { return last[a] > last[b]; });
    std::vector<int> ref_order((size_t) p.geo.n_vocab);
    std::iota(ref_order.begin(), ref_order.end(), 0);
    std::partial_sort(ref_order.begin(), ref_order.begin() + 5, ref_order.end(),
                      [&](int a, int b) { return ref[(size_t) a] > ref[(size_t) b]; });
    int top5 = 0;
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) top5 += order[(size_t) i] == ref_order[(size_t) j];
    std::printf("last-token logits: max abs %.4e, rel RMS %.4e\n", max_abs, rel);
    std::printf("top-1: got %d (%.4f), reference %d (%.4f); top-5 overlap %d/5\n", order[0], last[order[0]],
                ref_order[0], ref[(size_t) ref_order[0]], top5);
    if (order[0] != ref_order[0]) ++g_fail;
    std::printf("step35 full parity: %s\n", g_fail ? "FAILED" : "done");
    return g_fail ? 1 : 0;
}