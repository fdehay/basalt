// tests/models/step35/ops_parity_test.cpp - the Step-3.7-Flash glue kernels against a double-precision reference.
// moe_combine is checked bitwise against the forward's per-entry add_scaled loop (the grouped-prefill gate).
// Exit 77 without a GPU.
#include "basalt/kernels/dense_ops.hpp"
#include "models/step35/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    const int T = 3, NH = 12, HD = 128;
    std::mt19937 g(1234);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<float> out((size_t) T * NH * HD), gate((size_t) T * NH);
    for (float& x : out) x = U(g);
    for (float& x : gate) x = 4.0f * U(g);
    const std::vector<float> orig = out;

    float *d_out = nullptr, *d_gate = nullptr;
    if (cudaMalloc(&d_out, out.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_gate, gate.size() * sizeof(float)) != cudaSuccess)
        return 1;
    cudaMemcpy(d_out, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gate, gate.data(), gate.size() * sizeof(float), cudaMemcpyHostToDevice);
    basalt::models::step35::kernels::head_gate_scale(d_out, d_gate, T, NH, HD, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 1;
    cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double worst = 0.0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h) {
            const double s = 1.0 / (1.0 + std::exp(-(double) gate[(size_t) t * NH + h]));
            for (int d = 0; d < HD; ++d) {
                const size_t i = ((size_t) t * NH + h) * HD + d;
                worst = std::fmax(worst, std::fabs(orig[i] * s - out[i]));
            }
        }
    std::printf("head_gate_scale: max abs error %.3e\n", worst);

    // Step-3.7's clamp is after SiLU: min(silu(g), limit) * clamp(u, -limit, limit)
    const int N = 3 * 1280;
    const float limit = 7.0f;
    std::vector<float> gate_c((size_t) N), up_c((size_t) N), h((size_t) N);
    for (int i = 0; i < N; ++i) {
        gate_c[i] = 20.0f * U(g);
        up_c[i] = 20.0f * U(g);
    }
    float *d_g = nullptr, *d_u = nullptr, *d_h = nullptr;
    if (cudaMalloc(&d_g, gate_c.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_u, up_c.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_h, h.size() * sizeof(float)) != cudaSuccess)
        return 1;
    cudaMemcpy(d_g, gate_c.data(), gate_c.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, up_c.data(), up_c.size() * sizeof(float), cudaMemcpyHostToDevice);
    basalt::models::step35::kernels::swiglu_postclamp(d_g, d_u, limit, d_h, N, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return 1;
    cudaMemcpy(h.data(), d_h, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
    double clamp_worst = 0.0;
    for (int i = 0; i < N; ++i) {
        const double gv = gate_c[i];
        const double act = std::fmin(gv / (1.0 + std::exp(-gv)), (double) limit);
        const double uv = std::fmax(-(double) limit, std::fmin((double) limit, (double) up_c[i]));
        clamp_worst = std::fmax(clamp_worst, std::fabs(act * uv - h[i]));
    }
    std::printf("swiglu_postclamp: max abs error %.3e\n", clamp_worst);
    cudaFree(d_g);
    cudaFree(d_u);
    cudaFree(d_h);
    // moe_combine vs the forward's per-entry add_scaled loop, bitwise, at Step-3.7 shapes (T=1, 5, 64)
    double combine_worst = 0.0;
    size_t combine_differ = 0;
    for (int TC : {1, 5, 64}) {
        const int TK = 8, TD = 4096;
        std::vector<float> y((size_t) TC * TK * TD), w((size_t) TC * TK), comb((size_t) TC * TD), seq((size_t) TC * TD, 0.f);
        for (float& v : y) v = 2.0f * U(g);
        for (float& v : w) v = U(g);
        float *d_y = nullptr, *d_w = nullptr, *d_comb = nullptr, *d_seq = nullptr;
        if (cudaMalloc(&d_y, y.size() * 4) != cudaSuccess || cudaMalloc(&d_w, w.size() * 4) != cudaSuccess ||
            cudaMalloc(&d_comb, comb.size() * 4) != cudaSuccess || cudaMalloc(&d_seq, seq.size() * 4) != cudaSuccess)
            return 1;
        cudaMemcpy(d_y, y.data(), y.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        basalt::models::step35::kernels::moe_combine(d_y, d_w, d_comb, TC, TK, TD, nullptr);
        cudaMemset(d_seq, 0, seq.size() * 4);
        for (int e = 0; e < TC * TK; ++e) {
            const int t = e / TK;
            basalt::kernels::add_scaled(d_seq + (size_t) t * TD, d_y + (size_t) e * TD, d_w + e, TD, nullptr);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return 1;
        cudaMemcpy(comb.data(), d_comb, comb.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(seq.data(), d_seq, seq.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < comb.size(); ++i) {
            combine_worst = std::fmax(combine_worst, std::fabs((double) comb[i] - seq[i]));
            combine_differ += std::memcmp(&comb[i], &seq[i], 4) != 0;
        }
        cudaFree(d_y);
        cudaFree(d_w);
        cudaFree(d_comb);
        cudaFree(d_seq);
    }
    std::printf("moe_combine vs per-entry add_scaled: max abs %.3e, %zu values differ in any bit\n", combine_worst,
                combine_differ);
    if (worst > 1e-6 || clamp_worst > 1e-5 || combine_differ > 0) {
        std::printf("step35 ops parity: FAILED\n");
        return 1;
    }
    std::printf("step35 ops parity: done\n");
    return 0;
}