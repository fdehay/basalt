// tests/models/step35/ops_bench.cpp - the Step-3.7-Flash glue kernels' cost: us per call and GB/s over the bytes
// they read and write. Exit 77 without a GPU.
#include "models/step35/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace {

using basalt::models::step35::kernels::head_gate_scale;
using basalt::models::step35::kernels::swiglu_postclamp;

struct Timer {
    cudaEvent_t a = nullptr, b = nullptr;
    Timer() {
        cudaEventCreate(&a);
        cudaEventCreate(&b);
    }
    ~Timer() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    template <class F>
    double us(F&& f, int iterations) {
        for (int i = 0; i < 20; ++i) f();
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int i = 0; i < iterations; ++i) f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        return (double) ms * 1000.0 / iterations;
    }
};

void line(const char* name, const char* shape, double us, double bytes) {
    std::printf("%-16s %-24s %8.3f us/call  %8.1f GB/s  (%.2f MiB moved)\n", name, shape, us,
                bytes / us / 1000.0, bytes / (1024.0 * 1024.0));
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    Timer timer;
    for (int T : {1, 8}) {
        for (int nh : {64, 96}) {
            const int hd = 128;
            const size_t out_n = (size_t) T * nh * hd;
            const size_t gate_n = (size_t) T * nh;
            float *out = nullptr, *gate = nullptr;
            if (cudaMalloc(&out, out_n * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&gate, gate_n * sizeof(float)) != cudaSuccess)
                return 1;
            cudaMemset(out, 0, out_n * sizeof(float));
            cudaMemset(gate, 0, gate_n * sizeof(float));
            const double bytes = 2.0 * out_n * sizeof(float) + gate_n * sizeof(float);
            char shape[64];
            std::snprintf(shape, sizeof shape, "T=%d NH=%d HD=%d", T, nh, hd);
            const double us = timer.us([&] { head_gate_scale(out, gate, T, nh, hd, nullptr); }, 2000);
            line("head_gate_scale", shape, us, bytes);
            cudaFree(out);
            cudaFree(gate);
        }
    }
    for (int n : {1280, 11264}) {
        float *gate = nullptr, *up = nullptr, *out = nullptr;
        if (cudaMalloc(&gate, (size_t) n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&up, (size_t) n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&out, (size_t) n * sizeof(float)) != cudaSuccess)
            return 1;
        cudaMemset(gate, 0, (size_t) n * sizeof(float));
        cudaMemset(up, 0, (size_t) n * sizeof(float));
        const double bytes = 3.0 * n * sizeof(float);
        char shape[64];
        std::snprintf(shape, sizeof shape, "N=%d", n);
        const double us = timer.us([&] { swiglu_postclamp(gate, up, 7.0f, out, n, nullptr); }, 5000);
        line("swiglu_postclamp", shape, us, bytes);
        cudaFree(gate);
        cudaFree(up);
        cudaFree(out);
    }
    return 0;
}