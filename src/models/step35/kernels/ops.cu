// src/models/step35/kernels/ops.cu - the small glue kernels of the Step-3.7-Flash forward.
#include "models/step35/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::models::step35::kernels {
namespace {

__global__ void head_gate_scale_kernel(float* out, const float* gate, int tokens, int n_head, int head_dim) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) tokens * n_head * head_dim;
    if (i >= total) return;
    const int h = (int) ((i / head_dim) % n_head);
    const int t = (int) (i / ((int64_t) n_head * head_dim));
    const float g = gate[(size_t) t * n_head + h];
    out[i] *= 1.0f / (1.0f + expf(-g));
}

__global__ void swiglu_postclamp_kernel(const float* g, const float* u, float limit, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    const float act = fminf(gv / (1.0f + expf(-gv)), limit);
    h[i] = act * fminf(fmaxf(u[i], -limit), limit);
}

__global__ void moe_combine_kernel(const float* y, const float* weights, float* out, int T, int K, int D) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) T * D;
    if (i >= total) return;
    const int t = (int) (i / D);
    const int d = (int) (i % D);
    float acc = 0.0f;
    for (int kk = 0; kk < K; ++kk) {
        const size_t e = (size_t) t * K + kk;
        // rn mul then rn add, matching add_scaled_kernel's FMUL+FADD (not FFMA): bitwise equal, see ops parity.
        const float prod = __fmul_rn(y[e * (size_t) D + d], weights[e]);
        acc = __fadd_rn(acc, prod);
    }
    out[i] = acc;
}

}  // namespace

void head_gate_scale(float* out, const float* gate, int tokens, int n_head, int head_dim, void* stream) {
    const int64_t total = (int64_t) tokens * n_head * head_dim;
    const int blocks = (int) ((total + 255) / 256);
    head_gate_scale_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(out, gate, tokens, n_head, head_dim);
}

void swiglu_postclamp(const float* g, const float* u, float limit, float* h, int64_t n, void* stream) {
    const int blocks = (int) ((n + 255) / 256);
    swiglu_postclamp_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(g, u, limit, h, n);
}

void moe_combine(const float* y, const float* weights, float* out, int T, int K, int D, void* stream) {
    const int64_t total = (int64_t) T * D;
    const int blocks = (int) ((total + 255) / 256);
    moe_combine_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(y, weights, out, T, K, D);
}

}  // namespace basalt::models::step35::kernels