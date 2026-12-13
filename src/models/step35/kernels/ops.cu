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

__global__ void draft_argmax_conf_kernel(const float* logits, int n, int32_t* tok, float* conf) {
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    float best = -3.4028235e30f;
    int idx = -1;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float v = logits[i];
        if (v > best) {
            best = v;
            idx = i;
        }
    }
    s_v[threadIdx.x] = best;
    s_i[threadIdx.x] = idx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < (unsigned) s && s_v[threadIdx.x + s] > s_v[threadIdx.x]) {
            s_v[threadIdx.x] = s_v[threadIdx.x + s];
            s_i[threadIdx.x] = s_i[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) tok[0] = s_i[0];
    __shared__ double s_s[256];
    double sum = 0.0;
    for (int i = threadIdx.x; i < n; i += 256) sum += std::exp((double) (logits[i] - s_v[0]));
    s_s[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < (unsigned) s) s_s[threadIdx.x] += s_s[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) conf[0] = (float) (1.0 / s_s[0]);
}

void draft_argmax_conf(const float* logits, int n, int32_t* tok, float* conf, void* stream) {
    draft_argmax_conf_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(logits, n, tok, conf);
}

}  // namespace basalt::models::step35::kernels