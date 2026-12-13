// src/models/step35/kernels/ops.hpp - the small glue kernels of the Step-3.7-Flash forward.
#pragma once

#include <cstdint>

namespace basalt::models::step35::kernels {

/// out[t][h][d] *= sigmoid(gate[t][h]) for d in [0, head_dim). `out` is [tokens][n_head][head_dim], `gate` is
/// [tokens][n_head]. In place, on `stream`.
void head_gate_scale(float* out, const float* gate, int tokens, int n_head, int head_dim, void* stream);

/// h[i] = min(silu(g[i]), limit) * clamp(u[i], -limit, limit): Step-3.7's clamp, which applies to the activated gate
/// (the fork's order), not to the gate before SiLU. `n` values, on `stream`.
void swiglu_postclamp(const float* g, const float* u, float limit, float* h, int64_t n, void* stream);

/// out[t][d] = sum_kk weights[t][kk] * y[t][kk][d], accumulated per element in kk order: the batched form of the
/// per-entry `add_scaled` loop the forward runs today, bitwise equal to it (same additions, same order, FMA
/// contraction on both sides). `y` is [T*K][D] entry rows in (t, kk) order, `weights` is [T*K]; `out` is [T][D]
/// and is overwritten (the caller does not zero it).
void moe_combine(const float* y, const float* weights, float* out, int T, int K, int D, void* stream);

/// draft_argmax_conf: argmax over `logits` (n floats) into `tok`, and the max softmax probability into `conf`.
/// One block of 256 threads. On `stream`.
void draft_argmax_conf(const float* logits, int n, int32_t* tok, float* conf, void* stream);

}  // namespace basalt::models::step35::kernels