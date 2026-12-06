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

}  // namespace basalt::models::step35::kernels