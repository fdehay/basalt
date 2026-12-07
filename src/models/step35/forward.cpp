// src/models/step35/forward.cpp - the Step-3.7-Flash forward: a validated prefix and the full model.
#include "models/step35/forward.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "models/step35/expert_tier.hpp"
#include "models/step35/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::step35 {
namespace {

constexpr int D = 4096;
constexpr int HD = 128;
constexpr int NE = 288;
constexpr int K = 8;
constexpr int FF = 1280;
constexpr int DENSE_FF = 11264;

struct Dev {
    void* p = nullptr;
    ~Dev() { if (p) cudaFree(p); }
    Dev() = default;
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool alloc(Dev& d, size_t bytes, const char* what, std::string& err) {
    return ck(cudaMalloc(&d.p, bytes), what, err);
}

struct Streams {
    std::map<int, cudaStream_t> by_device;
    ~Streams() {
        for (auto& [dev, s] : by_device) {
            core::OnDevice here(dev);
            cudaStreamDestroy(s);
        }
    }
    cudaStream_t get(int dev) {
        auto it = by_device.find(dev);
        if (it != by_device.end()) return it->second;
        core::OnDevice here(dev);
        cudaStream_t s = nullptr;
        if (cudaStreamCreate(&s) != cudaSuccess) return nullptr;
        by_device[dev] = s;
        return s;
    }
};

struct ExpertSource {
    const uint8_t* prefix_dev = nullptr;   ///< layer 3's blobs on the device (the prefix)
    const uint8_t* host = nullptr;         ///< the whole experts section in host memory (the full forward)
};

using ProfClock = std::chrono::steady_clock;

bool prof_enabled() {
    static const bool on = std::getenv("BASALT_STEP35_PROFILE") != nullptr;
    return on;
}

double prof_ms(ProfClock::time_point a, ProfClock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// One line per forward. This is deliberately local to the experiment: no aggregation, no effect unless the
// environment asks for it.
struct Prof {
    bool on = prof_enabled();
    bool done = false;
    int T = 0;
    int layers = 0;
    ProfClock::time_point start = ProfClock::now();
    double moe = 0, pre = 0, tier = 0, sync = 0, accum = 0, combine = 0, lout = 0;
    uint64_t experts = 0, syncs = 0, misses = 0, bytes = 0;

    ~Prof() {
        if (!on || !done) return;
        const double total = prof_ms(start, ProfClock::now());
        std::fprintf(stderr,
                     "step35 profile T=%d layers=%d total_ms=%.3f moe_ms=%.3f other_ms=%.3f pre_ms=%.3f "
                     "tier_ms=%.3f sync_ms=%.3f accum_ms=%.3f combine_ms=%.3f "
                     "lout_ms=%.3f experts=%llu syncs=%llu tier_misses=%llu tier_GiB=%.3f\n",
                     T, layers, total, moe, total - moe, pre, tier, sync, accum, combine, lout,
                     (unsigned long long) experts, (unsigned long long) syncs, (unsigned long long) misses,
                     bytes / 1073741824.0);
    }
};

bool run_forward(const Pack& p, const std::map<std::string, DevTensor>& dense, const int32_t* tokens, int T,
                 int n_layers, const ExpertSource& es, PrefixOutput* prefix, std::vector<float>* logits, KvCache* kv,
                 int64_t pos0, Step35ExpertTier* tier, const std::vector<int>* layer_devices,
                 const std::vector<Step35ExpertTier*>* layer_tiers, std::string& err) {
    if (T <= 0 || T > 8) {
        err = "step35 forward: T must be 1..8";
        return false;
    }
    if (kv && (pos0 < 0 || pos0 + T > kv->max_context)) {
        err = "step35 forward: the step is outside the KV cache";
        return false;
    }
    if (n_layers < 1 || n_layers > p.geo.n_layers) {
        err = "step35 forward: bad layer count";
        return false;
    }
    if (prefix && n_layers != 4) {
        err = "step35 forward: the prefix is layers 0..3";
        return false;
    }
    const auto dev_of = [&](int l) {
        if (layer_devices && l < (int) layer_devices->size()) return (*layer_devices)[(size_t) l];
        if (kv && l < (int) kv->device.size()) return kv->device[(size_t) l];
        return 0;
    };
    const auto tier_of = [&](int l) -> Step35ExpertTier* {
        // With a per-layer tier list, a null entry means this layer has no tier on its card: use the host source rather
        // than a tier that may live on another card.
        if (layer_tiers) return l < (int) layer_tiers->size() ? (*layer_tiers)[(size_t) l] : nullptr;
        return tier && tier->device() == dev_of(l) ? tier : nullptr;
    };
    Prof prof;
    prof.T = T;
    prof.layers = n_layers;
    try {
        int cur = dev_of(0);
        if (!ck(cudaSetDevice(cur), "device", err)) return false;
        Streams streams;
        cudaStream_t st = streams.get(cur);
        if (!st) {
            err = "step35 forward: cannot make a stream";
            return false;
        }
        std::vector<Step35ExpertTier*> active;
        if (layer_tiers) {
            for (Step35ExpertTier* t : *layer_tiers)
                if (t && std::find(active.begin(), active.end(), t) == active.end()) active.push_back(t);
        } else if (tier) {
            active.push_back(tier);
        }
        for (Step35ExpertTier* t : active) t->begin_token();

        const auto need = [&](const std::string& name) -> const DevTensor* {
            auto it = dense.find(name);
            if (it == dense.end() || !it->second.ptr) {
                err = "step35 forward: missing tensor " + name;
                return nullptr;
            }
            return &it->second;
        };
        const auto name = [](int l, const char* suffix) { return "blk." + std::to_string(l) + "." + suffix; };

        const DevTensor* emb = need("token_embd.weight");
        if (!emb) return false;
        if (!basalt::kernels::embed_type_supported(emb->type)) {
            err = "step35 forward: unsupported token embedding type";
            return false;
        }

        Dev d_tokens, d_pos, x;
        if (!alloc(d_tokens, (size_t) T * sizeof(int32_t), "tokens", err) ||
            !alloc(d_pos, (size_t) T * 3 * sizeof(int32_t), "pos", err) ||
            !alloc(x, (size_t) T * D * sizeof(float), "x", err))
            return false;
        if (!ck(cudaMemcpyAsync(d_tokens.p, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st), "tokens", err))
            return false;
        std::vector<int32_t> pos((size_t) T * 3, 0);
        for (int t = 0; t < T; ++t) pos[(size_t) t * 3] = (int32_t) (pos0 + t);
        if (!ck(cudaMemcpyAsync(d_pos.p, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "pos", err))
            return false;

        basalt::kernels::iq_embed_rows(emb->type, emb->ptr, basalt::kernels::iq_row_bytes(emb->type, D),
                                       (const int32_t*) d_tokens.p, T, D, (float*) x.p, st);
        cudaFree(d_tokens.p);   // the embedding was the only use of the token ids
        d_tokens.p = nullptr;

        int max_nh = 0;
        for (int l = 0; l < n_layers; ++l) max_nh = std::max(max_nh, p.geo.n_head[(size_t) l]);
        Dev scratch;
        int scratch_dev = -1;
        const int64_t scratch_cells = kv ? kv->cap + T : 0;

        for (int l = 0; l < n_layers; ++l) {
            const int dev = dev_of(l);
            if (dev != cur) {
                // the layer split: the hidden rows cross to the next card
                std::vector<float> hx((size_t) T * D);
                if (!ck(cudaMemcpy(hx.data(), x.p, hx.size() * sizeof(float), cudaMemcpyDeviceToHost), "split read", err))
                    return false;
                cudaFree(x.p);
                x.p = nullptr;
                if (!ck(cudaSetDevice(dev), "split device", err)) return false;
                if (!alloc(x, hx.size() * sizeof(float), "x split", err) ||
                    !ck(cudaMemcpy(x.p, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "split write", err))
                    return false;
                cur = dev;
                st = streams.get(cur);
                if (!st) {
                    err = "step35 forward: cannot make a stream";
                    return false;
                }
                cudaFree(d_pos.p);
                d_pos.p = nullptr;
                if (!alloc(d_pos, (size_t) T * 3 * sizeof(int32_t), "pos", err) ||
                    !ck(cudaMemcpy(d_pos.p, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "pos", err))
                    return false;
            }
            if (kv && scratch_dev != dev) {
                if (scratch.p) {
                    cudaFree(scratch.p);
                    scratch.p = nullptr;
                }
                if (!alloc(scratch,
                           basalt::kernels::gqa_decode_scratch_floats(scratch_cells, T, max_nh, HD) * sizeof(float),
                           "scratch", err))
                    return false;
                scratch_dev = dev;
            }
            const int nh = p.geo.n_head[(size_t) l];
            const int nkv = p.geo.n_head_kv[(size_t) l];
            const int qdim = nh * HD, kvdim = nkv * HD;
            const bool swa = p.geo.is_swa[(size_t) l];

            const DevTensor* attn_norm = need(name(l, "attn_norm.weight"));
            const DevTensor* wq = need(name(l, "attn_q.weight"));
            const DevTensor* wk = need(name(l, "attn_k.weight"));
            const DevTensor* wv = need(name(l, "attn_v.weight"));
            const DevTensor* wg = need(name(l, "attn_gate.weight"));
            const DevTensor* wo = need(name(l, "attn_output.weight"));
            const DevTensor* qn = need(name(l, "attn_q_norm.weight"));
            const DevTensor* kn = need(name(l, "attn_k_norm.weight"));
            const DevTensor* ffn_norm = need(name(l, "ffn_norm.weight"));
            if (!attn_norm || !wq || !wk || !wv || !wg || !wo || !qn || !kn || !ffn_norm) return false;

            Dev xn, q, k, v, qo, kc, vc, attn, gate, attn_out, xq, xq2;
            if (!alloc(xn, (size_t) T * D * sizeof(float), "xn", err) ||
                !alloc(q, (size_t) T * qdim * sizeof(float), "q", err) ||
                !alloc(k, (size_t) T * kvdim * sizeof(float), "k", err) ||
                !alloc(v, (size_t) T * kvdim * sizeof(float), "v", err) ||
                !alloc(qo, (size_t) T * qdim * sizeof(float), "qo", err) ||
                !alloc(attn, (size_t) T * qdim * sizeof(float), "attn", err) ||
                !alloc(gate, (size_t) T * nh * sizeof(float), "gate", err) ||
                !alloc(attn_out, (size_t) T * D * sizeof(float), "attn_out", err) ||
                !alloc(xq, basalt::kernels::native_q8_1_bytes(D, T), "xq", err) ||
                !alloc(xq2, basalt::kernels::native_q8_1_bytes(qdim, T), "xq2", err))
                return false;
            if (!kv && (!alloc(kc, (size_t) T * kvdim * sizeof(uint16_t), "kc", err) ||
                        !alloc(vc, (size_t) T * kvdim * sizeof(uint16_t), "vc", err)))
                return false;
            uint16_t* kc_ptr = kv ? (uint16_t*) kv->k[(size_t) l] : (uint16_t*) kc.p;
            uint16_t* vc_ptr = kv ? (uint16_t*) kv->v[(size_t) l] : (uint16_t*) vc.p;

            basalt::kernels::rms_norm_rows((const float*) x.p, (const float*) attn_norm->ptr, (float*) xn.p, T, D,
                                           p.geo.rms_eps, st);
            basalt::kernels::native_quantize_q8_1((const float*) xn.p, xq.p, D, T, st);
            basalt::kernels::native_mmvq(wq->type, wq->ptr, xq.p, (float*) q.p, D, qdim, T, st);
            basalt::kernels::native_mmvq(wk->type, wk->ptr, xq.p, (float*) k.p, D, kvdim, T, st);
            basalt::kernels::native_mmvq(wv->type, wv->ptr, xq.p, (float*) v.p, D, kvdim, T, st);
            basalt::kernels::native_mmvq(wg->type, wg->ptr, xq.p, (float*) gate.p, D, nh, T, st);

            basalt::kernels::RopeSpec rope;
            rope.rot = swa ? 128 : 64;
            rope.theta = swa ? p.geo.rope_base_swa : p.geo.rope_base_full;
            basalt::kernels::attn_qk_prepare((const float*) q.p, (const float*) k.p, (const float*) v.p,
                                             (const float*) qn->ptr, (const float*) kn->ptr, p.geo.rms_eps, rope,
                                             (const int32_t*) d_pos.p, T, nh, nkv, (float*) qo.p, kc_ptr, vc_ptr, pos0,
                                             st, HD, false, kv && swa ? kv->cap : 0);
            if (kv && swa && pos0 + T > kv->window) {
                // the ring wraps (or the window's low bound cuts the cache): the window kernel reads it
                basalt::kernels::gqa_window_attn((const float*) qo.p, kc_ptr, vc_ptr, nh, nkv, HD, pos0, T, pos0 + T,
                                                 kv->window, kv->cap, (float*) scratch.p, scratch_cells,
                                                 (float*) attn.p, st, false, {}, 0, true);
            } else {
                // the whole visible range is contiguous from cell 0 (a full layer, or a SWA layer before its first wrap)
                basalt::kernels::gqa_prompt_attn((const float*) qo.p, kc_ptr, vc_ptr, nh, nkv, pos0, T,
                                                 (float*) attn.p, st, {}, nullptr, 0, {}, HD);
            }
            kernels::head_gate_scale((float*) attn.p, (const float*) gate.p, T, nh, HD, st);
            basalt::kernels::native_quantize_q8_1((const float*) attn.p, xq2.p, qdim, T, st);
            basalt::kernels::native_mmvq(wo->type, wo->ptr, xq2.p, (float*) attn_out.p, qdim, D, T, st);
            basalt::kernels::add_inplace((float*) x.p, (const float*) attn_out.p, (int64_t) T * D, st);

            if (!p.geo.is_moe(l)) {
                const DevTensor* wgate = need(name(l, "ffn_gate.weight"));
                const DevTensor* wup = need(name(l, "ffn_up.weight"));
                const DevTensor* wdown = need(name(l, "ffn_down.weight"));
                if (!wgate || !wup || !wdown) return false;
                const float clamp = p.geo.clamp_exp[(size_t) l];
                Dev fg, fu, fh, hq, fout;
                if (!alloc(fg, (size_t) T * DENSE_FF * sizeof(float), "fg", err) ||
                    !alloc(fu, (size_t) T * DENSE_FF * sizeof(float), "fu", err) ||
                    !alloc(hq, basalt::kernels::native_q8_1_bytes(DENSE_FF, T), "hq", err) ||
                    !alloc(fout, (size_t) T * D * sizeof(float), "fout", err) ||
                    (clamp > 0.0f && !alloc(fh, (size_t) T * DENSE_FF * sizeof(float), "fh", err)))
                    return false;
                basalt::kernels::rms_norm_rows((const float*) x.p, (const float*) ffn_norm->ptr, (float*) xn.p, T, D,
                                               p.geo.rms_eps, st);
                basalt::kernels::native_quantize_q8_1((const float*) xn.p, xq.p, D, T, st);
                basalt::kernels::native_mmvq(wgate->type, wgate->ptr, xq.p, (float*) fg.p, D, DENSE_FF, T, st);
                basalt::kernels::native_mmvq(wup->type, wup->ptr, xq.p, (float*) fu.p, D, DENSE_FF, T, st);
                if (clamp > 0.0f) {
                    kernels::swiglu_postclamp((const float*) fg.p, (const float*) fu.p, clamp, (float*) fh.p,
                                              (int64_t) T * DENSE_FF, st);
                    basalt::kernels::native_quantize_q8_1((const float*) fh.p, hq.p, DENSE_FF, T, st);
                } else {
                    basalt::kernels::native_swiglu_quantize_q8_1((const float*) fg.p, (const float*) fu.p, hq.p,
                                                                 DENSE_FF, T, st);
                }
                basalt::kernels::native_mmvq(wdown->type, wdown->ptr, hq.p, (float*) fout.p, DENSE_FF, D, T, st);
                basalt::kernels::add_inplace((float*) x.p, (const float*) fout.p, (int64_t) T * D, st);
                continue;
            }

            // MoE: the residual into the FFN, the router, the shared expert and the routed experts
            const auto prof_moe0 = ProfClock::now();
            std::vector<float> ffn_inp;
            if (prefix) {
                ffn_inp.resize((size_t) T * D);
                if (!ck(cudaMemcpyAsync(ffn_inp.data(), x.p, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost,
                                        st),
                        "ffn_inp", err))
                    return false;
            }
            basalt::kernels::rms_norm_rows((const float*) x.p, (const float*) ffn_norm->ptr, (float*) xn.p, T, D,
                                           p.geo.rms_eps, st);
            if (prefix) {
                prefix->ffn_inp = ffn_inp;
                prefix->ffn_norm.resize((size_t) T * D);
                if (!ck(cudaMemcpyAsync(prefix->ffn_norm.data(), xn.p, (size_t) T * D * sizeof(float),
                                        cudaMemcpyDeviceToHost, st),
                        "ffn_norm", err))
                    return false;
            }

            const DevTensor* router_w = need(name(l, "ffn_gate_inp.weight"));
            const DevTensor* router_b = need(name(l, "exp_probs_b.bias"));
            const DevTensor* sg = need(name(l, "ffn_gate_shexp.weight"));
            const DevTensor* su = need(name(l, "ffn_up_shexp.weight"));
            const DevTensor* sd = need(name(l, "ffn_down_shexp.weight"));
            if (!router_w || !router_b || !sg || !su || !sd) return false;
            const ExpertLayer* el = nullptr;
            for (const auto& e : p.experts) if (e.layer == l) el = &e;
            if (!el) {
                err = "step35 forward: no experts.layout entry for layer " + std::to_string(l);
                return false;
            }
            const size_t gate_bytes = basalt::kernels::native_mmvq_weight_bytes(el->gu_type, D, FF);
            const size_t down_bytes = basalt::kernels::native_mmvq_weight_bytes(el->d_type, FF, D);
            if (gate_bytes * 2 + down_bytes != el->blob_bytes) {
                err = "step35 forward: unexpected expert blob layout";
                return false;
            }
            Step35ExpertTier* tier_l = tier_of(l);
            if (!tier_l && !es.host && !(prefix && l == 3 && es.prefix_dev)) {
                err = "step35 forward: no expert source for layer " + std::to_string(l);
                return false;
            }

            const float clamp_exp = p.geo.clamp_exp[(size_t) l];
            const float clamp_shexp = p.geo.clamp_shexp[(size_t) l];
            Dev logits_d, ids_d, weights_d, sgate, sup, sh, rh, hq, shared_dev, y, moe_dev, blob_d;
            if (!alloc(logits_d, (size_t) T * NE * sizeof(float), "logits", err) ||
                !alloc(ids_d, (size_t) T * K * sizeof(int32_t), "ids", err) ||
                !alloc(weights_d, (size_t) T * K * sizeof(float), "weights", err) ||
                !alloc(sgate, (size_t) T * FF * sizeof(float), "sgate", err) ||
                !alloc(sup, (size_t) T * FF * sizeof(float), "sup", err) ||
                !alloc(hq, basalt::kernels::native_q8_1_bytes(FF, T), "hq", err) ||
                !alloc(shared_dev, (size_t) T * D * sizeof(float), "shared", err) ||
                !alloc(y, (size_t) D * sizeof(float), "y", err) ||
                !alloc(moe_dev, (size_t) T * D * sizeof(float), "moe", err) ||
                (clamp_shexp > 0.0f && !alloc(sh, (size_t) T * FF * sizeof(float), "sh", err)) ||
                (clamp_exp > 0.0f && !alloc(rh, (size_t) FF * sizeof(float), "rh", err)))
                return false;
            if (!tier_l && es.host && !alloc(blob_d, el->blob_bytes, "expert blob", err)) return false;

            basalt::kernels::RouterArgs ra;
            ra.n_expert = NE;
            ra.n_embd = D;
            ra.k = K;
            ra.weight_scale = p.geo.weight_scale;
            ra.gate = basalt::kernels::RouterGate::Sigmoid;
            basalt::kernels::router((const float*) xn.p, (const float*) router_w->ptr, (const float*) router_b->ptr, T, ra,
                                    (float*) logits_d.p, (int32_t*) ids_d.p, (float*) weights_d.p, st);
            std::vector<int32_t> host_ids((size_t) T * K);
            if (!ck(cudaMemcpyAsync(host_ids.data(), ids_d.p, host_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    st),
                    "ids", err))
                return false;

            basalt::kernels::native_quantize_q8_1((const float*) xn.p, xq.p, D, T, st);
            basalt::kernels::native_mmvq(sg->type, sg->ptr, xq.p, (float*) sgate.p, D, FF, T, st);
            basalt::kernels::native_mmvq(su->type, su->ptr, xq.p, (float*) sup.p, D, FF, T, st);
            if (clamp_shexp > 0.0f) {
                kernels::swiglu_postclamp((const float*) sgate.p, (const float*) sup.p, clamp_shexp, (float*) sh.p,
                                          (int64_t) T * FF, st);
                basalt::kernels::native_quantize_q8_1((const float*) sh.p, hq.p, FF, T, st);
            } else {
                basalt::kernels::native_swiglu_quantize_q8_1((const float*) sgate.p, (const float*) sup.p, hq.p, FF, T,
                                                             st);
            }
            basalt::kernels::native_mmvq(sd->type, sd->ptr, hq.p, (float*) shared_dev.p, FF, D, T, st);
            std::vector<float> shared;
            if (prefix) {
                shared.resize((size_t) T * D);
                if (!ck(cudaMemcpyAsync(shared.data(), shared_dev.p, (size_t) T * D * sizeof(float),
                                        cudaMemcpyDeviceToHost, st),
                        "shared", err))
                    return false;
            }

            std::vector<const uint8_t*> tier_blobs;
            double prof_tier_ms = 0;
            if (tier_l) {
                tier_blobs.resize((size_t) T * K);
                const auto tier_stats0 = tier_l->stats();
                const auto prof_tier0 = ProfClock::now();
                const bool tier_ok = tier_l->begin_layer(l, host_ids.data(), T * K, tier_blobs.data(), st, err);
                if (prof.on) {
                    prof_tier_ms = prof_ms(prof_tier0, ProfClock::now());
                    prof.tier += prof_tier_ms;
                    const auto tier_stats1 = tier_l->stats();
                    prof.misses += tier_stats1.misses - tier_stats0.misses;
                    prof.bytes += tier_stats1.bytes_copied - tier_stats0.bytes_copied;
                }
                if (!tier_ok) return false;
            }
            if (prof.on) prof.pre += prof_ms(prof_moe0, ProfClock::now()) - prof_tier_ms;

            if (!ck(cudaMemsetAsync(moe_dev.p, 0, (size_t) T * D * sizeof(float), st), "moe zero", err))
                return false;
            const size_t xq_col = basalt::kernels::native_q8_1_bytes(D, 1);
            for (int t = 0; t < T; ++t) {
                const uint8_t* xt = (const uint8_t*) xq.p + (size_t) t * xq_col;
                for (int kk = 0; kk < K; ++kk) {
                    const int e = host_ids[(size_t) t * K + kk];
                    const uint8_t* blob = nullptr;
                    if (tier_l) {
                        blob = tier_blobs[(size_t) t * K + kk];
                    } else if (es.prefix_dev && l == 3) {
                        blob = es.prefix_dev + (size_t) e * el->blob_bytes;
                    } else {
                        const uint8_t* src = es.host + el->offset + (size_t) e * el->blob_bytes;
                        if (!ck(cudaMemcpyAsync(blob_d.p, src, el->blob_bytes, cudaMemcpyHostToDevice, st),
                                "expert", err))
                            return false;
                        blob = (const uint8_t*) blob_d.p;
                    }
                    if (tier_l) tier_l->wait_expert(t * K + kk, st);
                    basalt::kernels::native_mmvq(el->gu_type, blob, xt, (float*) sgate.p, D, FF, 1, st);
                    basalt::kernels::native_mmvq(el->gu_type, blob + gate_bytes, xt, (float*) sup.p, D, FF, 1, st);
                    if (clamp_exp > 0.0f) {
                        kernels::swiglu_postclamp((const float*) sgate.p, (const float*) sup.p, clamp_exp,
                                                  (float*) rh.p, FF, st);
                        basalt::kernels::native_quantize_q8_1((const float*) rh.p, hq.p, FF, 1, st);
                    } else {
                        basalt::kernels::native_swiglu_quantize_q8_1((const float*) sgate.p, (const float*) sup.p,
                                                                     hq.p, FF, 1, st);
                    }
                    basalt::kernels::native_mmvq(el->d_type, blob + 2 * gate_bytes, hq.p, (float*) y.p, FF, D, 1,
                                                 st);
                    const auto prof_accum0 = ProfClock::now();
                    basalt::kernels::add_scaled((float*) moe_dev.p + (size_t) t * D, (const float*) y.p,
                                                (const float*) weights_d.p + (size_t) t * K + kk, D, st);
                    if (prof.on) {
                        prof.accum += prof_ms(prof_accum0, ProfClock::now());
                        ++prof.experts;
                    }
                }
            }
            if (tier_l) tier_l->end_layer();
            if (prefix) {
                std::vector<float> moe((size_t) T * D);
                const auto prof_sync0 = ProfClock::now();
                if (!ck(cudaMemcpyAsync(moe.data(), moe_dev.p, moe.size() * sizeof(float), cudaMemcpyDeviceToHost, st),
                        "moe", err) ||
                    !ck(cudaStreamSynchronize(st), "moe sync", err))
                    return false;
                if (prof.on) {
                    prof.sync += prof_ms(prof_sync0, ProfClock::now());
                    ++prof.syncs;
                }
                const auto prof_combine0 = ProfClock::now();
                std::vector<float> lout((size_t) T * D);
                for (size_t i = 0; i < lout.size(); ++i) lout[i] = ffn_inp[i] + moe[i] + shared[i];
                if (prof.on) prof.combine += prof_ms(prof_combine0, ProfClock::now());
                prefix->moe = std::move(moe);
                prefix->shared = std::move(shared);
                prefix->lout = lout;
                return true;   // the prefix stops after layer 3
            }
            const auto prof_lout0 = ProfClock::now();
            basalt::kernels::add_inplace((float*) x.p, (const float*) moe_dev.p, (int64_t) T * D, st);
            basalt::kernels::add_inplace((float*) x.p, (const float*) shared_dev.p, (int64_t) T * D, st);
            if (prof.on) {
                prof.lout += prof_ms(prof_lout0, ProfClock::now());
                prof.moe += prof_ms(prof_moe0, ProfClock::now());
            }
        }

        // the head and the embedding live on the main card
        if (cur != 0) {
            std::vector<float> hx((size_t) T * D);
            if (!ck(cudaMemcpy(hx.data(), x.p, hx.size() * sizeof(float), cudaMemcpyDeviceToHost), "head read", err))
                return false;
            cudaFree(x.p);
            x.p = nullptr;
            if (!ck(cudaSetDevice(0), "head device", err)) return false;
            if (!alloc(x, hx.size() * sizeof(float), "x head", err) ||
                !ck(cudaMemcpy(x.p, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "head write", err))
                return false;
            cur = 0;
            st = streams.get(0);
        }
        if (p.geo.n_vocab <= 0) {
            err = "step35 forward: the pack has no vocabulary size";
            return false;
        }
        const DevTensor* on = need("output_norm.weight");
        const DevTensor* oh = need("output.weight");
        if (!on || !oh) return false;
        Dev xn, xq, logits_d;
        if (!alloc(xn, (size_t) T * D * sizeof(float), "xn", err) ||
            !alloc(xq, basalt::kernels::native_q8_1_bytes(D, T), "xq", err) ||
            !alloc(logits_d, (size_t) T * p.geo.n_vocab * sizeof(float), "logits", err))
            return false;
        basalt::kernels::rms_norm_rows((const float*) x.p, (const float*) on->ptr, (float*) xn.p, T, D, p.geo.rms_eps, st);
        basalt::kernels::native_quantize_q8_1((const float*) xn.p, xq.p, D, T, st);
        basalt::kernels::native_mmvq(oh->type, oh->ptr, xq.p, (float*) logits_d.p, D, (int) p.geo.n_vocab, T, st);
        logits->resize((size_t) T * p.geo.n_vocab);
        if (!ck(cudaMemcpyAsync(logits->data(), logits_d.p, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, st),
                "logits", err) ||
            !ck(cudaStreamSynchronize(st), "logits sync", err))
            return false;
        prof.done = true;
        return true;
    } catch (const std::exception& e) {
        err = std::string("step35 forward: ") + e.what();
        return false;
    }
}

}  // namespace

bool forward_prefix(const Pack& p, const std::map<std::string, DevTensor>& dense, const int32_t* tokens, int T,
                    const uint8_t* layer3_experts, PrefixOutput& out, std::string& err) {
    if (!layer3_experts) {
        err = "step35 prefix: no layer-3 experts";
        return false;
    }
    ExpertSource es;
    es.prefix_dev = layer3_experts;
    return run_forward(p, dense, tokens, T, 4, es, &out, nullptr, nullptr, 0, nullptr, nullptr, nullptr, err);
}

bool forward_full(const Pack& p, const std::map<std::string, DevTensor>& dense, const int32_t* tokens, int T,
                  const uint8_t* experts_host, std::vector<float>& logits, std::string& err, Step35ExpertTier* tier,
                  const std::vector<int>* layer_devices,
                  const std::vector<Step35ExpertTier*>* layer_tiers) {
    if (!experts_host && !tier && !layer_tiers) {
        err = "step35 full: no experts";
        return false;
    }
    ExpertSource es;
    es.host = experts_host;
    return run_forward(p, dense, tokens, T, p.geo.n_layers, es, nullptr, &logits, nullptr, 0, tier, layer_devices,
                       layer_tiers, err);
}

bool kv_alloc(const Pack& p, int max_context, KvCache& kv, std::string& err,
              const std::vector<int>* layer_devices) {
    kv_free(kv);
    if (max_context < 1 || p.geo.window < 1) {
        err = "step35 kv: bad context or window";
        return false;
    }
    kv.max_context = max_context;
    kv.window = p.geo.window;
    kv.cap = p.geo.window + 8;   // the largest step (forward_step takes at most 8 tokens)
    const int n = p.geo.n_layers;
    kv.device.assign((size_t) n, 0);
    kv.k.assign((size_t) n, nullptr);
    kv.v.assign((size_t) n, nullptr);
    for (int l = 0; l < n; ++l) {
        const int dev = layer_devices && l < (int) layer_devices->size() ? (*layer_devices)[(size_t) l] : 0;
        core::OnDevice here(dev);
        kv.device[(size_t) l] = dev;
        const int64_t cells = p.geo.is_swa[(size_t) l] ? kv.cap : max_context;
        const size_t bytes = (size_t) cells * p.geo.n_head_kv[(size_t) l] * HD * sizeof(uint16_t);
        if (cudaMalloc(&kv.k[(size_t) l], bytes) != cudaSuccess || cudaMalloc(&kv.v[(size_t) l], bytes) != cudaSuccess) {
            err = "step35 kv: out of device memory";
            kv_free(kv);
            return false;
        }
    }
    return true;
}

void kv_free(KvCache& kv) {
    for (size_t l = 0; l < kv.k.size(); ++l) {
        const int dev = l < kv.device.size() ? kv.device[l] : 0;
        core::OnDevice here(dev);
        if (kv.k[l]) cudaFree(kv.k[l]);
        if (kv.v[l]) cudaFree(kv.v[l]);
    }
    kv.k.clear();
    kv.v.clear();
    kv.device.clear();
    kv.max_context = kv.window = kv.cap = 0;
}

bool forward_step(const Pack& p, const std::map<std::string, DevTensor>& dense, KvCache& kv,
                  const uint8_t* experts_host, const int32_t* tokens, int T, int64_t pos0,
                  std::vector<float>& logits, std::string& err, Step35ExpertTier* tier,
                  const std::vector<int>* layer_devices,
                  const std::vector<Step35ExpertTier*>* layer_tiers) {
    if (!experts_host && !tier && !layer_tiers) {
        err = "step35 step: no experts";
        return false;
    }
    // A SWA layer reads the contiguous prompt path until its window wraps and the ring path after it. Split a step at
    // that boundary so a token's path depends on its absolute position only, never on how the caller chunked the prompt.
    if (kv.window > 0 && pos0 < kv.window && pos0 + T > kv.window) {
        const int first = (int) (kv.window - pos0);
        std::vector<float> a, b;
        if (!forward_step(p, dense, kv, experts_host, tokens, first, pos0, a, err, tier, layer_devices, layer_tiers))
            return false;
        if (!forward_step(p, dense, kv, experts_host, tokens + first, T - first, pos0 + first, b, err, tier,
                          layer_devices, layer_tiers))
            return false;
        logits = std::move(a);
        logits.insert(logits.end(), b.begin(), b.end());
        return true;
    }
    ExpertSource es;
    es.host = experts_host;
    return run_forward(p, dense, tokens, T, p.geo.n_layers, es, nullptr, &logits, &kv, pos0, tier, layer_devices,
                       layer_tiers, err);
}

}  // namespace basalt::models::step35