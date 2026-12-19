// src/models/step35/forward.cpp - the Step-3.7-Flash forward: a validated prefix and the full model.
#include "models/step35/forward.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/step35/expert_tier.hpp"
#include "models/step35/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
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
constexpr int DENSE_FF = kStep35DenseFf;

struct Dev {
    void* p = nullptr;
    ~Dev() = default;   // the arena owns the allocation
    Dev() = default;
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

thread_local ForwardWorkspace* active_workspace = nullptr;

bool alloc(Dev& d, size_t bytes, const char* what, std::string& err) {
    if (!active_workspace) {
        err = std::string(what) + ": no forward workspace";
        return false;
    }
    return active_workspace->allocate(bytes, &d.p, err);
}

void free_dev(void*& p) {
    p = nullptr;   // persistent scratch is released with its owning workspace, not with a temporary buffer
}

// native_mmvq takes 1..8 activation columns, so a wider row batch runs in slices of kStep35MmvqCols columns. In the
// default exact mode every column is bitwise equal to a single-column call, so a slice writes exactly the bits the
// per-column calls wrote. With rows <= 8 the loop runs once and the call is the one it replaces.

// The q8_1 scratch of a whole row batch. native_q8_1_bytes validates ncols <= 320, which a wide step exceeds, so
// the size is taken per column: columns are contiguous, each one n_in / 32 blocks.
size_t q8_1_bytes_rows(int n_in, int rows) {
    return (size_t) rows * basalt::kernels::native_q8_1_bytes(n_in, 1);
}

void mmvq_rows(int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int rows, void* stream) {
    const size_t col = basalt::kernels::native_q8_1_bytes(n_in, 1);
    for (int c = 0; c < rows; c += kStep35MmvqCols) {
        const int n = std::min(kStep35MmvqCols, rows - c);
        basalt::kernels::native_mmvq(type, w, (const uint8_t*) x_q8_1 + (size_t) c * col,
                                     y + (size_t) c * (size_t) n_out, n_in, n_out, n, stream);
    }
}

void quantize_rows(const float* x, void* x_q8_1, int n_in, int rows, void* stream) {
    const size_t col = basalt::kernels::native_q8_1_bytes(n_in, 1);
    for (int c = 0; c < rows; c += kStep35MmvqCols) {
        const int n = std::min(kStep35MmvqCols, rows - c);
        basalt::kernels::native_quantize_q8_1(x + (size_t) c * (size_t) n_in, (uint8_t*) x_q8_1 + (size_t) c * col,
                                              n_in, n, stream);
    }
}

void swiglu_quantize_rows(const float* gate, const float* up, void* h_q8_1, int n_in, int rows, void* stream) {
    const size_t col = basalt::kernels::native_q8_1_bytes(n_in, 1);
    for (int c = 0; c < rows; c += kStep35MmvqCols) {
        const int n = std::min(kStep35MmvqCols, rows - c);
        basalt::kernels::native_swiglu_quantize_q8_1(gate + (size_t) c * (size_t) n_in, up + (size_t) c * (size_t) n_in,
                                                     (uint8_t*) h_q8_1 + (size_t) c * col, n_in, n, stream);
    }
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
    return basalt::core::diagnostics().profile;
}

double prof_ms(ProfClock::time_point a, ProfClock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// One line per forward when --diag-step35-profile is set.
struct Prof {
    static constexpr int kRegions = 4;
    bool on = prof_enabled();
    bool done = false;
    bool events_ok = true;
    int T = 0;
    int layers = 0;
    ProfClock::time_point start = ProfClock::now();
    double moe = 0, pre = 0, tier = 0, sync = 0, accum = 0, combine = 0, lout = 0;
    struct DeviceEvents {
        double gpu[kRegions]{};
        bool open[kRegions]{};
        cudaEvent_t begin_event[kRegions]{};
        cudaEvent_t end_event[kRegions]{};
    };
    std::map<int, DeviceEvents> devices;
    uint64_t experts = 0, syncs = 0, misses = 0, bytes = 0;
    cudaError_t finish_status = cudaSuccess;

    DeviceEvents& events_for_current_device() {
        int dev = 0;
        cudaGetDevice(&dev);
        return devices[dev];
    }
    void begin(int region, cudaStream_t stream) {
        if (!on || !events_ok) return;
        DeviceEvents& events = events_for_current_device();
        if (events.open[region]) return;
        if (!events.begin_event[region] && cudaEventCreate(&events.begin_event[region]) != cudaSuccess) {
            events_ok = false;
            return;
        }
        const cudaError_t status = cudaEventRecord(events.begin_event[region], stream);
        if (status != cudaSuccess) {
            basalt::log::warn("basalt step35", "profile: event start failed: %s", cudaGetErrorString(status));
            events_ok = false;
            return;
        }
        events.open[region] = true;
    }
    void end(int region, cudaStream_t stream) {
        if (!on || !events_ok) return;
        DeviceEvents& events = events_for_current_device();
        if (!events.open[region]) return;
        if (!events.end_event[region] && cudaEventCreate(&events.end_event[region]) != cudaSuccess) {
            events_ok = false;
            return;
        }
        const cudaError_t status = cudaEventRecord(events.end_event[region], stream);
        if (status != cudaSuccess) {
            basalt::log::warn("basalt step35", "profile: event end failed: %s", cudaGetErrorString(status));
            events_ok = false;
            return;
        }
        events.open[region] = false;
    }
    void finish(Streams&, cudaError_t status) {
        if (!on) return;
        // Report only after the local buffers and streams have been destroyed: those calls can wait for all queued work.
        done = status == cudaSuccess;
        finish_status = status;
    }
    ~Prof() {
        if (!on) return;
        if (done) {
            if (events_ok) {
                for (auto& [dev, events] : devices) {
                    core::OnDevice here(dev);
                    for (int i = 0; i < kRegions; ++i) {
                        float ms = 0;
                        if (events.begin_event[i] && events.end_event[i] &&
                            cudaEventElapsedTime(&ms, events.begin_event[i], events.end_event[i]) == cudaSuccess)
                            events.gpu[i] += ms;
                    }
                }
            }
            double gpu[kRegions]{};
            for (const auto& [dev, events] : devices) {
                (void) dev;
                for (int i = 0; i < kRegions; ++i) gpu[i] += events.gpu[i];
            }
            const double total = prof_ms(start, ProfClock::now());
            basalt::log::info("basalt step35",
                              "profile T=%d layers=%d status=%s total_ms=%.3f moe_host_ms=%.3f non_moe_host_ms=%.3f "
                              "attn_dense_gpu_ms=%.3f moe_setup_gpu_ms=%.3f expert_gpu_ms=%.3f head_gpu_ms=%.3f "
                              "event_ms=%.3f pre_ms=%.3f tier_ms=%.3f sync_ms=%.3f accum_ms=%.3f combine_ms=%.3f "
                              "lout_ms=%.3f experts=%llu syncs=%llu tier_misses=%llu tier_GiB=%.3f",
                              T, layers, finish_status == cudaSuccess ? "ok" : cudaGetErrorString(finish_status), total, moe, total - moe,
                              gpu[0], gpu[1], gpu[2], gpu[3], gpu[0] + gpu[1] + gpu[2] + gpu[3],
                              pre, tier, sync, accum, combine, lout, (unsigned long long) experts,
                              (unsigned long long) syncs, (unsigned long long) misses, bytes / 1073741824.0);
        }
        for (auto& [dev, events] : devices) {
            core::OnDevice here(dev);
            for (int i = 0; i < kRegions; ++i) {
                if (events.begin_event[i]) cudaEventDestroy(events.begin_event[i]);
                if (events.end_event[i]) cudaEventDestroy(events.end_event[i]);
            }
        }
    }
};

bool run_forward(const Pack& p, const std::map<std::string, DevTensor>& dense, const int32_t* tokens, int T,
                 int n_layers, const ExpertSource& es, PrefixOutput* prefix, std::vector<float>* logits, KvCache* kv,
                 int64_t pos0, Step35ExpertTier* tier, const std::vector<int>* layer_devices,
                 const std::vector<Step35ExpertTier*>* layer_tiers, std::string& err, ForwardWorkspace* workspace, const DeviceSample* sample = nullptr,
                 basalt::kernels::cpu::ExpertPool* cpu_pool = nullptr, int layer_lo = 0, int layer_hi = -1,
                 const std::vector<float>* in_hidden = nullptr, std::vector<float>* out_hidden = nullptr) {
    // Stage slicing for the pipelined split: layers [layer_lo, layer_hi) run on their card, `in_hidden` seeds
    // the first layer (skipping the embedding) and `out_hidden` captures the last layer's output (skipping the
    // head). Defaults reproduce the whole forward.
    if (layer_hi < 0) layer_hi = n_layers;
    if (layer_lo < 0 || layer_hi > n_layers || layer_lo > layer_hi) {
        err = "step35 forward: bad layer range";
        return false;
    }
    if (T <= 0 || T > kStep35MaxStep) {
        err = "step35 forward: T must be 1.." + std::to_string(kStep35MaxStep);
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
    ForwardWorkspace local_workspace;
    ForwardWorkspace& scratch_workspace = workspace ? *workspace : local_workspace;
    struct WorkspaceGuard {
        ForwardWorkspace* previous;
        explicit WorkspaceGuard(ForwardWorkspace& next) : previous(active_workspace) {
            active_workspace = &next;
            next.reset();
        }
        ~WorkspaceGuard() { active_workspace = previous; }
    } workspace_guard(scratch_workspace);
    Prof prof;
    prof.T = T;
    prof.layers = n_layers;
    // Pinned host buffers for the router ids and the grouped-prefill tables: pageable cudaMemcpyAsync stages
    // through a shared buffer and serializes against GPU work (the prefill host bottleneck); pinned copies are
    // truly async. Sized for the max step; reused across layers (the per-layer ids sync orders reuse safely).
    struct PinnedBuf {
        void* p = nullptr;
        ~PinnedBuf() {
            if (p) cudaFreeHost(p);
        }
    };
    PinnedBuf pinned_ids, pinned_grp_ptr, pinned_grp_start, pinned_ent_tok, pinned_ent_dst;
    {
        const size_t max_entries = (size_t) kStep35MaxStep * K;
        const struct {
            PinnedBuf* b;
            size_t bytes;
            const char* what;
        } bufs[] = {{&pinned_ids, max_entries * sizeof(int32_t), "pinned ids"},
                    {&pinned_grp_ptr, (size_t) NE * 8, "pinned grp ptr"},
                    {&pinned_grp_start, (size_t) (NE + 1) * 4, "pinned grp start"},
                    {&pinned_ent_tok, max_entries * 4, "pinned ent tok"},
                    {&pinned_ent_dst, max_entries * 4, "pinned ent dst"}};
        for (const auto& b : bufs) {
            if (cudaHostAlloc(&b.b->p, b.bytes, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                err = std::string("step35 forward: cannot allocate ") + b.what;
                return false;
            }
        }
    }
    int32_t* host_ids_ptr = (int32_t*) pinned_ids.p;
    try {
        int cur = dev_of(layer_lo);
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

        Dev d_tokens, d_pos, x;
        std::vector<int32_t> pos((size_t) T * 3, 0);
        for (int t = 0; t < T; ++t) pos[(size_t) t * 3] = (int32_t) (pos0 + t);
        if (in_hidden) {
            // Stage continuation: the hidden rows arrive from the previous stage (one sync host copy).
            if (in_hidden->size() != (size_t) T * D) {
                err = "step35 forward: bad staged hidden size";
                return false;
            }
            if (!alloc(x, (size_t) T * D * sizeof(float), "x staged", err) ||
                !ck(cudaMemcpy(x.p, in_hidden->data(), (size_t) T * D * sizeof(float), cudaMemcpyHostToDevice),
                    "staged hidden write", err))
                return false;
        } else {
            const DevTensor* emb = need("token_embd.weight");
            if (!emb) return false;
            if (!basalt::kernels::embed_type_supported(emb->type)) {
                err = "step35 forward: unsupported token embedding type";
                return false;
            }
            if (!alloc(d_tokens, (size_t) T * sizeof(int32_t), "tokens", err) ||
                !alloc(x, (size_t) T * D * sizeof(float), "x", err))
                return false;
            if (!ck(cudaMemcpyAsync(d_tokens.p, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st),
                    "tokens", err))
                return false;
            basalt::kernels::iq_embed_rows(emb->type, emb->ptr, basalt::kernels::iq_row_bytes(emb->type, D),
                                           (const int32_t*) d_tokens.p, T, D, (float*) x.p, st);
            free_dev(d_tokens.p);   // the embedding was the only use of the token ids
        }
        if (!alloc(d_pos, (size_t) T * 3 * sizeof(int32_t), "pos", err) ||
            !ck(cudaMemcpyAsync(d_pos.p, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st),
                "pos", err))
            return false;

        int max_nh = 0;
        for (int l = layer_lo; l < layer_hi; ++l) max_nh = std::max(max_nh, p.geo.n_head[(size_t) l]);
        Dev scratch;
        int scratch_dev = -1;
        // Attention runs in row groups of at most kStep35MmvqCols, so its scratch is sized for a group, not the step.
        const int attn_rows = std::min(T, kStep35MmvqCols);
        const int64_t scratch_cells = kv ? kv->cap + attn_rows : 0;

        for (int l = layer_lo; l < layer_hi; ++l) {
            const int dev = dev_of(l);
            if (dev != cur) {
                // the layer split: the hidden rows cross to the next card
                std::vector<float> hx((size_t) T * D);
                if (!ck(cudaMemcpy(hx.data(), x.p, hx.size() * sizeof(float), cudaMemcpyDeviceToHost), "split read", err))
                    return false;
                free_dev(x.p);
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
                free_dev(d_pos.p);
                if (!alloc(d_pos, (size_t) T * 3 * sizeof(int32_t), "pos", err) ||
                    !ck(cudaMemcpy(d_pos.p, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "pos", err))
                    return false;
            }
            if (kv && scratch_dev != dev) {
                if (scratch.p) {
                    free_dev(scratch.p);
                }
                if (!alloc(scratch,
                           basalt::kernels::gqa_decode_scratch_floats(scratch_cells, attn_rows, max_nh, HD) *
                               sizeof(float),
                           "scratch", err))
                    return false;
                scratch_dev = dev;
            }
            // Layer-local buffers are used only by this device's compute stream. Reuse them in stream order,
            // keeping the hidden rows, positions and attention scratch allocated above the checkpoint.
            struct LayerScratch {
                ForwardWorkspace& workspace;
                int device;
                size_t mark;
                ~LayerScratch() { workspace.rewind(device, mark); }
            } layer_scratch{scratch_workspace, dev, scratch_workspace.mark(dev)};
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

            // Attention, token-sliced at 512 rows like the MoE below: qkv/gate/out buffers stay slice-sized,
            // and each row's attention is computed exactly as one row at a time. Quantization is per-row and
            // the mmvq/gate kernels are row-local, so slicing is bitwise vs the full-T path.
            Dev xn, q, k, v, qo, kc, vc, attn, gate, attn_out, xq, xq2;
            const int SLICE = 512;
            // FFN normalization and input quantization reuse these two buffers for the entire step.
            if (!alloc(xn, (size_t) T * D * sizeof(float), "xn", err) ||
                !alloc(q, (size_t) SLICE * qdim * sizeof(float), "q", err) ||
                !alloc(k, (size_t) SLICE * kvdim * sizeof(float), "k", err) ||
                !alloc(v, (size_t) SLICE * kvdim * sizeof(float), "v", err) ||
                !alloc(qo, (size_t) SLICE * qdim * sizeof(float), "qo", err) ||
                !alloc(attn, (size_t) SLICE * qdim * sizeof(float), "attn", err) ||
                !alloc(gate, (size_t) SLICE * nh * sizeof(float), "gate", err) ||
                !alloc(attn_out, (size_t) SLICE * D * sizeof(float), "attn_out", err) ||
                !alloc(xq, q8_1_bytes_rows(D, T), "xq", err) ||
                !alloc(xq2, q8_1_bytes_rows(qdim, SLICE), "xq2", err))
                return false;
            if (!kv && (!alloc(kc, (size_t) T * kvdim * sizeof(uint16_t), "kc", err) ||
                        !alloc(vc, (size_t) T * kvdim * sizeof(uint16_t), "vc", err)))
                return false;
            uint16_t* kc_ptr = kv ? (uint16_t*) kv->k[(size_t) l] : (uint16_t*) kc.p;
            uint16_t* vc_ptr = kv ? (uint16_t*) kv->v[(size_t) l] : (uint16_t*) vc.p;

            basalt::kernels::RopeSpec rope;
            rope.rot = swa ? 128 : 64;
            rope.theta = swa ? p.geo.rope_base_swa : p.geo.rope_base_full;
            prof.begin(0, st);
            for (int a0 = 0; a0 < T; a0 += SLICE) {
                const int n = std::min(SLICE, T - a0);
                float* x_t = (float*) x.p + (size_t) a0 * (size_t) D;
                basalt::kernels::rms_norm_rows(x_t, (const float*) attn_norm->ptr, (float*) xn.p, n, D,
                                               p.geo.rms_eps, st);
                quantize_rows((const float*) xn.p, xq.p, D, n, st);
                mmvq_rows(wq->type, wq->ptr, xq.p, (float*) q.p, D, qdim, n, st);
                mmvq_rows(wk->type, wk->ptr, xq.p, (float*) k.p, D, kvdim, n, st);
                mmvq_rows(wv->type, wv->ptr, xq.p, (float*) v.p, D, kvdim, n, st);
                mmvq_rows(wg->type, wg->ptr, xq.p, (float*) gate.p, D, nh, n, st);
                // Keep KV writes within one row group so the SWA ring retains its visible history.
                for (int r0 = 0; r0 < n; r0 += kStep35MmvqCols) {
                    const int rows = std::min(kStep35MmvqCols, n - r0);
                    const int64_t gpos = pos0 + a0 + r0;
                    float* qo_g = (float*) qo.p + (size_t) r0 * (size_t) qdim;
                    float* attn_g = (float*) attn.p + (size_t) r0 * (size_t) qdim;
                    basalt::kernels::attn_qk_prepare((const float*) q.p + (size_t) r0 * (size_t) qdim,
                                                     (const float*) k.p + (size_t) r0 * (size_t) kvdim,
                                                     (const float*) v.p + (size_t) r0 * (size_t) kvdim,
                                                     (const float*) qn->ptr, (const float*) kn->ptr, p.geo.rms_eps, rope,
                                                     (const int32_t*) d_pos.p + (size_t) (a0 + r0) * 3, rows, nh, nkv, qo_g, kc_ptr,
                                                     vc_ptr, gpos, st, HD, false, kv && swa ? kv->cap : 0);
                    if (kv && swa && gpos + rows > kv->window) {
                        // the ring wraps (or the window's low bound cuts the cache): the window kernel reads it
                        basalt::kernels::gqa_window_attn(qo_g, kc_ptr, vc_ptr, nh, nkv, HD, gpos, rows, gpos + rows, kv->window,
                                                         kv->cap, (float*) scratch.p, scratch_cells, attn_g, st, false, {},
                                                         0, true);
                    } else {
                        // the whole visible range is contiguous from cell 0 (a full layer, or a SWA layer before its wrap)
                        basalt::kernels::gqa_prompt_attn(qo_g, kc_ptr, vc_ptr, nh, nkv, gpos, rows, attn_g, st, {}, nullptr, 0,
                                                         {}, HD);
                    }
                }
                kernels::head_gate_scale((float*) attn.p, (const float*) gate.p, n, nh, HD, st);
                quantize_rows((const float*) attn.p, xq2.p, qdim, n, st);
                mmvq_rows(wo->type, wo->ptr, xq2.p, (float*) attn_out.p, qdim, D, n, st);
                basalt::kernels::add_inplace((float*) x.p + (size_t) a0 * (size_t) D, (const float*) attn_out.p,
                                             (int64_t) n * D, st);
            }

            if (!p.geo.is_moe(l)) {
                const DevTensor* wgate = need(name(l, "ffn_gate.weight"));
                const DevTensor* wup = need(name(l, "ffn_up.weight"));
                const DevTensor* wdown = need(name(l, "ffn_down.weight"));
                if (!wgate || !wup || !wdown) return false;
                const float clamp = p.geo.clamp_exp[(size_t) l];
                Dev fg, fu, fh, hq, fout;
                if (!alloc(fg, (size_t) T * DENSE_FF * sizeof(float), "fg", err) ||
                    !alloc(fu, (size_t) T * DENSE_FF * sizeof(float), "fu", err) ||
                    !alloc(hq, q8_1_bytes_rows(DENSE_FF, T), "hq", err) ||
                    !alloc(fout, (size_t) T * D * sizeof(float), "fout", err) ||
                    (clamp > 0.0f && !alloc(fh, (size_t) T * DENSE_FF * sizeof(float), "fh", err)))
                    return false;
                basalt::kernels::rms_norm_rows((const float*) x.p, (const float*) ffn_norm->ptr, (float*) xn.p, T, D,
                                               p.geo.rms_eps, st);
                quantize_rows((const float*) xn.p, xq.p, D, T, st);
                mmvq_rows(wgate->type, wgate->ptr, xq.p, (float*) fg.p, D, DENSE_FF, T, st);
                mmvq_rows(wup->type, wup->ptr, xq.p, (float*) fu.p, D, DENSE_FF, T, st);
                if (clamp > 0.0f) {
                    kernels::swiglu_postclamp((const float*) fg.p, (const float*) fu.p, clamp, (float*) fh.p,
                                              (int64_t) T * DENSE_FF, st);
                    quantize_rows((const float*) fh.p, hq.p, DENSE_FF, T, st);
                } else {
                    swiglu_quantize_rows((const float*) fg.p, (const float*) fu.p, hq.p, DENSE_FF, T, st);
                }
                mmvq_rows(wdown->type, wdown->ptr, hq.p, (float*) fout.p, DENSE_FF, D, T, st);
                basalt::kernels::add_inplace((float*) x.p, (const float*) fout.p, (int64_t) T * D, st);
                prof.end(0, st);
                continue;
            }

            // MoE: the residual into the FFN, the router, the shared expert and the routed experts
            const auto prof_moe0 = ProfClock::now();
            prof.end(0, st);
            prof.begin(1, st);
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
                !alloc(hq, q8_1_bytes_rows(FF, T), "hq", err) ||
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
            if (!ck(cudaMemcpyAsync(host_ids_ptr, ids_d.p, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    st),
                    "ids", err))
                return false;
            if (!ck(cudaStreamSynchronize(st), "ids sync", err)) return false;

            quantize_rows((const float*) xn.p, xq.p, D, T, st);
            mmvq_rows(sg->type, sg->ptr, xq.p, (float*) sgate.p, D, FF, T, st);
            mmvq_rows(su->type, su->ptr, xq.p, (float*) sup.p, D, FF, T, st);
            if (clamp_shexp > 0.0f) {
                kernels::swiglu_postclamp((const float*) sgate.p, (const float*) sup.p, clamp_shexp, (float*) sh.p,
                                          (int64_t) T * FF, st);
                quantize_rows((const float*) sh.p, hq.p, FF, T, st);
            } else {
                swiglu_quantize_rows((const float*) sgate.p, (const float*) sup.p, hq.p, FF, T, st);
            }
            mmvq_rows(sd->type, sd->ptr, hq.p, (float*) shared_dev.p, FF, D, T, st);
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
            // CPU-pool path (decode only, first cut): tier misses are computed on the CPU pool from host RAM while
            // the GPU computes the hits, instead of being copied over PCIe on the critical path. The pool is
            // With a CPU expert pool and T == 1; otherwise the copy path runs
            // exactly as before. Any failure to build the CPU format falls back to the copy path for this layer.
            const bool use_cpu_want = cpu_pool && tier_l && T == 1 && !prefix && es.host;
            basalt::kernels::cpu::NativeFmt cpu_fmt;
            bool use_cpu = false;
            std::vector<uint8_t> tier_is_cpu;
            std::vector<float> cpu_xn, cpu_rows;
            std::vector<uint8_t> cpu_act;
            std::vector<basalt::kernels::cpu::ExpertJobMulti> cpu_jobs;
            bool cpu_batch = false;
            if (use_cpu_want) {
                std::string fmt_err;
                if (basalt::kernels::cpu::native_fmt(el->gu_type, el->d_type, D, FF, cpu_fmt, fmt_err, clamp_exp)) {
                    cpu_xn.resize((size_t) T * D);
                    if (!ck(cudaMemcpy(cpu_xn.data(), xn.p, cpu_xn.size() * sizeof(float), cudaMemcpyDeviceToHost),
                            "cpu xn", err))
                        return false;
                    tier_blobs.resize((size_t) T * K);
                    tier_is_cpu.assign((size_t) T * K, 0);
                    const auto tier_stats0 = tier_l->stats();
                    const auto prof_tier0 = ProfClock::now();
                    const bool tier_ok =
                        tier_l->begin_layer_cpu(l, host_ids_ptr, T * K, tier_blobs.data(), tier_is_cpu.data(), st, err);
                    if (prof.on) {
                        prof_tier_ms = prof_ms(prof_tier0, ProfClock::now());
                        prof.tier += prof_tier_ms;
                        const auto tier_stats1 = tier_l->stats();
                        prof.misses += tier_stats1.misses - tier_stats0.misses;
                        prof.bytes += tier_stats1.bytes_copied - tier_stats0.bytes_copied;
                    }
                    if (!tier_ok) return false;
                    cpu_act.assign(cpu_fmt.act_bytes, 0);
                    basalt::kernels::cpu::native_quant_act(cpu_fmt, cpu_xn.data(), cpu_act.data());
                    int n_miss = 0;
                    for (int i = 0; i < T * K; ++i)
                        if (tier_is_cpu[(size_t) i]) ++n_miss;
                    cpu_rows.assign((size_t) n_miss * D, 0.f);
                    cpu_jobs.reserve((size_t) n_miss);
                    int mi = 0;
                    for (int i = 0; i < T * K; ++i) {
                        if (!tier_is_cpu[(size_t) i]) continue;
                        const int e = host_ids_ptr[i];
                        basalt::kernels::cpu::ExpertJobMulti job;
                        job.blob = es.host + el->offset + (size_t) e * el->blob_bytes;
                        job.nt = 1;
                        job.nact[0] = cpu_act.data();
                        job.out[0] = cpu_rows.data() + (size_t) mi * D;
                        cpu_jobs.push_back(job);
                        ++mi;
                    }
                    if (!cpu_jobs.empty())
                        cpu_batch = cpu_pool->start_split_multi_native(cpu_fmt, cpu_jobs.data(), (int) cpu_jobs.size());
                    use_cpu = true;
                }
            }
            if (tier_l && !use_cpu) {
                tier_blobs.resize((size_t) T * K);
                const auto tier_stats0 = tier_l->stats();
                const auto prof_tier0 = ProfClock::now();
                const bool tier_ok = tier_l->begin_layer(l, host_ids_ptr, T * K, tier_blobs.data(), st, err);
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

            prof.end(1, st);
            prof.begin(2, st);
            if (!ck(cudaMemsetAsync(moe_dev.p, 0, (size_t) T * D * sizeof(float), st), "moe zero", err))
                return false;
            // Grouped prefill (T > 1, tier path): all entries through native_expert_grouped in per-expert groups
            // instead of per-pair mmvq launches. Misses are still copied by begin_layer above (the CPU grouped
            // dispatch is a later task); the grouped kernel only removes launches and per-token weight re-reads.
            // Bitwise vs the per-pair loop: grouped decode-once is bitwise per entry (native_expert_parity at this
            // geometry) and moe_combine sums in (t, kk) order like add_scaled (ops parity, bitwise).
            bool grouped = false;
            basalt::kernels::NativeExpertLayout grp_layout;
            if (T > 1 && tier_l && !use_cpu && !prefix &&
                basalt::kernels::native_expert_supported(el->gu_type, el->d_type, D, FF)) {
                grp_layout = basalt::kernels::native_expert_layout(el->gu_type, el->d_type, D, FF, clamp_exp);
                grp_layout.exact_mmvq = (el->gu_type == 11 || el->gu_type == 12) &&
                                        (el->d_type == 11 || el->d_type == 12);
                grouped = true;
            }
            if (grouped) {
                // Token slices of at most 512 rows: y_entries and the grouped scratch stay slice-sized however
                // wide the step is (8192 rows need 1 GB unbatched). The tier lookup above is still once per layer
                // over all entries, so delivery amortizes over the whole step; slices only batch the compute.
                // moe_combine writes disjoint token rows per slice, in the same (t, kk) order - bitwise.
                for (int t0 = 0; t0 < T; t0 += 512) {
                    const int t1 = std::min(t0 + 512, T);
                    const int e0 = t0 * K, e1 = t1 * K, n_entries = e1 - e0;
                    std::vector<int> group_of((size_t) NE, -1);
                    std::vector<int> uniq;
                    std::vector<int> first_entry;  // per group: global first entry index (for wait_expert)
                    for (int i = e0; i < e1; ++i) {
                        const int e = host_ids_ptr[(size_t) i];
                        if (group_of[(size_t) e] < 0) {
                            group_of[(size_t) e] = (int) uniq.size();
                            uniq.push_back(e);
                            first_entry.push_back(i);
                        }
                    }
                    const int n_groups = (int) uniq.size();
                    unsigned long long* grp_ptr = (unsigned long long*) pinned_grp_ptr.p;
                    int32_t* grp_start = (int32_t*) pinned_grp_start.p;
                    int32_t* ent_tok = (int32_t*) pinned_ent_tok.p;
                    int32_t* ent_dst = (int32_t*) pinned_ent_dst.p;
                    for (int g = 0; g < n_groups; ++g) grp_start[g] = 0;
                    {
                        std::vector<int> cursor((size_t) n_groups, 0);
                        std::vector<int> cnt((size_t) n_groups, 0);
                        for (int i = e0; i < e1; ++i) cnt[(size_t) group_of[(size_t) host_ids_ptr[(size_t) i]]]++;
                        int running = 0;
                        for (int g = 0; g < n_groups; ++g) {
                            grp_start[g] = running;
                            cursor[(size_t) g] = running;
                            grp_ptr[g] = (unsigned long long) tier_blobs[(size_t) first_entry[(size_t) g]];
                            running += cnt[(size_t) g];
                        }
                        grp_start[n_groups] = running;
                        for (int i = e0; i < e1; ++i) {
                            const int g = group_of[(size_t) host_ids_ptr[(size_t) i]];
                            const int pos = cursor[(size_t) g]++;
                            ent_tok[pos] = i / K;          // global token (xq is full-width)
                            ent_dst[pos] = i - e0;         // slice-local entry (y_entries is slice-sized)
                        }
                    }
                    struct SliceScratch {
                        ForwardWorkspace& workspace;
                        int device;
                        size_t mark;
                        ~SliceScratch() { workspace.rewind(device, mark); }
                    } slice_scratch{scratch_workspace, dev_of(l), scratch_workspace.mark(dev_of(l))};
                    Dev grp_ptr_d, grp_start_d, ngroups_d, ent_tok_d, ent_dst_d, y_entries, scratch_d;
                    int ngroups_host = n_groups;
                    const size_t slice_scratch_bytes =
                        basalt::kernels::native_expert_scratch_bytes(grp_layout, (int64_t) n_entries);
                    if (!alloc(grp_ptr_d, (size_t) n_groups * 8, "grp ptr", err) ||
                        !alloc(grp_start_d, (size_t) (n_groups + 1) * 4, "grp start", err) ||
                        !alloc(ngroups_d, 4, "grp n", err) ||
                        !alloc(ent_tok_d, (size_t) n_entries * 4, "ent tok", err) ||
                        !alloc(ent_dst_d, (size_t) n_entries * 4, "ent dst", err) ||
                        !alloc(y_entries, (size_t) n_entries * D * sizeof(float), "grouped out", err) ||
                        !alloc(scratch_d, slice_scratch_bytes, "grouped scratch", err))
                        return false;
                    if (!ck(cudaMemcpyAsync(grp_ptr_d.p, grp_ptr, (size_t) n_groups * 8, cudaMemcpyHostToDevice, st), "grp ptr copy", err) ||
                        !ck(cudaMemcpyAsync(grp_start_d.p, grp_start, (size_t) (n_groups + 1) * 4, cudaMemcpyHostToDevice, st), "grp start copy", err) ||
                        !ck(cudaMemcpyAsync(ngroups_d.p, &ngroups_host, 4, cudaMemcpyHostToDevice, st), "grp n copy", err) ||
                        !ck(cudaMemcpyAsync(ent_tok_d.p, ent_tok, (size_t) n_entries * 4, cudaMemcpyHostToDevice, st), "ent tok copy", err) ||
                        !ck(cudaMemcpyAsync(ent_dst_d.p, ent_dst, (size_t) n_entries * 4, cudaMemcpyHostToDevice, st), "ent dst copy", err))
                        return false;
                    // One wait per distinct expert (all its entries share the slot), not per entry.
                    for (int g = 0; g < n_groups; ++g) tier_l->wait_expert(first_entry[(size_t) g], st);
                    if (clamp_exp > 0.0f) {
                        basalt::kernels::native_expert_grouped_clamped(grp_layout, clamp_exp, (const unsigned long long*) grp_ptr_d.p,
                                                                       (const int32_t*) grp_start_d.p, (const int32_t*) ngroups_d.p,
                                                                       (const int32_t*) ent_dst_d.p, (const int32_t*) ent_tok_d.p,
                                                                       n_groups, n_entries, xq.p, scratch_d.p,
                                                                       (float*) y_entries.p, st, 0, /*clamp_after_silu=*/true);
                    } else {
                        basalt::kernels::native_expert_grouped(grp_layout, (const unsigned long long*) grp_ptr_d.p,
                                                               (const int32_t*) grp_start_d.p, (const int32_t*) ngroups_d.p,
                                                               (const int32_t*) ent_dst_d.p, (const int32_t*) ent_tok_d.p,
                                                               n_groups, n_entries, xq.p, scratch_d.p,
                                                               (float*) y_entries.p, st);
                    }
                    kernels::moe_combine((const float*) y_entries.p, (const float*) weights_d.p + (size_t) e0,
                                         (float*) moe_dev.p + (size_t) t0 * D, t1 - t0, K, D, st);
                    if (prof.on) prof.experts += n_entries;
                    // The pinned host tables are reused by the next slice; their async H2D copies must have
                    // completed before the host overwrites them (and the arena rewind below reuses device memory).
                    if (!ck(cudaStreamSynchronize(st), "grouped slice", err)) return false;
                }
            } else {
            const size_t xq_col = basalt::kernels::native_q8_1_bytes(D, 1);
            for (int t = 0; t < T; ++t) {
                const uint8_t* xt = (const uint8_t*) xq.p + (size_t) t * xq_col;
                for (int kk = 0; kk < K; ++kk) {
                    if (use_cpu && tier_is_cpu[(size_t) t * K + kk]) {
                        if (prof.on) ++prof.experts;  // computed on the CPU pool, merged below
                        continue;
                    }
                    const int e = host_ids_ptr[(size_t) t * K + kk];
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
            }  // else (per-pair)
            if (use_cpu) {
                if (cpu_batch) cpu_pool->finish_split_multi_native();
                int mi = 0;
                for (int i = 0; i < T * K; ++i) {
                    if (!tier_is_cpu[(size_t) i]) continue;
                    const int t = i / K, kk = i % K;
                    if (!ck(cudaMemcpyAsync(y.p, cpu_rows.data() + (size_t) mi * D, (size_t) D * sizeof(float),
                                           cudaMemcpyHostToDevice, st),
                            "cpu expert row", err))
                        return false;
                    basalt::kernels::add_scaled((float*) moe_dev.p + (size_t) t * D, (const float*) y.p,
                                                (const float*) weights_d.p + (size_t) t * K + kk, D, st);
                    ++mi;
                }
            }
            prof.end(2, st);
            if (tier_l) {
                tier_l->end_layer();
                if (use_cpu && !tier_is_cpu.empty() &&
                    !tier_l->admit_cpu(l, host_ids_ptr, T * K, tier_is_cpu.data(), st, err))
                    return false;
            }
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
                prof.finish(streams, cudaSuccess);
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

        if (out_hidden) {
            // Stage exit: capture the hidden rows for the next stage (sync copy, one per chunk).
            out_hidden->assign((size_t) T * D, 0.0f);
            if (!ck(cudaMemcpy(out_hidden->data(), x.p, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToHost),
                    "stage hidden read", err))
                return false;
            const cudaError_t status = cudaStreamSynchronize(st);
            prof.finish(streams, status);
            return ck(status, "stage exit sync", err);
        }

        if (!logits && !sample) {
            // Complete the KV writes before the next forward can reuse this workspace.
            const cudaError_t status = cudaStreamSynchronize(st);
            prof.finish(streams, status);
            return ck(status, "KV-only forward sync", err);
        }

        // the head and the embedding live on the main card
        if (cur != 0) {
            std::vector<float> hx((size_t) T * D);
            if (!ck(cudaMemcpy(hx.data(), x.p, hx.size() * sizeof(float), cudaMemcpyDeviceToHost), "head read", err))
                return false;
            free_dev(x.p);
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
        prof.begin(3, st);
        // A wide step only needs its last row's logits, and T rows of a 128896 vocabulary would not fit the scratch
        // arena (512 rows is 264 MiB). Up to kStep35MmvqCols rows every row is still produced, as before.
        const int head_T = T > kStep35MmvqCols ? 1 : T;
        const float* x_head = (const float*) x.p + (size_t) (T - head_T) * D;
        Dev xn, xq, logits_d;
        if (!alloc(xn, (size_t) head_T * D * sizeof(float), "xn", err) ||
            !alloc(xq, q8_1_bytes_rows(D, head_T), "xq", err) ||
            (!sample && !alloc(logits_d, (size_t) head_T * p.geo.n_vocab * sizeof(float), "logits", err)))
            return false;
        basalt::kernels::rms_norm_rows(x_head, (const float*) on->ptr, (float*) xn.p, head_T, D, p.geo.rms_eps, st);
        quantize_rows((const float*) xn.p, xq.p, D, head_T, st);   // the normalized row, as before
        auto* head_rows = sample ? sample->logits : static_cast<float*>(logits_d.p);
        mmvq_rows(oh->type, oh->ptr, xq.p, head_rows, D, (int) p.geo.n_vocab, head_T, st);
        prof.end(3, st);
        if (sample) {
            basalt::kernels::sample_tokens(head_rows, 1, (int) p.geo.n_vocab, sample->history, sample->history_len,
                                           sample->params, sample->pick, st);
            if (!ck(cudaMemcpyAsync(sample->host_pick, sample->pick, sizeof(int32_t), cudaMemcpyDeviceToHost, st),
                    "sampler readback", err))
                return false;
            const cudaError_t status = cudaStreamSynchronize(st);
            prof.finish(streams, status);
            return ck(status, "sampler sync", err);
        }
        logits->resize((size_t) head_T * p.geo.n_vocab);
        if (!ck(cudaMemcpyAsync(logits->data(), logits_d.p, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, st),
                "logits", err)) {
            prof.finish(streams, cudaGetLastError());
            return false;
        }
        if (!ck(cudaStreamSynchronize(st), "logits sync", err)) {
            prof.finish(streams, cudaGetLastError());
            return false;
        }
        prof.finish(streams, cudaSuccess);
        return true;
    } catch (const std::exception& e) {
        err = std::string("step35 forward: ") + e.what();
        return false;
    }
}

}  // namespace

struct ForwardWorkspace::Arena {
    static constexpr size_t kBytes = 320 * 1024 * 1024;
    int device = -1;
    size_t capacity = kBytes;
    void* base = nullptr;
    size_t used = 0;
    ~Arena() {
        if (!base) return;
        core::OnDevice here(device);
        cudaFree(base);
    }
};

ForwardWorkspace::ForwardWorkspace() = default;
ForwardWorkspace::~ForwardWorkspace() = default;

void ForwardWorkspace::reset() {
    for (auto& [device, arena] : arenas_) {
        (void) device;
        arena->used = 0;
    }
}

size_t ForwardWorkspace::mark(int device) const {
    const auto it = arenas_.find(device);
    return it == arenas_.end() ? 0 : it->second->used;
}

void ForwardWorkspace::rewind(int device, size_t mark) {
    const auto it = arenas_.find(device);
    if (it != arenas_.end()) it->second->used = mark;
}

size_t ForwardWorkspace::reserved(int device) const {
    const auto it = arenas_.find(device);
    return it != arenas_.end() && it->second->base ? it->second->capacity : 0;
}

bool ForwardWorkspace::reserve(int device, size_t bytes, std::string& err) {
    auto& slot = arenas_[device];
    if (!slot) slot = std::make_unique<Arena>();
    if (slot->base && slot->capacity >= bytes) return true;
    core::OnDevice here(device);
    if (slot->base) {
        // Only ever called before the first forward, so nothing is live in the arena.
        cudaFree(slot->base);
        slot->base = nullptr;
        slot->used = 0;
    }
    slot->device = device;
    slot->capacity = std::max(slot->capacity, bytes);
    const cudaError_t status = cudaMalloc(&slot->base, slot->capacity);
    if (status != cudaSuccess) {
        err = std::string("step35 workspace: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

void ForwardWorkspace::transfer_to(int device, ForwardWorkspace& target) {
    target.arenas_.insert(arenas_.extract(device));
}

bool ForwardWorkspace::allocate(size_t bytes, void** out, std::string& err) {
    *out = nullptr;
    if (!bytes) return true;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        err = "step35 workspace: cannot identify device";
        return false;
    }
    auto& slot = arenas_[device];
    if (!slot) slot = std::make_unique<Arena>();
    if (!slot->base) {
        slot->device = device;
        const cudaError_t status = cudaMalloc(&slot->base, slot->capacity);
        if (status != cudaSuccess) {
            err = "step35 workspace: cannot allocate " + std::to_string(slot->capacity) + " bytes on device " +
                  std::to_string(device) + ": " + cudaGetErrorString(status);
            return false;
        }
    }
    const size_t offset = (slot->used + 255) & ~size_t(255);
    if (bytes > slot->capacity - offset) {
        err = "step35 workspace: forward scratch exhausted (need " + std::to_string(offset + bytes) +
               " bytes, limit " + std::to_string(slot->capacity) + ")";
        return false;
    }
    *out = static_cast<uint8_t*>(slot->base) + offset;
    slot->used = offset + bytes;
    return true;
}

bool forward_prefix(const Pack& p, const std::map<std::string, DevTensor>& dense, const int32_t* tokens, int T,
                    const uint8_t* layer3_experts, PrefixOutput& out, std::string& err) {
    if (!layer3_experts) {
        err = "step35 prefix: no layer-3 experts";
        return false;
    }
    ExpertSource es;
    es.prefix_dev = layer3_experts;
    return run_forward(p, dense, tokens, T, 4, es, &out, nullptr, nullptr, 0, nullptr, nullptr, nullptr, err, nullptr);
}

bool forward_full(const Pack& p, const std::map<std::string, DevTensor>& dense, const int32_t* tokens, int T,
                  const uint8_t* experts_host, std::vector<float>& logits, std::string& err, Step35ExpertTier* tier,
                  const std::vector<int>* layer_devices,
                  const std::vector<Step35ExpertTier*>* layer_tiers,
                  ForwardWorkspace* workspace, basalt::kernels::cpu::ExpertPool* cpu_pool, int layer_lo, int layer_hi,
                  const std::vector<float>* in_hidden, std::vector<float>* out_hidden) {
    if (!experts_host && !tier && !layer_tiers) {
        err = "step35 full: no experts";
        return false;
    }
    ExpertSource es;
    es.host = experts_host;
    return run_forward(p, dense, tokens, T, p.geo.n_layers, es, nullptr, &logits, nullptr, 0, tier, layer_devices,
                       layer_tiers, err, workspace, nullptr, cpu_pool, layer_lo, layer_hi, in_hidden, out_hidden);
}

bool kv_alloc(const Pack& p, int max_context, KvCache& kv, std::string& err,
              const std::vector<int>* layer_devices, int max_step, int64_t base_positions,
              const std::map<int, uint64_t>* keep_free) {
    kv_free(kv);
    if (max_context < 1 || p.geo.window < 1 || max_step < 1 || max_step > kStep35MaxStep || base_positions < 1) {
        err = "step35 kv: bad context, window, step or base";
        return false;
    }
    kv.max_context = max_context;
    kv.window = p.geo.window;
    kv.cap = p.geo.window + max_step;   // the ring must hold a whole step's rows without overwriting what they read
    kv.base_positions = std::min<int64_t>(max_context, base_positions);
    const int n = p.geo.n_layers;
    kv.device.assign((size_t) n, 0);
    kv.k.assign((size_t) n, nullptr);
    kv.v.assign((size_t) n, nullptr);
    kv.elastic_k.resize((size_t) n);
    kv.elastic_v.resize((size_t) n);
    kv.elastic = core::vmm::supported();
    const auto keep = [&](int dev) -> uint64_t {
        if (!keep_free) return 0;
        const auto it = keep_free->find(dev);
        return it == keep_free->end() ? 0 : it->second;
    };
    for (int l = 0; l < n; ++l) {
        const int dev = layer_devices && l < (int) layer_devices->size() ? (*layer_devices)[(size_t) l] : 0;
        core::OnDevice here(dev);
        kv.device[(size_t) l] = dev;
        const bool swa = p.geo.is_swa[(size_t) l];
        const int64_t cells = swa ? kv.cap : max_context;
        const size_t row = (size_t) p.geo.n_head_kv[(size_t) l] * HD * sizeof(uint16_t);
        const size_t bytes = (size_t) cells * row;
        if (!swa && core::vmm::supported()) {
            auto k = std::make_unique<core::ElasticArray>();
            auto v = std::make_unique<core::ElasticArray>();
            if (!k->open(bytes, err, 1) || !v->open(bytes, err, 1)) {
                kv_free(kv);
                return false;
            }
            // ElasticArray falls back to a plain allocation if address reservation fails. Keep the owner either
            // way; if any layer is plain, all full layers are backed whole below.
            if (k->backed() != 0 || v->backed() != 0) kv.elastic = false;
            kv.k[(size_t) l] = k->data();
            kv.v[(size_t) l] = v->data();
            kv.elastic_k[(size_t) l] = std::move(k);
            kv.elastic_v[(size_t) l] = std::move(v);
        } else {
            if (cudaMalloc(&kv.k[(size_t) l], bytes) != cudaSuccess || cudaMalloc(&kv.v[(size_t) l], bytes) != cudaSuccess) {
                err = "step35 kv: out of device memory";
                kv_free(kv);
                return false;
            }
            if (!swa) kv.elastic = false;
        }
    }
    // Back the initial prefix, or the whole cache when any layer had to use the plain fallback.
    const int64_t positions = kv.elastic ? kv.base_positions : max_context;
    for (int l = 0; l < n; ++l) {
        if (p.geo.is_swa[(size_t) l]) continue;
        const size_t row = (size_t) p.geo.n_head_kv[(size_t) l] * HD * sizeof(uint16_t);
        const uint64_t want = (uint64_t) positions * row;
        const uint64_t keep_bytes = keep(kv.device[(size_t) l]);
        if (kv.elastic_k[(size_t) l]) {
            if (!kv.elastic_k[(size_t) l]->ensure(want, keep_bytes, err) ||
                !kv.elastic_v[(size_t) l]->ensure(want, keep_bytes, err)) {
                kv_free(kv);
                return false;
            }
        }
    }
    kv.backed_positions = positions;
    return true;
}

void kv_free(KvCache& kv) {
    for (size_t l = 0; l < kv.k.size(); ++l) {
        const int dev = l < kv.device.size() ? kv.device[l] : 0;
        core::OnDevice here(dev);
        if (l < kv.elastic_k.size() && kv.elastic_k[l]) {
            kv.k[l] = nullptr;
            kv.elastic_k[l].reset();
        } else if (kv.k[l]) {
            cudaFree(kv.k[l]);
        }
        if (l < kv.elastic_v.size() && kv.elastic_v[l]) {
            kv.v[l] = nullptr;
            kv.elastic_v[l].reset();
        } else if (kv.v[l]) {
            cudaFree(kv.v[l]);
        }
    }
    kv.k.clear();
    kv.v.clear();
    kv.elastic_k.clear();
    kv.elastic_v.clear();
    kv.device.clear();
    kv.max_context = kv.window = kv.cap = 0;
    kv.backed_positions = kv.base_positions = 0;
    kv.elastic = false;
}

bool forward_step(const Pack& p, const std::map<std::string, DevTensor>& dense, KvCache& kv,
                  const uint8_t* experts_host, const int32_t* tokens, int T, int64_t pos0,
                  std::vector<float>& logits, std::string& err, Step35ExpertTier* tier,
                  const std::vector<int>* layer_devices,
                  const std::vector<Step35ExpertTier*>* layer_tiers,
                  ForwardWorkspace* workspace, bool want_logits, const DeviceSample* sample,
                  basalt::kernels::cpu::ExpertPool* cpu_pool, int layer_lo, int layer_hi,
                  const std::vector<float>* in_hidden, std::vector<float>* out_hidden) {
    if (!want_logits || sample) logits.clear();
    if (sample && T != 1) {
        err = "step35 step: device sampling requires one row";
        return false;
    }
    if (!experts_host && !tier && !layer_tiers) {
        err = "step35 step: no experts";
        return false;
    }
    // A SWA layer reads the contiguous prompt path until its window wraps and the ring path after it. Split a step at
    // that boundary so a token's path depends on its absolute position only, never on how the caller chunked the prompt.
    // The two sub-steps are independent token subsets (each embeds its own rows): staged hidden inputs/outputs are
    // row-sliced per subset, never chained between sub-steps.
    if (kv.window > 0 && pos0 < kv.window && pos0 + T > kv.window) {
        const int first = (int) (kv.window - pos0);
        const size_t Dd = 4096;
        auto slice_in = [&](const std::vector<float>* h, int first_rows) {
            if (!h) return std::vector<float>{};
            return std::vector<float>(h->begin() + (size_t) first_rows * Dd, h->end());
        };
        const std::vector<float> in_b = in_hidden ? slice_in(in_hidden, first) : std::vector<float>{};
        const std::vector<float> in_a = in_hidden
            ? std::vector<float>(in_hidden->begin(), in_hidden->begin() + (size_t) first * Dd)
            : std::vector<float>{};
        std::vector<float> a, b, ha, hb;
        if (!forward_step(p, dense, kv, experts_host, tokens, first, pos0, a, err, tier, layer_devices, layer_tiers,
                          workspace, want_logits, nullptr, cpu_pool, layer_lo, layer_hi,
                          in_hidden ? &in_a : nullptr, out_hidden ? &ha : nullptr))
            return false;
        if (!forward_step(p, dense, kv, experts_host, tokens + first, T - first, pos0 + first, b, err, tier,
                          layer_devices, layer_tiers, workspace, want_logits, nullptr, cpu_pool, layer_lo, layer_hi,
                          in_hidden ? &in_b : nullptr, out_hidden ? &hb : nullptr))
            return false;
        logits = std::move(a);
        logits.insert(logits.end(), b.begin(), b.end());
        if (out_hidden) ha.insert(ha.end(), hb.begin(), hb.end()), *out_hidden = std::move(ha);
        return true;
    }
    ExpertSource es;
    es.host = experts_host;
    return run_forward(p, dense, tokens, T, p.geo.n_layers, es, nullptr, want_logits && !sample ? &logits : nullptr,
                       &kv, pos0, tier, layer_devices, layer_tiers, err, workspace, sample, cpu_pool, layer_lo,
                       layer_hi, in_hidden, out_hidden);
}

}  // namespace basalt::models::step35
