// src/models/step35/model.cpp - the Step-3.7-Flash load: the dense tensors to the GPU (milestone 1, T2.3 step A).
#include "models/step35/model.hpp"
#include "models/step35/forward.hpp"
#include "models/step35/session.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace basalt::models::step35 {
namespace {

// Request-owned buffers. The caller keeps the selected CUDA device current until destruction.
class VisionGemm {
public:
    ~VisionGemm() {
        if (blas_) cublasDestroy(blas_);
        for (auto& buffer : buffers_) if (buffer.ptr) cudaFree(buffer.ptr);
    }

    bool run(const float* x, const uint16_t* w, float* y, int rows, int outs, int ins) {
        if (failed_) return false;
        const size_t inputs = (size_t) rows * ins;
        rounded_.resize(inputs);
        for (size_t i = 0; i < inputs; ++i) rounded_[i] = __float2half_rn(x[i]);
        const size_t xb = inputs * sizeof(__half), wb = (size_t) outs * ins * sizeof(uint16_t);
        const size_t yb = (size_t) rows * outs * sizeof(float);
        const float one = 1.f, zero = 0.f;
        if ((!blas_ && cublasCreate(&blas_) != CUBLAS_STATUS_SUCCESS) ||
            !buffers_[0].reserve(xb) || !buffers_[1].reserve(wb) || !buffers_[2].reserve(yb) ||
            cudaMemcpy(buffers_[0].ptr, rounded_.data(), xb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(buffers_[1].ptr, w, wb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, outs, rows, ins, &one,
                         buffers_[1].ptr, CUDA_R_16F, ins, buffers_[0].ptr, CUDA_R_16F, ins,
                         &zero, buffers_[2].ptr, CUDA_R_32F, outs, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS ||
            cudaMemcpy(y, buffers_[2].ptr, yb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            failed_ = true;
            (void) cudaGetLastError();
            basalt::log::warn("basalt step35 vision", "GPU projection failed; remaining projections use CPU");
            return false;
        }
        return true;
    }

private:
    struct Buffer {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool reserve(size_t need) {
            if (need <= bytes) return true;
            if (ptr && cudaFree(ptr) != cudaSuccess) return false;
            ptr = nullptr;
            bytes = 0;
            if (cudaMalloc(&ptr, need) != cudaSuccess) return false;
            bytes = need;
            return true;
        }
    };
    Buffer buffers_[3];
    cublasHandle_t blas_ = nullptr;
    std::vector<__half> rounded_;
    bool failed_ = false;
};

constexpr int64_t kHeadDim = 128;        ///< attention.key_length == value_length
constexpr int64_t kKvBytes = 2;          ///< fp16 K and V cache entries
constexpr int64_t kTrainedContext = 262144;

}  // namespace

LoadBudget budget_of(const Pack& p, int64_t ctx) {
    LoadBudget b;
    for (const auto& [name, t] : p.tensors) b.dense_bytes += t.bytes;
    for (const ExpertLayer& e : p.experts) b.experts_bytes += e.blob_bytes * (uint64_t) p.geo.n_expert;

    // the KV layout comes from the pack's per-layer arrays: full layers keep every cell up to ctx, the sliding-window
    // layers keep only the window's cells (a ring)
    const Geometry& g = p.geo;
    for (int l = 0; l < g.n_layers; ++l) {
        const uint64_t per_cell = (uint64_t) g.n_head_kv[(size_t) l] * kHeadDim * 2 * kKvBytes;   // K and V
        if (g.is_swa[(size_t) l]) b.kv_bytes_ring += per_cell * (uint64_t) g.window;
        else b.kv_bytes_full += per_cell * (uint64_t) ctx;
    }
    return b;
}

bool is_dense_tensor(const std::string& name, int& layer) {
    layer = -1;
    if (name == "rope_freqs.weight") return false;              // identity: computed analytically (T1.1)
    if (name.compare(0, 4, "blk.") != 0) return true;           // token_embd, output, output_norm
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return false;
    layer = std::atoi(name.substr(4, dot - 4).c_str());
    const std::string rest = name.substr(dot + 1);
    // the routed experts are the only exclusions: they live in the experts section, not meta.tensors. The router
    // (ffn_gate_inp, exp_probs_b) and the shared expert (shexp) are ordinary dense tensors and load with the rest.
    if (rest.compare(0, 9, "ffn_gate_") == 0 || rest.compare(0, 8, "ffn_up_") == 0 || rest.compare(0, 9, "ffn_down_") == 0)
        return rest.find("_exps") == std::string::npos;
    return true;
}

model::Result StepModel::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& count,
                                    model::ImageGrid& grid) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (!vision_projector_) return {model::Status::NotImplemented, "step35: started without --vision"};
    vision::Image image;
    std::string err;
    if (!vision::decode_image(data, bytes, image, err)) return {model::Status::Error, "step35 vision: " + err};
    const auto& hp = vision_projector_->hp();
    std::vector<vision::Step3VLImage> views;
    vision::Size crops;
    if (!vision::step3vl_preprocess(image, hp.image_size, hp.longest_edge, hp.mean, hp.std, views, crops))
        return {model::Status::Error, "step35 vision: invalid image or projector settings"};
    rows.clear();
    const double preprocess_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::unique_ptr<core::OnDevice> device;
    std::unique_ptr<VisionGemm> workspace;
    vision::CpuEncoder::Step3VLGemm offload;
    bool released_tier = false;
    if (vision_gpu_ >= 0) {
        device = std::make_unique<core::OnDevice>(vision_gpu_);
        const auto status = cudaDeviceSynchronize();
        if (status != cudaSuccess) return {model::Status::Error, cudaGetErrorString(status)};
        released_tier = tiers_.erase(vision_gpu_) != 0;
        workspace = std::make_unique<VisionGemm>();
        offload = [&](const float* x, const uint16_t* w, float* y, int n, int outs, int ins) {
            return workspace->run(x, w, y, n, outs, ins);
        };
        basalt::log::info("basalt step35 vision", "transient projections on cuda%d (expert tier released: %s)",
                          vision_gpu_, released_tier ? "yes" : "no");
    }
    std::vector<float> encoded;
    for (size_t i = 0; i < views.size(); ++i) {
        // The text prompt places detail crops first, then the overview.
        const size_t view = (i + 1) % views.size();
        vision::CpuEncoder::Step3VLTimings timing;
        if (!vision_encoder_.encode_step3vl(views[view], encoded, {}, &timing, offload)) {
            err = "image encoder failed";
            break;
        }
        basalt::log::info("basalt step35 vision",
                          "%s %zu/%zu %dx%d: %.1f ms (patch/setup %.1f, attention %.1f, MLP %.1f, downsample %.1f, projector %.1f; "
                          "of total: input rounding %.1f, weight widening %.1f, GEMM %.1f)",
                          view == 0 ? "overview" : "crop", i + 1, views.size(), views[view].size.w, views[view].size.h,
                          timing.total_ms, timing.patch_ms, timing.attention_ms, timing.mlp_ms,
                          timing.downsample_ms, timing.projector_ms, timing.input_round_ms, timing.weight_widen_ms,
                          timing.gemm_ms);
        rows.insert(rows.end(), encoded.begin(), encoded.end());
    }
    workspace.reset();
    device.reset();
    if (released_tier) {
        std::string restore_error;
        if (!ensure_tier(restore_error)) return {model::Status::Error, "step35 vision: " + restore_error};
    }
    if (!err.empty()) return {model::Status::Error, "step35 vision: " + err};
    count = (int) (rows.size() / hp.proj);
    grid = {crops.w, crops.h};  // ENC carries the tile layout to the server for splitting into prompt records.
    basalt::log::info("basalt step35 vision", "%d rows in %.1f ms including %.1f ms of preprocessing", count,
                      std::chrono::duration<double, std::milli>(Clock::now() - start).count(), preprocess_ms);
    return {};
}

StepModel::~StepModel() {
    if (experts_pinned_) {
        if (cudaHostUnregister(experts_.data()) != cudaSuccess) (void) cudaGetLastError();
        experts_pinned_ = false;
    }
    for (auto& [device, tier] : tiers_) {
        core::OnDevice here(device);
        tier.reset();
    }
    tiers_.clear();
    for (auto& [name, t] : dense_) {
        if (!t.ptr) continue;
        core::OnDevice here(t.device);
        cudaFree(t.ptr);
    }
    if (fd_ >= 0) platform::close_fd(fd_);
}

bool StepModel::open(const std::string& path, std::string& err) {
    if (!open_pack(path, pack_, err)) return false;
    path_ = path;
    budget_ = budget_of(pack_, kTrainedContext);
    desc_.arch = "step35";
    desc_.n_layers = pack_.geo.n_layers;
    desc_.n_embd = pack_.geo.n_embd;
    desc_.n_expert = pack_.geo.n_expert;
    desc_.n_expert_used = pack_.geo.n_used;
    desc_.n_ff_exp = pack_.geo.n_ff_exp;
    desc_.n_expert_shared = pack_.geo.n_ff_shexp;
    desc_.n_vocab = pack_.geo.n_vocab;
    desc_.context_length = pack_.geo.context_length;
    desc_.expert_gate_up_type.assign((size_t) pack_.geo.n_layers, 0);
    desc_.expert_down_type.assign((size_t) pack_.geo.n_layers, 0);
    for (const ExpertLayer& e : pack_.experts) {
        if (e.layer < 0 || e.layer >= pack_.geo.n_layers) continue;
        desc_.expert_gate_up_type[(size_t) e.layer] = e.gu_type;
        desc_.expert_down_type[(size_t) e.layer] = e.d_type;
    }
    if (fd_ < 0) fd_ = platform::open_fd_utf8(path_);
    if (fd_ < 0) {
        err = "cannot open " + path + " for reading";
        return false;
    }
    return true;
}

bool StepModel::ensure_experts(std::string& err) {
    if (!experts_.empty()) return true;
    basalt::log::info("basalt step35", "reading the experts section into host memory (%.1f GiB)",
                      (double) pack_.experts_range.bytes / (1024.0 * 1024.0 * 1024.0));
    experts_.resize((size_t) pack_.experts_range.bytes);
    if (!core::read_range(pack_.experts_range, experts_, err)) {
        experts_.clear();
        return false;
    }
    const auto pin0 = std::chrono::steady_clock::now();
    const cudaError_t pin = cudaHostRegister(experts_.data(), experts_.size(), cudaHostRegisterPortable);
    const double pin_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pin0).count();
    if (pin == cudaSuccess) {
        experts_pinned_ = true;
        basalt::log::info("basalt step35", "pinned %.1f GiB of expert weights in %.2f s", experts_.size() /
                          (1024.0 * 1024.0 * 1024.0), pin_s);
    } else {
        (void) cudaGetLastError();
        basalt::log::warn("basalt step35", "could not pin expert weights (%s); copies will be staged and slow",
                          cudaGetErrorString(pin));
    }
    return true;
}

size_t StepModel::scratch_budget(int device, bool reclaim) const {
    core::OnDevice here(device);
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return 0;
    size_t hold = (size_t) (device == 0 ? split_reserve_mib_ : secondary_reserve_mib_) << 20;
    if (const auto* tier = tier_for_device(device); tier && reclaim && tier_slots_ <= 0) {
        uint64_t blob = 0;
        for (const auto& layer : pack_.experts) blob = std::max<uint64_t>(blob, layer.blob_bytes);
        free += (size_t) tier->slots() * blob;
        // A wide grouped forward may pin every expert in a layer at once.
        hold += (size_t) pack_.geo.n_expert * blob;
    }
    return free > hold ? free - hold : 0;
}

bool StepModel::release_tier(int device, std::string& err) {
    core::OnDevice here(device);
    const auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        err = cudaGetErrorString(status);
        return false;
    }
    tiers_.erase(device);
    return true;
}

uint64_t StepModel::kv_keep_free(int device) const {
    uint64_t max_blob = 0;
    for (const auto& layer : pack_.experts) max_blob = std::max<uint64_t>(max_blob, layer.blob_bytes);
    const int reserve_mib = device == 0 ? split_reserve_mib_ : secondary_reserve_mib_;
    return ((uint64_t) std::max(reserve_mib, 0) << 20) + 64 * max_blob;
}

bool StepModel::ensure_tier(std::string& err) {
    if (!ensure_experts(err)) return false;
    if (!cpu_pool_) {
        const int workers = pool_workers_;
        if (workers > 0) {
            cpu_pool_ = std::make_unique<basalt::kernels::cpu::ExpertPool>(workers);
            basalt::log::info("basalt step35", "CPU expert pool: %d workers (misses computed on the CPU)", workers);
        }
    }
    std::vector<int> devices;
    for (int l = 0; l < pack_.geo.n_layers; ++l) {
        if (!pack_.geo.is_moe(l)) continue;
        const int d = layer_device_.empty() ? 0 : layer_device_[(size_t) l];
        if (std::find(devices.begin(), devices.end(), d) == devices.end()) devices.push_back(d);
    }
    for (int d : devices) {
        if (tiers_.count(d)) continue;
        core::OnDevice here(d);
        int slots = tier_slots_;
        if (slots <= 0) {
            uint64_t blob = 0;
            for (const ExpertLayer& e : pack_.experts) blob = std::max<uint64_t>(blob, e.blob_bytes);
            size_t free_b = 0, total_b = 0;
            if (blob == 0 || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                err = "step35 tier: cannot size the VRAM cache";
                return false;
            }
            const int reserve_mib = d == 0 ? split_reserve_mib_ : secondary_reserve_mib_;
            const uint64_t reserve = (uint64_t) reserve_mib << 20;
            const uint64_t budget = free_b > reserve ? free_b - reserve : 0;
            int routed_layers = 0;
            for (int l = 0; l < pack_.geo.n_layers; ++l)
                if (pack_.geo.is_moe(l) && (layer_device_.empty() ? 0 : layer_device_[(size_t) l]) == d)
                    ++routed_layers;
            slots = (int) std::min<uint64_t>(budget / blob, (uint64_t) routed_layers * pack_.geo.n_expert);
            if (slots < 64) {
                err = "step35 tier: fewer than 64 expert slots fit on device " + std::to_string(d) +
                      " after the VRAM reserve";
                return false;
            }
            basalt::log::info("basalt step35",
                              "expert tier device %d: %d slots, %.2f GiB (%.2f GiB free, %d MiB reserve, blob %.2f MiB)",
                              d, slots, slots * (double) blob / (1024.0 * 1024.0 * 1024.0),
                              free_b / (1024.0 * 1024.0 * 1024.0), reserve_mib, blob / (1024.0 * 1024.0));
        }
        auto tier = std::make_unique<Step35ExpertTier>(pack_, experts_, slots, err);
        if (!tier->ok()) return false;
        tiers_[d] = std::move(tier);
    }
    return true;
}

model::Result StepModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) sessions;   // the session is made in attach(), once the reads have landed
    if (req.paths.empty()) return {model::Status::Error, "step35: no model file was given"};
    std::string err;
    if (!open(req.paths.front(), err)) return {model::Status::Error, "step35: " + err};
    vision_projector_.reset();
    if (req.vision) {
        vision_gpu_ = req.gpus.cards.size() == 2 ? 1 : 0;
        if (pack_.vision_range.empty()) return {model::Status::Refused, "step35: this pack has no vision projector"};
        auto projector = std::make_unique<vision::Mmproj>();
        if (!projector->open(pack_.vision_range, err, "step3vl") ||
            !vision_encoder_.init(*projector, 0, false, false, err))
            return {model::Status::Error, "step35 vision: " + err};
        vision_projector_ = std::move(projector);
    }

    auto_prefill_ = req.step35_prefill_rows == 0;
    chunk_rows_ = auto_prefill_ ? kStep35MaxStep : std::clamp(req.step35_prefill_rows, 1, kStep35MaxStep);
    pool_workers_ = req.pool_workers < 0
                        ? 0
                        : basalt::kernels::cpu::start_pool_workers(req.pool_workers, req.pool_affinity_given, req.pool_affinity);
    if (req.expert_cache > 0) tier_slots_ = req.expert_cache;
    basalt::log::info("basalt step35", "chunk=%d cpu_pool=%d", chunk_rows_, pool_workers_);

    // One card, or a two-card layer split (the second card takes the upper layers). The expert tier follows the
    // layers; the head and the embedding stay on the main card. The standard SplitHooks cut chooses the split from
    // the layer bytes and the cards' room; --diag-gpu-cut and --diag-gpu-same are its diagnostics.
    split_context_ = req.max_context > 0 ? (int) std::min<int64_t>(req.max_context, 1 << 30) : 4096;
    split_reserve_mib_ = req.vram_reserve_mib > 0 ? req.vram_reserve_mib : program::kDefaultVramReserveMib;
    secondary_reserve_mib_ = std::max(req.peer_reserve_mib, 0);
    layer_device_.assign((size_t) pack_.geo.n_layers, 0);
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() >= 2) {
        if (!split_open(req.gpus, err)) return {model::Status::Error, "step35: " + err};
    } else if (req.gpus.mode == program::GpuMode::Peer || req.gpus.mode == program::GpuMode::Tensor) {
        return {model::Status::Error, "step35: only one GPU or a layer split is implemented"};
    } else if (!req.gpus.cards.empty()) {
        std::fill(layer_device_.begin(), layer_device_.end(), req.gpus.cards[0].device);
    }

    dense_file_ = reads.file_fd(fd_);
    uint64_t total = 0;
    for (const auto& [name, t] : pack_.tensors) {
        int layer = -1;
        if (!is_dense_tensor(name, layer)) continue;

        DevTensor d;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        d.device = layer >= 0 ? layer_device_[(size_t) layer] : 0;
        core::OnDevice here(d.device);
        if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
            // free what this call already allocated: a failed plan leaves no device memory behind
            for (auto& [n, x] : dense_) {
                if (!x.ptr) continue;
                core::OnDevice undo(x.device);
                cudaFree(x.ptr);
            }
            dense_.clear();
            return {model::Status::Error, "step35: out of device memory loading " + name};
        }

        core::LoadItem it;
        it.file = dense_file_;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = d.device;
        it.conv = core::Conv::Copy;     // the bytes as stored: K-quants and F32 are read by the kernels as they are
        reads.add(it);

        total += d.bytes;
        dense_.emplace(name, std::move(d));
    }
    basalt::log::info("basalt step35", "%zu dense tensors queued, %.2f GiB on the GPU", dense_.size(),
                      (double) total / (1024.0 * 1024.0 * 1024.0));
    return {};
}

model::SplitSpec StepModel::split_spec(const model::GpuCards& c) const {
    model::SplitSpec s;
    const int n = pack_.geo.n_layers;
    s.layer.assign((size_t) n, 0);
    // Every card keeps room for its expert tier (the slots are sized from what is left after the KV) and the CUDA
    // context; the main card also holds the embedding and the output head. The floor covers the tier's minimum of 64
    // slots of the largest expert blob plus a margin.
    uint64_t max_blob = 0;
    for (const ExpertLayer& e : pack_.experts) max_blob = std::max<uint64_t>(max_blob, e.blob_bytes);
    const uint64_t card_floor = std::max<uint64_t>(512ull << 20, 64 * max_blob + (32ull << 20));
    s.fixed.assign(std::max<size_t>(1, c.cards.size()), card_floor);
    s.room.assign(c.cards.size(), 0);
    const int64_t ctx = split_context_;
    for (const auto& [name, t] : pack_.tensors) {
        int l = -1;
        if (!is_dense_tensor(name, l)) continue;
        if (l >= 0) {
            s.layer[(size_t) l] += t.bytes;
        } else {
            s.fixed[0] += t.bytes;   // the embedding, the output head and its norm live on the main card
        }
    }
    bool elastic = true;
    for (const auto& card : c.cards) {
        core::OnDevice here(card.device);
        elastic = elastic && core::vmm::supported();
    }
    for (int l = 0; l < n; ++l) {
        const int64_t cells = pack_.geo.is_swa[(size_t) l]
                                  ? pack_.geo.window + 8
                                  : elastic ? std::min<int64_t>(ctx, kStep35KvBasePositions) : ctx;
        s.layer[(size_t) l] += (uint64_t) (2 * cells * pack_.geo.n_head_kv[(size_t) l] * 128 * sizeof(uint16_t));
    }
    for (size_t i = 0; i < c.cards.size(); ++i) {
        core::OnDevice here(c.cards[i].device);
        size_t free_b = 0, total_b = 0;
        const uint64_t free_now = core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? free_b : 0;
        const uint64_t keep = (uint64_t) (i == 0 ? split_reserve_mib_ : secondary_reserve_mib_) << 20;
        s.room[i] = free_now > keep ? free_now - keep : 0;
    }
    return s;
}

bool StepModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    (void) err;
    layer_device_.assign((size_t) pack_.geo.n_layers, devices.empty() ? 0 : devices[0]);
    for (size_t i = 1; i < devices.size() && i < cut.first.size(); ++i) {
        const int end = i + 1 < cut.first.size() ? cut.first[i + 1] : pack_.geo.n_layers;
        for (int l = cut.first[i]; l < end; ++l) layer_device_[(size_t) l] = devices[i];
    }
    return true;
}

model::Result StepModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) req;
    (void) sessions;
    // Checked here: the size and the type of every dense tensor against the pack's meta.tensors. The bytes themselves
    // are not compared with the file yet (the read-back check is a separate step of T2.3).
    for (const auto& [name, d] : dense_) {
        const TensorRef* t = pack_.find(name);
        if (!t || t->bytes != d.bytes || t->type != d.type)
            return {model::Status::Error, "step35: dense tensor " + name + " does not match the pack"};
        if (!d.ptr) return {model::Status::Error, "step35: dense tensor " + name + " was not placed"};
    }
    // The session is made here (start requires one). Its KV caches are sized from --max-context; the experts are read
    // into host memory on the first request until the RAM tier lands.
    const int ctx = req.max_context > 0 ? (int) std::min<int64_t>(req.max_context, 1 << 30) : 4096;
    sessions.push_back(
        std::make_unique<StepSession>(*this, req.paths.empty() ? path_ : req.paths.front(), ctx, layer_device_));
    basalt::log::info("basalt step35", "dense weights on the GPU; session context %d", ctx);
    return {};
}

}  // namespace basalt::models::step35
