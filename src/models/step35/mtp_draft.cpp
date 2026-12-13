// src/models/step35/mtp_draft.cpp - the MTP draft forward (one NextN block, one token, main card).
//
// Reuses the target's kernels shot-for-shot: rms_norm_rows, native_quantize_q8_1 + native_mmvq for the matmuls,
// attn_qk_prepare + gqa_window_attn (causal, draft ring) for attention, head_gate_scale, add_inplace. Draft
// blocks are dense (no experts), so there is no tier involvement; the draft ring is a fixed 521-cell fp16 SWA
// ring (window 512 + the current row), ~2 MiB.
#include "models/step35/mtp_draft.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "models/step35/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <cstring>
#include <fstream>
#include <vector>

namespace basalt::models::step35 {
namespace {

constexpr int HD = 128;
constexpr float kEps = 1e-5f;

bool ck(cudaError_t s, const char* what, std::string& err) {
    if (s == cudaSuccess) return true;
    err = std::string("step35 mtp draft: ") + what + ": " + cudaGetErrorString(s);
    return false;
}

uint64_t type_bytes(uint32_t type, uint64_t elements, bool& ok) {
    ok = true;
    switch (type) {
    case 0:
        return elements * 4;  // F32
    case 1:
        return elements * 2;  // F16
    case 8:
        return elements / 32 * 36;  // Q8_0
    default:
        ok = false;
        return 0;
    }
}

bool copy_tensor(std::ifstream& f, int dev, const TensorInfo& t, uint64_t data_off, void*& dst, std::string& err) {
    bool ok = true;
    const uint64_t bytes = type_bytes(t.type, t.elements(), ok);
    if (!ok || bytes == 0) {
        err = "step35 mtp draft: unsupported tensor type " + std::to_string(t.type) + " for " + t.name;
        return false;
    }
    dst = nullptr;
    if (!ck(cudaMalloc(&dst, bytes), "tensor alloc", err)) return false;
    std::vector<uint8_t> host((size_t) bytes);
    f.clear();
    f.seekg((std::streamoff) (data_off + t.offset), std::ios::beg);
    if (!f.read((char*) host.data(), (std::streamsize) bytes)) {
        err = "step35 mtp draft: short read on " + t.name;
        return false;
    }
    return ck(cudaMemcpy(dst, host.data(), bytes, cudaMemcpyHostToDevice), "tensor copy", err);
}

void q8_row(const float* x, uint8_t* xq, int n_in, cudaStream_t st) {
    basalt::kernels::native_quantize_q8_1(x, xq, n_in, 1, st);
}

// (draft_argmax_conf lives in kernels/ops.cu: CUDA kernels cannot be declared in a .cpp.)

// One Q8_1 row through one weight matrix (single-token draft: ncols = 1).
void matvec(uint32_t type, const void* w, const uint8_t* xq, float* y, int n_in, int n_out, cudaStream_t st) {
    basalt::kernels::native_mmvq(type, w, xq, y, n_in, n_out, 1, st);
}

}  // namespace

bool mtp_draft_load(const std::string& pack_path, const MtpPack& mtp, const Geometry& geo, int dev, MtpDraft& out,
                    std::string& err) {
    out = {};
    out.n_predict = mtp.n_predict;
    out.d = geo.n_embd;
    out.vocab = geo.n_vocab;
    out.window = geo.window;
    out.ring_cap = out.window + 1;
    if (!ck(cudaSetDevice(dev), "device", err)) return false;
    const int nh = 96, nkv = 8;  // NextN geometry (sidecar metadata: SWA layers, 96/8 heads)
    out.qdim = nh * HD;
    out.kvdim = nkv * HD;
    out.ff = 11264;
    std::ifstream f(pack_path, std::ios::binary);
    if (!f) {
        err = "step35 mtp draft: cannot open " + pack_path;
        return false;
    }
    auto slots = [&](const MtpBlock& b) {
        return std::vector<TensorInfo>{b.eh_proj, b.enorm, b.hnorm, b.shared_head_norm, b.shared_head_head, b.attn_norm,
                                       b.attn_q, b.attn_k, b.attn_v, b.attn_gate, b.attn_output, b.attn_q_norm,
                                       b.attn_k_norm, b.ffn_norm, b.ffn_gate, b.ffn_up, b.ffn_down};
    };
    for (const MtpBlock& b : mtp.blocks) {
        std::vector<void*> dv;
        std::vector<uint32_t> tv;
        for (const TensorInfo& t : slots(b)) {
            void* p = nullptr;
            if (!copy_tensor(f, dev, t, mtp.data_off, p, err)) return false;
            dv.push_back(p);
            tv.push_back(t.type);
        }
        out.dev_block.push_back(std::move(dv));
        out.block_types.push_back(std::move(tv));
    }
    if (!copy_tensor(f, dev, mtp.token_embd, mtp.data_off, out.emb_dev, err)) return false;
    out.emb_type = mtp.token_embd.type;
    if (!ck(cudaMalloc(&out.ring_k, (size_t) out.ring_cap * out.kvdim * 2), "ring k", err) ||
        !ck(cudaMalloc(&out.ring_v, (size_t) out.ring_cap * out.kvdim * 2), "ring v", err) ||
        !ck(cudaMemset(out.ring_k, 0, (size_t) out.ring_cap * out.kvdim * 2), "ring k zero", err) ||
        !ck(cudaMemset(out.ring_v, 0, (size_t) out.ring_cap * out.kvdim * 2), "ring v zero", err))
        return false;
    const size_t scratch_floats = basalt::kernels::gqa_decode_scratch_floats(out.ring_cap, 1, nh, HD);
    if (!ck(cudaMalloc(&out.scratch, scratch_floats * sizeof(float)), "scratch", err)) return false;
    out.ws_bytes = 0;
    // Fixed single-row workspace (no arena: the draft is one token wide by design). Offsets match the bump
    // sequence in mtp_draft_step.
    {
        const size_t d_ = (size_t) out.d, qd = (size_t) out.qdim, kd = (size_t) out.kvdim, ff = (size_t) out.ff;
        size_t total = 0;
        const auto align = [](size_t b) { return (b + 255) & ~size_t(255); };
        for (size_t s : {(size_t) 2 * d_ * 4, d_ * 4, d_ * 4, (d_ / 32) * 36, (qd / 32) * 36, qd * 4, kd * 4,
                         kd * 4, qd * 4, qd * 4, (size_t) 96 * 4, d_ * 4, ff * 4, ff * 4, (ff / 32) * 36, d_ * 4,
                         size_t(4)})
            total += align(s);
        out.step_ws_bytes = total;
        // Chain scratch after the step range: h, h_out, emb, logits + 8 (toks, confs, tid).
        total += align((size_t) 3 * d_ * 4) + align((size_t) geo.n_vocab * 4) + align(9 * 4);
        if (!ck(cudaMalloc(&out.ws, total), "workspace", err)) return false;
        out.ws_bytes = total;
    }
    basalt::log::info("basalt step35", "mtp draft loaded: %d blocks, ring %d cells, ws %.1f MiB", out.n_predict,
                      out.ring_cap, (double) out.ws_bytes / (1 << 20));
    return true;
}

void mtp_draft_free(MtpDraft& d) {
    for (auto& dv : d.dev_block)
        for (void* p : dv)
            if (p) cudaFree(p);
    d.dev_block.clear();
    for (void** p : {&d.emb_dev, &d.ring_k, &d.ring_v, &d.scratch, &d.ws}) {
        if (*p) cudaFree(*p);
        *p = nullptr;
    }
}

bool mtp_draft_chain(MtpDraft& d, const float* h0, const int32_t* anchor, int64_t pos, int n, int32_t* toks,
                    float* confs, void* stream, std::string& err) {
    // Device-resident chain: argmax + confidence per block on device, the token id feeds the next embedding.
    // No host round-trip and one sync at the end. Scratch sits after mtp_draft_step's bump range.
    auto st = (cudaStream_t) stream;
    const int D = d.d;
    uint8_t* cb = (uint8_t*) d.ws + d.step_ws_bytes;
    float* h_cur = (float*) cb;
    float* h_out = h_cur + D;
    float* emb = h_out + D;
    float* logits = emb + D;
    int32_t* tid = (int32_t*) (logits + d.vocab);
    if (cudaMemcpyAsync(h_cur, h0, (size_t) D * 4, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(tid, anchor, sizeof(int32_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        err = "step35 mtp draft: chain upload";
        return false;
    }
    const uint32_t emb_type = d.emb_type;
    for (int k = 0; k < n; ++k) {
        basalt::kernels::iq_embed_rows((int) emb_type, d.emb_dev, basalt::kernels::iq_row_bytes((int) emb_type, D),
                                       tid, 1, D, emb, st);
        if (!mtp_draft_step(d, k, h_cur, emb, pos + 1 + k, h_out, logits, st, err)) return false;
        kernels::draft_argmax_conf(logits, d.vocab, toks + k, confs + k, st);
        if (cudaMemcpyAsync(tid, toks + k, sizeof(int32_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(h_cur, h_out, (size_t) D * 4, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            err = "step35 mtp draft: chain carry";
            return false;
        }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        err = "step35 mtp draft: chain sync";
        return false;
    }
    return true;
}
bool mtp_draft_step(MtpDraft& d, int block, const float* h, const float* tok_emb, int64_t pos, float* h_out,
                    float* logits, void* stream, std::string& err) {
    if (block < 0 || block >= d.n_predict) {
        err = "step35 mtp draft: bad block";
        return false;
    }
    auto st = (cudaStream_t) stream;
    const int D = d.d, QD = d.qdim, KD = d.kvdim, FF = d.ff;
    auto slot = [&](int s) { return d.dev_block[(size_t) block][(size_t) s]; };
    auto wtype = [&](int s) { return d.block_types[(size_t) block][(size_t) s]; };
    // Bump allocator over the fixed workspace (single row, deterministic offsets).
    uint8_t* ws = (uint8_t*) d.ws;
    auto bump = [&](size_t bytes) {
        void* p = ws;
        ws += (bytes + 255) & ~size_t(255);
        return p;
    };
    float* eh_in = (float*) bump((size_t) 2 * D * 4);
    float* x = (float*) bump((size_t) D * 4);
    float* xn = (float*) bump((size_t) D * 4);
    uint8_t* xq = (uint8_t*) bump((size_t) (D / 32) * 36);
    uint8_t* xq2 = (uint8_t*) bump((size_t) (QD / 32) * 36);
    float* q = (float*) bump((size_t) QD * 4);
    float* k = (float*) bump((size_t) KD * 4);
    float* v = (float*) bump((size_t) KD * 4);
    float* qo = (float*) bump((size_t) QD * 4);
    float* attn = (float*) bump((size_t) QD * 4);
    float* gate = (float*) bump((size_t) 96 * 4);
    float* attn_out = (float*) bump((size_t) D * 4);
    float* fg = (float*) bump((size_t) FF * 4);
    float* fu = (float*) bump((size_t) FF * 4);
    uint8_t* hq = (uint8_t*) bump((size_t) (FF / 32) * 36);
    float* fout = (float*) bump((size_t) D * 4);
    int32_t* d_pos = (int32_t*) bump(4);
    // Types come from the sidecar tensors (Q8_0 weights, F32 norms in the published pack).
    const float* enorm_w = (const float*) slot((int) MtpDraftSlot::Enorm);
    const float* hnorm_w = (const float*) slot((int) MtpDraftSlot::Hnorm);
    basalt::kernels::rms_norm_rows(tok_emb, enorm_w, eh_in, 1, D, kEps, st);
    basalt::kernels::rms_norm_rows(h, hnorm_w, eh_in + D, 1, D, kEps, st);
    q8_row(eh_in, xq, 2 * D, st);
    matvec(wtype((int) MtpDraftSlot::EhProj), slot((int) MtpDraftSlot::EhProj), xq, x, 2 * D, D, st);
    // Attention (SWA ring, causal, this row only).
    const int nh = 96, nkv = 8;
    basalt::kernels::rms_norm_rows(x, (const float*) slot((int) MtpDraftSlot::AttnNorm), xn, 1, D, kEps, st);
    q8_row(xn, xq, D, st);
    matvec(wtype((int) MtpDraftSlot::AttnQ), slot((int) MtpDraftSlot::AttnQ), xq, q, D, QD, st);
    matvec(wtype((int) MtpDraftSlot::AttnK), slot((int) MtpDraftSlot::AttnK), xq, k, D, KD, st);
    matvec(wtype((int) MtpDraftSlot::AttnV), slot((int) MtpDraftSlot::AttnV), xq, v, D, KD, st);
    matvec(wtype((int) MtpDraftSlot::AttnGate), slot((int) MtpDraftSlot::AttnGate), xq, gate, D, nh, st);
    basalt::kernels::RopeSpec rope;
    rope.rot = 128;
    rope.theta = 10000.0f;  // SWA rope base (draft blocks are SWA geometry)
    if (!ck(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st), "pos", err)) return false;
    const int64_t scratch_cells = d.ring_cap;
    basalt::kernels::attn_qk_prepare(q, k, v, (const float*) slot((int) MtpDraftSlot::AttnQNorm),
                                     (const float*) slot((int) MtpDraftSlot::AttnKNorm), kEps, rope, d_pos, 1, nh,
                                     nkv, qo, (uint16_t*) d.ring_k, (uint16_t*) d.ring_v, pos, st, HD, false,
                                     d.ring_cap);
    basalt::kernels::gqa_window_attn(qo, (const uint16_t*) d.ring_k, (const uint16_t*) d.ring_v, nh, nkv, HD, pos,
                                     1, pos + 1, d.window, d.ring_cap, (float*) d.scratch, scratch_cells, attn, st,
                                     false, {}, 0, true);
    kernels::head_gate_scale(attn, gate, 1, nh, HD, st);
    q8_row(attn, xq2, QD, st);
    matvec(wtype((int) MtpDraftSlot::AttnOutput), slot((int) MtpDraftSlot::AttnOutput), xq2, attn_out, QD, D, st);
    basalt::kernels::add_inplace(x, attn_out, D, st);
    // Dense FFN.
    basalt::kernels::rms_norm_rows(x, (const float*) slot((int) MtpDraftSlot::FfnNorm), xn, 1, D, kEps, st);
    q8_row(xn, xq, D, st);
    matvec(wtype((int) MtpDraftSlot::FfnGate), slot((int) MtpDraftSlot::FfnGate), xq, fg, D, FF, st);
    matvec(wtype((int) MtpDraftSlot::FfnUp), slot((int) MtpDraftSlot::FfnUp), xq, fu, D, FF, st);
    basalt::kernels::native_swiglu_quantize_q8_1(fg, fu, hq, FF, 1, st);
    matvec(wtype((int) MtpDraftSlot::FfnDown), slot((int) MtpDraftSlot::FfnDown), hq, fout, FF, D, st);
    basalt::kernels::add_inplace(x, fout, D, st);
    if (!ck(cudaMemcpyAsync(h_out, x, (size_t) D * 4, cudaMemcpyDeviceToDevice, st), "h_out", err)) return false;
    // Shared head.
    basalt::kernels::rms_norm_rows(h_out,
                                   (const float*) slot((int) MtpDraftSlot::SharedHeadNorm), xn, 1, D, kEps, st);
    q8_row(xn, xq, D, st);
    matvec(wtype((int) MtpDraftSlot::SharedHeadHead), slot((int) MtpDraftSlot::SharedHeadHead), xq, logits, D,
           d.vocab, st);
    return true;
}

}  // namespace basalt::models::step35
