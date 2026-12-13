// src/models/step35/mtp_draft.hpp - the MTP draft forward: one NextN block, single token, on the main card.
//
// Increment 2 of the MTP stack (see mtp.hpp for the parsed sidecar). A draft step takes the previous block's
// hidden output `h` plus the embedding of the token feeding this block, runs eh_proj -> dense transformer block
// (SWA attention over the draft ring + dense FFN) -> shared head, and returns the new hidden plus draft logits.
// The draft KV is a small fp16 SWA ring (window+1 cells); drafts write into it at their positions and the target
// overwrites those cells on verify, so no draft KV cleanup is needed after a rejection.
#pragma once

#include "models/step35/mtp.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::step35 {

/// Device-side draft state loaded once from the sidecar (weights copied to the main card).
struct MtpDraft {
    int n_predict = 0;
    int d = 0;        ///< hidden size (4096)
    int qdim = 0;     ///< draft query width (12288: 96 heads x 128)
    int kvdim = 0;    ///< draft KV width (1024: 8 x 128)
    int ff = 0;       ///< dense FFN width (11264)
    int vocab = 0;    ///< output vocabulary (128896)
    int window = 0;   ///< SWA window (512)
    std::vector<std::vector<void*>> dev_block;        ///< [block][tensor slot] device pointers (mtp.cpp layout)
    std::vector<std::vector<uint32_t>> block_types;   ///< [block][tensor slot] ggml type ids
    void* emb_dev = nullptr;                    ///< token_embd rows on the device
    void* head_dev = nullptr;                   ///< shared_head_head per block is in dev_block; this is output.weight (unused by drafts)
    void* ring_k = nullptr;                     ///< draft SWA ring K [cap][kvdim] fp16
    void* ring_v = nullptr;                     ///< draft SWA ring V
    int ring_cap = 0;
    void* scratch = nullptr;  ///< attention scratch (decode scratch floats)
    void* ws = nullptr;       ///< forward workspace base
    size_t ws_bytes = 0;
    size_t step_ws_bytes = 0;  ///< mtp_draft_step's bump usage; the chain scratch lives after it
    uint32_t emb_type = 8;     ///< token_embd ggml type (token gather in the chain)
};

enum class MtpDraftSlot : int {
    EhProj = 0,
    Enorm,
    Hnorm,
    SharedHeadNorm,
    SharedHeadHead,
    AttnNorm,
    AttnQ,
    AttnK,
    AttnV,
    AttnGate,
    AttnOutput,
    AttnQNorm,
    AttnKNorm,
    FfnNorm,
    FfnGate,
    FfnUp,
    FfnDown,
    Count
};

/// Loads draft weights to device `dev` from the pack file (absolute offsets = sidecar range + GGUF offsets).
/// `D`/`WINDOW` must match the target geometry. Returns false with `err` on failure.
bool mtp_draft_load(const std::string& pack_path, const MtpPack& mtp, const Geometry& geo, int dev, MtpDraft& out,
                    std::string& err);

void mtp_draft_free(MtpDraft& d);

/// Runs one draft block for one token. `h` (d floats, device) is the previous hidden output, `tok_emb` (d floats,
/// device) the embedding of the token feeding this block, `pos` its position. Updates the draft ring at `pos`,
/// writes the new hidden into `h_out` (d floats, device) and draft logits into `logits` (vocab floats, device).
/// Returns false with `err` on CUDA failure.
bool mtp_draft_step(MtpDraft& d, int block, const float* h, const float* tok_emb, int64_t pos, float* h_out,
                    float* logits, void* stream, std::string& err);

/// The full draft chain, device-resident: block k's argmax feeds block k+1's embedding with no host round-trip.
/// `h0` (d, device) + `anchor` (device token id) seed block 0; writes `n` tokens to `toks` (n int32, device)
/// and confidences (max softmax prob) to `confs` (n floats, device). Positions are pos+1 .. pos+n. One stream
/// sync at the end; returns false with `err` on CUDA failure.
bool mtp_draft_chain(MtpDraft& d, const float* h0, const int32_t* anchor, int64_t pos, int n, int32_t* toks,
                    float* confs, void* stream, std::string& err);

}  // namespace basalt::models::step35
