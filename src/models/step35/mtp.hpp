// src/models/step35/mtp.hpp - the Step-3.7-Flash MTP/NextN sidecar: 3 dense draft blocks (blk.45-47).
//
// The pack stores the sidecar as a whole GGUF inside the `mtp/gguf` range (Pack::mtp_range). The draft forward
// (increment 2) will read these tensors; this header only names them. Blocks are dense (attention + dense FFN,
// no experts), fed (embedding || hidden) through eh_proj, and each carries a shared head.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "models/step35/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::step35 {

/// One NextN block's tensor refs (offsets are absolute in the .basalt file).
struct MtpBlock {
    int layer = 0;  ///< GGUF block number (45, 46, 47)
    TensorInfo eh_proj, enorm, hnorm, shared_head_norm, shared_head_head;
    TensorInfo attn_norm, attn_q, attn_k, attn_v, attn_gate, attn_output, attn_q_norm, attn_k_norm;
    TensorInfo ffn_norm, ffn_gate, ffn_up, ffn_down;
};

/// The parsed MTP sidecar: geometry checks against the target pack, refs into the mtp/gguf range.
struct MtpPack {
    int n_predict = 0;
    std::vector<MtpBlock> blocks;  ///< in draft order (45, 46, 47)
    TensorInfo token_embd, output, output_norm, rope_freqs;  ///< shared with the target
    uint64_t range_offset = 0, range_bytes = 0;  ///< the sidecar's range in the .basalt file
    uint64_t data_off = 0;  ///< absolute offset of the tensor data section (range_offset + GGUF data_start)
};

// Parses the sidecar at `Pack::mtp_range` of an already-open pack. `path` is the .basalt file path (the range
// is parsed in place, no extraction). Returns false with `err` when the sidecar is absent or malformed.
bool load_mtp(const std::string& path, const Pack& pack, MtpPack& out, std::string& err);

}  // namespace basalt::models::step35
