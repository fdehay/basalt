# Step-3.7-Flash

Architecture id `step35`. A mixture-of-experts model: 45 layers (12 full attention, 33 sliding-window), 288 routed
experts with 8 used per token plus one shared expert, and a 262,144-token trained context. Full-attention layers use
64 query heads and sliding-window layers 96, with 8 KV heads and head width 128. What it supports next to the others:
[models](index.md).

[Step-5-Preview](https://huggingface.co/stepfun-ai/Step-5-Preview) also uses the `step35` GGUF architecture id, but it is a different model: 92 main blocks plus three
NextN blocks, head width 192 and 352 experts. This adapter and converter target Step-3.7-Flash only; a Step-5 port is
separate future work.

**Status: in progress.** The converter, pack loader, tokenizer, ChatML dialect, forward, KV-cache session, VRAM expert
tier and two-card layer split are implemented. The engine generates from the command line and answers
`/v1/chat/completions`. The 100-chunk BF16 quality gate is measured, as is the one-card `basalt-bench` table. The
MTP/NextN and Step3VL sidecars are in the pack but have no runtime yet.

## Pack

Published pack: [fdehay/Step-3.7-Flash-Basalt](https://huggingface.co/fdehay/Step-3.7-Flash-Basalt), 101,713,548,783
bytes, sha256 `4108fd2f751f37c1d418001ea50925548b86ebc8568ae338d00ed65a8b5856e3`. Source:
`stepfun-ai/Step-3.7-Flash-GGUF` (Hugging Face), Q3_K_M, three shards, converted with

```sh
python3 tools/convert/convert.py --gguf Step3.7-flash-Q3_K_M-00001-of-00003.gguf \
    --mmproj mmproj-step3.7-flash-f16.gguf --mtp-gguf Step3.7-flash-mtp-Q8_0.gguf \
    --out Step-3.7-Flash-Q3_K_M.basalt
```

(the remaining shards are found by name). The converter keeps native K-quants as stored: 628 non-expert tensors in
`dense`/`gguf`, and 42 MoE layers (3-44) in `experts` with their native Q3_K/Q4_K blobs. `experts` is 84 GiB; the
non-expert tensors are 3.37 GiB.

The optional sidecars are stored whole: `mtp/gguf` (three NextN blocks, `blk.45`-`blk.47`) and `vision/mmproj` (the
47-layer `step3vl` projector). To add them to an existing pack without rewriting the experts section:

```sh
python3 tools/convert/step35_sidecars.py --pack Step-3.7-Flash-Q3_K_M.basalt \
    --mtp Step3.7-flash-mtp-Q8_0.gguf --mmproj mmproj-step3.7-flash-f16.gguf \
    --undo-dir ~/basalt/undo-step35
```

The append journals make the operation reversible (`--rollback`). `open_pack` exposes `mtp_range` and
`vision_range`, and checks their sizes against `meta`.

The routed experts live in host RAM. `Step35ExpertTier` is a model-specific VRAM LRU over the 84 GiB section: a
layer's selected experts are pinned while it computes, and slots are sized from free VRAM after the KV caches. Every
expert is computed by the same GPU kernels, so residency changes speed, not numerics.

## Chat and tools

ChatML (`<|im_start|>` / `<|im_end|>`), with the pack's own template rendered explicitly by
`serve/models/step35.py`: a `Reasoning: <level>` system line, JSONSchema tools in a `<tools>` block, assistant tool
calls, tool-response grouping, and the generation prompt. `preserve_reasoning` defaults to `true` and replays
earlier assistant reasoning (including `reasoning_content`); set it to `false` or use `drop_thinking=true` to
omit prior think blocks. `enable_thinking` controls thinking for the new response. Calls use

```
<tool_call>
<function=NAME>
<parameter=PARAM>
VALUE
</parameter>
</function>
</tool_call>
```

The parser streams typed arguments and protects against marker forgery. The turn ends at `<|im_end|>` (128007); token
1 is the DeepSeek sentence marker and does not end a turn. The tokenizer uses the `deepseek-v3` pre-tokenizer, whose
regex is the qwen35 pattern the pack ships.

## Parity

Against the llama.cpp `step3.7` fork (`~/src/llama-step37`, commit 8f34864) and independent CPU references:

| test | result |
| --- | --- |
| hd128 prompt attention, ratios 3/8/12 | `1.9e-4` / `2.0e-4` / `2.4e-4` max abs; 70-row multi-tile `2.0e-4`; position 130 `4.2e-5` |
| `step35_ops_parity_test` | `head_gate_scale` `9.05e-8`; `swiglu_postclamp` `4.64e-6` max abs |
| `step35_moe_parity_test`, layer 3 | 48/48 router ids exact; weights `2.5e-7`; per-expert products `1.4e-7` relative RMS; routed `3.1e-5`, shared `1.0e-7` against the Q8_1-aware reference |
| `step35_moe_parity_test`, layer 43 | post-SiLU clamps: routed `2.5e-7`, shared `1.3e-7` |
| `step35_prefix_parity_test` | `ffn_inp-3` `2.64e-3`, `ffn_norm-3` `2.31e-2`, `l_out-3` `2.11e-3` relative RMS |
| `step35_full_parity_test` | top-1 `11111` matches; top-5 overlap 4/5; max abs `0.8975`, relative RMS `5.8377e-2` |
| `step35_session_parity_test` | one-shot vs chunked prefill, decode vs full recompute, 520-token SWA-ring chunkings and a new conversation at position 0 bitwise identical |
| `step35_tier_parity_test` | tier vs host expert source bitwise |
| tokenizer | 5,037 cases, 0 mismatches |
| `test_step35_dialect.py` | 16 tests |

The full-forward difference is the accumulated Q8_1 activation cost of the native matvec path over 45 layers, measured
rather than a known math error. The router was checked independently: all 48 selected ids are exact and the weights
are within `1.25e-7` of the formula.

## Kernel cost

On the RTX 5070 Ti at 300 W. The small glue kernels are launch-bound at these shapes, so their GB/s is over the bytes
they move, not a bandwidth claim.

| kernel | shape | us/call | rate |
| --- | --- | ---: | ---: |
| `prompt_f16_kernel<128>` | 300 rows, ratio 12 | 50.7 | 43.7 TFLOP/s |
| `head_gate_scale` | T=1, NH=64 / 96 | 2.7 / 2.5 | 24 / 39 GB/s |
| `head_gate_scale` | T=8, NH=64 / 96 | 2.5 / 2.5 | 210 / 316 GB/s |
| `swiglu_postclamp` | N=1280 / 11264 | 2.5 / 2.5 | 6 / 54 GB/s |

## Two cards

`--gpu 0,1 --gpu-mode split` uses the standard `SplitHooks` cut from per-layer dense bytes + KV and free VRAM, so
`--gpu-share` and `--diag-gpu-cut` apply. Each layer, its KV cache and its expert tier live on its card; the embedding
and head stay on the main card. On the 5070 Ti + 5060 Ti at context 512 the automatic cut is layers 0-15 / 16-44.

`step35_split_parity_test` checks prefill and decode bitwise against one card, both through `forward_step` and
through `StepSession`. At the serve level, `tools/gpu_identity.py` reports the conv, struct and prose prompts
identical (8 tokens each) on one card and on the split. On this rig the automatic cut is layers 0-15 / 16-44 at
context 512 and 0-16 / 17-44 at the benchmark's 8,192.

A 1,200-token `basalt-bench -t conv -r 1 --seed 1` ABBA, one card, split, split, one card, at `--max-context 8192`,
300 W + 180 W:

| arm | run | t/s | ms/window | passes/s |
| --- | ---: | ---: | ---: | ---: |
| one card | 1 | 2.753 | 363.3 | 2.753 |
| split | 1 | 3.849 | 259.8 | 3.849 |
| split | 2 | 3.891 | 257.0 | 3.891 |
| one card | 2 | 2.816 | 355.2 | 2.816 |
| **one card mean** | | **2.784** | **359.2** | **2.784** |
| **split mean** | | **3.870** | **258.4** | **3.870** |

The split is **1.39x** on this fixture. A separate 32-token smoke at context 512 measured 2.3x (9.51 s against
4.19 s): the prompt and context change the expert cache's working set, so neither figure is a universal multiplier.

## Benchmark

A cold `basalt-bench -t conv,struct,prose -r 1 --seed 1` at 300 W, `--max-context 8305`:

| test | t/s | ms/window | passes/s | tokens |
| --- | ---: | ---: | ---: | ---: |
| tg conv | 2.58 | 388.0 | 2.58 | 1200 |
| tg struct | 2.41 | 414.3 | 2.41 | 7495 |
| tg prose | 3.32 | 301.2 | 3.32 | 1200 |

Every window is one token (`S=1`, no drafter), so ms/window is ms/token. This is one repetition per fixture, not an
ABBA comparison.

## Quality

The 100-chunk wikitext-2 KLD/perplexity gate against the official BF16 reference, through the decode path in
teacher-forced windows of three. The full result, reproduction command and artifacts are on the
[precision page](../precision/step35.md).

| metric | value |
| --- | ---: |
| PPL | 2.0004 +/- 0.0184 (report standard error) |
| BF16 base PPL | 1.6432 +/- 0.0129 |
| PPL ratio | 1.2174, chunk-bootstrap 95% CI [1.1974, 1.2387] |
| mean KLD (base to pack) | 0.22872, chunk-bootstrap 95% CI [0.21224, 0.24523] |
| median / p99 / max KLD | 0.02205 / 2.4961 / 10.4256 |
| same top-1 | 87.10%, chunk-bootstrap 95% CI [86.16%, 88.02%] |

The BF16 base (`step35-bf16-base.kld`, sha256
`35e570748aeda3c8253353dda8d5596616bde1c532905873781afd03f08a085f`) and the `quality/` result files are
published in the [pack's Hugging Face repo](https://huggingface.co/fdehay/Step-3.7-Flash-Basalt).

## Not measured

- Repetitions and ABBA over the `struct` and `prose` fixtures.
- Long-context quality, the server's tool grammar, and `basalt-bench --quality`.
- MTP/speculative decoding: the NextN sidecar is packed, but `StepSession::max_window()` is 1.
- Image input: the Step3VL projector is packed, but there is no Step35 vision encoder.
- `peer`, `tensor`, alternative `--kv` formats, idle sleep and multi-slot batching.
