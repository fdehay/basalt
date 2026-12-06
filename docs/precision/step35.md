# Step-3.7-Flash precision

The [published pack](https://huggingface.co/fdehay/Step-3.7-Flash-Basalt) keeps the official Q3_K_M tensors: native
Q3_K/Q4_K blobs for the routed experts and the non-expert K-quants as stored. The expert matvec reads the native blocks with a Q8_1 activation; the attention/MoE glue, router, shared
expert and head use the same native matvec path as the rest of the pack. The model's numerics are checked against the
llama.cpp step3.7 fork in the [model guide](../models/step35.md#parity). This page is the measured BF16 quality gate.

## Against the BF16 reference

Wikitext-2, 100 chunks of 512 tokens: prefill the first 256 tokens of each chunk, then score positions 256-510
through the decode path in teacher-forced windows of three (`tools/ppl_gate.py --architecture other --chunks 100
--t 3 --gpu 0`). The reference is the official nine-shard BF16 GGUF through `llama-perplexity` at the fork commit
`8f34864`, with `-c 512 -b 2048 -ub 2048 --no-warmup -ngl 99 --n-cpu-moe 99 -t 32`. It has 25,500 scored rows.

| metric | value |
| --- | ---: |
| PPL | 2.0004 +/- 0.0184 (report standard error) |
| BF16 base PPL | 1.6432 +/- 0.0129 |
| PPL ratio | 1.2174, chunk-bootstrap 95% CI [1.1974, 1.2387] |
| mean KLD (base to pack) | 0.22872, chunk-bootstrap 95% CI [0.21224, 0.24523] |
| median / p99 / max KLD | 0.02205 / 2.4961 / 10.4256 |
| same top-1 | 87.10%, chunk-bootstrap 95% CI [86.16%, 88.02%] |
| mean abs change of the base top-1 log-prob | 0.28826 |

The bootstrap resamples the 100 chunks with replacement (10,000 draws, seed 1). Mean excess NLL by position is
+0.180 to +0.234 across the eight 32-position bands, with no monotonic ramp across the window.

The run is one RTX 5070 Ti at 300 W. `T 3  load s 111  run s 14140.1  passes 1`, 77,633 ms/chunk prompt and
63,767 ms/chunk decode. The `--spec 5` argument in the report only permits the teacher-forced verify windows; the
adapter still plans no drafter. The MTP/NextN sidecar is packed but not executed.

Raw artifacts, with checksums in `design/reference/SHA256SUMS`:

- `design/reference/step35-q3km-gate-report.txt` — the full `ppl_gate.py` report, including every chunk.
- `design/reference/step35-q3km-gate-rows.tsv` — 25,500 scored rows.
- `design/reference/step35-q3km-gate-bootstrap.txt` — the chunk-bootstrap error bars.
- `design/reference/step35-q3km-gate-engine.log` — engine log.

Published copies are in the [pack's Hugging Face repo](https://huggingface.co/fdehay/Step-3.7-Flash-Basalt):
`step35-bf16-base.kld` and the `quality/` report, rows, bootstrap intervals and engine log.

The KLD/PPL difference includes both the Q3_K_M weight quantization and Basalt's activation-quantized matvec path;
it is not a claim of BF16 equivalence. The per-layer references separate the activation-quantization cost from math
errors, and the split/tier/session paths are bitwise against one card. This is one pack and one wikitext gate, not a
long-context quality suite.

## Reproduce

```sh
.venv/bin/python tools/ppl_gate.py \
    --model ~/basalt/packs/Step-3.7-Flash-Q3_K_M.basalt \
    --base ~/basalt/bf16/step35-bf16-base.kld \
    --out /tmp/step35-ppl --architecture other --chunks 100 --t 3 --gpu 0
```

The base is 6,574,104,820 bytes, sha256
`35e570748aeda3c8253353dda8d5596616bde1c532905873781afd03f08a085f`; its mean NLL is 0.49665 over the
25,500 scored rows. The reference command is:

```sh
llama-perplexity -m ~/basalt/bf16/Step3.7-flash-bf16-00001-of-00009.gguf \
    -f ~/basalt/bf16/wikitext-2-raw/wiki.test.raw -c 512 -b 2048 -ub 2048 --chunks 100 --no-warmup \
    -ngl 99 --n-cpu-moe 99 -t 32 --kl-divergence-base ~/basalt/bf16/step35-bf16-base.kld
```

The BF16 base and the gate results are published with the pack on Hugging Face, with the checksums above and the
repo's `SHA256SUMS`. The base file is the one to pass to `ppl_gate.py --base`; the official BF16 GGUF shards stay at
[StepFun's GGUF repo](https://huggingface.co/stepfun-ai/Step-3.7-Flash-GGUF).