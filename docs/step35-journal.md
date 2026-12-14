# Step35 change journal

Chronological log of engine changes and the benchmarks that justify them. Newest first.

Every entry records **when**, **what changed**, and **measured results**. A change without a
measurement is not finished.

## Measurement rules

- Same pack, fixtures, seed, GPUs, power limits and arguments on both sides of an A/B.
- One Step35 engine at a time: the expert section is 84 GiB and both GPUs are used.
- Always record the **split cut** (`basalt: gpus: ... layers a-b` in the engine log) and the tier
  settings (`BASALT_STEP35_TIER_PCT`, `BASALT_STEP35_TIER_LFU`); both change the result.
- Report run-to-run spread before calling a small difference a win.

## Rig

2 x 16 GiB: RTX 5070 Ti (PCIe 3.0 **x16**, 300 W) + RTX 5060 Ti (PCIe 3.0 **x8**, 180 W),
Xeon Gold 6252, 187 GiB RAM. Pack: `Step-3.7-Flash-Q3_K_M.basalt` (84 GiB experts).

Measured H2D ceiling (pinned, 7.11 MiB blobs, host-timed with a device sync):

| card | 1 stream | 2 | 4 |
|---|---:|---:|---:|
| GPU0 x16 | 13.79 GB/s | 13.79 | 13.79 |
| GPU1 x8 | 6.88 GB/s | 6.88 | 6.88 |

Concurrent: 13.80 + 6.88 = **20.68 GB/s aggregate, no contention**.
Extra copy streams buy nothing; the copy path is already at the gen3 link rate.

---

## 2026-12-12 — Quant survey (CPU microbench) and UD download queue (branch `step35-cpu-pool`, no engine change)

**Changed:** nothing in the engine. Measured every candidate quant's CPU expert cost at Step35 geometry
(4096x1280, `/tmp/step35-cpubench/`, synthetic blobs through `native_fmt`/`native_gu_rows`/`native_down_rows`,
AVX2 paths — this Xeon has no AVX512-VBMI; parity vs float ref rel 1.4e-3..1.5e-2):

| expert type | blob | T=1 1-thread | T=8 1-thread |
|---|---:|---:|---:|
| **Q2_K** | **5.16 MB** | **553 us (9.33 GB/s, 28.4 Gparam/s)** | 3037 us (13.6 GB/s) |
| Q4_K | 8.85 MB | 674 us (13.45 GB/s) | 3698 us (19.1 GB/s) |
| Q3_K/Q4_K (current pack) | 7.45 MB | 770 us (9.4 GB/s) | 3885 us (15.4 GB/s) |
| IQ4_XS | 8.36 MB | 968 us (8.63 GB/s) | 3890 us (17.2 GB/s) |
| IQ3_XXS | 6.02 MB | 2171 us (2.77 GB/s) | 5312 us (9.07 GB/s) |
| Q5_0 / Q8_0 | 10.8 / 16.7 MB | 1405 / 995 us | — |

Findings:
- **Q4_K is faster than Q3_K on CPU despite +19% bytes** (simpler nibble unpack vs Q3_K's split-bit/scale
  reassembly; single-thread is compute-bound, so bytes don't matter). Multi-thread aggregate converges for all
  (DRAM ceiling ~60 GB/s).
- **Q2_K is fastest per expert and smallest** (experts 84 → 62 GiB, +44% tier slots). But: no upstream GGUF
  (Unsloth `UD-Q2_K_XL` exists — 65.8 GB, calibrated; see queue below), and **`native_mmvq` has no Q2_K kernel**
  (type 10 absent from its list — decode GPU hits would need a port or grouped-decode routing; the grouped kernel
  does support Q2_K). Quality at 2 bits is unmeasured and is the deciding gate.
- **IQ is a CPU dead end**: IQ4_XS 36% slower than Q4_K at T=1, IQ3_XXS 5x slower than copying (codebook dots;
  this CPU's missing VBMI disables the AVX-512 IQ kernels too).
- **Q4_0/Q2_0 have no CPU `vec_dot` in Basalt** (`native_fmt` refuses both) — rejected.
- Correction: `native_expert_grouped` supports K-quants (`GU_FMTS` includes 10-14; `native_expert_parity
  --synthetic q3_k/q4_k@4096:1280` passes, 0 failures). The design note's "IQ-only" claim was wrong.

**Downloads queued** (`/mnt/hdd1.8/q4ks-gguf/`, HDD 815 GB free; packs will be converted to NVMe `/home`):
official Q4_K_S (111 GB, running ~40 MB/s), then Unsloth UD-Q2_K_XL (65.8 GB) and UD-Q4_K_XL (122.2 GB)
(UD-Q4_K_XL keeps Q4_K experts with higher-quants dense — may beat official Q4_K_S on quality at same expert cost).

**Backlog (in order):** (1) convert Q4_K_S (+ UD-Q4_K_XL) and run the bake-off: 20-chunk `ppl_gate` subset +
conv/pp bench vs Q3_K_M; (2) convert UD-Q2_K_XL and run the same quality gate *before* any kernel work —
if experts survive 2 bits, port Q2_K `mmvq` (or grouped decode) and bake off speed; (3) chunk raise to 8192 with
arena/SWA validation (100-200k context track, postponed); (4) per-layer residency floors, shipped profiles +
prompt seeding; (5) default-on decisions for pool/promote/chunk-512 (need long-context validation first).
Intended PR pack ladder: UD-Q2_K_XL (small/fast, if quality holds) / Q3_K_M (published) / Q4_K_S or UD-Q4_K_XL.

---

## 2026-12-14 — MTP production A/B: **spec is 14% SLOWER** (branch `step35-mtp`)

Fair two-process runs (warmed, `BASALT_STEP35_CPU_POOL=12`, `BASALT_STEP35_CHUNK=512`, ctx 4096):
plain (no draft, full tier) **15.7 tok/s** vs spec (draft resident, smaller tier) **13.5 tok/s**. Acceptance
95.1% (drafts are great) but verify windows (T=4 grouped, no CPU pool, tier copies) cost more than the 3.9
saved single forwards, and draft VRAM residency costs ~10% of plain. Persistent draft stream already applied.
MTP stays parked on `step35-mtp` until verify costs less (pool-verify for T>1, or a larger tier). Not merged.

## 2026-12-13 — MTP increments 3b+3c (branch `step35-mtp`): **session speculative decode works**

- Hidden exposure (`640d0efa7`): `forward_step/full` take optional hidden rows (residual stream, pre norm, main
  card); session captures them on decode windows. Parity repairs in the same pass: session-parity gates to
  fork-order tolerances (pre-existing failure at HEAD, both trees) + `copy_logits` now serves the on-device
  sampler row; suite fully green.
- Verify (`28e2b21fc`): greedy windows (T=1+N, `drawn_drafts`) verified in one grouped forward — longest-prefix
  acceptance, bonus pick, `tree_accepted`/`row_tokens` per the engine contract, pos rewind to the frontier.
  Drafts via `draft_begin`/`draft_end` (sync chain), draft weights load in `prepare` before the tier sizes
  (3.45 GiB reserved; ~480 fewer tier slots — the speculative tradeoff). Adapter `planned_spec` enables spec=3
  by default with a sidecar. Sampled requests stay plain (spec sampling needs draft probs, out of scope).
- Device-resident chain (3c): `draft_argmax_conf` kernel (ops.cu); the whole 3-block chain runs sync-free
  (device token ids feed embeddings directly), one sync per window.
- Spec test: **deterministic** (pool off — the CPU pool itself races run-to-run), **95.1% acceptance**
  (137/144), spec stream **extends plain token-for-token** over all 49 steps. Test-harness speed +18%
  (12.5 vs 10.6 tok/s, copy-bound verify at a small test tier, no pool — verify windows T>1 skip the CPU pool).
  Production greedy speedup pending (conv fixtures are sampled → drafts suppress by design).

---

## 2026-12-13 — MTP increments 1–2 (branch `step35-mtp`): **parser + draft forward pass**

- Parser (`6962f324c`): `load_mtp` reads the sidecar GGUF in place from `mtp/gguf` (`GgufFile` over the range,
  no extraction), validates `n_predict=3`, names all 55 tensors into 3 dense blocks. CPU test vs the real pack:
  blk.45-47, `eh_proj [8192 4096]`. Sidecar geometry: SWA blocks (96/8 heads, window 512, rope 1e4), dense FFN
  11264, fused (emb||hidden) input.
- Draft forward (`2ce2ea73d`): per block eh_proj → SWA attention over a 521-cell fp16 draft ring (anchored
  window kernel, causal; drafts write into the ring, the target overwrites on verify) → dense FFN → shared head.
  Reuses target kernels shot-for-shot. GPU test: finite, **bitwise deterministic** across fresh draft state,
  valid argmax ids. Random hidden inputs give meaningless drafts (expected) — real acceptance needs target hidden
  states from the session (increment 3: expose `x` + verify loop with KV/tier rollback).
- Draft state lives on the main card (3.45 GiB weights + 2 MiB ring); draft tokens cross to the verify forward as
  id arrays. Single-card draft assumption holds for split mode.

---

## 2026-12-13 — UD-Q4_K_XL bake-off (Q8.2): **quality champion, decode slowest**

UD-Q4_K_XL (122 GiB pack, `--verify` OK). Gate (20-chunk wikitext KLD vs BF16 base, decode path): PPL ratio
**1.020**, KLD mean **0.036**, top-1 **96.2%** — beats Q4_K_S (1.050/0.062/95.2%). Same Q4_K experts with
better dense tensors pays. Speed (split `--gpu-share 2,1`): conv decode (pool+promotion) **20.54 tok/s**
(slowest of the three), pp16384 chunk-6144 **128.20 tok/s** (fastest prefill). Ladder after Q8.2: UD-Q4_K_XL =
quality pack, Q4_K_S = mid, Q3_K_M = speed (parked on HDD, symlinked, per user decision — nothing deleted).
HF: UD-Q4_XL uploaded (`027b285`), UD-Q2_XL uploaded (`dd8a647`), SHA256SUMS + README updated.

---

## 2026-12-13 — Tuning: pool sweep + split rebalance (Q9.3/Q9.4)

Pool sweep (conv decode, pool+promotion): pool 8 **30.49**, 12 **32.38** (baseline, stays), 16 **31.45**,
24 **31.55** tok/s. Pool 12 is the spot (bigger oversubscribes the Xeon); tune later under MTP (draft windows
change routing patterns).

Split sweep (cut via `--gpu-share`, chunk 6144 pp / pool+promotion conv); the 2,1 baseline (cut 0-28/29-44) is
pp **124.28**, conv **32.38**:
- 1,1 (cut 0-16/17-44): pp **105.63**, conv **26.26** — worse both
- 3,1 (cut 0-34/35-44): pp **136.73** (+10%), conv **26.96** — prefill wins, decode loses
- 1,2 (cut 0-5/6-44): pp engine crash, conv **10.43** — unusable

Verdict: keep **2,1** (decode-first: prefill gain at 3,1 costs 17% decode; the main card becomes the decode
bottleneck before the second card's slower per-layer time is reached).

---

## 2026-12-13 — UD-Q2_K_XL bake-off (Q8.3): **quality gate FAILS, pack rejected**

UD-Q2_K_XL (68.6 GiB pack, `--verify` OK). Gate (20-chunk wikitext KLD vs BF16 base, decode path): PPL ratio
**1.777**, KLD mean **0.587**, top-1 **78.4%** — vs Q3_K_M 1.217/0.229/87.1% and Q4_K_S 1.050/0.062/95.2%.
2-bit experts collapse quality despite the model's scale. Speeds (for the record, pack rejected anyway): conv
decode with CPU pool+promotion **33.02 tok/s** (Q3_K_M: 32.38), pp16384 chunk-6144 **170.76 tok/s** (Q3_K_M:
124.28) — smallest blobs win speed, quality vetoes. **Q9.7 (Q2_K decode port) cancelled.** Q3_K_M stays the
speed pack, Q4_K_S the quality pack. Q2 pack parked on HF + local (no deletion per user decision).

---

## 2026-12-13 — 200k validation at fp16 (Q9.1 outcome C): **viable, 57 tok/s**

pp-bench, split `--gpu-share 2,1`, chunk 6144, `--stall-seconds 3600` (the stock 60 s stall watchdog kills
long prefills during prompt feeding — that was the earlier "crash", not OOM):

- pp131072: **71.97 tok/s** (144697 tokens)
- pp196608: **57.25 tok/s** (217033 tokens, ~63 min prefill)

Tier at 196k: main card **502 slots** (3.49 GiB), second **1199** (8.32 GiB) — KV (full layers ~10 GB total,
2:1 main/second) squeezes the tier but the run completes without OOM. 200k context is usable at fp16; int8 KV
(Q9.1 kernel project) stays deferred until tier pressure hurts decode in practice.

---

## 2026-12-12 — Chunk raise C2: MoE token-slicing, cap 6144: **pp16384 103 → 124 tok/s** (branch `step35-chunk-raise`)

**Changed:** grouped prefill now runs in 512-token slices inside one forward (group tables, `y_entries`, scratch
per slice; tier `begin_layer` stays once per layer over all entries so delivery amortizes over the whole step;
per-slice sync before pinned-table reuse — the async-copy race that first showed as NaN; `moe_combine` per slice
on disjoint rows). `kStep35MaxStep` 2048 → **6144** (not 8192 — see below); arena formula slice-sized.

**Parity:** chunk 512/2048/4096/6144 **bitwise identical** (longprompt driver, 8192-token prompt, per-logit diff
0.0); slicing is sound. **But single forwards with T in (6144, 6200] produce frozen, prompt-independent output**
(same argmax/sum across different prompts) — a pre-existing kernel limit (some shared attention/matmul kernel
truncates rows beyond ~6150), exposed by the cap raise, NOT by the slicing. Backlog Q9.8 tracks the hunt.

**Bench** (split `--gpu-share 2,1`, grouped): pp16384 chunk 2048 **103.32** → chunk 6144 **124.28 tok/s**
(+20%; +92% over chunk 512's 64.75); pp32768 **114.87** (vs 96.47 at 2048). Tier slots 1332/1613 (arena
~2.2 GB at 6144 — C3 attention slicing would recover ~250 slots/card if profiling shows tier-bound).

---

## 2026-12-12 — Q4_K_S bake-off (Q8.1): **quality decisive win, speed small loss**

Converted official Q4_K_S (112 GiB pack, `--verify` OK, 754 tensors). Quality gate (20-chunk wikitext KLD vs
BF16 base, decode path): PPL ratio **1.050** (Q3_K_M: 1.217), KLD mean **0.062** (0.229), top-1 **95.2%**
(87.1%) — Q4_K experts recover most of the BF16 gap. Speed (split `--gpu-share 2,1`): conv decode with CPU pool +
promotion **24.91** tok/s (Q3_K_M: 32.38/32.00) and pp16384 chunk-2048 **99.62** (103.32) — Q4_K blobs are
larger (8.85 vs 7.45 MB) so the tier holds fewer slots and misses more, outweighing the faster per-expert CPU
math (674 vs 770 us). Verdict: offer both — Q3_K_M as the speed pack, Q4_K_S as the quality pack (Q8.4 ladder).
UD-Q4_K_XL (Q8.2) may add quality at similar speed; UD-Q2_K_XL gate (Q8.3) still pending.

---

## 2026-12-12 — Chunk raise C1: arena scaling + cap 2048: **pp16384 64.75 → 103.32 tok/s (+60%)** (branch `step35-chunk-raise`)

**Changed:** `kStep35MaxStep` 512 → 2048; `arena_bytes_for(rows, pack)` computes one layer's peak live set from the
pack geometry (SWA worst-case heads + grouped MoE buffers incl. `y_entries` and scratch, +15% headroom, 320 MiB
floor) instead of returning 320 MiB flat. Chunk default stays 8; 2048 is env-reached for now. New
`step35_longprompt_parity_test`: 4096-token prompt, one session, checksum print (single-session driver because the
session test holds too many live sessions for 1 GB workspaces).

**Parity:** chunk-size invariance **bitwise** — longprompt checksum identical at chunk 512 and 2048
(sum=24539.6250004694, argmax=255). Session/tier parity unchanged (tier test's grouped gates still pass).

**Bench** (split `--gpu-share 2,1`, grouped, pp16384): chunk 512 **64.75** → chunk 2048 **103.32 tok/s**.
Tier slots 1567/1848 → 1459/1740 (−108/card, −7%, as predicted); per-layer misses collapse (layer 28:
6444 → 2191, −66%) — fewer chunks re-touching the same ~200-distinct working set. Design:
`design/step35-chunk-raise-design.md`. Next: C2 MoE T-batching for 4096/8192.

Q9.2 scaling (split `--gpu-share 2,1`, grouped): pp16384 **103.32**, pp32768 **96.47** (vs 61.39 at chunk 512,
+57%), pp65536 **82.75** tok/s. Main-card tier slots 1459 → 1382 → 1232 as KV grows (full layers' KV on the
main card: 8 layers ≈ 3.2 GB at 100k). 65k prefill in ~13 min; 100k extrapolates to ~22 min at chunk 2048
(vs ~39 min at 512). C2 (8192) is the remaining prefill lever.

---

## 2026-12-12 — Tier floors A/B: **no gain** (branch `step35-cpu-pool`, opt-in)

**Changed:** `BASALT_STEP35_TIER_FLOOR=N` makes `admit_miss` prefer victims from layers holding more than N slots
(per-layer slot counts maintained in the tier; N=0 is today's global LRU/LFU). Default off. Also fixed
`tier_parity_test` for grouped prefill: T=1 stays bitwise (per-pair both sides), T=8 becomes tolerance
(rel RMS 0.038, top-1 kept) with second-pass-vs-first-tier-pass bitwise (grouped residency-independence).

pp16384 grouped, split `--gpu-share 2,1`, chunk 512: floor 0 **64.82**, floor 32 **64.80**, floor 48 **64.81**
tok/s. Floors bind and redistribute (e.g. layer 20: 45→52 resident, misses −3%) but total miss copies do not
move — F0's distribution already showed why: entry hit rate is ~96% and residency variance tracks routing demand
(layer 4: 38 resident, fewest misses; layer 28: 104 resident, most misses). Redistribution swaps which layers
miss. Kept opt-in (default off); a floor may still help under routing skews the bench prompt lacks. The remaining
prefill lever is chunk size (bytes/token), not residency policy.

---

## 2026-12-12 — Prefill host fixes (pinned buffers, per-expert waits): **no measurable gain, keep anyway**

**Changed:** router ids + grouped tables now live in pinned host buffers (`cudaHostAlloc` portable, reused per
forward) instead of pageable vectors, and `wait_expert` is called once per distinct expert (~288/layer) instead of
per entry (4096/layer). Housekeeping for the copy-gating analysis below; numerics unchanged (session parity
identical to grouped: prefill vs fork 0.903/0.058, chunked bitwise).

**Profile (pp16384 grouped, T=512 forwards):** `total 7.4s`, host `moe_host 6.9s` (93%), GPU expert 0.34s.
Launch cost measured in isolation (12.5 us/enqueue) rules out launch overhead (~170 ms/forward). The host wall is
**copy-gating**: each layer's ~146 distinct misses (~1 GB) must land on its card's link before the grouped kernel
starts (~50 ms/layer serialized across sequential layers ≈ 4.6 s/forward warm; cold chunks 9787 misses/68 GiB).
Both links cannot parallelize across sequential layers, so aggregate PCIe bandwidth is not the relevant figure.
Bench after the fixes: pp512 43.87, pp16384 64.82 tok/s — unchanged. Conclusion: prefill needs **fewer misses**
(hit rate), not less sync plumbing. Next levers: per-layer residency floors + shipped profiles/prompt seeding
(preload the experts the prompt will touch), then chunk raise.

---

## 2026-12-12 — Grouped expert prefill: **+5%**, CPU prefill tried and abandoned (branch `step35-cpu-pool`)

**Changed:** prefill (T>1) computes tier experts in per-expert groups through `native_expert_grouped[_clamped]`
(Q3_K/Q4_K are in its format list — verified with `native_expert_parity --synthetic q3_k/q4_k@4096:1280`, 0 failures;
the earlier "IQ-only" assumption was wrong) instead of per-pair single-column `mmvq` launches, merged by the new
`moe_combine` glue kernel (bitwise vs per-entry `add_scaled` at T=1/5/64 — it needs rn mul-then-add, not FFMA:
`add_scaled` emits FMUL+FADD, SASS-checked). Misses are still copied by `begin_layer` (below). Decode unchanged.

Baseline chunk 512, split `--gpu-share 2,1`, default tier, context 8192 (pp512 context auto):

| test | per-pair | grouped |
|---|---:|---:|
| pp512 | 42.96 tok/s | **43.97** |
| pp16384 | 61.26 tok/s | **64.77** |

**Validation:** session parity grouped (pool off): prefill vs fork 0.903/0.058 (per-pair 0.897/0.058), one-shot vs
chunked bitwise, top-1s kept. Grouped-vs-per-pair is tolerance-level (different kernel rounding order), so
decode-vs-full and the SWA-ring comparisons become tolerance-level too (rel RMS 0.07/0.015, same order as the fork
gap) — chunk-invariance *within* the grouped path is still bitwise.

**CPU prefill (G3) tried, slower, reverted:** extending the decode dispatch to grouped CPU jobs (nt≤8/job, ≤64
experts/batch, per-entry H2D copies, then a batched staging+scatter variant) measured pp512 **38.65, then 29.94 tok/s**
— both worse than grouped-GPU 43.97. Profile of a T=511 forward: `moe_host_ms 12398` of `total_ms 12653`, GPU expert
only 447 ms. Prefill at chunk 512 is not copy-bound: it is expert-compute/launch-bound at ~50 GB/s DRAM aggregate
on the CPU vs the GPU grouped path, and the batch joins, per-token activation quantize, and row copies eat the
remainder. The tree is back to exactly the grouped-GPU commit; decode CPU (T=1) is untouched and kept.

**Not done:** chunk-size raise past 512, per-layer residency floors, profiles, making pool+promote+grouped the
default. Prefill's remaining lever is grouped-kernel efficiency for K-quants / larger chunks, not the CPU path.

---

## 2026-12-12 — Tier-size sweep, and promotion: **+15% on conv decode** (branch `step35-cpu-pool`, opt-in)

**Changed (measurement):** tier size sweep with the CPU pool on (12 workers, split `--gpu-share 2,1`, cut layers
0-28 / 29-44, conv decode 1200 tokens, seed 1):

| `BASALT_STEP35_TIER_PCT` | tok/s |
|---:|---:|
| 80 | 26.10 |
| 90 | 27.36 |
| **95 (default)** | **27.90** (28.30 on the earlier run, spread ~1.4%) |
| 98 | OOM: `step35 workspace: out of memory` (the lazy arena after the tier, as before) |

Larger tier is monotonically better and 95% stays. Admission thrash, not tier size, was the remaining lever.

**Changed (code):** `BASALT_STEP35_PROMOTE=1` gates `admit_cpu` on `core::policy` (`tier_policy.hpp`): a CPU miss is
copied into the tier only after 12 CPU uses (halved every 128 tokens) or a repeat miss within 64 tokens; otherwise it
stays CPU-only — no copy, no eviction. Victims unchanged. Default off (admit-everything, as before). The counts live in
the tier (`cpu_uses_`, `last_miss_`, per layer*expert); `begin_token` is the token clock (exact at decode, where the
CPU path runs). GPU-path (`begin_layer`) admissions are untouched.

Baseline for the A/B (pool 12, PCT 95): promote off 27.90/28.30 tok/s. Promote on: **32.38, 32.00 tok/s** (repeat
spread 1.2%) — **+15%**, cumulative decode 16.42 → 32.2 tok/s (**1.96x** the original copy path). One-hit wonders were
evicting hot experts; not admitting them wins both PCIe bytes and hit rates.

**Validation:** session parity with promote on (`BASALT_STEP35_TIER_PCT=80 BASALT_STEP35_CPU_POOL=12
BASALT_STEP35_PROMOTE=1`): prefill vs fork unchanged (T>1 untouched); decode vs full recompute `max abs 4.15e-01`,
`rel RMS 3.6e-02` (promote off was 0.218/0.019 — promotion leaves more experts to the CPU, so more Q8_K rounding is in
the mix; still the same order as the GPU-vs-fork gap 0.897/0.058) with top-1 still 16. Ring comparisons stay
tolerance-level as before. Tier/MoE/split parity bitwise with promote off (the tier refactor is unchanged).

**Not done:** per-layer residency floors, shipped profiles + prompt seeding, T>1 prefill CPU dispatch, grouped prefill
experts, making pool+promote the default (needs the long-context runs that are currently postponed).

---

## 2026-12-12 — CPU pool computes tier misses: **1.72x on conv decode** (branch `step35-cpu-pool`, opt-in)

**Changed:** tier misses at T=1 (decode) no longer cross PCIe on the critical path. `Step35ExpertTier::begin_layer_cpu`
flags misses instead of copying them; the forward quantizes the layer input on the host and dispatches the misses to
`kernels::cpu::ExpertPool::start_split_multi_native` (the same pool `core::ExpertTier` drives) while the GPU computes
the hits, joins, merges the CPU rows in the original (token, expert) order on the GPU, and admits the CPU-computed
blobs into the tier on the copy stream (`admit_cpu`) for later tokens. `BASALT_STEP35_CPU_POOL=N` workers enables it
(**unset/0: the copy path, unchanged**); any `native_fmt` failure falls back to the copy path for that layer. T>1
(prefill chunks) is untouched. One pool is shared across both cards' tiers (the pool gate holds one batch at a time;
the split's forwards are sequential).

Baseline `6c37e0371`, split, `--gpu-share 2,1` (cut layers 0-28 / 29-44), default tier (95%, LFU), context 8192,
`basalt-bench --fixtures step/data/bench/step35 --seed 1`:

| test | pool off | pool 12 | pool 24 |
|---|---:|---:|---:|
| conv decode (1200 tok) | 16.42 tok/s | **28.30 (1.72x)** | 28.67 (1.75x) |
| pp512 (590 tok) | 18.12 tok/s | 18.05 (1.00x) | — |

12 workers saturate it; 24 adds nothing. The microbench behind this (`/tmp/step35-cpubench/`: synthetic blobs at true
geometry through `native_fmt`/`native_gu_rows`/`native_down_rows`, AVX2 paths — this Xeon has no AVX512-VBMI) measured
Q3_K/Q4_K at 9.4 GB/s single-thread, 50 GB/s at 12 threads, 60 GB/s at 24 against the 20.68 GB/s two-card PCIe
aggregate, so the pool wins by ~3x in aggregate even before overlap. Q4_K uniform is 13.2 GB/s single-thread; Q8_0 is
fastest (17 GB/s) but its 16.7 MB blobs need 188 GiB of host RAM and do not fit. Q4_0 was rejected: no upstream GGUF,
no CPU `vec_dot` in Basalt's ggml traits (`native_fmt` refuses it), and byte-identical size to Q4_K with worse quality.
Q2_0 is refused too (row width over the pool buffers).

**Validation:** session parity with the pool off is bitwise as before (tier, MoE layers 3/43, split; the session test's
two failures — workspace OOM on the second session at the default 95% tier, and `copy_logits` after sampled decode —
are pre-existing on `6c37e0371` with the same messages, verified by stashing this branch). With the pool on
(`BASALT_STEP35_TIER_PCT=80 BASALT_STEP35_CPU_POOL=12`, needed for the session test's second session to fit):
prefill vs fork identical to the GPU path (`max abs 8.9752e-01`, `rel RMS 5.8377e-02`); decode vs full recompute
`max abs 2.18e-01`, `rel RMS 1.9e-02` with the same top-1 (16) — the CPU path's Q8_K activations differ from the GPU's
Q8_1 by rounding, accumulated over 42 layers at the same order as the GPU-vs-fork difference, not a math error. The
SWA-ring chunk comparison becomes tolerance-level for the same reason (boundary splits create T=1 sub-steps that take
the CPU path). CLI smoke: pool on and off both print `T 455, T 6102, T 294, T 10322`.

**Not done:** promotion/admission policy beyond admit-after-compute, shipped profiles, T>1 (prefill) CPU dispatch,
making the pool the default (needs long-context validation first: `pp16384` and a 32k+ context run).

---

## 2026-12-12 — Decode breakdown, and the layer cut is already optimal

**Changed:** nothing. Measured steady-state decode with `--diag-step35-profile`, split, `--gpu-share 2,1`,
56 steps after the cold start:

| term | ms/token | share |
|---|---:|---:|
| expert copies (`tier_GiB` 0.199 over the measured links) | 21.4 | 57% |
| kernel launches (336 pairs x 5 x ~5 us) | 8.4 | 22% |
| residual | 7.8 | 21% |
| total | 37.6 | |

**Correction:** an earlier note in this session claimed a ~34 ms "pipeline bubble" in decode. That was wrong: it used
the one-card copy figure against the split link rates. The real unexplained residual is ~8 ms/token.

**The cut was swept and 2:1 is the peak.** The x8 card spends 11.8 ms of copy on 16 MoE layers while the x16 card
spends 9.6 ms on 26, which suggested moving layers onto the fast link. It does not help: GPU0 loses cache slots as it
takes more layers, and its miss rate rises faster than the x8 card's falls.

| `--gpu-share` | cut | conv decode | tier (GPU0) |
|---|---|---:|---|
| 1,1 (default) | 0-16 / 17-44 | 11.6 tok/s | - |
| **2,1** | 0-28 / 29-44 | **16.48 tok/s** | 1652 slots |
| 3,1 | 0-34 / 35-44 | 15.94 tok/s | 1588 slots |
| 4,1 | 0-37 / 38-44 | 14.34 tok/s | 1556 slots |

**What is left for decode:** 57% is PCIe bytes with the cache already at its hit-rate ceiling and the cut at its
optimum; 22% is a constant launch cost that needs CUDA graphs (or the grouping that failed); 21% is the host
round-trip between layers, which the pinned-staging experiment already showed does not respond.

---

## 2026-12-11 — NUMA placement of the 84 GiB expert buffer: **closed, interleave is best**

`ensure_experts` allocates the expert section as a plain `std::vector`, first-touched by the loading thread, with
no NUMA awareness, on a box where GPU0 is on node 0 and GPU1 on node 1 across SYS. `BENCH_STATE.md` measured
`numactl --interleave=all` at +1.9% on DeepSeek over localalloc.

**Closed by the user's own experiments: interleave remains the best policy.** Do not retry per-worker binding,
per-device placement or hugetlb reservations for this. (The DeepSeek numbers in `BENCH_STATE.md` already said
per-worker `MPOL_BIND` adds nothing over interleave, and that node 1's THP coverage is fragmentation, not policy.)

---

## 2026-12-11 — Grouping pairs by expert: **abandoned, branch `step35-grouped`**

**Tried:** group a layer's (token, expert) pairs by expert and run each expert's product for up to 8 tokens per
`native_mmvq` launch instead of one, with a new `gather_rows` kernel compacting the scattered activation rows
(`native_mmvq` needs contiguous columns). Aim: ~20.5k launches per layer down to ~7k, worth roughly 20% at chunk 512
now that copies are no longer 88% of a forward.

**Status: not working, not committed.** What is established:

1. **The design cannot be bitwise, by construction.** Grouping accumulates `add_scaled` in expert-major order, not
   the original `kk` order. (I stated the opposite when proposing it; it was wrong.) Fixing that needs per-pair output
   rows plus a combine kernel that sums in `kk` order — a second new kernel, not one.
2. **`step35_moe_parity_test` cannot validate this.** It carries its own per-pair MoE implementation and never calls
   `run_forward`, so its passing (layers 3 and 43, both matching the documented errors) says nothing about the
   forward's expert loop.
3. **The fork gate's `max abs 0.0000e+00 / rel RMS nan` means NaN, not agreement.** `diff_of` takes
   `std::max(max_abs, |a-b|)`, and `std::max(0, NaN)` returns 0, so a NaN in the logits prints as zero error. The CLI's
   `T 0` is argmax over NaN.
4. **Tier and split parity passed anyway** — the third time these two gates were blind to a forward-shared defect.
5. On a 12-token single-GPU prompt the grouped build and the validated parent produce the same tokens
   (`T 201, T 128799`), so the NaN is specific to the fork-gate session path, not to every configuration.

`gather_rows` itself is sound: it has a parity test in `elementwise_parity.cpp` (8 of 37 rows, including a repeat and
the first/last source row) and passes bitwise.

**What the last experiments established.** With single-column calls the grouped path is correct on the fork-gate
prompt (`T 11111`, the fork's top-1, same as the validated parent). With `n > 1` slices it returns `T 0` while the
expert loop still runs in full (`experts=336` per T=1 decode step) and a host-side check shows the gathered rows are
byte-exact against the source rows (0 mismatches). So the fault is in the `n > 1` path and is neither the gather's
output nor a skipped loop; it was not isolated before the effort was stopped.

**Why it was dropped.** The idea needs two kernels (the gather plus a `kk`-order combine), a bitwise-order redesign,
and still has an open defect — for roughly 20% at chunk 512, against a validated 2.38x already banked on
`step35-chunk`. The experiment is preserved, uncommitted, as patches:
`/tmp/opencode/grouped-wip.patch` (the `n <= 8` version) and `/tmp/opencode/grouped-exp2-with-debug.patch`
(the last variant with the temporary host-side gather check). The branch `step35-grouped` carries only its journal
commit.

---

## 2026-12-11 — Wide prefill steps: **2.38x on pp512** (branch `step35-chunk`, opt-in)

**Changed:** a forward was capped at 8 rows, so a 512-token prefill ran the 42 layers 64 times and re-fetched the
experts that fell out of the cache each time. `kStep35MaxStep = 512` lifts the cap; `BASALT_STEP35_CHUNK` selects it
(**default 8, so the existing path is unchanged**). `native_mmvq` takes 1..8 columns, so the row batch runs in
8-column slices; the head produces only the last row when T > 8; the tier's slot check counts *distinct* experts;
attention runs in row groups of at most 8, which keeps the scratch at one group's size and the SWA ring at
`window + 8`.

Baseline `375e909db`, split, `--gpu-share 2,1`, default tier, context 8192:

| test | baseline | chunk 8 (default) | chunk 512 |
|---|---:|---:|---:|
| pp512 | 18.03 tok/s | 18.02 (1.00x) | **42.96 (2.38x)** |
| conv decode | 16.36 tok/s | 16.40 (1.00x) | 16.04 (0.98x) |
| tier slots (GPU0) | 1652 | 1652 | 1609 |

**Validation:** session prefill against the fork reference identical to baseline (`max abs 8.9752e-01`,
`rel RMS 5.8377e-02`), tier parity bitwise, split parity bitwise (prefill and decode, both through `forward_step` and
the session), and a 512-token prompt generating the same 8 tokens at chunk 8 and chunk 512.

**The scratch was the cost, twice.** A first version needed a 1.5 GiB arena, almost all of it the window-attention
scratch, which scales with the step's rows. Reserving that before the tier sized itself cost the tier 205 slots and
decode 12% (0.88x). Grouping attention into 8-row groups brought the arena back to 320 MiB and decode to 0.98x.

### What went wrong, because it is the useful part

1. **A wrong pointer in the head.** The baseline quantizes the RMS-normalized row (`xn`); the first version quantized
   the raw row (`x_head`). One pointer, garbage logits at *any* row count. The 42 tok/s measured with it was real as a
   timing but the output was wrong.
2. **Two bitwise gates could not see it.** Tier parity compares host-source vs tier, split parity compares one card vs
   two — each compares two paths that share the same head, so a head bug is invisible to both. Only the comparison
   against the fork's reference logits caught it. **"Tier + split parity pass" is not sufficient.**
3. **A token comparison proved nothing.** The CLI run at chunk 8 and chunk 512 produced identical tokens — because
   both had the same bug. It showed chunk-invariance, not correctness.
4. **A retracted result.** With the bug, decode measured 21-22 tok/s. Garbage logits produced a degenerate,
   repetitive sequence, which re-selected the same experts and hit the cache far more often. On a correct build decode
   is 0.88x, not 1.3x. The "a larger SWA ring speeds decode" claim was an artifact of that.
5. **I destroyed the working tree while bisecting.** `git checkout 375e909db -- <files>` overwrote uncommitted changes
   on the branch; there was no stash and no commit. The work was reapplied from the diff. Bisect from a commit, or
   stash first.

---

## 2026-12-11 — Profile attribution: a forward is ~88% PCIe transfer

**Changed:** nothing. Measured with `bin/basalt --diag-step35-profile` on a 35-token prompt, split,
`--gpu-share 2,1`. (Note: the per-region profile is gated on the `--diag-step35-profile` **flag**;
`BASALT_STEP35_PROFILE=1` alone produces no profile lines, so `basalt-bench` runs do not carry them.)

One T=8 forward, warm tier:

```
total_ms=781.960  moe_host_ms=729.173  non_moe_host_ms=52.787
expert_gpu_ms=51.990  attn_dense_gpu_ms=0.549  moe_setup_gpu_ms=0.295
pre_ms=691.259  tier_ms=3.001  accum_ms=6.633
tier_misses=962  tier_GiB=6.679
```

The 6.679 GiB splits ~4.14 GiB over the x16 card and ~2.54 GiB over the x8 card; at the measured
13.79 / 6.88 GB/s that is 0.300 + 0.369 = **669 ms against `pre_ms` = 691 ms**. The `pre` host time
is the host blocked on the ids readback, which transitively waits for the previous layer's expert
copies: `begin_layer` records an event on the compute stream that the copy stream waits for, and the
compute stream waits on each expert's copy event, so a forward is a serialized convoy of PCIe traffic.

**Consequences**

- Host launch overhead is **not** the bottleneck here: `tier_ms` 3.0 ms and `accum_ms` 6.6 ms out of
  782 ms. The earlier "one core at 100%, ~1M launches" reading is a symptom — the core is busy
  because it is waiting on copies.
- Grouping pairs by expert into `ncols <= 8` mmvq calls (bitwise-safe: the default exact mode makes
  every column equal to a single-column call) is therefore **not worth doing** for this workload. It
  attacks the 3-7 ms, not the 669 ms.
- The only lever left is **bytes copied**, i.e. the chunk size. At T=8 a layer needs <=64 distinct
  experts and misses ~21; at T=512 it needs all 288 once = 86 GiB per 512 tokens = 0.168 GiB/token,
  against ~0.68-0.83 GiB/token today.

**What caps the row count:** only `native_mmvq`'s `ncols` (1..8). `attn_qk_prepare`,
`gqa_prompt_attn` and the quantize kernels take `rows` with no 8-row cap (the attention probe runs
300 rows). So raising T means slicing the ~10 mmvq call sites into <=8-column groups, plus tier
dedupe to <=288 distinct experts per layer and an SWA ring of `window + T`. **Not implemented.**

---

## 2026-12-11 — Pinned router-id staging: **no effect, reverted**

**Tried:** the ids readback (`forward.cpp`) copies device-to-host into a pageable `std::vector`,
which cannot return until the copy completes, so it drains the compute stream once per MoE layer
and sits before the shared-expert work is enqueued. Staged the ids in pinned memory on a
non-blocking stream, ordered after the router with an event, enqueued the shared expert first and
moved the host wait to just before `begin_layer`. Bitwise-neutral by construction.

Baseline: commit `375e909db`, split, `--gpu-share 2,1`, default tier, context 8192.

| test | baseline | with id staging | delta |
|---|---:|---:|---:|
| pp512 | 18.03 tok/s | 18.05 tok/s | +0.09% |
| conv decode | 16.36 tok/s | 16.21 tok/s | -0.96% |

One run per arm, so the decode delta is inside what a single run can tell us; the prefill delta is
well inside the 0.06% spread measured earlier the same day.

**Verdict: reverted.** No measurable win, and the change adds a staging stream, two events and a
pinned buffer per card. The shared-expert work it overlaps is too small to matter. The per-layer
host wait itself is not removable — the layer's copies need that layer's ids.

**Rollback:** the change was never committed, so there is no revert commit to look for. It lived
only in the working tree and was discarded with `git checkout -- src/models/step35/forward.cpp`.
`git diff 375e909db HEAD -- src/` is empty: no engine source differs from `375e909db`. The two
builds that measured it (`base-*` and `p0-*` under `/tmp/opencode/ab/`) are the only trace.

**What this does not disprove:** the host is still busy (one core at ~100%, GPU alternating
busy/idle). The profile attribution above shows why — it is waiting on PCIe, not launching. The
lever is bytes copied, not where the host waits.

---

## 2026-12-11 — Split cut weighted by PCIe bandwidth (no code change)

**Changed:** nothing in the engine. `--gpu-share 2,1` instead of the default free-VRAM split.
The default cut puts layers 0-16 on GPU0 / 17-44 on GPU1 (14 of 42 MoE layers on the x16 card);
`2,1` gives 0-28 / 29-44 (26 of 42). The measured link ratio is 13.79 : 6.88 = 2.0 : 1.

Command: `basalt-bench --gpu 0,1 --gpu-mode split [--gpu-share 2,1] --seed 1 -o json`,
default tier (95%, LFU), bench context 8192, 590 prompt tokens for pp512.

| test | default cut | `--gpu-share 2,1` | ratio |
|---|---:|---:|---:|
| pp512 | 12.62 tok/s | **17.97 tok/s** | 1.42x |
| pp512 (repeat) | — | 17.96 tok/s | spread 0.06% |
| conv decode, 1200 tokens | 11.6 tok/s | **16.3 tok/s** | 1.41x |

**Findings**

- The 17.7 tok/s in `step35-optimization.md` was measured with `--gpu-share 2,1`; the default cut
  is 12.6. The headline number depended on that flag and the notes did not say so.
- `BASALT_STEP35_TIER_PCT=98`, listed as "best measured", **fails on the split**:
  `step35 workspace: out of memory`. The 320 MiB `ForwardWorkspace` arena per card is allocated
  lazily at the first forward, after the tier has taken 98% of free VRAM.
- Prefill is bound by bytes copied, not by GPU compute or copy rate. `kStep = 8`
  (`session.cpp`) runs the 42 layers once per 8 tokens, so a 512-token prefill re-fetches experts
  64 times: 64 x 42 x ~50 experts x 7.11 MiB ~ 690 GiB -> 33 s at 20.7 GB/s, against the 32.8 s
  measured. One forward over the whole prompt would load each layer's <=288 experts once
  (86 GiB -> ~4.5 s, ~110 tok/s floor). **Not implemented; this is the next lever.**

**Artifacts:** `/tmp/opencode/ab/` (JSON + engine logs per arm), `/tmp/opencode/h2d*.cu`.

---

## 2026-12-09 — Profiling instrumentation

**Changed:** `--diag-step35-profile` (`adapter.cpp`), per-region CUDA-event timers (`forward.cpp`),
setup/forward/destruction timers (`session.cpp`).

| metric (median, 16 decode tokens) | one card | split |
|---|---:|---:|
| total | 63.2 ms/token | 65.3 ms/token |
| sum of measured GPU regions | 1.314 ms | 3.252 ms |
| MoE host launch/cache bookkeeping | 10.1 ms | 11.3 ms |
| expert-cache copying | 0.562 GiB/token | 0.375 GiB/token |

Cold CLI prefill of 8 tokens took ~137 s, of which ~137.5 s was reading the 84 GiB expert section
into host memory before the forward — a lazy cold-start cost, not GPU work.

**Findings:** decode and prefill are ~98% / ~97% outside the measured GPU regions. The engine is
host-dispatch and copy bound, not kernel bound. Report: `design/step35-profiling-report.md`.

---

## 2026-12-07 — Exact optimizations (bitwise-preserving)

**Changed** (`forward.cpp`, `expert_tier.*`, `model.*`): pinned expert memory, one VRAM arena for
tier slots, larger cache (default 95% of free VRAM), LFU-with-aging replacement, copy/compute
overlap on a dedicated copy stream with per-slot events, GPU-side expert accumulation
(`add_scaled`), device-side residual and shared-expert combine.

pp512 engine tok/s, split, `--gpu-share 2,1`:

| configuration | tok/s |
|---|---:|
| original runtime | 3.07 |
| pinned, 50% LRU | 7.20 |
| pinned, 95% LRU | 13.71 |
| + GPU accumulation | 15.02 |
| + device combine | 15.32 |
| 95% LFU | 16.06 |
| 98% LFU + copy/compute overlap | 18.36 |
| final defaults, 95% LFU | 17.71 |

Validation: meta/pack/adapter, tier parity (bitwise), split parity (prefill and decode bitwise).

**Rejected, with reasons**

- `native_expert_grouped`: not a bitwise replacement for the per-expert `native_mmvq` path
  (3.84% relative RMS, 0.882 max abs); reduction order differs. Removed.
- Transparent huge pages: 18.56 vs 18.36 tok/s, within noise. Removed.

**Finding:** one CPU core at ~100% during prefill, GPU alternating busy/idle — the single host
thread feeding cache lookup, CUDA calls and ~1M small kernel launches is the bottleneck.
Notes: `step/docs/step35-optimization.md`.
