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

**What this does not disprove:** the host is still the bottleneck (one core at ~100%, GPU
alternating busy/idle). The lever is bytes copied, not where the host waits.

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
