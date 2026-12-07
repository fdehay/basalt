# Step35 optimization notes

Date: 2026-12-07
Branch: `step35-dev` in `/home/fdehay/basalt/step`
Status: optimized exact path working and validated; changes are **not committed**.

## 1. Goal and constraints

Optimize the Step-3.7-Flash port without changing model results.

- Keep `/home/fdehay/basalt/src` on `main` for upstream releases.
- Do all Step35 work in `/home/fdehay/basalt/step`.
- Keep the production runtime `/home/fdehay/basalt/step35` untouched until a candidate is validated.
- Do not run two Step35 engines at once: the expert section is 84 GiB and each engine uses the GPUs.
- Compare runs with the same model, fixtures, seed, GPUs, and benchmark arguments.
- The production runtime binary must not be replaced during experiments.

Build layout:

```text
/home/fdehay/basalt/src/build   -> src/bin       (main)
/home/fdehay/basalt/step/build  -> step/bin      (step35-dev)
```

The `step` build is configured with:

```bash
cmake -S /home/fdehay/basalt/step -B /home/fdehay/basalt/step/build \
  -DBASALT_MODELS=step35 -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
```

## 2. Starting point

Model:

```text
/home/fdehay/models/Step-3.7-Flash-Q3_K_M.basalt
```

Fixtures:

```text
/home/fdehay/basalt/step/data/bench/step35/
```

The original Step35 runtime was at about 3.4 tokens/s prefill. The first controlled `pp512` baseline was:

| Binary | pp512 engine tok/s |
|---|---:|
| production `step35/bin/basalt-bench` | 3.07351 |
| `step/bin/basalt-bench` before optimization | 3.05082 |

The 0.74% difference was noise; fixture files were verified byte-for-byte identical.

The hot path was `src/models/step35/forward.cpp`:

- For each token and each MoE layer, eight experts were processed.
- Each expert launched gate, up, SwiGLU/quantize, and down kernels.
- The result was copied GPU -> CPU, the stream was synchronized, and the weighted sum was accumulated on the CPU.
- Expert blobs were copied from a pageable `std::vector` into VRAM slots.

## 3. Exact optimizations kept

These changes preserve the original arithmetic and pass bitwise parity tests.

### 3.1 Pinned expert memory

`StepModel::ensure_experts()` now registers the 84 GiB expert buffer with:

```cpp
cudaHostRegister(experts_.data(), experts_.size(), cudaHostRegisterPortable);
```

It is unregistered in the `StepModel` destructor. Registration failure is non-fatal: the engine logs a warning and continues with pageable memory.

Why it matters: `cudaMemcpyAsync` from pageable memory blocks and stages through the driver. Pinning made the copies truly asynchronous and raised effective copy bandwidth substantially.

### 3.2 One VRAM arena for expert slots

`Step35ExpertTier` previously allocated every slot with a separate `cudaMalloc`. A 7.11 MiB blob was rounded to an 8 MiB allocation.

It now allocates one arena and places slot pointers inside it:

```cpp
cudaMalloc(&arena_, blob * slots);
slots_[i].ptr = arena_ + i * blob;
```

This removes per-slot allocation waste and allows larger caches to fit.

### 3.3 Larger VRAM cache

The tier uses a percentage of free VRAM after model and KV allocation:

- Default: `95%`
- Override: `BASALT_STEP35_TIER_PCT=10..98`
- The value is clamped to that range.

The cache is sized independently per GPU. At 95% the current machine gets roughly 11.47 GiB on GPU 0 and 13.27 GiB on GPU 1 for expert slots.

### 3.4 LFU with aging

LRU was replaced by an optional LFU policy, enabled by default:

- `BASALT_STEP35_TIER_LFU=0` restores LRU.
- Each slot has a `uses` counter.
- Hits increment `uses`.
- New entries start at `uses = 1`.
- Every 16 token steps, all counters are halved (`uses >>= 1`) so stale hot experts age out.
- Victim selection uses lowest `uses`, then oldest `last` as tie-breaker.

This matters because layers are visited cyclically. A pure LRU can evict a layer's hot expert before that layer runs again.

### 3.5 Copy/compute overlap

`Step35ExpertTier` now owns:

- A non-blocking `copy_stream_`
- One `cudaEvent_t` per slot
- A `sync_event_`

`begin_layer()` records an event on the compute stream and makes the copy stream wait for it. This prevents a slot from being overwritten while the previous layer still uses it. Expert copies then run on `copy_stream_`.

`wait_expert(i, compute_stream)` enqueues a wait for only the expert about to be used. The compute stream no longer waits for all of a layer's copies before starting the first expert.

The original per-expert loop is retained, so the arithmetic is unchanged.

### 3.6 GPU-side expert accumulation

The old loop copied every expert result GPU -> CPU and synchronized:

```cpp
cudaMemcpyAsync(hy, y, D, DeviceToHost);
cudaStreamSynchronize(stream);
for (d) moe[t * D + d] += w * hy[d];
```

It now accumulates on the GPU:

```cpp
basalt::kernels::add_scaled(moe_dev + t * D, y,
                            weights_d + t * K + kk, D, stream);
```

This removes hundreds of thousands of small readbacks and CPU accumulation loops.

### 3.7 Device-side residual and shared-expert combine

For normal forward/decode, the code no longer copies the residual, shared expert, and MoE result to the host just to add them.

It keeps the residual in `x` and does:

```cpp
add_inplace(x, moe_dev, T * D, stream);
add_inplace(x, shared_dev, T * D, stream);
```

The prefix parity path still produces its required host outputs.

### 3.8 Profiling

Set:

```bash
BASALT_STEP35_PROFILE=1
```

Each forward prints a line with total/MoE/other time, tier time, synchronization, accumulation, combine, lout, expert count, sync count, tier misses, and GiB copied.

## 4. Results

### Prefill

| Configuration | Result |
|---|---:|
| Original runtime, pp512 | 3.07351 tok/s |
| Original `step` build, pp512 | 3.05082 tok/s |
| Pinned, 50% LRU, pp512 | 7.19639 tok/s |
| Pinned, 75% LRU, pp512 | 11.126 tok/s |
| Pinned, 90% arena LRU, pp512 | 12.734 tok/s |
| Pinned, 95% LRU, pp512 | 13.7091 tok/s |
| GPU accumulation, 95% LRU, pp512 | 15.0196 tok/s |
| Device combine, 95% LRU, pp512 | 15.3196 tok/s |
| 98% LRU, pp512 | 15.8935 tok/s |
| 95% LFU, pp512 | 16.0646 tok/s |
| 98% LFU, pp512 | 16.5473 tok/s |
| Copy/compute overlap, 98% LFU, pp512 | **18.3585 tok/s** |
| Final exact defaults, 95% LFU, pp512 | **17.7136 tok/s** |
| 98% LFU, pp2048 | **21.4527 tok/s** |

### Decode

With 98% LFU and copy/compute overlap:

```text
conv: 15.9288 tok/s, 1200 tokens
```

The earlier reference was roughly 3.9 tok/s in split mode, so this is about a 4x decode improvement.

### Validation

After removing the grouped-expert experiment:

```text
step35_meta_test: passed
step35_pack_test: passed
step35_adapter_test: passed
step35_tier_parity_test: host vs tier logits bitwise identical
                             second tier pass bitwise identical
step35_split_parity_test: prefill bitwise, decode bitwise
                          split session prefill bitwise, decode bitwise
```

## 5. CPU utilization finding

A monitored `pp512` run showed:

- The engine process used about **100% of one CPU core** during prefill.
- It had 9-10 threads, but only one was doing the hot work.
- GPU utilization was bursty: one or both GPUs alternated between busy and idle.

This means the remaining bottleneck is not just PCIe bandwidth. The single host thread is also feeding the GPUs: cache lookup, CUDA API calls, and hundreds of thousands of small kernel launches.

The next useful optimization should therefore target host launch overhead or multi-threaded dispatch, but it must preserve the exact `native_mmvq` arithmetic.

## 6. Grouped-expert path attempted and rejected

This section records the approach in detail so it is not repeated blindly.

### 6.1 Motivation

For one `pp512` run, the original loop launched roughly:

- 198,240 expert evaluations
- About 4-5 kernels per expert
- Roughly one million small kernel launches

The idea was to use the existing `native_expert_grouped` API to process all 64 token/expert pairs of a layer in a handful of launches instead of hundreds.

Relevant API:

```cpp
NativeExpertLayout native_expert_layout(
    int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
    float swiglu_limit = 0.0f, int up_type = -1);

void native_expert_grouped(
    const NativeExpertLayout& L,
    const unsigned long long* grp_ptr,
    const int32_t* grp_start,
    const int32_t* n_groups,
    const int32_t* ent_dst,
    const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries,
    const void* x_q8_1, void* scratch, float* out, void* stream,
    int64_t grid_groups = 0);
```

Semantics used:

- Group `g` has blob device address `grp_ptr[g]`.
- Its entries are `[grp_start[g], grp_start[g + 1])`.
- Entry `e` reads token `ent_tok[e]`.
- Entry `e` writes output row `ent_dst[e]`.
- `n_groups` is a device pointer to the group count.

### 6.2 First plan construction: group pairs by expert

For a layer with `T <= 8`, `K = 8`, `pairs = T * K`:

1. Read `host_ids[pairs]` from the router.
2. Build `group_of[288]`, assigning a group index on first occurrence of each expert.
3. Build `grp_ptr[g]` from `tier_blobs[i]` for the first pair using that expert.
4. Count entries per group and prefix-sum into `grp_start`.
5. Fill `ent_tok[e] = pair / K` and `ent_dst[e] = pair` in group order.
6. Pack `grp_ptr`, `grp_start`, `ent_tok`, `ent_dst`, and `n_groups` into one host buffer and upload with one `cudaMemcpyAsync`.
7. Call `native_expert_grouped` with the layer's q8_1 activations.
8. Add a custom `moe_combine` CUDA kernel:

```text
out[t][d] = sum_k weights[t*K + k] * rows[(t*K + k)*D + d]
```

This replaced the per-expert `add_scaled` calls and the CPU-side planning was cheap.

### 6.3 Clamp layers

Step35 uses a post-activation clamp only on layers 43 and 44:

```text
h = min(silu(gate), limit) * clamp(up, -limit, limit)
```

The generic `NativeExpertLayout::swiglu_limit` path clamps the gate before SiLU, which is different. Therefore the grouped path was restricted to `clamp_exp == 0`; layers 43-44 stayed on the original per-expert path.

### 6.4 First failure

Tier parity failed:

```text
host vs tier logits: DIFFERENT
max abs about 8.2e-1
rel RMS about 4.1e-2
```

The host reference used the original per-expert path; the tier path used grouped execution.

### 6.5 Debugging the plan

A temporary debug path compared grouped output rows against the original per-expert computation for layer 3.

The first diagnostic was wrong: it compared against the entry position in the sorted plan rather than the output row `ent_dst[e]`. After correcting that, the grouped rows matched the original rows to about `3.7e-6` max abs for the checked pairs.

A separate CPU check of the custom `moe_combine` showed about `1.5e-8` max abs, so the combine was not the problem.

### 6.6 Per-layer comparison

A temporary debug path computed both grouped and original outputs for every MoE layer and compared the final `moe_dev` tensors.

Examples:

| Layer | max abs | rel RMS |
|---|---:|---:|
| 3 | 1.028e-6 | 6.104e-6 |
| 5 | 6.820e-6 | 2.067e-5 |
| 12 | 2.795e-5 | 2.472e-5 |
| 17 | 9.477e-5 | 2.389e-5 |
| 25 | 2.924e-4 | 5.821e-5 |
| 37 | 2.364e-4 | 3.120e-5 |
| 38 | 3.152e-4 | 3.559e-5 |
| 41 | 6.928e-4 | 1.029e-5 |

Many layers had small differences; a few had larger ones. These differences amplified through the remaining layers and changed final logits by several percent.

### 6.7 One-entry-per-pair variant

Hypothesis: the multi-entry grouped path might use different arithmetic from the single-entry path.

The plan was changed to:

```text
ng = pairs = 64
grp_ptr[i] = tier_blobs[i]
grp_start[i] = i
grp_start[64] = 64
ent_tok[i] = i / K
ent_dst[i] = i
```

This makes every group contain exactly one pair, so each group should use the single-entry kernel path while still keeping one grouped launch per layer.

The per-layer differences were unchanged. The multi-entry grouping was therefore not the root cause.

### 6.8 Compatibility modes tested

The following `native_expert_grouped` modes were tried, including together:

```cpp
native_grouped_set_v1(true);
iq_set_old_kernels(true);
native_grouped_set_gu2(0);
```

Environment hooks were used for:

```text
BASALT_STEP35_GROUPED_V1=1
BASALT_STEP35_GROUPED_OLD=1
BASALT_STEP35_GROUPED_GU2=0
```

None produced bitwise-identical logits.

### 6.9 Conclusion

`native_expert_grouped` is not a drop-in bitwise replacement for this Step35 per-expert `native_mmvq` path for the Q3_K gate/up and Q4_K down tensors.

The difference is in the expert kernel arithmetic/reduction order, not in:

- the CPU plan construction,
- `ent_dst`/`ent_tok` mapping,
- the weighted combine,
- the multi-entry grouping,
- the clamp layers alone.

Because the goal is an exact optimization, the grouped path and its custom combine kernel were removed. No grouped/debug code remains in the tree.

If this is revisited, build a standalone per-layer bitwise parity harness first. Do not integrate it into the model until every MoE layer is bitwise identical. A custom grouped kernel that reproduces `native_mmvq`'s exact reduction order may be required.

## 7. Huge pages experiment

The machine had:

```text
transparent_hugepage/enabled = madvise
transparent_hugepage/defrag  = madvise
HugePages_Total              = 0
```

`MADV_COLLAPSE` on the expert buffer reported unavailable. With approval, THP was temporarily set to `always` / `defer+madvise`, benchmarked, and restored to `madvise` / `madvise`.

Result: 18.56 tok/s versus 18.36 tok/s, within noise. The THP experiment was removed from the code.

## 8. Current modified files

```text
src/models/step35/expert_tier.cpp
src/models/step35/expert_tier.hpp
src/models/step35/forward.cpp
src/models/step35/model.cpp
src/models/step35/model.hpp
```

No debug references remain. The test files are back to their original content.

## 9. Useful commands

Build:

```bash
cmake --build /home/fdehay/basalt/step/build \
  --target basalt basalt-bench step35_tier_parity_test step35_split_parity_test -j4
```

CPU tests:

```bash
cd /home/fdehay/basalt/step/build
ctest --output-on-failure -R 'step35_(meta|pack|adapter)_test'
```

GPU parity tests:

```bash
/home/fdehay/basalt/step/build/step35_tier_parity_test \
  /home/fdehay/models/Step-3.7-Flash-Q3_K_M.basalt
/home/fdehay/basalt/step/build/step35_split_parity_test \
  /home/fdehay/models/Step-3.7-Flash-Q3_K_M.basalt
```

Default `pp512` benchmark:

```bash
BASALT_STEP35_PROFILE=1 /home/fdehay/basalt/step/bin/basalt-bench \
  --model /home/fdehay/models/Step-3.7-Flash-Q3_K_M.basalt \
  --fixtures /home/fdehay/basalt/step/data/bench/step35 \
  --gpu 0,1 --gpu-mode split --gpu-share 2,1 \
  -p 512 --seed 1 -o json \
  --logs /tmp/basalt-profile/final-exact95 \
  > /tmp/basalt-profile/final-exact95/result.json
```

Best measured cache setting:

```bash
BASALT_STEP35_TIER_PCT=98 BASALT_STEP35_TIER_LFU=1 \
  /home/fdehay/basalt/step/bin/basalt-bench \
  --model /home/fdehay/models/Step-3.7-Flash-Q3_K_M.basalt \
  --fixtures /home/fdehay/basalt/step/data/bench/step35 \
  --gpu 0,1 --gpu-mode split --gpu-share 2,1 \
  -p 512 --seed 1 -o json
```

Decode:

```bash
BASALT_STEP35_TIER_PCT=98 BASALT_STEP35_TIER_LFU=1 \
  /home/fdehay/basalt/step/bin/basalt-bench \
  --model /home/fdehay/models/Step-3.7-Flash-Q3_K_M.basalt \
  --fixtures /home/fdehay/basalt/step/data/bench/step35 \
  --gpu 0,1 --gpu-mode split --gpu-share 2,1 \
  -t conv --seed 1 -o json
```

## 10. Suggested next steps

1. Commit the exact optimized state before new experiments.
2. Attack host launch overhead without changing arithmetic:
   - Reduce per-layer `cudaMalloc`/`cudaFree` churn with reusable scratch.
   - Consider CUDA graph capture/replay for the repeated expert sequence.
   - Consider a persistent worker pool to dispatch independent token/expert work across CPU cores.
3. If retrying grouped experts, require bitwise per-layer parity before integration.
4. Validate `pp16384`, all decode fixtures, and longer contexts before deploying to `step35`.
