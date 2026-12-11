# MoE offload on the AMD host: first real-model measurements

Date: 2026-11-03. Branch `feat/bench-moe` from `main` @ `ee4f07324`.

## Setup

| | |
|---|---|
| Machine | the AMD host: RX 9070 XT 16 GB (Vulkan, RADV), a 16-core AVX2 desktop CPU (AVX2), 78 GB DDR4 shared with other workloads (11–20 GB free during runs, swap in use) |
| Model | Qwen3-30B-A3B-Instruct-2507, unsloth `IQ4_XS` (16.38 GB; 128 experts, 8 active). Bigger than VRAM; IQ4_XS experts take the iqk AVX2 tile path for prefill |
| Tool | `llama-batched-bench -c 8192 -b 2048 -ub 512 -fa on -npp 512,4096 -ntg 128 -npl 1`, wrapped by `scripts/quasar-bench-moe.sh` (median of 2 reps unless noted, GPU lock held) |
| Note | `llama-bench` has no `--moe-cache-mib` / residency flags, hence batched-bench. tg is the median of the tg phases after the 512- and 4096-token prompts, so it includes some cache warm-up. |

## Results

| Config | pp512 t/s | pp4096 t/s | tg t/s | Peak RSS |
|---|---:|---:|---:|---:|
| a. `-ngl 99 -ot exps=CPU` (experts on CPU) | 214.5 | 250.9 | 18.2 | 15.7 GB |
| a. same, `GGML_CPU_IQK=0` | 230.3 | 239.8 | 17.1 | 15.6 GB |
| b. + `--moe-cache-mib 4096` (upstream cache, Vulkan) | 282.4 | 337.5 | 22.9 | 15.7 GB |
| **b. + `--moe-cache-mib 8192`** | **338.9** | **565.4** | **40.4** | 15.7 GB |
| b. + `--moe-cache-mib 10240` | 259.9 | 549.6 | 36.7 | 14.6 GB |
| b. + `--moe-cache-mib 12288` | 270.3 | 420.8 | 18.3 | 15.7 GB |
| c. `--expert-ram-mib 8000` (residency) | 197.0 | 269.7 | 17.4 | 15.5 GB |
| c. `--expert-ram-mib 4000` + Optane-style blob on NVMe | 236.9 | 250.1 | 17.1 | 15.7 GB |
| c. `--expert-ram-mib 1024` (wave) ¹ | 217.9 | 235.3 | 16.9 | 15.7 GB |
| c. route=cpu / zero-copy / prefetch | 230 / 200 / 217 | 229 / 233 / 252 | 16.8 / 16.9 / 16.5 | 15.7 GB |
| c. `--expert-ram-mib 8000` + `--moe-cache-mib 4096` | 314.0 | 351.0 | 22.3 | 15.7 GB |
| d. CPU only `-ngl 0` | 170.0 | 201.1 | 8.1 | 16.5 GB |
| d. CPU only, `GGML_CPU_IQK=0` | 136.6 | 192.9 | 5.1 ² | 16.5 GB |
| e. CPU only + `--expert-ram-mib 8000` ¹ | 37.3 | 50.3 | **0.86** | **25.2 GB** |

¹ one rep. ² ran under the tightest memory of the session (7 GB free); part of the gap may be page-cache pressure.

Thread scaling (pp512, tg; one rep): base `-t 8/16` → tg 13.1 / 12.6; moe-cache 8192 `-t 8/16/24/32` → tg 25.2 / 23.5 / 25.3 / 31.3. No consistent scaling: see finding 3.

Correctness: KLD of `--moe-cache-mib 8192` against the `-ot exps=CPU` baseline over 12 chunks: mean KLD ≈ 0, max 5.4e-5, same top token 100%.

## Offload statistics (`llama-completion`, moe-cache 8192, 20-token prompt + 256 generated)

```
llama_moe_offload: moe_cache: selections = 101113, device hits = 96710 (95.65%), cpu experts = 0, uploaded = 10525.92 MiB
llama_moe_cache: ubatch <= 8: hits = 96213, misses = 2424, hit rate = 97.54%, uploaded = 5794.88 MiB
llama_moe_cache: ubatch  > 8: hits = 497,   misses = 1979, hit rate = 20.07%, uploaded = 4731.05 MiB
eval: 35.7 tok/s
```

Decode has strong temporal locality (97.5% hits with an 8 GB cache for a 15 GB expert set), matching
upstream PR #27861's trace. Prefill does not: 20% hits, and it uploads 4.7 GB to process a 20-token prompt.

## Profiles (`perf record -g`, decode: `-npp 64 -ntg 192`)

| Config | Top samples |
|---|---|
| `-ot exps=CPU` | 82% `gomp_team_barrier_wait_end`, 12% `gomp_barrier_wait_end`, 4.5% `ggml_vec_dot_iq4_xs_q8_K` |
| `--moe-cache-mib 8192` | 32% `ggml_vk_wait_for_fence`, 15% `__memmove_avx_unaligned_erms` |

With a short prompt the moe-cache run decoded at 19.2 tok/s, against 40.4 after a 4096-token prompt had warmed the cache.

## Findings, ranked

### 1. Expert residency does not engage on Vulkan at all
Every residency run (`c.*`) logged `expert residency: no layer could be bound (device without
pointer-table support?)` and measured at the baseline. Binding is per layer device, and Vulkan has no
`MUL_MAT_ID` pointer-table support, so the whole layer is skipped, including the host tiers (T1/T2/T3)
and the CPU miss path, which only need the CPU backend. With `--moe-cache-mib` also set, the upstream
cache takes over (22.3 tok/s, same as b-4096).

Fix, in order: (a) when a layer's GPU cannot read tables, bind that layer's experts on the CPU device so
the host tiers still apply (a small change to the binding loop in `llama-expert-runtime.cpp`; tried and
reverted here because of finding 2); (b) Vulkan pointer-table support for `MUL_MAT_ID` (roadmap: Vulkan T0).
Gain: makes the tiers usable on the AMD host at all; (b) is the prerequisite for anything beating row b.

### 2. Host tiers duplicate the mmap'd model and bypass the page cache
CPU-only residency with an 8 GB T1 decoded at **0.86 tok/s** (baseline 8.1) with **25 GB** peak RSS,
pushing the machine into swap. T1 copies experts that the mmap'd model already holds in the page
cache, and in stream mode misses are re-read from NVMe with `O_DIRECT`, which bypasses the same page
cache. On a RAM-limited box the tiers fight the OS for the same memory.

Fix: when the model is mmap'd, let T1 reference the mapped pages instead of copying (pin/`mlock` the hot
ones, `madvise` the cold ones), and read T3 through the page cache when the pages are resident (`mincore`)
instead of `O_DIRECT`. Count mmap residency in the RAM budget. Gain: removes a 10× regression and the
double memory; turns T1 into a cheap policy layer over the page cache.

### 3. The CPU expert path is barrier-bound, not compute-bound
94% of CPU samples in the experts-on-CPU decode are OpenMP barrier waits, against 4.5% in the IQ4_XS dot
product, and decode does not scale with threads (8 → 16 threads: 13.1 → 12.6 tok/s). At decode each
expert matmul is tiny, and every op ends in a full-team barrier; 16 threads spin while one op's
work is a few microseconds.

Fix: one fused CPU MoE op per layer (gate/up/act/down for all selected experts, one barrier instead of
many; ik_llama's fused MoE and gamozolabs' kernel do this), a smaller decode thread team for expert
ops, and a passive barrier while the GPU part of the graph runs. Gain: estimated 1.5–2× on CPU-side
decode, which is what the residency miss path runs on.

### 4. The upload path copies and blocks
In the moe-cache decode profile, 15% of samples are `memmove` (expert bytes copied from mmap pages into a
staging buffer before DMA) and 32% are fence waits (the host blocks on each upload). Prefill makes it worse:
20% hit rate, 4.7 GB uploaded for a 20-token prompt.

Fix: register/pin the expert source memory so uploads DMA directly (no staging copy), keep uploads on a
separate queue overlapped with compute instead of fencing, and at prefill route busy experts through one
batched upload (or wave them) rather than churning the decode cache. Gain: closes most of the 19 → 40 tok/s
cold/warm gap and cuts prefill upload traffic.

### 5. VRAM budget cliff with no feedback
The moe-cache sweet spot is 8 GB (40.4 tok/s). At 10 GB it drops to 36.7, and at 12 GB to **18.3**, below
half, without any warning: the 16 GB card is shared with the desktop and the Vulkan driver silently
places the excess in host-visible memory.

Fix: size the cache from measured free device memory with headroom (the shared budget arbiter from the
design, P6), and warn when an allocation lands outside device-local memory. Gain: avoids a silent 2× loss.

### Also noted
- **Cold start:** decode with a cold cache is half the warm speed. Persisting expert heat across runs
  (neurall's `moe-state.ini`, buun's heatmap) or prewarming from the prompt would close it.
- **iqk tiles:** for IQ4_XS on CPU only, prefill pp512 170 vs 137 (+24%) and decode 8.1 vs 5.1 tok/s. With
  experts on CPU behind Vulkan the difference is within noise, because finding 3 dominates.
- **Benchmark tooling:** `llama-bench` should accept `--moe-cache-mib` and the residency flags so these
  sweeps don't need batched-bench, and batched-bench should print the offload stats at teardown.

## W2 offload fixes (branch `fix/w2-offload`)

Same machine and model, `scripts/quasar-bench-moe.sh` (batched-bench, median of 2, `-c 8192 -ntg 128`).
The bar is the best upstream configuration, `-ngl 99 -ot exps=CPU --moe-cache-mib 8192`.

| Config | pp512 | pp4096 | tg128 | before |
|---|---:|---:|---:|---|
| bar (upstream, moe-cache 8192) | 339 | 565 | 40.4 | |
| **moe-cache 8192, pinned load (new default)** | **720** | **1163** | **43.0** | 339 / 565 / 40.4 |
| **`--expert-ram-mib 8000 --moe-cache-mib 8192`, pinned load** | **753** | **1225** | **47.6** | 16.5–17.4 tok/s |
| `-ot exps=CPU` (no moe cache), pinned load | 509 | 542 | 18.7 | 237 / 275 / 20.6 |
| moe-cache 8192, mmap (`LLAMA_LOAD_PINNED=0`), staging, batch limit 16 | 340–385 | 623–632 | 41.8–45.0 | |
| moe-cache 8192, `LLAMA_MOE_CACHE_MAX_BATCH=32` | 389 | 640 | 42.7 | |
| moe-cache 12288 (now clamped to free VRAM) | 363 | 696 | 42.9 | 18.3 tok/s cliff |
| `--expert-ram-mib 8000 --moe-cache-mib 8192` (Vulkan) | 380–400 | 622–627 | 42.9–44.8 | 16.5–17.4 tok/s |
| `-ngl 0` plain mmap | 236 | | 13.7 | |
| `-ngl 0 --expert-ram-mib 8000` | 131 | | 9.7 | 0.86 tok/s, +8 GB RSS |

KLD of the moe-cache and the residency-fallback configurations against `-ot exps=CPU` (10 chunks of 512):
0.000000, same top token 100%.

What changed:
- **Pinned load (largest gain).** With `load_mode` auto, a model whose weights partly stay on the host behind a
  GPU (partial offload, tensor overrides, `--expert-ram-mib`) is read into the GPU backend's pinned host buffers
  instead of being mmap'd when it fits in the available RAM with headroom (max(4 GiB, RAM/8)). Large-batch
  offload and the moe cache then upload by DMA: prefill doubles. Costs: loading reads the file (23 s for the
  15.6 GB model from a warm page cache, vs instant mmap) and the pinned pages can't be reclaimed (they don't
  show in RSS). `LLAMA_LOAD_PINNED=0/1` or an explicit `--load-mode` overrides the choice.
- **Upload path (finding 4).** `ggml_backend_vk_set_tensor_async` from pageable memory memcpys into the sync
  staging buffer and waits on a fence for every call. The moe cache now registers the host experts with
  the backend (`ggml_backend_register_host_buffer`, newly exposed by Vulkan through
  `VK_EXT_external_memory_host`; CUDA through `GGML_CUDA_REGISTER_HOST`) so uploads are direct copies. On
  AMD the Vulkan backend refuses host import (amdgpu re-faults imported pages on every submission), so when
  nothing could be pinned the cache allocates a pinned staging buffer from the device's host buffer type and
  gathers each layer's misses into it: one host memcpy, then async copies with no per-call fence
  (`LLAMA_MOE_CACHE_STAGE_MIB`, default 512). `LLAMA_MOE_PIN_HOST=0` disables pinning.
- **Prefill batches.** The cache only serves batches of up to 16 tokens (was 32, `LLAMA_MOE_CACHE_MAX_BATCH`);
  larger batches run the experts on the CPU instead of churning the cache. Short prompts prefill 41% faster
  (pp24 77 vs 55 tok/s); decode right after them is 5% slower because the prompt no longer warms the cache.
- **Budget (finding 5, F3, F12).** The moe-cache budget is capped at the device's free memory minus 1536 MiB
  (`LLAMA_MOE_CACHE_HEADROOM_MIB`), with a warning, e.g. "MoE cache budget 8192 MiB exceeds the free memory
  (9546 MiB free, 1536 kept), using 8010 MiB". `--moe-cache-mib` is a total over the devices that hold MoE
  layers; `--expert-vram-mib` is per device. An MTP context gets no T0 of its own and draft models get no
  host tiers. The residency's buffers appear in the memory breakdown.
- **Residency on Vulkan (finding 1, partial).** When no device can read expert pointer tables the residency
  runtime is dropped and its VRAM budget goes to the moe cache instead, so `--expert-*` flags are never slower
  than the moe cache alone. Pointer-table kernels for Vulkan are still missing.
- **Host tiers (finding 2).** T1 references the model's own expert bytes (mmap'd or in RAM) instead of
  copying them: no extra RSS, and eviction of an mmap'd entry is `MADV_DONTNEED`, which leaves the page cache
  to the kernel. CPU-only decode with residency goes from 0.86 to 9.7 tok/s; it is still below the plain
  mmap path (13.7), the remaining gap is the residency routing on the CPU.
- **Options (F9).** The `LLAMA_EXPERT_*` variables are now context options:
  `llama_context_params::expert_opts` / `--expert-opt key=value[,...]` with the keys `route, prefill_route,
  prefill_min_tokens, prefill_slots, skip_weight, upload_mib, upload_per_layer, heat_decay, score_gain, offload_min_tokens,
  prefetch, prefetch_alpha, prefetch_tau, prefetch_depth, prefetch_temporal_depth, prefetch_decay,
  prefetch_max, prefetch_inflight`. The variables remain as deprecated fallbacks, and the `--moe-stream-*` and
  `--prefetch-experts` flags set options instead of the environment.

Not changed: the CUDA sorted fallback for table nodes still synchronizes, because it needs the per-expert token
counts on the host anyway; the table readback rides the same synchronize.

## W3: slot-remap residency on Vulkan (branch `fix/w3-vk-residency`)

Finding 1 above (residency never binds on Vulkan) is fixed without pointer tables. The routed experts of a layer are read
by two plain `MUL_MAT_ID`s whose ids are remapped on the device, so a decode token needs no host synchronization:

```
router ids ──get_rows(remap_t0)───▶ T0 slot or -1 ─▶ MUL_MAT_ID(T0 slot array)        ─┐
           └─get_rows(remap_host)─▶ expert or -1   ─▶ MUL_MAT_ID(model's pinned experts) ─┴─ add
```

- **T0 slot array.** The T0 pool is one device buffer; every part of an expert (up/gate/down) is a view of it with one
  expert per slot (slot stride and part offsets are multiples of the block size of each type). `remap_t0[e]` is the slot of
  expert `e`, or -1.
- **Zero-copy branch.** The model's own expert tensors sit in pinned Vulkan host memory (the pinned load). A new Vulkan proc
  address `ggml_backend_alias_pinned_host` exposes that range as a device tensor, so the shader reads the experts T0 does
  not hold over PCIe, without an upload. `remap_host[e]` is `e` for those experts, -1 for the ones T0 holds.
- **Skipped slots.** An id of -1 selects no expert and its output row is zero (the upstream convention, already in the
  CPU and the Vulkan `MUL_MAT_ID`). The vector shaders (all 21) now leave before reading any weight for a skipped slot;
  before, they read expert 0 and zeroed the result afterwards, which cost PCIe bandwidth in the zero-copy branch (decode
  36.6 → 55.8 tok/s at 4 GiB T0). For every (slot, token) exactly one branch computes, so the sum is exact.
- **Promotion** is the existing runtime machinery: ids are read back asynchronously, heat decides which experts move into T0
  between batches (upload backend with its own stream), the remap tensors are rewritten with every backend idle.
- **Pools.** One slot array is one buffer binding (at most 4 GiB on Vulkan), so a bigger T0 budget is split over several
  pools; layers are spread over them (`il % n_pools`), each pool has its own slots, uploads and id buffers.
- **Large graphs** (more than `LLAMA_EXPERT_REMAP_MAX_TOKENS`, default 16) use the model tensors like without residency; the
  scheduler uploads the used experts, and the ones that sit in T0 are copied device to device instead (`copy_experts`).
  Running the zero-copy branch for prefill-size graphs was measured at 313/413 t/s (pp512/pp2048), well below the offload.
- **Eligibility.** Resident mode only (`--expert-ram-mib` at least the expert size, no stream mode), and the expert tensors
  must be in pinned host memory (the default load when the model fits in RAM, not `-lm mmap`). Otherwise the runtime stays
  out and the upstream MoE cache serves the layers as before (with a warning that says why). `LLAMA_EXPERT_REMAP=0` turns the
  flavor off.

Qwen3-30B-A3B IQ4_XS on the 9070 XT, `-ngl 99 -ot exps=CPU`, pinned load, median of 3 (llama-batched-bench, same harness as
above; the GPU was shared with the desktop, about 3 GiB in use):

| config | T0 / cache | pp512 | pp4096 | tg128 |
|---|---:|---:|---:|---:|
| no cache (`-ot exps=CPU`) | none | 515 | 544 | 21.8 |
| upstream MoE cache (the previous best) | 8 GiB | 758 | 1,234 | 48.3 |
| upstream MoE cache | 4 GiB | 704 | 763 | 36.5 |
| **slot-remap residency** | 2 GiB | 516 | 614 | 36.9 |
| **slot-remap residency** | 3 GiB | 515 | 663 | 47.7 |
| **slot-remap residency** | 4 GiB | 516 | 728 | **56.8** |
| **slot-remap residency** | 6 GiB (2 pools) | 515 | 878 | **70.4** |
| **slot-remap residency** | 8 GiB (3 pools) | 508 | 1,140 | **74.3** |
| **slot-remap residency** | 10 GiB (3 pools) | 513 | 1,508 | **79.1** |

- **Decode:** at the same 4 GiB the remap flavor is 1.56x the upstream cache, and at 8 GiB it is 1.54x the previous best
  (74.3 vs 48.3 tok/s). In the KLD run below (batches of 8 tokens only) the T0 hit rate is 95% at 8 GiB.
- **Prefill:** pp4096 is within 5% of the upstream cache at the same budget and 22% above the previous best at 10 GiB.
  pp512 is the plain offload (515): the harness runs it as the first batch, when T0 is still empty. The upstream cache
  looks faster there only because the harness's 16-token warm-up batch fills it with arbitrary experts, which then serve the
  large batch from VRAM. In steady state (T0 filled by decode heat) the pp4096 column is the comparable one.
- **Correctness:** against the same model with every expert computed on the GPU through the upstream cache, mean KLD
  0.000000, max 5.4e-5, same top token 100% (8 chunks of 512 tokens, `-b 8` so that every ubatch takes the remap path;
  T0 of 8 GiB with a 95% hit rate and T0 of 8 MiB with a 0.7% hit rate both give this). Against the experts-on-CPU run the mean
  KLD is 0.0021 (98.0% same top token): that is the Vulkan kernels against the CPU kernels, the same number the upstream
  cache has.
- **Tests:** `test-backend-ops -b Vulkan0 -o MUL_MAT_ID` 1395 OK (170 with skipped ids, which run the new early exit),
  `test-llama-archs -r` 44/44, `test-expert-*`, `test-mul-mat-id-table` 118/118, `test-arg-parser`; `build-cuda` compiles.

Not done: stream mode (model larger than T1) on Vulkan still uses the upstream cache, because the CPU branch needs the
pointer-table CPU matmul and the zero-copy branch needs every expert in pinned memory. A zero-copy `mul_mm_id` for prefill
sizes would need a shader that reads the host range with better access patterns than the tile loaders do.

## Resident mode: prompt-size graphs read the model tensors (CUDA pointer tables, 2026-11-21)

In resident mode (T1 holds every expert) a prompt-size graph used to read its T0 misses zero-copy from inside the
MMQ kernels, about 1 GB/s on the A4000. Graphs of at least `offload_min_tokens` tokens (`--expert-opt
offload_min_tokens=N`, `LLAMA_EXPERT_OFFLOAD_MIN_TOKENS`, default 32 = the CUDA op-offload batch size, 0 = off) now
take the model tensors instead, like the slot-remap flavor already did on Vulkan: the scheduler offloads the matmul,
uploads only the experts the batch uses, and takes the ones in T0 from the pool on the device (`copy_experts`, logged
as "offloaded graphs: ... MiB of experts copied from T0"). Decode graphs keep the pointer tables. Stream mode is
unchanged (T1 is not a complete copy there).

Qwen3-30B-A3B IQ4_XS, `-cmoe`, `--expert-ram-mib 20000 --expert-vram-mib 6000`, RTX A4000:

| | before | after |
|---|---|---|
| 603-token prompt (llama-completion) | 77 t/s | 128.5 t/s (same as plain `-cmoe` offload) |
| perplexity, 4 x 512 tokens per pass | 17.8 s/pass | 13.0 s/pass |
| KLD against pre-sync main | 2.217e-3 | 2.217e-3 (same text in greedy generation) |

Over 12 perplexity chunks 5.3 GiB of experts came from T0 on the device instead of crossing PCIe.
