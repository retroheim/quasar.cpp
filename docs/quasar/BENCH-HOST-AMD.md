# Host-side overhead on the AMD host (RX 9070 XT, Vulkan)

Where quasar spends CPU time while serving Ternary Bonsai 2, what the GPU waits on, and which
architectural changes would pay. Measured 2026-11-03 on `feat/bench-host` (main @ee4f07324).

The machine was shared: load average 20-55 from other jobs during every run. Server numbers are
therefore noisy (±5-10% between identical runs); every comparison below is an interleaved A/B with
at least two rounds, and only differences larger than that noise are called real.

## Method

- **Instrumentation** (kept, env-gated, off by default):
  - `LLAMA_HOST_TIMING=N`: every N `decode()` calls, per context: time in graph reuse check / build,
    alloc, `set_inputs`, compute launch (Vulkan records and submits inside it), the rest of
    `decode()`, the device wait inside `synchronize()`, the host gap from a sync to the next
    `decode()`, graph-reuse miss reasons and the ubatch size histogram. Printed to stderr, so it
    also works under `llama-bench`.
  - `GGML_VK_HOST_PROFILE=1` (from the replay work) now also prints to stderr.
- **GPU utilization**: `/sys/class/drm/card1/device/gpu_busy_percent` sampled every 50 ms during
  each load run.
- **perf**: `perf record -g -F 999` on the server process during a concurrency-1 run.
- **Workloads**: `llama-bench -fa 1 -n 256` on the 27B PTQ1_0 and 9B MTP GGUFs; `llama-server` with
  the 9B MTP GGUF (`-np 4 --kv-unified -c 32768 --reasoning off`), plain and with
  `--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-max-slots 2`, under
  `scripts/quasar-codegen-bench.py` (4.3k-token repo-context prompts, 384-token answers) at
  concurrency 1 and 4.

## Per-token breakdown

### `llama-bench`, decode only

| Model | Wall / token | GPU span | Host record + submit | Host not overlapped | Graph reuse |
|---|---:|---:|---:|---:|---:|
| 27B PTQ1_0 | 19.5 ms (51.3 t/s) | 18.2 ms | 5.8 ms (overlapped) | ~1.3 ms (6.5%) | 126/128, 2 misses at start (hybrid memory input) |
| 9B PQ2_0-MTP | 8.9 ms (111.9 t/s) | 8.1 ms | 2.4 ms (overlapped) | ~0.8 ms (9%) | 126/128 |

`decode()` returns after recording and submitting; the wait happens in the following
`synchronize()`. Recording runs ahead of the GPU, so it is hidden.

### `llama-server`, 9B, codegen load

| Config | Decode / request | Aggregate | TTFT | GPU busy |
|---|---:|---:|---:|---:|
| plain, 1 request | 103-108 tok/s | 78-82 tok/s | ~1.01 s | 86-90% |
| plain, 4 requests | 48-53 | 131-140 | 1.7-2.0 s | 78-83% |
| MTP + n-gram, 1 request | 156-162 | 100-105 | ~1.20 s | 82-85% |
| MTP + n-gram, 4 requests | 43-49 | 122-128 | 1.5-2.6 s | 82-84% |

Steady-state decode step on the main context (from `LLAMA_HOST_TIMING`, 4-token ubatches):

| Part | Plain c4 | MTP + n-gram c4 |
|---|---:|---:|
| graph reuse check | 0.01-0.03 ms | 0.02 ms |
| alloc (only on a reuse miss) | 0.04 ms avg | 0.06-0.09 ms avg |
| `set_inputs` (KQ mask over the 32k unified KV, positions, ids) | 0.17-0.65 ms | 0.20-0.39 ms |
| compute launch (record + submit, overlapped with GPU) | 2.7-10 ms | 3.5-4.7 ms |
| `synchronize()` calls per decode | 21 (6 at c1); only the first waits | 27 |
| host gap from sync to next `decode()` | 0.05-0.33 ms | 0.05-0.07 ms |
| MTP draft context, per draft decode | — | 0.75-0.95 ms host, of which `set_inputs` 0.18-0.29 ms |

Steady-state decode in the server is only ~0.6 ms/token (~6%) slower than in `llama-bench`. Much
of the 10-17% "idle" GPU time at concurrency 1 is between requests: the client round trip, then
tokenizing and prompt-cache matching the next 4.3k-token prompt.

## Host hotspots (perf, MTP + n-gram, concurrency 1)

Self time, share of on-CPU samples of the server process:

| Symbol | Share | Notes |
|---|---:|---|
| `ggml_vk_wait_for_fence` | 37.6% | busy-spin (`_mm_pause`) while the GPU runs; not on the critical path, but it burns a core |
| `__memmove_avx_unaligned_erms` | 6.8% | input/state copies: MTP sub-batches (`set_token_state`), `process_ubatch` inputs, slot iteration |
| Vulkan graph compute, `ggml_vk_can_fuse`, `ggml_can_fuse_subgraph*`, `ggml_vk_graph_optimize` | ~7.5% combined | fusion matching and graph optimization re-run on every decode, even when the llama graph was reused |
| `common_sampler_sample` | 1.9% | sampling over the 248k vocabulary |
| `__memset_avx2_unaligned_erms` | 1.9% | input clearing in `process_ubatch` |
| `dequantize_row_pq2_0` | 1.5% | CPU token-embedding lookup (`tok_embd` stays in host memory) |
| `set_input_kq_mask_impl` | 0.9% | host KQ mask build |

No single host function dominates; the host work is spread thin and mostly overlapped.

## Experiments that did not help

| Change | Result | Why |
|---|---|---|
| `LLAMA_SYNC_TRIM=1` (skip a `synchronize()` with nothing queued) | no gain; medians within noise, if anything slightly lower | on Vulkan a sync with nothing pending already returns without submitting or waiting |
| `GGML_VK_GRAPH_REPLAY=1` in the server | ±1%, identical text at temp 0 | recording is ahead of the GPU; removing it does not shorten the critical path |
| `LLAMA_MTP_CHAIN=1` (all draft steps in one decode) | crashes on Vulkan (see below); refuses to run with more than one slot | — |

**MTP chain mode** was broken for every backend after upstream's `llama_batch_ext` refactor: its
graph asserted on `ubatch.embd`, but hidden rows now arrive in `ubatch.embd_state` (the input
setter already reads `embd_state`). Fixed on this branch. With that fixed, the chain graph hits a
Vulkan `CPY` type it does not support (`ggml-vulkan.cpp:6413`), so on the AMD host it stays unusable;
it may work on CUDA. It is also limited to one sequence, so a multi-slot server never uses it.

## Ranked architectural fixes

| # | Fix | Evidence | Estimated gain |
|---|---|---|---|
| 1 | **Batched multi-sequence MTP drafting**: one draft decode for every drafting slot (chain mode generalized to N sequences), and draft-max-slots chosen from measured acceptance | at 4 requests MTP + n-gram gives 122-128 agg vs 131-140 plain; chain mode is single-sequence only | recover the 6-10% loss at c2-c4, then +10-15% over plain |
| 2 | **Fold the MTP catch-up into the main prefill**: compute the MTP head as an extra output of the main pass instead of a second pass over the whole prompt, which also removes the host copy of hidden rows | TTFT +170-200 ms (+17%) with MTP; MTP windows show 4-25k catch-up tokens with `set_inputs` 0.7-2.4 ms per decode | −10-15% TTFT on long prompts |
| 3 | **Graph cache keyed by shape** (small LRU instead of one previous graph) | 10-20% of decodes miss reuse under mixed prefill/decode load (`no-prev`, `params`); each miss costs 1.3-2.4 ms build + alloc | 2-3% in mixed agent workloads, more with frequent new prompts |
| 4 | **Build the KQ mask and position inputs on the GPU** (or incrementally) | `set_inputs` 0.17-0.65 ms per decode at 32k unified KV and 4 slots, growing with n_kv × n_tokens | 3-6% at c4 today; ~4× more at 128k context |
| 5 | **Cache Vulkan fusion / graph-optimize decisions with a reused graph** | ~7.5% of server CPU in `can_fuse` / `graph_optimize` per decode | CPU only (overlapped); matters under CPU contention |
| 6 | **Spin-then-block fence wait** when CPU-side compute is active | `ggml_vk_wait_for_fence` spins a full core | frees ~1 core; important on the multi-GPU host, where the AVX2 expert miss path wants all 16 |
| 7 | **Overlap next-request preparation** (tokenize + prompt-cache match while a slot decodes) | part of the 10-17% GPU idle at concurrency 1 is between requests | single-digit % at low concurrency |

## Implemented here

- `LLAMA_HOST_TIMING` instrumentation (env-gated, off by default) and stderr output for
  `GGML_VK_HOST_PROFILE`.
- MTP chain assert fix (`ubatch.embd` → `ubatch.embd_state`).

## Follow-up (fix/w2-serving, 2026-11-03)

- **Fix 1 was a configuration problem, not missing batching.** MTP drafting already decodes every
  drafting slot in one batch per step. The 4-request loss came from `--spec-draft-max-slots 2`:
  with drafting on all 4 slots, MTP+ngram gives 160-188 aggregate tok/s and 129-131 tok/s decode
  per request vs 148-150 / 56-64 plain (table in LOCAL-SERVING.md). `quasar-serve-bonsai.sh` now
  sets max-slots to the slot count. A batched multi-slot catch-up (hold every slot's MTP catch-up
  rows across steps, decode them together) was implemented and measured: no gain with the gate on,
  ~8% slower per-request decode at 4 slots with drafting on, so it was dropped.
- **Fix 6 done: spin-then-block fence wait** (`GGML_VK_FENCE_SPIN_US`, default 200 µs; 0 blocks at
  once, -1 is the old spin). tg128 unchanged within noise; llama-bench host CPU 2.7-4.1 → 1.8-1.9 s
  (9B) and 7.5-14.2 → 3.5-7.4 s (27B).
- **Fix 2 (MTP TTFT) not solved.** MTP still adds ~250 ms TTFT at 1 request (1.58-1.67 s vs
  1.36 s). It is not the draft context's ubatch round trips (`-ub 2048`: no change) and not the MTP
  head's compute (`LLAMA_MTP_KV_ONLY=1`, which skips attention/FFN/head in the catch-up and is
  text-identical: −10 to −75 ms only). Needs a `LLAMA_HOST_TIMING` trace of one cold request to
  attribute the rest (candidates: unmasked nextn copy + `verify_h` copy of every prompt row,
  checkpoint/prompt-cache save of the draft context, the target's last layer not narrowing to the
  output rows when nextn embeddings are on).
- **Fixes 3-5 not done.** Graph cache by shape (2-3%) and GPU-built KQ mask (3-6% at c4) sit in
  `llama-context.cpp` / `llama-graph.cpp`, the most conflict-prone upstream files, for single-digit
  gains; the Vulkan fusion-decision cache is CPU-only and overlaps the ggml-vulkan fusion code
  another branch is changing.

Raw logs, perf data and per-request JSON: `$HOME/models/bonsai-2/work/host/` on the AMD host.
