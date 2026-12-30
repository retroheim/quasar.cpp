# Block KV cache streaming

**Experimental.** Bounds KV cache VRAM at long context by keeping only a
resident subset of pages on the GPU, in one shared CUDA arena, and streaming
the rest to/from host RAM on demand.

## Enabling it

```bash
llama-server -m model.gguf --kv-stream-arena-mib 8192 ...
```

`--kv-stream-arena-mib N` (alias `--kv-stream-stage-mib`) sets the total
size, in MiB, of one physical CUDA allocation shared between resident/ring KV
pages and the active phase's compute workspace. `0` (the default) disables
streaming entirely and falls back to ordinary KV cache allocation.

When a nonzero arena is set, `llama.cpp`'s normal `-fit`/auto-memory-fit pass
is skipped (`common_params_should_fit_device_memory()`) - you are responsible
for the arena being small enough to fit alongside the model weights and
compute buffers, and large enough to hold your working set. See
[Sizing the arena](#sizing-the-arena) below.

## Operational limitations

Read this before enabling the arena on a server. Two features a running
deployment normally has are unavailable while streaming, because the host
cache is authoritative and the GPU holds only a mirror of it:

| Feature | Behaviour with an arena | Why |
|---|---|---|
| **Context shift** (`--context-shift`) | Disabled at startup. `get_can_shift()` reports false, so `common_init_from_params` turns it off with `KV cache shifting is not supported for this context, disabling KV cache shifting`. Generation stops at the context limit instead of sliding the window. | K-shift rewrites K in place on the GPU; `seq_add` refuses. |
| **Shared / copied sequences** (`seq_cp`) | Unavailable. | `seq_cp` aliases one slot into a second sequence, which the resident mirror's per-page bookkeeping does not model. Streaming already requires `-np 1`, so this mainly rules out shared-prompt and multi-slot features. |

Prompt caching and `llama_state_*` save/restore do work with an arena: the
streamed KV buffer is a full-size pinned host buffer that holds every cell,
so the flat cell-order read and write are valid, and a restore resets the GPU
resident mirror. Checked on a GB10 with q8_0/turbo3 and turbo3/turbo3: a
6.8K-token prompt restored from the server prompt cache after a different
request processed 4 tokens instead of 6,792, with identical greedy output.

`seq_rm` **is** supported - it only edits cell bookkeeping - so ordinary
request turnover, slot reuse and speculative-draft rollback all work
normally.

## Requirements

Streaming only activates when **all** of the following hold; otherwise it is
silently disabled (arena size ignored, ordinary allocation used) or, for a
non-zero arena that can't be honored, context creation fails with a specific
error naming which requirement was not met:

- Flash Attention enabled (`-fa on`)
- GPU KV offload enabled (default; not `--no-kv-offload`)
- Exactly one sequence (`--parallel 1` / `-np 1`) - see
  [Why single-sequence only](#why-single-sequence-only)
- The target context, not an MTP/draft context (speculative decoding's draft
  context never receives the arena - it always uses ordinary allocation, see
  `common/speculative.cpp`)
- A standard, uniform-per-layer-geometry KV cache - see
  [Supported architectures](#supported-architectures)
- Not combined with `--swa-full` - see
  [Supported architectures](#supported-architectures)

## Supported architectures

| Shape | Support |
|---|---|
| Plain dense/MoE models (one `llama_kv_cache`) | Yes |
| `llama_memory_hybrid` (recurrent + attention layers) | Yes, on the attention sub-cache |
| iSWA (dual full + sliding-window cache - Gemma-family, and this fork's own `laguna` arch) | Yes, on the full-attention (`kv_base`) sub-cache. The sliding-window sub-cache stays always-resident (it's small by construction) and does not stream, **unless** `--swa-full` is also set, in which case both sub-caches would need to stream at once - currently rejected outright (see below), not silently broken |
| MLA (DeepSeek-V2/V3-style) | Not excluded by architecture, but never empirically validated against a real model - treat as unverified, not safe |
| DSA (GLM-DSA / DeepSeek-V3.2), DSV4 (DeepSeek-V4), MSA (MiniMax-M3) | Excluded. DSV4 was attempted and found to have a real correctness bug (streaming vs non-streaming KL-divergence diverges significantly) whose root cause is still unidentified; DSA and MSA were never attempted given that finding |

`--swa-full` makes the sliding-window sub-cache full-context-length too, so
it would need its own concurrent streaming runtime sharing the same arena -
the arena only supports one lease today. This combination is explicitly
rejected at startup with a clear error rather than allowed to fail deep
inside cache construction.

## Attention dispatch: direct vs F16 fallback

Streamed CUDA attention selects a kernel for each K/V pair.

- The default build reads F16/F16 and Q8_0/Q8_0 directly from resident and streamed pages. These pairs use no F16 conversion workspace.
- Custom builds need the corresponding pair in `GGML_CUDA_FA_QUANTS`. Set `-DGGML_CUDA_FA_QUANTS=all` to build the full set of supported direct combinations, including compatible TurboQuant pairs.
- Other supported pairs use a page-sized F16 conversion buffer. The startup warning identifies the pair. PQ2_0M uses this path.

The default direct path keeps partial sums for single-query F16 decode. During verification, a fully streamed F16 layer can use ordinary Flash Attention when it fits in one contiguous span. Different reduction orders can change close token decisions.

Streamed Q8_0/Q8_0 rounds the active length to 256-token pages. For example, 1,267 occupied slots need five pages. Resident GPU attention normally rounds to 1,024 tokens, which would use eight pages here.

Streamed contexts use a dense attention mask in physical cache order. After a rollback or cell removal, a compact row list can skip holes that the partial attention kernels still read.

F16/F16 keeps the original padded length to preserve the reduction order. For masked attention on a single stream, the host reports the end of the highest occupied cell after applying the batch. CUDA copies rows below that bound and zeroes the padded tail on the device. It keeps holes below the bound and falls back to a full copy if the bound is unavailable or excludes a modified row. This reduces transfers without shrinking the allocated cache.

On entering generation and when the active cache grows to a new page count, the phase arena can use spare transfer slots to make the whole active cache resident. This applies to direct attention when there is still room to stage a complete layer. If the active cache grows beyond that capacity, the arena restores its planned ring size without moving the compute slice. The arena remembers the largest page count in the current generation phase so a speculative rollback does not repeatedly invalidate resident copies. A fixed ring setting disables this adjustment.

When switching phases, batches with more than 32 query tokens use the uniform layout from the start. The feedback path uses the same cutoff to avoid a second layout change on a continued prompt.

Direct attention loads adjacent cold resident pages with one K transfer and one V transfer per run. Dirty-row refreshes stay separate.

**The fallback's cost is not a fixed factor - it grows with context**,
because every streamed page is dequantized again on every ubatch, so the
dequant work scales with the KV already in the cache. Prefill therefore
goes from flat to roughly O(n^1.7) as soon as the arena is on. Measured on
one RTX 5090 (32 GiB, Linux), Qwen3.8-27B-Q5_0, `-c 65536 -b 2048 -ub 512`,
same prompts and server flags in both builds, prefill t/s:

| prompt tokens | arena off | arena 1024 MiB | arena 4096 MiB |
|---:|---:|---:|---:|
| **`GGML_CUDA_FA_ALL_QUANTS=ON`** | | | |
| 3902 | 3357 | 3293 | 3279 |
| 11193 | 3336 | 3336 | 3363 |
| 17490 | 3267 | 3171 | 3202 |
| 39511 | 2938 | 2810 | 2875 |
| **default build (flag off)** | | | |
| 3902 | 3161 | 1743 | 1699 |
| 11193 | 3188 | 975 | 965 |
| 17490 | 3180 | 700 | 695 |
| 39511 | 2914 | 352 | 336 |

With the flag on, streaming costs 4-6% of prefill throughput at 40K tokens.
Without it, the same run is 8x slower than its own baseline, and the gap
keeps widening with context - which is the regime this feature exists for.
Arena size barely matters either way: 4096 MiB lands within 3% of 1024 MiB
at every length in both builds.

These historical measurements predate the default F16 and Q8_0 direct paths. Check the actual pair and build before applying them to a new workload.

**Head dim must be 256 for either path to activate at all.** Both
`direct_attention` and F16 fallback require `Q->ne[0] == V->ne[0] == 256`
(`ggml_cuda_flash_attn_ext_streamed_supported` in `fattn.cu`) - this isn't
architecture-gated the way MLA/DSA/DSV4/MSA are, so a head-dim-128 model
(common outside this fork's own turbo/Qwen3.8 testing) still passes every
other requirement above, still gets its KV cache pinned into the streaming
buffer, and still streams pages - it just never gets a streaming-accelerated
attention kernel for it. Every `GGML_OP_FLASH_ATTN_EXT` op for that model
falls through to ordinary (non-streamed) Flash Attention instead, which
still produces correct output by reading K/V from the pinned host buffer
over PCIe, but pays that transfer on every single decode step with none of
streaming's page-residency/prefetch benefit. Correct, just slow - budget
for it rather than assume streaming accelerates every model uniformly.

## Numerical exactness

Streamed output is close to non-streamed output, not bit-identical, and by
design:

- The chunked reduction combines each streamed block's partial attention
  result via a sequential online-softmax rescale as blocks arrive, rather
  than the single combined pass ordinary (non-streamed) Flash Attention
  uses (`flash_attn_combine_results`). Floating-point addition isn't
  associative, so summing the same terms in a different order gives a
  slightly different result - mean KL-divergence around 0.000000 and
  99%+ same-top-token in every correctness check run for this PR (see the
  PR description), not exact equality.
- `ggml_cuda_kv_stream_span_tuner` (`kv-stream-span-tuner.h`) picks between
  the ordinary coalesced streamed kernel and a bounded-span pipeline by
  comparing measured wall-clock time across trial runs, once per resident/
  ring layout. Which one wins depends on transient timing noise (system
  load, thermal state, etc.) during that trial window, so the same model/
  context/hardware can select a different kernel variant - and therefore a
  slightly different numerical result within the tolerance above - from one
  run to the next.

Both are intentional performance trade-offs, not bugs, but they mean two
runs of the same request are not guaranteed to produce byte-identical
logits even with all sampling held constant.

## Why single-sequence only

This is not a simple validation gate that could be relaxed by testing more -
the resident-page/eviction design itself assumes one sequence:

- Page residency is a fixed window by absolute buffer offset ("the first N
  pages are resident, the rest stream"), not "each sequence's own hot range
  stays resident." With multiple sequences sharing one buffer, only whichever
  sequence happens to sit at the lowest offsets would ever be resident.
- The low-latency decode fast path is gated on the whole ubatch containing
  exactly one query token. A batch of N concurrently-decoding sequences
  (`n_tokens == N`) fails that check and would silently fall back to the
  slower prefill-style path every step.
- The adaptive resident:ring repartitioning feedback loop tracks one global
  deadline-miss counter, not per-sequence state.

Supporting real multi-sequence continuous batching would need a sequence
dimension added to the resident-cache layout and decode-path classification,
not a flag flip. Not attempted in this branch.

## Sizing the arena

Two categories of failure exist near the VRAM boundary:

- **Arena itself too large to allocate at context creation** - a clean,
  caught failure. The server logs an error and exits; nothing is corrupted.
- **Arena large enough to construct, but too tight for the streamed
  attention kernel's transient scratch workspace** (`fattn.cu`'s
  `ggml_cuda_flash_attn_ext_streamed` allocates four small buffers from the
  device's general CUDA memory pool - not from the arena itself - for its
  chunked partial-attention reduction). Construction now computes that
  workspace's worst case from the model's head count/dim and `--ubatch-size`
  and confirms that much free VRAM survives reserving the arena, refusing
  construction with a clear error if not - the same clean, caught failure as
  an oversized arena, not the hard, unrecoverable `GGML_ASSERT`/`SIGABRT`
  this used to risk mid-request. This check uses free VRAM as measured at
  that point in context construction; other allocations later in
  construction (e.g. the compute buffer) aren't yet accounted for, so it
  catches the clearly-too-tight case, not necessarily every possible one.

Use `benchmarks/benchmark_kv_stream.py` (see `benchmarks/README.md`) to find
a safe arena size empirically for your model/GPU/context combination rather
than guessing - it probes VRAM headroom and backs off automatically on
allocation failure, which a production deployment does not get for free.

## Verifying it's actually active

There is currently no INFO-level log line confirming streaming activated for
a given request (a pre-existing gap, not something this doc can fix). The
most reliable signs it's working:
- `common_init_: skipping device-memory auto-fit because a shared KV/compute
  arena is explicitly configured` at startup confirms the flag was parsed
  and is nonzero - it does not by itself confirm activation.
- Context creation failing with one of the specific errors above confirms
  streaming was attempted and rejected for a named reason.
- Absent any error, and the model architecture is on the supported list
  above, streaming is active.

## Speculative decoding (MTP)

MTP and block KV streaming compose, and MTP keeps its full speedup on top of
streaming. The two do not share memory: `common/speculative.cpp` forces
`kv_stream_arena_mib = 0` on the draft context, so **the MTP draft KV cache
stays in ordinary VRAM** and only the target cache streams. Rejected draft
tokens are rolled back with `seq_rm` on the target, which is bookkeeping-only
and safe while streaming (see `llama_kv_cache::seq_rm`).

Measured on one RTX 5090 (32 GiB, Linux, `GGML_CUDA_FA_ALL_QUANTS=ON`):
target `Qwen3.8-27B-Q5_0`, draft `mtp-Qwen3.8-27B-Q4_0`,
`--spec-type draft-mtp`, `-c 16384 -b 2048 -ub 512 -np 1`, 96 generated
tokens at `temperature 0`, two repetitions per cell. Decode t/s:

**Short prompt (18 tokens - the whole cache is resident, nothing streams):**

| config | no arena | arena 2048 MiB |
|---|---|---|
| no MTP | 70.3 / 69.8 | 70.7 / 71.5 |
| MTP, draft depth 1 | 101.5 / 104.8 | 101.8 / 104.1 |
| MTP, draft depth 4 | 111.4 / 112.4 | 113.0 / 112.4 |

**9748-token prompt, arena 1024 MiB (39 active vs 54 resident pages/layer -
still fully resident):**

| config | no arena | arena 1024 MiB |
|---|---|---|
| no MTP | 69.0 / 69.1 | 67.7 / 68.4 |
| MTP, draft depth 4 | 127.1 / 126.4 | 129.3 / 129.4 |

**9748-token prompt, arena 512 MiB - the case where streaming actually
happens** (39 active pages/layer against 22-31 resident, `copy busy 24.2%`
on the no-MTP run):

| config | arena 512 MiB |
|---|---|
| no MTP | 66.4 |
| MTP, draft depth 4 | 85.1 |

So the arena costs nothing measurable while the working set is resident
(within run-to-run noise at every depth), and 3-4% once pages genuinely
stream. MTP is worth 1.6x at short context, 1.87x at 9748 tokens resident,
and 1.28x with the cache actively streaming - the ratio shrinks because
verification steps pay for streamed pages, not because streaming interferes
with drafting. Draft and accept counts are unchanged by the arena at a given
context (132/61 and 136/60 with and without it at arena 1024), confirming
the draft path is untouched; they do shift across arena sizes, which is the
non-bit-identical behaviour described under [Numerical
exactness](#numerical-exactness).

## Verification batches

The default automatic policy uses the generation layout for a single token. With MTP, the target typically verifies the sampled token plus several drafts at once. Those steps ordinarily keep the larger prefill workspace.

Set `LLAMA_KV_STREAM_VERIFY=1` to try the generation layout for small verification batches. Keep `-np 1` and use a separate draft cache. The server sets the per-sequence output limit from the draft depth. The arena measures all widths through that limit, bounded by the microbatch and context size. It reserves the CUDA peak even if an intermediate width needs more space. Widths above 32 or a measurement exceeding the prefill budget leave the single-token policy in place.

Automatic selection requires an output for every token in a multi-token batch. This also matches short all-logit prompts. Callers can force the prompt phase with `llama_set_decode_phase()`. Explicit generation outside the reserved shapes fails. CUDA can prefetch unchanged KV pages across layers during verification. Pages written by the batch and the last page wait for each layer to finish its K and V writes. Batches above 16 queries need at least three staging slots for prefetch. Q8_0 on both sides uses one local copy batch when the ring can hold the full active layer. A verification graph uses per-layer copies throughout if any layer needs that path. Older CUDA backends and batches whose row count differs from the query count also keep per-layer copies.

Check for `phase arena verification up to` and `activated decode phase` in the log. Compare against the same build with the option off and against resident KV. Test split prompts, repeated requests, both F16 and Q8, and an active context larger than the resident allocation. Compare token IDs and log probabilities before timing. With `LLAMA_KV_STREAM_TRACE=1`, inspect resident pages and copy deadlines separately.

### Earlier measurements with the default policy

Measured on a real MTP+streaming request (Qwen3.8-27B, `-c 22000`, 8192 MiB
arena, `--spec-chain 8`, 200 generated tokens / 90 decode steps): 89 of 90
steps ran in the prompt-phase layout (1246 resident pages/layer, 10 ring
slots); the one true single-token step got the generation-phase layout
(1273 resident pages/layer, 12 ring slots). That is a real but modest gap at
this context size (+2.2% resident pages, +20% ring slots) - measure again at
larger contexts before assuming it stays this small.

A second, sharper symptom shows up under real streaming pressure. On the
arena-512 runs above, the no-MTP request reports `samples 26, copy busy
24.2%` and settles at 31 resident pages/layer, while the MTP request reports
`samples 0, misses 0, copy busy 0.0%` and only 22 resident pages/layer. Verification used the prefill layout. These figures predate the opt-in policy. They do not establish a speedup from changing the arena split.
