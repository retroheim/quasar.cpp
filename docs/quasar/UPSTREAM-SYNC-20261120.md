# Upstream sync, 2026-11-20

Branch `sync/upstreams-20261120` (from `main` 07db91daa). Three merges, in order:

| source | ref | commits | result |
|---|---|---|---|
| PrismML-Eng/llama.cpp | `prism` cec7baeff | 9 | 1 conflict (`server-context.cpp`: `--checkpoint-every-nt` spacing next to our checkpoint spill) |
| TheTom/llama-cpp-turboquant | `feature/turboquant-kv-cache` 4185b90a0 | 7 | clean |
| ggml-org/llama.cpp | `master` 8bf88ba93 | 669 | 99 files / ~400 hunks, resolved by hand |

PrismML had last synced ggml at d854d98ba (2026-10-26), so ggml was merged directly this time.

Follow-up merges on 2026-11-21 (same branch):

| source | ref | commits | notes |
|---|---|---|---|
| PrismML-Eng/llama.cpp | `prism` d12ca13bb | 3 | `pq2_0m` KV type at **159** here (PrismML uses 145 = ik IQ2_KS; KV-only, never in a GGUF); its Vulkan FA has no coopmat2 decode, so it takes coopmat1/scalar like the TurboQuant types |
| ggml-org/llama.cpp | `master` 1fdda89a4 | 49 | graph node budget in the model classes, indexer gating removed, chunked Vulkan GDN (only without PrismML's GDN extensions), packed GDN rows |

TheTom had nothing new. A4000 after both: CUDA GDN/replay/MUL_MAT_ID and Vulkan GDN all pass, Bonsai 2 9B KLD against
pre-sync main 0 (CUDA) / 7.8e-4 (Vulkan), ctest 100/104 (environment only); `-p pq2_0m` CUDA 1509/1509, Vulkan
1518/1520 (two f16-source SET_ROWS round ties differently).

## ABI

- `GGML_TYPE_F8_E4M3` landed upstream at **43**, the slot we had reserved. ggml ftype 29, llama ftype 42.
  No other type id moved (TheTom 44-53, PQ2_0 142, PTQ1_0 143, ik types unchanged).
- `GGML_OP_COUNT` = **101**: upstream's 100 (it added `GGML_OP_SLEEP`) plus our `GGML_OP_GATED_DELTA_NET_REPLAY`,
  appended after `SLEEP` so the upstream op ids match upstream. `ggml-rpc.h` asserts 101.
- `GGML_CUDA_CC_DGX_SPARK` is now an alias of upstream's `GGML_CUDA_CC_GB10`.

## Where upstream was adopted on top of our code

- CUDA graphs: upstream `graph.cuh` (instances with the cluster-dims check) plus ours: `uint64` graph keys
  (`ggml_cuda_graph_get_key`, the prefill key), the LRU cap of 64 graphs, recoverable instantiation, `kv_stream_generation`.
- MMQ: upstream #31188 (MoE gate/up/GLU fusion), #31373 (RDNA4_M), #31296 (NVFP4 weight-scale fusion), #32067 (empty MoE
  tiles in the fixup), #32504 (MMQ for MoE on V100), #32374 (64-bit dst offsets) replayed onto our MMQ.
- MoE `mul_mat_id` duplicate expert ids (#32505), CUDA FA `kv_rows` (#29510), KV rotation constants on the GPU (#31073,
  replaces our device copies of the Hadamard matrices), `llama_memory_bufs` / `no_alloc` model loading.
- `prec_policy` is upstream's reference to `model.prec_policy`.
- Server: prompt cache and slot selection moved to `server-slot-sched.*` upstream; our checkpoint trimming
  (ik_llama.cpp #2641), reasoning-aware prompt matching (prompt cache and `server_slot_sched::select`) and checkpoint
  spill were ported into it, and `update_prompt_cache` again keeps the slot state when the cache save failed and
  nothing better loaded. The spill lookup runs after `server_prompt::get_reuse` (which now reports the bounds it
  checked), and the slot cap spills the checkpoint it evicts again. Checkpoints are
  `shared_ptr<const common_prompt_checkpoint>` now.
- MMQ MoE scheduling (follow-up on `feat/mmq-tile-spec`, after the merge): #31047 (linear MoE tiles, `tile_spec`) and
  the four MMQ changes built on it: #26048 (NVFP4 weight scale of a fused MUL in the MMQ write-back; the gate-less
  MMQ fusion is on again), #32344 (HIP: row tiles innermost for MoE), #32392 (shared-memory limit only for the launched
  kernel), #30022 (GCN stream-k tuning; not built for GCN here, no such card), plus #31047's tile width against the
  tokens per expert on every GPU; MoE row tiles run innermost on NVIDIA too (ours, see below). Ported onto our MMQ with the expert
  table (the kernel reads expert `tile_spec[jt].expert` through it), the requant loaders, the iqk types and the PQ2_0
  J=128 kernel (dense only). The per-expert-bounds helper (`mmid-bounds.cu`) is gone, and so is
  `GGML_CUDA_MMQ_ID_BLOCKS` (ik_llama.cpp PR 2831): on linear tiles upstream's stream-k launch already runs one block
  per tile when that fills 90% of the waves (the switch ran one block per row tile and expert on the old grid, with the
  same 90% rule), and the row-tiles-innermost order keeps its block order. Both limits of the old helper are
  fixed: duplicate expert ids in one row (MMQ gave wrong rows or an illegal access) and MoE MMQ batches above smpbo/4
  tokens (~25k on sm_86, `GGML_ASSERT(nbytes_shared <= smpbo)`). Gate results under "MMQ MoE scheduling port" below.
- MoE cache (follow-up on `feat/moe-cache-30966`, after the merge): upstream's cache as of the sync (ClassLRU #31233,
  CPU share of the misses #30966, graph helpers `build_lookup` / `build_experts` of #32157) replaces ours. Kept from ours:
  the free-memory clamp of the budget (`LLAMA_MOE_CACHE_HEADROOM_MIB`), pinned host experts or a pinned staging buffer for
  the uploads (`LLAMA_MOE_CACHE_STAGE_MIB`), the 16-token ubatch limit (`LLAMA_MOE_CACHE_MAX_BATCH`, upstream 32), the
  stats for the `llama_moe_offload` line, and SLRU, now a mode of upstream's policy lists (`src/llama-moe-cache-lru.h`,
  upstream's `moe_cache_lru` moved into a header for `test-moe-cache-policy`), still the default. The cache reaches the
  graph through our `llama_moe_offload` adapter (`begin_layer` = `build_lookup`, the new `build_experts` hook builds the
  expert FFN twice with a CPU share). `llama-moe-cache-policy.h` is gone. Results under "MoE cache port" below.
- Upstream supersedes two ik ports: **xing4_0** (upstream #31589; our `src/models/xing4.cpp`, its arch/enum/gguf-py entries,
  quant rules and `scripts/ik-compat/gen-xing4-gguf.py` are removed) and the **gemma4 shared-KV row prune** (upstream version kept).

## Kept ours, upstream deferred (follow-ups)

| area | upstream | why ours | follow-up |
|---|---|---|---|
| DFlash / DSpark | #32016 refactor (variant files `dflash2.cpp`, `lilicorr.cpp`, `dspark.cpp`, DSV4 / Mistral-Large-4 drafters, `--spec-type draft-dflash2/lilicorr`), and #31904 (DFLASH2 for Ripple-65B) on top | PrismML's DFly/TreeFlash, beam selection and Hadamard-latent tables live in its own `dflash.cpp` / `dspark.cpp` / `common/speculative.cpp` | arrives through PrismML's next upstream merge. Re-checked 2026-11-21: PrismML's files differ from upstream's pre-refactor base by 886 (`dflash.cpp`), 575 (`dspark.cpp`) and 1907 (`speculative.cpp`) lines, no PrismML branch carries the refactor yet, and there is no DFlash drafter here to test a port with (serving uses MTP + ngram); the arch KV / tensor names of LiliCorr are in, the graph builders and spec types are not |
| fused GDN probes | removed upstream | PrismML's GDN raw-gate/replay paths read `cparams.fused_gdn_*` | none |

## Merge losses found afterwards

Every line that a fork-only commit (in `main`, not in ggml master) added and that `main` still had was looked up in
the branch tree (`tools`, `common`, `src`, `include`, `ggml`, `examples`). What was missing and is restored:

- server: reasoning-aware slot choice, the failed-save guard in `update_prompt_cache`, the spill directory read-back
  at the reuse site and the spill of checkpoints the slot cap evicts, the drop of empty (non-serializable) checkpoints.
- `test-backend-ops.cpp`: upstream's 72 test commits (they had been left out). Our `test_mul_mat_cr` and
  `test_mul_mat_w4a8` now override `build_graph(ctx, ctx_weights)`: upstream's `test_mul_mat` builds its weights in a
  weight context, so an override of `build_graph(ctx)` alone is never called. `test_mul_mat_vec_fusion` is
  upstream's `test_mul_mat_fusion` now; the fusion guard (`required_fusion`) is kept and upstream's determinism
  self-compare runs next to it.

Everything else the scan listed is superseded upstream (grammar clone is a copy now, CPU concat rewrite #31179,
upstream FWHT/GDN MMA/rotation code, Vulkan MUL_MAT ne3 broadcast) or reworded (model graph API, `build_attn_mha`,
set-rows templates). PrismML #312 (reuse evicted checkpoint buffers) is not ported: checkpoints are shared
`shared_ptr<const>` now, and upstream's no-init allocator already removes the zero fill.

SYCL and Metal were merged but not built here (no hardware). The SYCL PQ2_0/PTQ1_0 mat-vec launchers were regenerated
with upstream's `launch_mul_mat_vec_q`.

## Build and test status

Build: CPU + CUDA (nvcc 12.4, sm_86) Release, every target, no errors. Not built: Vulkan, ROCm, SYCL, Metal.

### ctest (A4000, real driver)

98/103 pass. The 5 failures are the environment: `numpy` missing (test-jinja-py, test-conversion-fp8,
test-kv-cache-scales), vocab files not downloaded (test-tokenizers-ggml-vocabs). test-kv-mean-center writes its GGUF
keys with a test-side `kv_writer` now (upstream removed `llama_model_saver(arch, ctx)`) and passes as on pre-sync main.

Fixed on the way (merge regressions or pre-existing failures the new upstream tests exposed):

| symptom | cause | fix |
|---|---|---|
| test-llama-context segfault on deepseek32 / dots3note / mistral-large4 | `llama_model_set_attn_rot(false)` dropped the lightning-indexer rotation the DSA graphs always multiply by | indexer rotation is always created (as upstream) |
| test-llama-context `unexpected graph reallocation` (upstream's new `GGML_SCHED_DEBUG_REALLOC` guard) on every MoE and recurrent model | TheTom's decode-only MoE permute+sum_rows, and PrismML's single-state recurrent fast path, made the decode graph outgrow the reserved tg graph | the MoE sum is opt-in (`LLAMA_MOE_DECODE_SUM=1`); the recurrent fast path only runs with `n_seq_max == 1` |
| test-moe-weighted-reduce `x_in_dst` | upstream #25952 fusion's range check skips graph inputs | explicit dst/input overlap check |
| test-chat corrupted tool call accepted | upstream's parser takes the raw bytes on the first pass, so PrismML's retry-only guard never ran | the guard also runs when the input had malformed UTF-8 |
| test-drama3-rope | TheTom's Drama-3 rope rule for QWEN35MOE was lost in an earlier merge | restored |
| test-gguf handcrafted files | the test sized row-scaled (ik) types as `ggml_row_size(type, total_ne)` | per-row size times rows |
| test-generate-models | upstream's generator builds every arch; PrismML's draft-only `dspark` needs draft keys | skipped there |
| test-kv-stream-cuda-set-rows | the KV classification test asserted on weight-only ik / Prism types | skipped |

### test-backend-ops (A4000, `-p '^(?!.*dup=1)'`)

Compared op by op against pre-sync `main` (07db91daa) on the same card:

| op | pre-sync main | this branch |
|---|---|---|
| FLASH_ATTN_EXT | all pass | 19331/19331 (after fixing the rotated K/V order, see below) |
| MUL_MAT | | 3770/3770 (after the cuBLAS converter fallback) |
| MUL_MAT_VEC_FUSION | 1216/1708 | 492 failures = the same 492 as main, + 12 new PrismML #397 cases |
| GET_ROWS | 372/380 | 372/380 (iq6_k tolerance, pre-existing) |
| MUL_MAT_RESIDUAL_FUSION | 23/24 | 23/24 |
| TOPK_MOE | 576/576 | 576/576 |

Regressions found and fixed here:
- FA MMA with native q8_0/q4_0 KV returned NaN rows when the Q batch was not a tile multiple: upstream's rotated
  K/V read order (#32407) was gated on the f16 stage count, the quantized path loads synchronously.
- MMVQ GLU fusion stopped firing for PTQ1_0 MUL_MAT_ID: the merged predicate checked `src1->ne[1]` (expert slots)
  against PTQ1_0's 4-column MMVQ cap.
- cuBLAS fallback asserted (`convert_func != nullptr`) for ik types: upstream now picks the compute type first.

Open: the 492 MUL_MAT_VEC_FUSION "did not fire" failures predate the sync; the 12 PrismML #397 cases test a PQ2_0
multi-column fusion PrismML only implements on Ada/Hopper, so they cannot pass on sm_86.

With upstream's test cases merged in (`-p '^(?!.*(dup=1|n=65536,k=256))'`, the two MoE MMQ limits of the old ids
helper, fixed since by the `tile_spec` port):
38011/38698 on the A4000. Every failure is one of:
- fusion guard only (our `required_fusion` check; the numbers compare fine): MUL_MAT_FUSION 674, of which 490 are the
  cases that already missed on pre-sync `main` (no case that fired there misses now), 169 F8_E4M3 (upstream's new type,
  no fused path on sm_86), the 12 PrismML #397 PQ2_0 cases, 2 NVFP4, and one q4_K K=2048 case that upstream routes to
  few-row MMQ on purpose; MUL_MAT_FUSION_W4A8 2; MUL_MAT_RESIDUAL_FUSION 1 (as before).
- GET_ROWS 8 (iq6_k tolerance, as before).
- MUL_MAT_FUSION ptq1_0 + SWIGLU_CLAMP decode, 2: fixed after that run (the PTQ1_0 fused mat-vec lacked upstream's new
  GLU op), now 0 numeric failures for ptq1_0.

The merged cases also found: the NVFP4 MUL_MAT -> MUL(scale) MMQ fusion of #31296 asserting in our MMQ (left unfused
until the tile_spec port, fused again since), and the filter pre-check building every case in a 128-tensor context (`-o GATED_DELTA_NET_REPLAY`
aborted; now sized by `ctx_tensors()`).

### MoE offload end to end (Qwen3-30B-A3B IQ4_XS, all experts on the CPU with `-cmoe`, A4000)

| mode | pre-sync main | this branch |
|---|---|---|
| `--moe-cache-mib 6000` (6 chunks) | PPL 5.2122 | PPL 5.2165, KLD 2.2e-3, same top-1 97.8% |
| `--expert-ram-mib 20000 --expert-vram-mib 6000` (residency) | PPL 5.2122 | was PPL 6.5e7 (fixed, see below), now 5.2165, KLD 2.2e-3 |
| greedy generation, plain `-cmoe` | | first 32 tokens identical to main, decode 25.1 vs 20.8 t/s |
| greedy generation, residency tiers | | same text as main |
| residency stream mode (`--expert-ram-mib 8000` / `3000`, also with `--expert-blob-dir`) | CUDA illegal memory access | fixed (pre-existing bug): KLD 2.2e-3 in every mode |

Stream mode (T1 smaller than the experts) crashed on pre-sync main as well: the scheduler placed the residency matmuls
by their neighbours, because their placeholder weights are not WEIGHTS buffers. The CPU miss branch ran on CUDA, where its
NULL table entries ("skip this expert") are wild pointers; pinned to the CPU alone, the device branch then moved to the CPU
and read device pointers. `llama-moe-offload` now pins both branches of stream mode explicitly (device branch to the device
of its placeholder, CPU branch to the CPU). Resident mode keeps the scheduler's placement.

The residency regression: upstream #31188's fused MMQ gate/up/GLU for MUL_MAT_ID read the gate experts from the
tensor while residency serves them through a per-expert pointer table. MUL_MAT_IDs with a table stay unfused in MMQ,
and the scale/bias epilogue fusions now pass the table on. `test_mul_mat_id_table_glu` had never run a fusion (node by
node comparison, VIEW nodes between gate and up); it runs the whole graph now, with a Qwen3-30B-A3B shaped case that
fails without the fix.

### MMQ MoE scheduling port (`feat/mmq-tile-spec`, A4000)

What changed against the merge: the linear MoE tiles of #31047 and its four MMQ follow-ups (list under "Where upstream
was adopted"), the MoE tile width picked against the tokens per expert on every GPU (the second half of #31047; it was
RDNA3/RDNA4 only, so NVIDIA picked J for all tokens of the batch and ran mostly empty columns at 32-512 tokens), and one
deliberate difference to upstream: the MoE blocks run row tiles innermost on NVIDIA as well (upstream: HIP only, #32344),
in the tiled grid and in the stream-k tile order, which is the block order ik_llama.cpp PR 2831 gave our MoE MMQ before.

Gates (all on the A4000):

| gate | result |
|---|---|
| `MUL_MAT_ID`, whole op, no filter (dup=1 and n=65536 included) | 1613/1613 |
| `-p table=1` (expert table, all ops) | 126/126 `MUL_MAT_ID`, table GLU included in the full run |
| `MUL_MAT_FUSION` | 0 numeric failures; 674 guard-only, the same set as before the port |
| NVFP4 MUL_MAT -> MUL(scale) | fires again (MMQ called with the MUL as dst, dense n=11/150 and `MUL_MAT_ID` n=150), passes |
| Qwen3-30B-A3B IQ4_XS KLD vs the resident base (6 x 512) | `-cmoe`, resident, `--moe-cache-mib`, `-ncmoe 14`: 0.002217, identical to before; stream mode 0.00215-0.00227, which it also varies between two runs of one build |
| ROCm gfx1201 | compiles; not run (the 9070 XT is not used for tests) |

Speed, kernel level (`test-backend-ops perf`, IQ4_XS, 128 experts top-8, Qwen3-30B-A3B shapes, interleaved, time ratio
pre-port `main` / this branch, so > 1 is faster here): up 768x2048 and down 2048x768 at 64 tokens 2.0-2.1x, at 512 tokens
1.5-1.6x, fused gate/up 1.15x (32), 2.1x (64), 1.75x (256), 1.5x (512); 16 tokens (down) 1.04x; 2048 tokens 0.94-0.98x.
Row tiles innermost gives 1-7% over upstream's NVIDIA order at every shape. These cases route uniformly at random; a
real router is skewed, so end to end moves less: 24-layer copy of Qwen3-30B-A3B fully on the GPU, `llama-bench -fa 1
-ub 2048`, 10 interleaved pairs, under a CPU load of ~35: pp16 0.97, pp64 1.08, pp512 1.11, pp2048 1.06, tg32 1.01
(spread +-10-25% per pair at that load, so read these as "no regression", not as the gain). The 2048-token kernel gap is
what `GGML_CUDA_MMQ_ID_BLOCKS` gave on the old grid (one block per row tile and expert walking that expert's column tiles);
on linear tiles one block runs per tile.

### MoE cache port (`feat/moe-cache-30966`, A4000)

- `test-moe-cache-policy`: the SLRU mode makes the same decisions as the SLRU of the cache before the port, slot for
  slot (synthetic traces, 1-5 tokens per ubatch, 40-120 slots), and upstream's ClassLRU the same as the copy of ik's;
  a new case checks the CPU share (zero slots distinct per token, a miss without one is cached, a hot expert stays).
- Qwen3-30B-A3B IQ4_XS, `-cmoe`, 2 x 512 tokens in 4-token ubatches: default SLRU gives the hits, misses, uploaded bytes
  and PPL of the pre-port build exactly (3000 MiB: 54.32%, 249 GB; 6000 MiB: 88.30%, 63.8 GB; PPL 4.3818). ClassLRU:
  62.16% / 206 GB at 3000 MiB, 85.60% / 78.5 GB at 6000 MiB. CPU share 0.5 at 6000 MiB: 11649 of 25826 misses on the
  CPU, 33.9 GB uploaded, PPL 4.3954.
- KLD vs the resident base (6 x 512): `-cmoe`, resident, `--moe-cache-mib 6000`, `-ncmoe 14` all 0.002217 as before;
  8-token ubatches with the cache 0.0020, with CPU share 0.5 0.0019 (no cache 0.0027).
- ctest: the same 4 environment-only failures as before.
- Speed not measured: the box ran at a load average of 30-70 from other builds during this work, and decode pairs
  scattered by 0.45-1.13x. Default settings change nothing in the cache's decisions or the graph's numbers.
- Same as before the port (not changed here): the cache uses the pinned staging buffer even when the model was loaded
  into pinned host buffers (the check for pinned experts does not see them).

### `-ser` on CUDA after the port (`feat/ser-cuda-dup`, A4000)

CUDA (and HIP/MUSA, same code) now advertises repeated expert ids (`ggml_backend_mul_mat_id_dup_ids`), and `-ser` in
auto mode prefers a repeated id (`dup`) over a spare expert (`unique`) whenever every backend takes it. Qwen3-30B-A3B,
`-ser 4,0.2`: `-ncmoe 14` KLD 0.0128 with `dup` vs 0.0136 with `unique` (same within the error, SER is lossy by design);
on the fully resident 24-layer copy `dup` decodes 6% faster than `unique` (tg64, 8 interleaved pairs, all >= 1.007) and
prefill pp512 +11% (noisy), though either is slower than no SER on CUDA (tg 0.91x and 0.85x). New: SER with the MoE cache
(`-cmoe --moe-cache-mib 6000`, 4-token ubatches) and with expert residency, which it refused on CUDA before: KLD 0.0131
and 0.0128, the cache uploads 11% less (215 vs 243 GB) at a slightly higher hit rate (88.6% vs 87.8%). `test-ser` 34/34.

### Follow-up merge: ggml master 1fdda89a4..cbb1c1c50 (18 commits, 2026-11-21)

Conflicts and how they went:
- #32669 (`.scale` tensors applied automatically, `model.get_w_scale(w)`): `build_lora_mm_id` and `build_moe_ffn` lost
  their `*_s` arguments upstream; ours follow (the offload layer stays the last argument of `build_lora_mm_id`). The
  router F32 and GLM4 accumulation rules moved into `llama_prec_policy` (upstream's), and `prec_policy.apply` now runs
  after the NVFP4 accumulation default.
- #31804 (Vulkan RDNA4 MMVQ rows table): upstream's table plus our PQ2_0 entry; PTQ1_0 keeps its own pipeline line
  (4 rows and the column-group constant do not fit the table).
- SYCL: #31753's fused ADD + RMS_NORM + MUL goes after PrismML's ARC-LAB fusions; PrismML's `gated_delta_net.cpp`
  (fused state gather) kept over #32456's column-blocked kernel (not built here, PrismML owns SYCL).
- test-backend-ops: `g_min` of the GDN cases (#32456) comes right after `permuted_k`, as upstream's calls pass it;
  our rows-mode / raw-gate arguments follow it.
Gates (A4000): Bonsai 2 9B / 27B PQ2_0 / 27B PTQ1_0 KLD 0 against the pre-sync bases; Qwen3-30B-A3B 0.002217 in
`-cmoe`, resident, `--moe-cache-mib`, `-ncmoe 14`; test-backend-ops MUL_MAT_ID 1613/1613, `table=1` 215/215, GDN
115/115, replay 14/14, MUL_MAT/SET_ROWS only the known flaky pq2_0 cases; ctest the same 4 environment-only failures.
ik_llama.cpp 13b44efd2..3ed960ed3: #2965 (keep `result_norm` alive for qwen35 MTP heads) does not apply: our graph
marks the MTP hidden state (`t_h_nextn`) as an output already. InferSSD 8fa9ee1..846ceac triaged in INFERSSD-TRIAGE.

### Follow-up merge: ggml master 225a5345b..e300919cc (4 commits, 2026-11-22)

No conflicts. #32735 lets Vulkan SCALE take non-contiguous sources (SCALE Vulkan 15/15, CUDA 11/11 with the new view
case); #32686 (OpenCL Adreno coopmat GEMM), #32779 / #32782 (WebGPU) touch backends not built here. No CUDA, CPU or
model code changed, so no KLD rerun. InferSSD #366 triaged in INFERSSD-TRIAGE.

### Follow-up merges: ggml master e300919cc..8d60873df (5 commits, 2026-11-22)

- e300919cc..42f6a58fd (3 commits): no conflicts. #32727 (Vulkan/WebGPU nonzero clear on non-UMA devices):
  test-backend-tensor passes on Vulkan0. #32790 (HIP NVFP4 scales on CDNA3) is a gfx942-only branch, not built here.
  #32497 (chat lazy grammar on bare JSON tool calls): test-chat passes. CUDA MUL_MAT 4055/4055, MUL_MAT_ID 1798/1798,
  FLASH_ATTN_EXT 20950/20950.
- 42f6a58fd..8d60873df (2 commits): conflicts in ggml-rpc.h, ggml.c, gguf.cpp. #32126 adds `GGML_OP_SIGMOID_BACK`;
  it goes after the fork's `GATED_DELTA_NET_REPLAY`, so existing op numbers stay put (op count 102,
  `RPC_PROTO_PATCH_VERSION` 5). #32641 (gguf enum hardening): our tensor-type read already goes through an int32 and
  `gguf_type_is_implemented`, kept; the KV-type part merged as is. test-gguf 149/149, test-opt, SIGMOID_BACK on CPU,
  CUDA EXPM1/SIGMOID/GLU/SILU_BACK 236/236.
- First full `test-backend-ops grad` run here: it aborted, upstream too. Tests mark params on ops that have no backward
  pass (CEIL/FLOOR/ROUND/TRUNC, GLU other than split SWIGLU, POOL_1D, CUMSUM, SOLVE_TRI, ...) or on in-place ops, and
  `ggml_build_backward_expand` aborts on those. `eval_grad` now reports them as "not supported [no backward pass for
  OP]" (`grad_backward_implemented` mirrors the case list of `ggml_compute_backward`; extend it when upstream adds a
  backward). EXPM1 got a nonfinite gradient (inputs up to 150 overflow exp) and now uses the small-range 4-point check
  that #32126 gave SIGMOID; TURBO_WHT gets MAA 1e-3 like test_mul_mat.
- That run found a CUDA bug shared with upstream: the MUL_MAT backward for a one-row src0 (m=1) calls OUT_PROD with
  the transpose of a [1, n] gradient, which has nb0 == nb1, is not detected as transposed and gets ldb = 1 < n, so
  cuBLAS rejects the call ("parameter number 10 had an illegal value") and the process aborts. out-prod.cu now raises
  a leading dimension to cuBLAS's minimum when the dimension it steps over has size 1. New OUT_PROD cases (transposed
  b, k = 1, all three GEMM paths): abort with the old lib, CUDA 83/83 and Vulkan 83/83 with the fix.
- Grad mode now runs to the end on CPU, CUDA and Vulkan. What still fails is in upstream test cases and not a backend
  problem: CPY / MUL_MAT MAA of 1.2e-4..2e-3 against 1e-4 (f32 rounding of the summed loss; 50-100 cases per run
  depending on the random init, ggml/master's CPU build the same); MUL_MAT_PREC_* (inputs of +-1e6 by design, the
  numeric gradient is meaningless); MUL_MAT_HADAMARD (the hint lets a backend ignore the src0 values, so the numeric
  gradient for src0 is 0); SOFT_MAX with sinks (MAA 0.015-0.05: the 2-point estimate's error; the no-sinks cases pass
  only because their summed loss is constant, so the gradient is 0); RMS_NORM with ne0 = 1 (x/|x|, ill-conditioned).
  ggml/master's own grad run aborts on the first in-place case.

### CUDA: -1 expert ids on every path (`feat/cuda-skip-ids`, A4000)

Upstream's convention (#30966, CPU): an id of -1 selects no expert, MUL_MAT_ID writes a zero row, ADD_ID leaves the row.
CUDA honoured it only for expert-table nodes, and test-backend-ops skipped every -1 case on CUDA. Now every path does:
the mat-vec kernels (MMVQ, its multi-token variant, MMVF, the iqk and TQ mat-vecs) write the zeros themselves, MMQ and
MMF zero the rows no tile covers with one small kernel (and start their tile specs and gather maps empty), the sorted
fallback reads a zero row, ADD_ID copies the row. CUDA advertises `ggml_backend_mul_mat_id_skip_ids`, so the harness runs
upstream's skip cases: MUL_MAT_ID 1798/1798 (+185), ADD_ID 72/72 (+36), MUL_MAT_ID_FUSION 14/14, MUL_MAT_FUSION 0 numeric
failures (the 56 new guard-only misses are skip twins of cases that already miss). `-ser` auto picks `skip` on CUDA
without an offload: KLD 0.012768 at 4,0.2, the same as `dup`; decode speed the same as `dup` (both 0.92x of no SER on
the 24-layer Qwen3 copy), prefill inconclusive at a load average of 79.

Cost of the -1 check when no id is negative (2026-11-22, `test-backend-ops perf`, MUL_MAT_ID 128 experts top-8,
m=768 k=2048, interleaved, 10-20 rounds, three runs): n=1 x0.983-0.990 for q4_0, q4_K and iq4_xs, x1.00 for q8_0 and
q6_K, parity at n=4 and 8. A branch-free variant (compute expert 0, write zeros) measured no better (x0.971-0.990), so
the cost is the extra prologue work in a short kernel, not the branch. Kept: about 1% of the routed expert mat-vecs at
batch 1, against correct results for every -1 producer (SER skip, upstream's CPU-share MoE cache).

### Fusion guard cleanup (2026-11-22, A4000)

The 730 guard-only `MUL_MAT_FUSION` misses listed above were two things, neither a lost fusion:
- six dispatch sites upstream added after TheTom's counters (d157c6e05) fused without counting: the MMVF and MMQ
  branches of the scaled GLU (F8_E4M3 / NVFP4 lane scale, dense and `MUL_MAT_ID`), the MMVF branch of the scaled single
  matmul with a bias, and the routed + shared expert MMVQ launch. 42 of the "169 F8_E4M3, no fused path" (the
  one-token lane-scale cases) did fuse; the other 127 are multi-token, below.
- TheTom's guard was written for one-token cases; upstream's `test_mul_mat_fusion` adds multi-token ones (#27621) where
  CUDA has no epilogue by design (dense mat-vecs fuse only `ncols_dst == 1`, as upstream) or picks by architecture and
  type (MMVQ MoE batch tables, e.g. MXFP4 tops out at 7 tokens on Turing+, and the MMQ fusion efficiency check). The
  guard now requires the counter for one token, and for `MUL_MAT_ID` with quantized weights up to 4 tokens (the
  smallest MMVQ MoE batch limit of any table); the rest check the numbers only. 1103 of the 2148 cases stay guarded.
- `MUL_MAT_RESIDUAL_FUSION` tq4_1s n=1: TQ weights take TheTom's TurboQuant mat-vec, which has no epilogue
  (`ggml_cuda_should_fuse_mul_mat_vec_q` excludes them, in TheTom's tree too); dropped from that guard.

Result: `MUL_MAT_FUSION` 2148/2148, `MUL_MAT_FUSION_W4A8` 6/6, `MUL_MAT_RESIDUAL_FUSION` 24/24, `MUL_MAT_ID_FUSION`
14/14, `MUL_MAT_SHARED_SRC1` 12/12, `MUL_MAT_ID_REDUCE` 6/6, `ELEM_CHAIN_FUSION` 5/5, `ADD_ID` 72/72. A full run got
through 32781 cases (stopped by memory pressure from other jobs on the box) with only the known GET_ROWS iq6_k (8)
and SET_ROWS bf16 -> pq2_0m tie (1) failures. No kernel changed; the counters are plain host-side increments.

### GET_ROWS iq6_k (2026-11-22)

The 8 GET_ROWS iq6_k failures listed as tolerance were a real CPU/GPU disagreement: the CPU `dequantize_row_iq6_k`
(from ik_llama.cpp, unchanged there) evaluated the cubic the iq6_k codebook was fitted from, while the quantizer, the
AVX2 dot product and every CUDA kernel use the rounded codebook `iq6nl_values` (off by up to half a step). The CPU
dequantizer now reads the codebook. Besides GET_ROWS this changes requantizing from iq6_k and the scalar (non-AVX2)
CPU vec_dot, which dequantizes through it. GET_ROWS 392/392, every iq6_k case 50/50, test-quantize-fns passes.

### SET_ROWS -> PQ2_0M on CUDA (2026-11-22)

The "flaky SET_ROWS bf16 -> pq2_0m tie" was CUDA's PQ2_0M block quantizer rounding differently from
`quantize_row_pq2_0m_ref`: under `-use_fast_math` its two divisions were approximate, and `(int)(x*id + 0.5f)` was
contracted into an FMA, against the CPU's correctly rounded `roundf((x - min) * (1/d))`. With only 4 levels, many inputs
(bf16 K/V above all) sit exactly on a .5 boundary, so an ulp picked the other level. The quantizer now uses `__fdiv_rn`,
`__frcp_rn`, `__fmul_rn` and `roundf`. SET_ROWS `type_dst=pq2_0m`, 40 runs each: 12 of 548 cases failed before, 0 of
560 after.

Vulkan had the same disagreement, worse (A4000, NVIDIA driver, 20 runs: 31 of 483 cases failed): GLSL divisions are only
2.5 ulp and `floor(x + 0.5)` rounds 0.49999997 up. `copy_to_quant.comp` now corrects each division with one FMA step,
rounds as `roundf` does, and marks the arithmetic `precise`. 0 of 500 after; SET_ROWS 371/371, CPY 303/303.

### MUL_MAT pq2_0 m=1 (2026-11-22)

PrismML's #417 cases `MUL_MAT(pq2_0, m=1, n=1|2, k=1024)` failed 18 / 2 times in 100 runs: one or two outputs, whose
sum of squares (the NMSE denominator) is a dot product that can cancel to near zero, while CUDA quantizes the activations
to q8_1 and the CPU reference to q8_K. `test_mul_mat::err` now floors that denominator for 16 outputs or fewer at
0.05 * k per output, about half of what a k-term dot product of the uniform [-1, 1] test data squares to; a wrong
result still scores ~1. 0 failures in 100 runs after, MUL_MAT 4055/4055.

### Vulkan test-backend-ops leftovers (2026-11-22, A4000)

The three Vulkan failure groups left after the sync, none of them tolerance noise:
- ELEM_CHAIN_FUSION self_mul (ERR 0.158): upstream's UNARY + MUL fusion (#27220) took `MUL(silu(x), silu(x))` and read
  its second operand from the unary's output, which the fusion never writes. The matcher now rejects a MUL whose two
  operands are the unary (upstream has the same matcher).
- GATED_DELTA_NET_REPLAY exact=1 (7/14, 1 ulp): the forward state update and the replay loop wrote the same
  `g*S + k*delta`, but the compiler contracted it into an FMA differently at the two sites. Both go through a `precise`
  temporary now; 14/14 over 5 runs, decode GDN speed unchanged on the A4000 (x0.994-1.013). Not measured on RDNA4
  (the 9070 XT is not used for tests); the Vulkan path there is the fallback behind ROCm.
- RMS_NORM_HADAMARD_LOOKAHEAD n_tokens 8/33 (~1e-6 > 1e-7): the error came from the test's stand-in f32 matmul (the
  ssm_alpha/ssm_beta reads), which Vulkan may accumulate in f16, not from the norm + transform. That matmul now asks
  for F32 accumulation (`ggml_prec_set_acc`); asking for F32 activations instead makes Vulkan decline the whole graph.
  54/54 on Vulkan and CUDA.

### State after the 2026-11-22 fixes (A4000)

Vulkan test-backend-ops: 40446/40446. CUDA: 37652 cases passed with no failure before the run was stopped by memory
pressure from other jobs on the box (it had reached FLASH_ATTN_EXT, near the end); ctest all pass apart from the four
environment-only tests (no torch / numpy vocab files / python jinja). test-backend-sched 194/194 on CUDA and Vulkan.

### Vulkan and ROCm

Built here: Vulkan (glslc from shaderc 2026.1) and `ggml-hip` for gfx1201 (ROCm 7.2.3), both clean. CPU + CUDA builds
never compile the Vulkan shaders, so the first Vulkan build found a merge break: our PQ2_0 / PTQ1_0 coopmat1 int8 MMQ
loaders lacked the `in_bounds` argument of upstream #30283.

test-backend-ops on Vulkan runs on the A4000 with only the NVIDIA ICD loaded (`VK_DRIVER_FILES=.../nvidia_icd.json`,
`VK_LOADER_DRIVERS_DISABLE` unset for that process), so the 9070 XT is never touched. Compared op by op with pre-sync
`main` built for Vulkan:

| op | pre-sync main | this branch |
|---|---|---|
| everything else | | 38744/38776 overall before the fix below |
| ADD_RMS_NORM_HADAMARD, MUL_MAT_HADAMARD (rms) | all pass | all pass (were 44/58 and 2 failures: the fused RMS_NORM -> Hadamard pipeline left the new BLOCK_SIZE / UNROLL specialization constants at their defaults, wrong for every row after the first on the NVIDIA driver; now specialized to 512 / 1) |
| RMS_NORM_HADAMARD_LOOKAHEAD | 4 fail (n_tokens 33) | 8 fail (n_tokens 8 and 33); NMSE ~7e-7 against 1e-7, the same with every fusion off: f32 MUL_MAT rounding of the unrelated branch of the graph |
| GATED_DELTA_NET_REPLAY | 7/14 (`exact=1` bit identity) | 7/14, same cases |
| ELEM_CHAIN_FUSION | 1 fail | the same case |

The cm1 int8 MMQ path (RDNA3/4) cannot run on the A4000; it is compile-checked only.

End to end, Bonsai 2 9B PQ2_0 on Vulkan (A4000, `-fa 1`, wikitext-2, ctx 512, 12 chunks) against the pre-sync CUDA logits:
this branch KLD 7.7e-4 +/- 1.1e-4, same top-1 98.2%; pre-sync `main` on Vulkan KLD 1.4e-3 +/- 7.4e-4, 98.4%. Both are the
usual Vulkan-vs-CUDA difference; the fused Hadamard paths are in that graph.

### KLD and speed against pre-sync main (A4000, wikitext-2 valid, ctx 512)

| model | KLD | same top-1 | note |
|---|---|---|---|
| Bonsai 2 27B PQ2_0 | 0 | 100% | bit-identical |
| Bonsai 2 27B PTQ1_0 | 0 | 100% | bit-identical |
| Bonsai 2 9B PQ2_0 (12 chunks) | 0 with FA | 100% | was 3e-4 before the FA rotation became opt-in |
| Bonsai 2 9B PQ2_0, `-fa 0` | 1.3e-3 | | upstream's cuBLAS F16 batched compute-type selection for KQ/KQV; serving uses FA |
| Qwen3-30B-A3B IQ4_XS, `-ncmoe 14` (6 chunks) | 2.2e-3 | 97.8% | PPL ratio 1.003 +/- 0.003; the first divergence is the Q5_K `attn_v` MMQ, and the sync build is the one closer to the CPU backend (layer-0 Vcur mean abs diff to CPU 6.4e-5 vs 1.5e-4, logits 0.064 vs 0.087) |

Speed (llama-bench `-fa 1`, pp512 / tg128). The A4000 throttles thermally under sustained load (93 C, SM clock down
to 1155 of 2100 MHz, reason SW thermal slowdown), so block A/B rounds drift by up to 17% for the same build. The
numbers below alternate the two builds on every repetition (`-r 1`, order flipped each pair, CPU load ~15) and give the
median of the per-pair ratios branch / pre-sync main:

| model | pairs | pp512 | tg128 |
|---|---|---|---|
| Bonsai 2 27B PQ2_0 | 8 | 0.997 | 0.998 |
| Bonsai 2 27B PTQ1_0 | 8 | 1.006 | 0.997 |
| Bonsai 2 9B PQ2_0 | 10 | 1.015 | 1.003 |

PQ2_0 matmuls at the 9B and 27B shapes (N = 512) time the same on both builds (within 1%). An earlier -6% on 9B pp512
did not reproduce. Qwen3-30B-A3B with `-ncmoe 14` is CPU-bound and too noisy to compare this way (+-10% per run).
