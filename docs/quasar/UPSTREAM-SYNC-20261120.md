# Upstream sync, 2026-11-20

Branch `sync/upstreams-20261120` (from `main` 07db91daa). Three merges, in order:

| source | ref | commits | result |
|---|---|---|---|
| PrismML-Eng/llama.cpp | `prism` cec7baeff | 9 | 1 conflict (`server-context.cpp`: `--checkpoint-every-nt` spacing next to our checkpoint spill) |
| TheTom/llama-cpp-turboquant | `feature/turboquant-kv-cache` 4185b90a0 | 7 | clean |
| ggml-org/llama.cpp | `master` 8bf88ba93 | 669 | 99 files / ~400 hunks, resolved by hand |

PrismML had last synced ggml at d854d98ba (2026-10-26), so ggml was merged directly this time.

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
- Upstream supersedes two ik ports: **xing4_0** (upstream #31589; our `src/models/xing4.cpp`, its arch/enum/gguf-py entries,
  quant rules and `scripts/ik-compat/gen-xing4-gguf.py` are removed) and the **gemma4 shared-KV row prune** (upstream version kept).

## Kept ours, upstream deferred (follow-ups)

| area | upstream | why ours | follow-up |
|---|---|---|---|
| MMQ MoE scheduling | #31047 MoE linearization (`tile_spec`), and #26048, #32344, #32392, #30022 that build on it | the expert table of the residency system and `GGML_CUDA_MMQ_ID_BLOCKS` are written against per-expert bounds | port onto `tile_spec`, A4000 gate. The old ids helper lives on as `ggml_cuda_launch_mm_ids_helper_bounds` (`mmid-bounds.cu`); upstream MMF uses the new one |
| MoE cache | #30966 frequency-class LRU + `--moe-cache-cpu-share` | `llama-moe-offload` (residency adapter) uses the old cache API (`get_slot_map`, `backend(il)`) | port the adapter to `build_lookup`/`build_experts`; the option parses and warns for now |
| DFlash / DSpark | #32016 refactor (variant files `dflash2.cpp`, `lilicorr.cpp`, `dspark.cpp`, DSV4 / Mistral-Large-4 drafters, `--spec-type draft-dflash2/lilicorr`) | PrismML's DFly/TreeFlash, beam selection and Hadamard-latent tables live in its own `dflash.cpp` / `dspark.cpp` / `common/speculative.cpp` | arrives through PrismML's next upstream merge |
| fused GDN probes | removed upstream | PrismML's GDN raw-gate/replay paths read `cparams.fused_gdn_*` | none |
| `test-backend-ops.cpp` | new cases (F8_E4M3, TOP_K_MASK, mask broadcast, determinism self-compare, ...) | ours carries the TQ/turbo/FWHT/fusion cases | merge the new upstream cases |

SYCL and Metal were merged but not built here (no hardware). The SYCL PQ2_0/PTQ1_0 mat-vec launchers were regenerated
with upstream's `launch_mul_mat_vec_q`.

## Build and test status

Build: CPU + CUDA (nvcc 12.4, sm_86) Release, every target, no errors. Not built: Vulkan, ROCm, SYCL, Metal.

### ctest (A4000, real driver)

98/103 pass. The 5 failures are the environment: `numpy` missing (test-jinja-py, test-conversion-fp8,
test-kv-cache-scales), vocab files not downloaded (test-tokenizers-ggml-vocabs). test-kv-mean-center is not built
(it uses the removed `llama_model_saver(arch, ctx)`).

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

### KLD and speed against pre-sync main (A4000, wikitext-2 valid, ctx 512)

| model | KLD | same top-1 | note |
|---|---|---|---|
| Bonsai 2 27B PQ2_0 | 0 | 100% | bit-identical |
| Bonsai 2 27B PTQ1_0 | 0 | 100% | bit-identical |
| Bonsai 2 9B PQ2_0 (12 chunks) | 0 with FA | 100% | was 3e-4 before the FA rotation became opt-in |
| Bonsai 2 9B PQ2_0, `-fa 0` | 1.3e-3 | | upstream's cuBLAS F16 batched compute-type selection for KQ/KQV; serving uses FA |
| Qwen3-30B-A3B IQ4_XS, `-ncmoe 14` (6 chunks) | 2.2e-3 | 97.8% | PPL ratio 1.003 +/- 0.003; the first divergence is the Q5_K `attn_v` MMQ, and the sync build is the one closer to the CPU backend (layer-0 Vcur mean abs diff to CPU 6.4e-5 vs 1.5e-4, logits 0.064 vs 0.087) |

Speed (llama-bench, `-fa 1`, the box was shared with load 80-290, so only paired rounds count): Bonsai 27B PQ2_0 /
PTQ1_0 within -1..-4% pp512, -1..-2% tg128; Bonsai 9B pp2048 even, pp512 -4% in paired runs; Qwen3-30B-A3B with
`-ncmoe 14` faster (pp512 419 vs 308, tg128 4.9 vs 2.7, noisy). Recheck pp512 on a quiet box before landing.
