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
  (ik_llama.cpp #2641), reasoning-aware prompt matching and checkpoint spill were ported into it. Checkpoints are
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
| server slot choice | upstream slot scheduler | our reasoning-strip similarity in `get_available_slot` and the save/load robustness tweak were dropped | port into `server-slot-sched.cpp` |

SYCL and Metal were merged but not built here (no hardware). The SYCL PQ2_0/PTQ1_0 mat-vec launchers were regenerated
with upstream's `launch_mul_mat_vec_q`.

## Build and test status (at merge commit)

Build: CPU + CUDA (nvcc 12.4, sm_86) Release, every target, no errors. Not built: Vulkan, ROCm, SYCL, Metal.

`ctest -E test-backend-ops` (CUDA runtime fell back to the stub `libcuda`, so CUDA ran on CPU): 92/103 pass. Failures:

| test | cause | status |
|---|---|---|
| test-jinja-py, test-conversion-fp8, test-kv-cache-scales | `numpy` missing in the environment | env |
| test-tokenizers-ggml-vocabs | vocab files not downloaded | env |
| test-kv-stream-cuda-attn, -set-rows | no real CUDA driver in this run (stub libcuda) | rerun with the driver |
| test-generate-models (+ test-llama-context, dependent) | upstream's generator builds every arch; PrismML's `dspark` arch needs `dspark.block_size` | open: skip or seed PrismML-only archs |
| test-gguf | handcrafted-file cases fail (`failed to seek to beginning of data section`) | open: check our gguf changes vs upstream's new cases |
| test-chat | `expected failure for corrupted tool call argument` | open |
| test-drama3-rope | aborts | open |
| test-kv-mean-center | not built: uses the removed `llama_model_saver(arch, ctx)` | open |

test-backend-ops (A4000) and quasar-gate were not run yet.
