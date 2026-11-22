# ik_llama.cpp triage, wave 2: server / speculative / checkpoint fixes

Range: ik `main` 35e0be560 (#2823) .. 308fb08df. Eight commits in scope (the other 30 in that range are
model, quant and kernel work covered by the main triage in `IK-TRIAGE.md`).
Branch `feat/ik-w2-server`, off `feat/ik-ports-2026-11` e60830f1f. ik is MIT: ports are our own code,
credited "ported from ik_llama.cpp PR #NNNN". Nothing here was run on a GPU (the box is switching GPUs);
every run below is CPU only (`-ngl 0`, build `-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF`).

Why so few ports: ik's server is not ours. ik keeps its own `apply_checkpoint()`, a text-level prefix matcher
(`find_common_text_token_prefix`), banned-string buffers and a `llama_ckpt_data` rewind API. Our `tools/server`
is upstream-derived: exact-token prefix matching, one `n_past`, `common_prompt_checkpoint`. Four of the eight
bugs (#2827, #2772, #2867, #2824) exist only because of ik-side machinery we do not have.

## Verdicts

| # | ik commit | item | verdict | evidence |
|---|---|---|---|---|
| 1 | fff8dcbd0 #2827 | duplicate tokens when restoring checkpoints | **ALREADY-FIXED (by design)**, regression test added; B9 spill hook does not share the bug | see 1 below; `tests/test-server-quasar-cache.cpp` "restore never reaches past the shared prefix"; live probe, RAM and disk restore, `cache_n + prompt_n == prompt_tokens` |
| 2 | 762eca65b #2828 | EOG tokens in generated text with `--special` | **PORTED** `c315ff5bd`, with a `preserved_tokens` exemption | bug reproduced on the baseline binary, fixed on the new one, see 2 below |
| 3 | ccc66a366 #2772 | banned strings with speculative decoding, recurrent models | **NOT-APPLICABLE** (feature absent), SKIP | `grep -ri banned` over the tree hits only CONTRIBUTING.md; ik's diff is 100% banned-string machinery, see 3 |
| 4 | 0c24daf7b #2853 | `--ngram-file`, n-gram tables from a separate GGUF | **SKIP** (not our n-gram speculation; narrow file layout; public struct change) | see 4 |
| 5 | 8a9bf106e #2867 | do not disable FA with LoRA | **NOT-APPLICABLE** (we never had the restriction) | `grep -rin "flash.*lora\|lora.*flash"` over src, common, tools: nothing; `llama_set_adapters_lora` is called from `common_set_adapter_lora` (common/common.cpp:1712) with no flash_attn check |
| 6 | d4c9bc8fd #2838 | reset draft offload defaults | **ALREADY-FIXED for the server/MTP path; PORTED the residual in `llama-speculative`** `bfc897ded` | see 6 |
| 7 | ae7e9b5e0 #2841 | llama-bench: common options, loader for `-ncmoe` | **SKIP** | see 7 |
| 8 | 2af2f5500 #2824 | CUDA graphs with Hadamard rotations | **NOT-APPLICABLE**, no CUDA change; GPU check done 2026-11-22 (graphs captured, output identical) | see 8 |

## 1. #2827, duplicate tokens after a checkpoint restore

ik's bug: its cache/prompt matcher is text-level (`find_common_text_token_prefix`, `get_common_prefix_first_n`),
so a restored checkpoint can leave `n_past` (cache index) greater than `n_past_prompt` (prompt index). The server
keeps the cache up to `n_past` but resumes the prompt at `n_past_prompt`, so the tokens in between are decoded twice.

Ours cannot get there:

- One `n_past`, and the prefix is an exact token compare: `server_tokens::get_common_prefix`
  (`tools/server/server-common.cpp:819`), used at `server-context.cpp:4127`. `n_prefix = n_past` (`:4212`) is
  therefore a prefix on which cache and prompt hold the same tokens.
- A RAM checkpoint is only offered when `cur.pos_max <= pos_next` (the search lambda, `server-context.cpp:4276-4287`), and the restore
  sets `n_past = min(size_up_to_pos(pos_next), ckpt->n_tokens)` (`:4326`), i.e. never beyond the checkpoint
  and never beyond `n_prefix`.
- Checkpoints that reach past what survives are erased after the search, and are not spilled:
  `if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) ... erase` (`:4344-4353`). This is what ik #2827
  adds ("drop checkpoints invalidated by a rewind", "never spill invalid entries"); on a full reset
  `pos_next = 0` makes the same loop clear them all.
- B9 spill hook (`:4294-4306`): `ckpt_spill.find(slot.prompt.tokens.get_tokens(), n_prefix, ...)` asks for an entry
  with `n_tokens <= n_prefix` (`server-quasar-cache.h:110`: `e.n_tokens > n_max` is skipped) whose token hash
  matches the cache tokens, then goes through the same `n_past = min(...)` line. So the disk restore cannot keep
  cache tokens the new prompt lacks either. Entries erased as invalidated are not written to disk.

Tests:

- Unit: `test-server-quasar-cache` 29 tests / 112 assertions pass (new test: n_max below the longest entry, restored
  `n_tokens <= n_max`, a cache that diverged inside an entry's span only matches the shorter entry).
- Live probe, Ternary-Bonsai-2-2B PTQ1_0 (qwen35 hybrid, recurrent), CPU, `-b 128 -ub 64 -cms 16`, chat requests
  A = [user U1 (120 words), assistant, user X], B = [U1, assistant, user Y]: B shares U1 and the assistant turn
  with A and diverges in the last user message, where the server keeps a checkpoint.
  RAM: A 408 prompt tokens `cache_n=0`; B 407 tokens `cache_n=385 prompt_n=22` (restored checkpoint
  n_tokens=385, 385+22 = 407, the checkpoint at 404 beyond the shared prefix was erased); repeat of B `cache_n=403
  prompt_n=4`.
  Disk (`-ctxcp 1 --cache-spill-dir`, so the n_tokens=385 checkpoint is spilled when the next one is made): B
  `cache_n=385 prompt_n=22`, log "restored spilled context checkpoint (n_tokens = 385, n_past = 385)", the RAM
  checkpoint at 404 erased and not spilled.
  Baseline binary (before the commits of this branch); the code under test is unchanged by them.

## 2. #2828, EOG text with `--special`

Reproduced on the baseline binary (Ternary-Bonsai-2-2B, CPU, `--special --jinja`, greedy):

| request | before | after (`c315ff5bd`) |
|---|---|---|
| `/completion` | `OK<|im_end|>` | `OK` |
| `/v1/chat/completions` message content | `OK<|im_end|>` | `OK` |
| `/completion` with `preserved_tokens: ["<|im_end|>"]` | `OK<|im_end|>` | `OK<|im_end|>` (kept) |
| `/completion` `return_tokens` | `[3793, 248046]` | `[3793, 248046]` |
| streaming | not run | content chunks `"OK"`, `""`, `""`, no marker |
| `stop` string `"five"` | not run | `stop_type=word`, content `one two three four ` (stop handling unaffected) |

Differences from ik's change: ik clears the text of every EOG token; we keep the piece of a token the request put
in `preserved_tokens` (the markers a chat template's parser needs; they are rendered with `special=true` even
without `--special`, `server-context.cpp:4867-4869`). Without `--special` a CONTROL-typed EOG token already renders
as an empty piece, so the default behaviour does not change for the usual vocabularies; EOG tokens typed
USER_DEFINED are now hidden too. Not run: tool-call parsing of a model whose EOG token is also a tool end marker
(no such model on this box); the `preserved_tokens` exemption is there for it.

Not a pure unit test: the logic lives in a private member of `server_context_impl::process_token`, there is no
model-free harness for it, and the pytest suite in `tools/server/tests` needs a downloaded model. The live run above
is the regression evidence.

## 3. #2772, banned strings with speculative decoding

The commit is entirely ik's string-ban feature: `can_ban_phrases`, `positional_ban_set` passed into
`common_sampler_sample_and_accept_n`, a token buffer with `n_buffer`, rewind checkpoints
(`llama_rewind_ckpt_*`, `llama_ckpt_data` gaining `pos2`), and the matching DSV4 call-site renames. We have no
banned-string feature (no sampler parameter, no server field, nothing in the webui). Nothing to fix.
Our own stop-string handling in `process_token` stops the slot, so no recurrent state has to be rolled back.
If banned strings are ever wanted, build them on the GDN replay (F14, `docs/quasar/GDN-REPLAY.md`) rather than on a
rewind-checkpoint API; that would be a feature, not a port.

## 4. #2853, `--ngram-file`

Despite the name this has nothing to do with n-gram speculation (`common/speculative.cpp` ngram / suffix types).
It loads the sparse per-layer-token-embedding / Engram tables of ISTA-DASLab's GSQ-RCO quantizations from a
separate GGUF that all quantizations of one model share, either as the missing shard `split.no` or as an extra file.
Why not ported:

- Value: only for those file sets (ik names Qwen3.8-Flash-Next; its DeepSeek-V4.1 layout is the mainline
  `per_layer_token_embd` one, which ik does not read yet). We have no such files and no model in our matrix needs it.
  The existing split loader already works when the shard sits next to shard 1 under its own name (or is symlinked).
- Cost: a new field in `llama_model_params` (public struct, our ABI table), a change to `llama_model_loader`'s
  constructor and shard bookkeeping (ours is upstream's loader, not ik's `weights.emplace_back` one, so it is a
  re-implementation, not a patch), a CLI flag. Not testable here without a split GGUF whose table shard is in
  another directory.
- Revisit if an ISTA-DASLab table GGUF shows up that we actually run; the diff in ik is ~70 loader lines.

## 5. #2867, FA with LoRA

ik removed an `ik`-side guard (`llama_lora_adapter_set` returned -1 when flash attention was on). We never had it:
LoRA is applied through `build_lora_mm` on the weight matmuls, outside the attention kernel, and no code path
mentions flash attention in the adapter code (`src/llama-adapter.*`, `common_set_adapter_lora`). Not run at runtime
(no LoRA adapter GGUF on the box); the claim rests on the absence of the check plus the graph structure.

## 6. #2838, draft offload defaults

ik bug: the draft model was loaded with a copy of the target's params, so `-ncmoe`, `-ot`, the offload policy
and the MoE cache leaked into it (MTP was special-cased, other drafts were not).
Ours, server and `common_init` path: `common_base_params_to_speculative()` (`common/speculative.cpp:4221`)
replaces `tensor_buft_overrides` with the draft's own list when there is a draft model (`:4237`; `-cmoe` / `-ncmoe`
only append to `params.tensor_buft_overrides`, `common/arg.cpp:2864-2877`, and the draft has `-cmoed` /
`-ncmoed`, `:4435-4448`), and zeroes `moe_cache_size` and the expert residency tiers (RAM, blob, VRAM). With no
draft file (MTP head in the target file, ngram) the draft context shares the target model's weights, so there
is nothing to place.

Residual (ported, `bfc897ded`): `examples/speculative/speculative.cpp` reuses the target's `params` for the draft
and only swapped the tensor list, so the MoE cache and the expert tiers leaked. The resets are now one helper,
`common_speculative_reset_draft_offload_defaults()`, called from both places.
Test: `test-speculative-draft-params` (new, 3 cases) passes; with two of the resets commented out it aborts on
`p.moe_cache_size == 0`.

Left alone on purpose: `-ser Kmin,t` (B5) is inherited by a draft model, like every other cparam. A MoE draft
with expert reduction is lossy only in the draft, which the target verifies, so it is a quality knob and not
a correctness issue. Say so if you want it cleared for separate draft models too.

## 7. #2841, llama-bench

A 384-line rewrite of ik's `llama-bench` onto its `gpt_params` plus `common_vram_tracker` / `common_rss_hwm_mib`
helpers, and `printf` -> `LLAMA_LOG_INFO` in ik's own `ncmoe` loader path (`ml.ncmoe`, which we do not have).
Ours: upstream's `tools/llama-bench` already takes `-ncmoe/--n-cpu-moe` (`llama-bench.cpp:476`, `:755`) and
we have our own `-ser` there. A common-options rewrite is not cheap and the gain is convenience. SKIP.

## 8. #2824, CUDA graphs with Hadamard rotations

ik's hunk teaches `check_node_graph_compatibility_and_refresh_copy_ops` to look through a `GGML_OP_HADAMARD` node
sitting between its fused `GGML_OP_MOE_FUSED_UP_GATE` and the following quantized `MUL_MAT_ID`. Neither op exists in
our ggml (`GGML_HINT_SRC0_IS_HADAMARD` on a plain `MUL_MAT` is all there is, `ggml/include/ggml.h:490`; the TurboQuant
rotation is built from it since 4ebf3a90e).

Where our capture is decided: `ggml_cuda_graph_check_compability` (`ggml/src/ggml-cuda/ggml-cuda.cu:4413`). It only
rejects (a) kv-stream nodes that are not mirrorable and (b) a `MUL_MAT_ID` that needs a stream sync
(`ggml_cuda_mul_mat_id_needs_sync`, `:4462`, the `[TAG_MUL_MAT_ID_CUDA_GRAPHS]` rule). There is no per-op whitelist, so
a rotation `MUL_MAT` is not rejected. The rotation kernel (`ggml_cuda_op_fwht`, call at `:3308`, `fwht.cu`) has no
`cudaMemcpy`, `cudaMalloc` or stream synchronisation. No code change; nothing to compile.
GPU validation done 2026-11-22 (A4000): Ternary Bonsai 2 9B PQ2_0 (`prism.hadamard` rotations, block 4096),
`llama-completion -fa 1 -ctk q8_0 -ctv turbo3 --temp 0 -n 48` with `GGML_CUDA_GRAPH_DEBUG=1`: no "disabling CUDA graphs"
line, 46 graphs reused, and the text is byte-identical to the run with `GGML_CUDA_DISABLE_GRAPHS=1`.

## What was not verified

- Nothing on a GPU: items 2, 6 touch no device code; item 8 is a code reading.
- Item 2: no tool-calling model with an EOG tool-end marker was available; the `preserved_tokens` exemption is
  reasoning, covered only by the `<|im_end|>` preserved probe.
- Item 1: the live probe used a recurrent (hybrid) model; a pure-SWA model and `--cache-ram` prompt-state loads
  were not exercised, and cache reuse (`--cache-reuse`) on a non-recurrent model was not run.
- Item 5: reading only, no LoRA adapter available.
- Builds: one CPU build (`-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF`, Release, `-j 8`); the machine was at
  load average 20-60, so no timings are quoted.
