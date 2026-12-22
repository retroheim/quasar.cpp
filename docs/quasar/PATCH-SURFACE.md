# quasar.cpp patch surface

What this fork changes on top of its sources, why, and which side wins when a sync conflicts.
Read this before resolving any conflict from `scripts/sync-upstreams.sh merge`.

quasar.cpp is built as:

1. **PrismML** `prism` (github.com/PrismML-Eng/llama.cpp) — the base. It carries upstream
   ggml-org/llama.cpp and adds the Prism quants (PQ2_0, PTQ1_0), FWHT/Hadamard kernels, Hopper
   kernels, GDN replay and the GPU MoE expert cache.
2. **TheTom turboquant** `feature/turboquant-kv-cache` (github.com/TheTom/llama-cpp-turboquant) —
   merged on top (merge commit `6cc60d6d6`). TurboQuant KV cache, TQ weights, ConvRot, kv-stream.
3. **Ports** from ik_llama.cpp and ideas from InferSSD, done as our own commits (never merged).
4. **quasar features**: tiered expert residency (`feat/expert-residency-*`), sync infrastructure.

Sources and licenses:

| source | how it enters | license | notes |
|---|---|---|---|
| ggml-org/llama.cpp | through PrismML (`--with-ggml` for a direct merge) | MIT | |
| PrismML-Eng/llama.cpp `prism` | git merge (first) | MIT | |
| TheTom/llama-cpp-turboquant | git merge (second) | MIT | |
| ikawrakow/ik_llama.cpp | ported as our own commits | MIT | credit ik_llama.cpp (Iwan Kawrakow) in commit messages |
| wici-ai/inferssd | ported as our own commits | Apache-2.0 | keep the Apache-2.0 header and NOTICE attribution on every lifted file |
| GPL/AGPL projects (KoboldCpp, croco.cpp, esobold, FATE, ...) | ideas only, clean-room | GPL/AGPL | never copy code; see Porting rules |

ggml-org master arrives through PrismML. Merge it directly only with `--with-ggml`, and only
when PrismML lags far behind.

## Rule for new work: new files + thin hooks

Every line we change in a file owned by a source fork is a potential conflict on every sync.

- Put feature logic in **new files** (`src/llama-expert-*.cpp`, `ggml/src/ggml-cuda/<feature>.cu`,
  `tools/<tool>/`), named so they can never collide with upstream additions.
- Touch upstream-owned files only for **hooks**: a call, a struct field, an enum value, a switch
  case, a CMake source list entry. Keep each hook a few lines and greppable (name the feature in a
  short comment).
- New enum values (ggml types, ops, ftypes, CLI options) go at the **end** of the enum or in a
  reserved numeric range, never in the middle of an upstream sequence.
- Port features from hard forks (ik_llama, InferSSD) as our own commits; do not add them as merge
  sources.
- When a port has to change an upstream function body, record it in the table below.

## Porting rules

- **Permissive sources (MIT, Apache-2.0):** port code directly. Keep the original copyright and
  license header on lifted files (Apache-2.0 files keep their header and need a NOTICE entry), and
  name the source project and commit in the commit message.
- **GPL / AGPL sources (KoboldCpp, croco.cpp, esobold, FATE, and anything else copyleft):** ideas
  only, through a clean-room process:
  1. One agent or person reads the copyleft source and writes a **behavioral spec** in
     `docs/quasar/specs/` or a scratch area: what the feature does, inputs, outputs, edge cases,
     observable behavior. No code and no pseudocode copied or paraphrased from the source.
  2. A **different** agent or person who has never seen the copyleft source implements from the
     spec alone.
  3. The commit message says `idea from <project>, clean-room implementation`.
- Never paste GPL or AGPL code into the tree, including tests, shaders and scripts.
- Non-commercial or unclear licenses: treat like GPL until the license is confirmed.

## Which side wins

| area | files | origin | license | why we diverge | wins on conflict |
|---|---|---|---|---|---|
| ggml core / ABI (`ggml.h`, `ggml.c`, `gguf-py/constants.py`, `llama.h` ftypes) | 6 | turboquant | MIT | turbo/TQ/ConvRot types, `GGML_OP_TURBO_WHT`, ftype names | **merge both**; numeric IDs follow the ABI table below, never renumber |
| CPU / quants | 7 | turboquant | MIT | turbo/TQ/ConvRot quantize, dequantize and vec_dot; grouped quantized-KV FA | PrismML for shared code; keep turbo/TQ/CR additions |
| ggml backend / scheduler | 4 | turboquant | MIT | TheTom MoE-cache provider registry (dormant; expert residency will remove it) | PrismML |
| CUDA / HIP | 116 | turboquant (+6 quasar) | MIT | turbo FA vec/MMA instances, TQ MMVQ/MMQ, ConvRot, moe-devsort, kv-stream partials; fused turbo MMA decode port (`a9db4156d`) | PrismML for kernels it owns (MMA, MMQ templates, FWHT, Hopper); keep turbo/TQ dispatch and instances |
| Vulkan | 23 | turboquant (+3 merge) | MIT | turbo/TQ dequant, FA, set_rows, turbo_wht; f32 accumulation for quantized KV in FA | PrismML for pipeline creation; keep turbo/TQ paths |
| Metal | 19 | turboquant (+9 merge) | MIT | TheTom monolithic `ggml-metal.metal` ported into PrismML's split `kernels/` layout | PrismML layout; turbo kernels stay in `kernels/turbo*.metal`, `kernels/fa_*turbo.metal` |
| SYCL | 34 | turboquant | MIT | turbo set_rows/FA, Arc B70 launch geometry | PrismML |
| KV cache / memory | 15 | turboquant | MIT | turbo KV types, head padding, rotation tensors, layer-adaptive types, kv-stream arena | **merge both**; attention rotation policy below |
| llama runtime / API | 15 | turboquant | MIT | decode phase API, kv-stream, turbo FA auto-enable, effective KV type getters | PrismML for MTP chain, GDN replay, MoE cache |
| models / loader | 6 | turboquant | MIT | TQ/ConvRot ftype names and type maps, kv-stream ctor args | PrismML (upstream models are newer) |
| common / CLI | 9 | turboquant (+6 quasar) | MIT | turbo cache types, kv-stream arena, adaptive MTP; suffix-tree speculation (`73d5a3f10`, `650922771`) | PrismML for arg structure; keep our flags |
| tools / examples | 38 | turboquant (+5 quasar) | MIT | llama-bench turbo names, kv-stream-bench, quantize TQ/CR, server Anthropic effort, turboanchorkv; sweep-bench (`5fe234372`) | PrismML; keep tool additions |
| tests | 16 | turboquant | MIT | turbo/TQ/CR test-backend-ops cases, fusion guards, kv-stream tests | merge both |
| python / conversion | 7 | turboquant | MIT | constants for turbo/TQ/CR, laguna `DECODER_ARCH` key | PrismML for converters; keep constants |
| CI / packaging, docs, scripts | 27 | turboquant | MIT | TheTom release workflow, docs | PrismML (private repo has no runners) |
| `README.md`, `docs/quasar/assets/` | 3 | quasar | MIT | Quasar's own README and banner replace PrismML's fork notice | **ours**; on sync take `--ours` for `README.md`, then port any PrismML model-file guidance into the Quick start note |

### Decisions that a sync must not undo

- **Duplicate features resolve to PrismML.** GDN rollback replay (`ggml_gated_delta_net_replay`;
  TheTom `emit_mode` dropped), MoE expert cache (`moe_cache_size`; TheTom `moe_cache_mode`, expert
  heat and CUDA/Vulkan/Metal providers dropped), MTP chain (ARC-LAB `n_steps`), lazy-read naming
  (`llama_lazy_mode`), session versions 11/4.
- **GDN stays PrismML's against upstream's replay (#31669).** The 12-09 sync recorded `d35dc4d9e` with `-s ours`; every
  later upstream GDN hunk (Vulkan chunked/cm2 replay, SYCL/WebGPU replay, CUDA GDN prologue fusion, in-place recurrent
  reads) keeps quasar's side until an A4000 KLD/prefill comparison decides (`docs/quasar/UPSTREAM-SYNC-20261209.md`).
  DFlash/DSpark stay PrismML's too (upstream's #32016 `dflash2.cpp`/`lilicorr.cpp` stay out).
- **Expert table slot.** Upstream's `ggml_mul_mat_id_ext` keeps quantization scales in `src[3]`/`src[4]`, so the
  `MUL_MAT_ID` expert table lives in `src[GGML_MAX_SRC - 1]`; read it only through `ggml_mul_mat_id_get_expert_table()`.
- **Weight scales** follow upstream #28898 (`model.w_scales`, `build_lora_mm(w, cur)`, `ggml_mul_mat[_id]_ext`); do not
  bring back per-weight `*_s` arguments.
- **Estimated imatrix** (`llama-quantize --estimate-imatrix`, ik_llama.cpp #2862, own code in
  `src/llama-quant-estimate.{h,cpp}`, `docs/quasar/IK-TRIAGE-W2-QUANT.md`). Hooks in `llama-quant.cpp`:
  `llama_quant_estimate_from_weights` (one extra pass on its own loader) and the per-tensor combine in the
  main loop, `llama_model_quantize_params::estimate_imatrix` (trailing field), the "collapses without an
  imatrix" warning. Also in `llama-quant.cpp`: `tensor_requires_imatrix` no longer exempts a token
  embedding / output tensor whose type hard-requires an imatrix (IQ2_XXS, IQ2_XS, IQ1_S), which used to
  end in `GGML_ASSERT(imatrix != NULL)` (SIGABRT) for a tied embedding under `--pure`. Default off.
- **Context checkpoint spill** (`--cache-spill-dir`, ik_llama.cpp #2446 idea, own code in
  `tools/server/server-quasar-cache.{h,cpp}`, `[TAG_QUASAR_CKPT_SPILL]`). Hooks in upstream-owned
  files: `server_prompt_cache::spill` + the `copy_kept` call in `server-task.cpp`; in
  `server-context.cpp` the `ckpt_spill` member, `spill_checkpoint()` calls in `create_checkpoint()`
  and the disk lookup in the checkpoint search of `update_slots()` (the `it` -> `ckpt` pointer
  rewrite). Default off; with the flag unset every hook is a no-op.
- **Prompt cache restore beside idle slots** (own, `[TAG_QUASAR_UNIFIED_RESTORE]`): with `--kv-unified`
  a restore from the RAM cache needs cells the idle slots hold. `server_prompt_cache::load()` in
  `tools/server/server-slot-sched.{h,cpp}` takes the entry out of `states` before restoring, calls the
  caller's `make_room` callback (which saves and clears the idle slots when the cells would not fit), and
  puts the entry back whole when a restore fails. In `server-context.cpp`: the callback and one retry in
  `update_prompt_cache()`, `clear_idle_slots_for_restore()`, the clear of the slot after any failed
  restore, and the save before the purge in `try_clear_idle_slots()`. Test
  `test_completion_unified_restore_beside_idle_slot`. Keep the hooks on a sync.
- **Unified KV admission** (own, `[TAG_QUASAR_UNIFIED_ADMIT]`): with `--kv-unified` every slot reports
  the full context while the slots share its cells. Two agent sessions of ~160K and ~150K tokens on a 256K
  cache overflowed it mid-prefill: both requests failed ("Context size has been exceeded") and both slots
  were cleared. In `server-context.cpp`, `unified_kv_admits()` defers a task while the running slots'
  prompts plus their remaining `max_tokens` would not leave room for its prompt plus its own budget (a task
  always starts when no other slot runs). After `update_prompt_cache()` (whose restore must go first: a save
  could evict the entry it restores), `unified_kv_make_room()` saves and clears the idle slots that would
  still overflow. Test `test_completion_unified_waits_for_room`.
- **Stream headers while queued** (own, `[TAG_QUASAR_STREAM_EARLY_HEADERS]`): upstream holds a streamed
  response's headers until the first result, so a request queued behind busy slots or prefilling a long
  prompt sends nothing for minutes; opencode drops it after 5 minutes ("Timed out waiting for response
  headers") and retries. `handle_completions_impl()` waits for the first result for one `sse_ping_interval`
  at most, then starts the stream with an SSE ping; the ping loop carries it, a later error is an SSE error
  event, and a result with null JSON sends nothing. Test `test_completion_stream_headers_while_queued`.
- **Nearest reasoning effort** (own, `[TAG_QUASAR_EFFORT_NEAREST]`): upstream #32332 answers an effort
  level the template raises on with 400, which pre-empted `--reasoning-effort-allow`/`-fallback`.
  Without that flag the level becomes the nearest one the template accepts on none < minimal < low <
  medium < high < xhigh < max (a tie goes to the higher: the client asked for at least that much), via
  `server_nearest_reasoning_effort()` in `server-common.{h,cpp}`; with it, the allow list and fallback
  decide. Bonsai 2 accepts low, medium, xhigh (its default), and opencode sends "high", which becomes
  xhigh. `test_reasoning_effort_rejected_by_template` asserts the mapping.
- **Sleep keeps the prompt cache** (own, `[TAG_QUASAR_SLEEP_KEEPS_CACHE]`): `--sleep-idle-seconds` frees
  the model and contexts (VRAM) while `/health`, `/props`, `/models` and `/metrics` answer without waking
  it, so a poller cannot keep a GPU busy. Upstream `load_model()` built a new prompt cache on every wake and
  the slots' states died with their contexts, so each wake re-processed the whole agent prompt (160K
  tokens: 7 minutes on a 9070 XT, half an hour on an A4000). `handle_sleeping_state()` now saves the slots
  to the prompt cache before `destroy()`, and `load_model()` keeps an existing cache (same model, same
  params, host memory only). Test `test_server_sleep_keeps_prompt_cache`.
- **A failed wake stays asleep** (own, `[TAG_QUASAR_SLEEP_WAKE_FAIL]`): upstream aborts with "failed to
  reload model after sleeping" when the wake cannot load the model (a game holding the 9070 XT's VRAM).
  `handle_sleeping_state()` frees the partial load and returns false; sleep callbacks return bool, and
  `server_queue::start_loop()` then stays asleep and counts the failure, so `wait_until_no_sleep()` returns
  false and `server_res_generator` throws `server_unavailable_error` (`server-common.h`), which `ex_wrapper`
  in `server.cpp` answers with 503 (the realtime socket gets an error event). The next request tries again.
  Test `test_server_sleep_wake_failure_stays_asleep`.
- **Disk prompt cache** (upstream #32303, open, ported on 2026-11-25 from its 11-15 head; `--cache-disk`,
  `--cache-disk-max-size`): states dropped from the RAM cache, and all of them on sleep and shutdown, go to
  `{compat}-{hash}.cache` files and come back after a restart. The PR predates #32434 and #28992, so on top of it:
  `server_prompt` keeps both `lora` (#32434) and the PR's sticky `lora_changed`; `server_prompt_cache::load()`
  takes `n_ctx_slot` and asks the disk before `find_better()`, with the startup lora config in
  `server_prompt_cache::lora_init` (set on every load: a reload makes new adapter pointers);
  `flush_prompt_cache()` runs before `destroy()` on sleep and shutdown, not inside it, since after a failed wake
  the slots point to freed contexts; the compat id adds the KV policy (CLI and env aliases), the draft KV types
  and the speculative types. Tests: `test_cache_disk.py` (the PR's, plus `test_cache_disk_sleep`). When upstream
  merges #32303, take its version and keep these three points.
- **Prompt divergence log** (own, `[TAG_QUASAR_PROMPT_DIVERGENCE]`): `log_prompt_divergence()` in
  `server-context.cpp`, called once per launched task: a prompt of 8K+ tokens that keeps less than half of
  the best match among the slots and the prompt cache logs the position and the text on both sides, so a
  client rewriting an early part of its prompt shows up in the log (one opencode turn kept 3725 of 161609
  cached tokens).
- **Cache consulted when it holds a better entry** (upstream #28992 via PrismML 83b7043be; replaced
  `[TAG_QUASAR_CACHE_SHORT_MATCH]` in the 2026-11-25 sync): `select()` in `server-slot-sched.cpp` reads the prompt
  cache only when the chosen slot would lose most of its own tokens, so after a subagent (whose prompt is mostly
  the agent's shared system prompt) the agent re-processed 90K tokens. `server_prompt_cache::find_better()` /
  `has_better()` (quasar's selection loop with the lora filter and reasoning-aware matching, factored out of
  `load()`) let the task launch in `server-context.cpp` run the cache update whenever the cache holds a better
  match. Test `test_completion_cache_beats_short_slot_match`. On a ggml sync, upstream's version lands in its own
  `server-slot-sched.cpp`: keep quasar's.
- **EOG text stays out of the response** (ik_llama.cpp #2828): `process_token()` in
  `tools/server/server-context.cpp` clears `text_to_send` of an end-of-generation token unless it is in
  the request's `preserved_tokens`. Upstream renders the piece with `--special`. Keep the hook on a sync.
- **Stop inside an accepted draft** (upstream #32771, open, ported as is on 2026-11-25): accepted draft
  tokens were cached before `process_token()` ran, so a stop at one of them left the stop token and the
  tokens after it in the slot, and the next turn diverged there. The speculative accept step in
  `server-context.cpp` now trims them and calls `seq_rm` once, at the final position. When upstream merges
  #32771, take its version.
- **Draft offload reset** (ik_llama.cpp #2838): `common_speculative_reset_draft_offload_defaults()` in
  `common/speculative.{h,cpp}`, called by `common_base_params_to_speculative()` and by
  `examples/speculative/speculative.cpp`; test `tests/test-speculative-draft-params.cpp`.
- **MoE cache** (upstream ClassLRU #31233 + CPU share #30966 since 2026-11-21): upstream's `moe_cache_lru` lives in
  `src/llama-moe-cache-lru.h` (moved out of `llama-moe-cache.cpp`, plus the SLRU mode behind `--moe-cache-policy`,
  marked `quasar`) so `tests/test-moe-cache-policy.cpp` drives the production code. Other quasar hunks in
  `src/llama-moe-cache.cpp`, marked `quasar`: the budget clamp, `init_uploads` (pinned experts / staging), the staged
  copy in `copy`, `max_batch` 16 with its env, `get_stats`, the `slru` constructor argument. Graph side: our
  `llama_moe_offload` adapter calls `build_lookup` / `build_experts` (`src/llama-moe-offload.cpp`), `build_moe_ffn`
  wraps the expert FFN in a `build_experts` lambda. If a sync conflicts in `llama-moe-cache.cpp` on `moe_cache_lru`,
  take upstream's body and apply it to the header, keeping `promote` / `place` / the SLRU branch of `victim`.
- **gemma4 computes only the output rows in the KV-shared layers** (ik_llama.cpp #2837, graph part;
  `src/models/gemma4.cpp`, `prune_shared`). If upstream lands its own version of the TODO there,
  take theirs and keep `test-llama-archs --shared-kv-prune`. The MTP part of #2837 is not ported
  (the gemma4 assistant still takes the target hidden state of every prompt token).
- **Ripple / `ricursive`** (ik_llama.cpp #2852): new `src/models/ricursive.cpp`; hooks are the arch
  enum + name, `LLM_KV_SWIGLU_CLAMP` and `LLM_TENSOR_ATTN_VRES_LAMBDA` (both at the end of their
  enums), `llama_layer::attn_vres_lambda`, the `llama_model_mapping` case and the NEOX rope case in
  `llama-model.cpp`, and the gguf-py constants. Tensor and key names equal ik's, keep them.
- **Xing4.0 / `xing4_0`** (ik_llama.cpp #2832, #2847, #2863, #2866; `docs/quasar/IK-PORT-XING4.md`): new
  `src/models/xing4.cpp`; hooks are the arch enum + name (end of the lists), the `llama_model_mapping` case, the
  NORM rope case and the hparams log list in `llama-model.cpp`, `llm_arch_supports_sm_tensor` in `llama-arch.cpp`,
  `graph_max_nodes` in `llama-context.cpp`, the two xing4 blocks in `llama-quant.cpp`, and the gguf-py constants.
  Tensor and key names equal ik's, keep them. The loader replaces `key_length` / `value_length` /
  `head_count_kv` by the MLA cache sizes and reads the NextN layer count from the tensors. The comb logit clamp
  (+-30) and eps 0 of the hc block are ik's values (without the clamp the sinkhorn gives NaN), do not change
  them to the dsv4 values. UNVERIFIED against a real checkpoint.
- **Attention rotation** (`src/llama-kv-cache.cpp`): upstream default ON for quantized K/V, skipped
  per side for TURBO types (they apply their own WHT). `LLAMA_ATTN_ROT_{K,V}_OVERRIDE=0/1` forces a
  side; `LLAMA_ATTN_ROT_K_NROT` forces the K size (default 0 = upstream largest power of two); a forced size
  must be a power of 2 >= 64 that divides head_dim (the sizes the rotation matrices exist for), other values warn
  and keep the default.
- **Vulkan FA f32 accumulation** for every quantized K/V type (`ggml-vulkan.cpp`, f32acc predicate).
  q8_0 at head size 128 produced inf with f16 accumulation on RADV (reproduced in test-backend-ops).
- **Vulkan host-read barrier** (`ggml_vk_sync_host`, `TAG_QUASAR_VK_HOST_BARRIER`, idea from InferSSD #399):
  a barrier from the queue's stages into the host stage, recorded at the end of a graph, in
  `ggml_vk_submit_sync` and in `ggml_vk_synchronize` before their fence wait. A fence orders device work
  only; without the barrier the host may read stale staging, pinned or UMA memory. ggml master has no such
  barrier (only the direct UMA read path, #23770). Drop it if upstream adds an equivalent.
- **CUDA `quantize_q8_1`** stores `ds.y = d * sum(q)` (TheTom `6000b3c66`, matches the CPU reference).
- **Fixes to upstream code kept until upstream has them** (2026-11-22; if a sync rewrites the spot, re-check the fix):
  `ggml-backend.cpp` `ggml_backend_sched_split_graph` lists a host expert tensor as an input of every split whose
  MUL_MAT_ID reads it (the copy callback fills the copy per split; ik_llama.cpp #2967), and
  `llama_context::sched_copy_experts` uploads all experts when a second node of the split reads them;
  `ggml-vulkan.cpp` `ggml_vk_can_fuse_unary_mul` rejects `MUL(u, u)`. Ours, not upstream code: PQ2_0M quantization in
  `cpy-utils.cuh` / `copy_to_quant.comp` rounds exactly like `quantize_row_pq2_0m_ref`, the GDN state update in
  `gated_delta_net.comp` is `precise` (replay bit-identity), `dequantize_row_iq6_k` reads `iq6nl_values`.
- **CUDA PDL launches** in `fattn-common.cuh` are upstream's; TheTom's squash `5fd308947` reverted
  them and must not be re-applied.
- **Fused turbo MMA decode** uses PrismML's MMA kernel with a `type_V` template parameter and
  PrismML's swizzle. TheTom's `fattn-swizzle.cuh` layout is unused. `GGML_TURBO_MMA_FUSED=0`
  falls back to the VEC kernels.

### Not ported from TheTom (revisit when it matters)

- Vulkan rotated TQ `mul_mm_id` (MoE prefill with TQ3_1S/TQ4_1S falls back to f16 dequant).
- Metal TurboFlash two-pass and fused block-dot paths (off upstream; corrupt on Apple10).
- TheTom sm_86 D=256 ncols=8 MMA tiling (would also change f16 MMA; re-tune on a 3090).
- kv-stream MMA prefill partial (`GGML_CUDA_KV_STREAM_MMA_PARTIAL`); D=640 MMA instances.
- Server: restored-checkpoint co-batch defer, slot cache-key reuse, `--cache-ram -1` host bound.
- EAGLE3/DFlash/Laguna-drafter ports and flags (upstream has its own speculative types).

## Type-ID ABI

Numeric IDs are part of the GGUF format. Never renumber an assigned ID; new types take a free ID
from a reserved range. `GGML_TYPE_COUNT` grows only at the end.

| id | ggml_type | source | on disk |
|---|---|---|---|
| 40 | NVFP4 (block 64, 4 x UE4M3 sub-scales; per-tensor scale in a `.scale` tensor) | upstream | yes; ik_llama.cpp loads it too (converted to its NVFP4_KS) |
| 41 | Q1_0 | upstream | yes |
| 42 | Q2_0 (group 64) | upstream | yes |
| 43 | *reserved* F8_E4M3 | upstream (not yet in PrismML) | — |
| 44 | TURBO3_0 | TheTom | runtime KV only |
| 45 | TQ3_1S | TheTom | yes |
| 46 | TQ4_1S | TheTom | yes |
| 47 | TURBO4_0 | TheTom | runtime KV only |
| 48–50 | Q8_CR, Q5_CR, Q6_CR | TheTom ConvRot | yes |
| 51, 52 | TURBO5_0, TURBO6_0 | TheTom | runtime KV only |
| 53 | TQ3_4S (TQ3_1S indices, 6-bit sub-scales, block 128) | TheTom | yes |
| 95 | PQ1_0 (Prism Q1_0 binary codec, group 64) | PrismML (144 there, which is IQ4_KS here; `gguf.cpp` maps type 144 in a file with `general.file_type` 144 to 95) | yes |
| 96 | PQ2_0M (Prism min/max Q2_0, group 128) | PrismML (145 there, which is IQ2_KS here); 159 until 2026-11-25, which is ik Q1_0_G128_R8 | runtime KV only |
| 132 | TURBO2_0 | TheTom (43 there, which is upstream F8_E4M3); 53 until 2026-11-22, when TheTom gave 53 to TQ3_4S | runtime KV only |
| 133 | Q6_0 | ik_llama (planned, `feat/ik-ports`) | yes |
| 137–141 | IQ2_K, IQ3_K, IQ4_K, IQ5_K, IQ6_K | ik_llama (planned) | yes |
| 142 | PQ2_0 (Prism group 128) | PrismML | yes |
| 143 | PTQ1_0 (Prism ternary group 128) | PrismML | yes |
| 144 | IQ4_KS | ik_llama (planned) | yes |
| 145 | IQ2_KS | ik_llama (planned) | yes |
| 146 | IQ4_KSS | ik_llama (planned) | yes |
| 152 | IQ5_KS | ik_llama (planned) | yes |
| 153-155 | IQ2_KT, IQ3_KT, IQ4_KT (trellis) | ik_llama | yes |
| 156 | IQ3_KS | ik_llama (planned) | yes |
| 157 | IQ2_KL | ik_llama (planned) | yes |
| 158 | IQ1_KT (trellis) | ik_llama | yes |
| 159-161 | *refused at load*: ik Q1_0_G128_R8, PQ2_0_R8, PTQ1_0_R8 (row-interleaved repacks) | ik_llama | no |
| 162-168 | *reserved, refused at load*: ik TQK6, TQK7, TQ2_T, TQP5-7 (runtime ids of the Agention trellis types) and **168 NVFP4_KS** (NVFP4 blocks behind a float row scale; `docs/quasar/IK-TRIAGE-W2-QUANT.md`). `static_assert(GGML_TYPE_COUNT <= 162)` in `gguf.cpp` keeps a new type from taking one | ik_llama | no |
| | COUNT 159 | | |

ik_llama runtime-only types (97–99, 136, 147–151) and repacked `_R*` types are never written to or
read from GGUF. Known-but-unsupported ik IDs must fail with a clear error at load.

Other enums:

- `ggml_ftype`: PrismML PQ2_0 = 128, PTQ1_0 = 129; ConvRot Q8_CR/Q5_CR/Q6_CR = 130–132
  (29 reserved for upstream F8_E4M3); PQ1_0 = 133 (PrismML 130).
- `llama_ftype`: PQ1_0 = 144, as in PrismML's `llama.h` (its gguf-py says 130; ours follows the C value).
- `llama_ftype` for the ik trellis types: IQ1_KT = 156 (ik's value), IQ2_KT/IQ3_KT/IQ4_KT = 164-166 (ik's 151-153 are
  taken by TQ3_1S/TQ4_1S/Q8_CR here; `general.file_type` is display-only).
- `llama_ftype`: PrismML PQ2_0 = 141, PQ2_0_LEGACY = 142, PTQ1_0 = 143; TheTom TQ3_1S = 150,
  TQ4_1S = 151, Q8_CR = 152, Q5_CR = 153, Q6_CR = 154 (42 reserved for upstream F8_E4M3); TQ3_4S = 172
  (TheTom: 47; ik_llama.cpp uses 135-171).
- `ggml_op`: TheTom `GGML_OP_TURBO_WHT` is the last op, after PrismML's
  `GGML_OP_GATED_DELTA_NET_REPLAY`.

## Feature branches

Since 2026-11-03 everything lands on `main`, the default branch, which replaced `prism` as the
integration line (`prism`, `quasar/residency` and all feature branches are merged into it). New work
starts on a `feat/*` branch from `main` and merges back after the gate passes.
Expert residency follows the hook rule: logic in `src/llama-expert-*.{h,cpp}`, hooks in
`llama-graph.cpp`, `llama-context.cpp`, `llama-model.cpp`, `include/llama.h`, `common/arg.cpp`,
and the `MUL_MAT_ID` expert table in `ggml.h`/`ggml.c`, `ggml-cpu`, and CUDA `mmvq.cu`/`mmq.cu`.

| feature branch | license of ported code |
|---|---|
| `feat/expert-residency-*` | MIT (ours); files lifted from InferSSD keep their Apache-2.0 header |
| `feat/ik-ports` | MIT (ik_llama.cpp, credited in commit messages) |

## Regenerating the appendix

```sh
scripts/quasar-patch-surface.sh main > /tmp/appendix.md
```

Replace everything from the `<!-- generated by ... -->` line to the end of this file with the output. The curated tables above are
maintained by hand; update them when a sync changes which side wins.

## Appendix: generated file list

Origin `turboquant` means the file is also changed on TheTom's branch; `quasar` lists our own
commits that touch it; `merge` means the change exists only in the merge resolution.

Files that differ from `prism` only because of the direct ggml-org master merge (upstream code PrismML has
not taken yet) are counted, not listed; a merge resolution inside such a file is not visible here.

**Churn** is the number of non-merge commits touching the file since the merge base with PrismML's
`prism` branch, ggml-org master's own commits excluded (`git log --no-merges <base>..main ^ggml/master -- <file>`,
computed by the script). It is the
sync-cost proxy: high-churn files are where upstream syncs conflict. The `files` column of the
"Which side wins" table counts files per area, not commits; use the churn table at the end of the
appendix for touch counts.

<!-- generated by scripts/quasar-patch-surface.sh HEAD (30ed0506f) vs prismml/prism (d22d40328) -->

| file | st | area | origin | churn | quasar commits |
|---|---|---|---|---:|---|
| `AGENTS.md` | M | docs | turboquant+quasar | 35 | 6c0e7a170 02a29255e 87327f381 750c8585b cef9e272b 181a8800d 05fec613f 466e388a4 657a71765 07fa589ac 58f87bded 0426538ca ccc3f8404 |
| `bench/baselines/amd-host-CPU-llama-dense.json` | A | other | quasar | 1 | 19f423bfb |
| `bench/baselines/amd-host-Vulkan0-llama-dense.json` | A | other | quasar | 1 | 19f423bfb |
| `bench/baselines/README.md` | A | docs | quasar | 1 | 19f423bfb |
| `benchmarks/benchmark_kv_memory.py` | A | other | turboquant | 1 |  |
| `benchmarks/benchmark_kv_stream.py` | A | other | turboquant | 4 |  |
| `benchmarks/benchmark_kv_type_matrix.py` | A | other | turboquant | 1 |  |
| `benchmarks/README.md` | A | docs | turboquant | 4 |  |
| `CMakeLists.txt` | M | other | quasar | 1 | b0e0f76ff |
| `common/arg.cpp` | M | common / CLI | turboquant+quasar | 37 | e00dbba88 11e664cb0 d2c5e8e03 681a4b502 87327f381 7f4f5fec6 22fdc0202 93e078b84 2dec13e8e 4ebf3a90e 175fb16bf 09b437404 057a51d80 d3a9596af 55d4213a4 46a2b6931 82d76e3fa 00cf14285 73d5a3f10 |
| `common/base64.hpp` | M | common / CLI | quasar | 1 | 8fa327aac |
| `common/chat-auto-parser-generator.cpp` | M | common / CLI | turboquant | 1 |  |
| `common/chat.cpp` | M | common / CLI | turboquant+quasar | 7 | 8fa327aac e6e06894c |
| `common/chat-tts-norm.cpp` | A | common / CLI | quasar | 1 | 8fa327aac |
| `common/chat-tts-norm.h` | A | common / CLI | quasar | 1 | 8fa327aac |
| `common/CMakeLists.txt` | M | common / CLI | quasar | 1 | 73d5a3f10 |
| `common/common.cpp` | M | common / CLI | turboquant+quasar | 18 | 8fa327aac 93e078b84 4ebf3a90e 175fb16bf 82d76e3fa 00cf14285 |
| `common/common.h` | M | common / CLI | turboquant+quasar | 20 | e00dbba88 d2c5e8e03 22fdc0202 93e078b84 2dec13e8e 4ebf3a90e 175fb16bf 09b437404 82d76e3fa 00cf14285 73d5a3f10 |
| `common/fit.cpp` | M | common / CLI | turboquant+quasar | 13 | 6fee21304 |
| `common/fit.h` | M | common / CLI | turboquant | 3 |  |
| `common/jinja/caps.cpp` | M | common / CLI | turboquant | 1 |  |
| `common/jinja/caps.h` | M | common / CLI | turboquant | 1 |  |
| `common/jinja/lexer.cpp` | M | common / CLI | quasar | 1 | 8fa327aac |
| `common/jinja/value.cpp` | M | common / CLI | quasar | 1 | 8fa327aac |
| `common/json.cpp` | M | common / CLI | quasar | 1 | 8fa327aac |
| `common/json-schema.cpp` | M | common / CLI | quasar | 1 | 8fa327aac |
| `common/json-schema-to-grammar.cpp` | M | common / CLI | quasar | 1 | 8fa327aac |
| `common/peg-parser.cpp` | M | common / CLI | quasar | 1 | 8fa327aac |
| `common/speculative-adaptive.h` | A | common / CLI | turboquant+quasar | 2 | 350091b12 |
| `common/speculative.cpp` | M | common / CLI | turboquant+quasar | 25 | e00dbba88 81f702f17 28b0d73a5 bfc897ded 94857331e 350091b12 650922771 73d5a3f10 |
| `common/speculative.h` | M | common / CLI | quasar | 1 | bfc897ded |
| `common/suffix-tree.cpp` | A | common / CLI | quasar | 2 | 81f702f17 73d5a3f10 |
| `common/suffix-tree.h` | A | common / CLI | quasar | 2 | 81f702f17 73d5a3f10 |
| `common/trie.cpp` | M | common / CLI | quasar | 1 | 8fa327aac |
| `common/unicode.cpp` | M | common / CLI | quasar | 1 | 8fa327aac |
| `conversion/base.py` | M | python / conversion | turboquant | 0 |  |
| `conversion/fish_omni.py` | A | python / conversion | turboquant | 1 |  |
| `conversion/__init__.py` | M | python / conversion | turboquant | 7 |  |
| `conversion/laguna.py` | M | python / conversion | turboquant | 1 |  |
| `conversion/muse_glimmer.py` | M | python / conversion | turboquant | 1 |  |
| `conversion/qwen4exp.py` | M | python / conversion | turboquant | 0 |  |
| `conversion/qwen.py` | M | python / conversion | turboquant | 3 |  |
| `convert_hf_to_gguf_update.py` | M | python / conversion | turboquant | 0 |  |
| `docs/build.md` | M | docs | turboquant | 2 |  |
| `docs/KV-cache-quantization.md` | A | docs | turboquant | 9 |  |
| `docs/kv-stream.md` | A | docs | turboquant | 12 |  |
| `docs/quality-benchmarks.md` | A | docs | turboquant | 1 |  |
| `docs/quasar/AGENT-SERVING-2026-11-25.md` | A | docs | quasar | 3 | 8b319d7f0 953524655 ca48eed20 |
| `docs/quasar/assets/banner-dark.svg` | A | docs | quasar | 1 | 8c00c0baf |
| `docs/quasar/assets/banner.svg` | A | docs | quasar | 1 | 8c00c0baf |
| `docs/quasar/assets/bench-dark.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/bench.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/divider-dark.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/divider.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/gen_assets.py` | A | docs | quasar | 2 | ba866d0aa 69acf5eb4 |
| `docs/quasar/assets/tiers-dark.svg` | A | docs | quasar | 2 | ba866d0aa 69acf5eb4 |
| `docs/quasar/assets/tiers.svg` | A | docs | quasar | 2 | ba866d0aa 69acf5eb4 |
| `docs/quasar/AUDIT-2026-11-25.md` | A | docs | quasar | 1 | 28cb9fc14 |
| `docs/quasar/BENCH-GENERATION.md` | A | docs | quasar | 1 | 8fa327aac |
| `docs/quasar/BENCH-GPU-VRAM.md` | A | docs | quasar | 1 | 8fa327aac |
| `docs/quasar/BENCH-HOST-AMD.md` | A | docs | quasar | 2 | 97671d5a1 b9385027a |
| `docs/quasar/BENCH-MOE-AMD-HOST.md` | A | docs | quasar | 5 | bb133c04c c2419cc81 a9635206a 29ab0eec3 dc8c87508 |
| `docs/quasar/BENCH-PROMPT-CACHE.md` | A | docs | quasar | 1 | 8fa327aac |
| `docs/quasar/BENCH-SERVING-HASH.md` | A | docs | quasar | 1 | 8fa327aac |
| `docs/quasar/CPU-THREADING.md` | A | docs | quasar | 1 | a2952bb84 |
| `docs/quasar/CUDA-PREFILL-GRAPHS.md` | A | docs | quasar | 1 | fb71d80ba |
| `docs/quasar/FA-COVERAGE.md` | A | docs | quasar | 2 | 1d6380b7e 61cd36547 |
| `docs/quasar/GDN-REPLAY.md` | A | docs | quasar | 1 | 4a5a41fd7 |
| `docs/quasar/IK-FUSED-UPGATE.md` | A | docs | quasar | 5 | 1d6380b7e 181a8800d 58f87bded f1b8f245e 0426538ca |
| `docs/quasar/IK-GPU-GATE-A4000.md` | A | docs | quasar | 3 | 7da226250 c1f31ef2d 824557ad2 |
| `docs/quasar/IK-PORT-GLM-OCR-MTP.md` | A | docs | quasar | 1 | c73eac48f |
| `docs/quasar/IK-PORT-XING4.md` | A | docs | quasar | 1 | bd6807588 |
| `docs/quasar/IK-TRIAGE.md` | A | docs | quasar | 14 | 02a29255e 750c8585b 07db91daa cef9e272b 7da226250 5d03dfe24 210bd5f4b 657a71765 50f76cb1f f94e02666 b40e35c8b f3c3424d6 0426538ca 1b46fc23f |
| `docs/quasar/IK-TRIAGE-W2-MODELS.md` | A | docs | quasar | 3 | c73eac48f bd6807588 d55061b2b |
| `docs/quasar/IK-TRIAGE-W2-MOE.md` | A | docs | quasar | 5 | 87327f381 750c8585b 181a8800d 5d03dfe24 657a71765 |
| `docs/quasar/IK-TRIAGE-W2-QUANT.md` | A | docs | quasar | 1 | 210bd5f4b |
| `docs/quasar/IK-TRIAGE-W2-SERVER.md` | A | docs | quasar | 2 | 1d6380b7e 50f76cb1f |
| `docs/quasar/IK-TRIAGE-W3.md` | A | docs | quasar | 3 | cafec44b8 0df73421c 75313a6ea |
| `docs/quasar/INFERSSD-TRIAGE-20261120.md` | A | docs | quasar | 4 | 1d83df9eb 7eb400df2 4dbb010c2 681a4b502 |
| `docs/quasar/LOCAL-SERVING.md` | A | docs | quasar | 4 | a85a6d2b3 1fc4797d8 3703a8ae1 09b437404 |
| `docs/quasar/LOW-BIT-CODECS.md` | A | docs | quasar | 1 | 08d943038 |
| `docs/quasar/MMQ-REQUANT.md` | A | docs | quasar | 2 | cef9e272b ccc3f8404 |
| `docs/quasar/P0-BENCH.md` | A | docs | quasar | 1 | 9ab12832d |
| `docs/quasar/PATCH-SURFACE.md` | A | docs | quasar | 23 | 11e664cb0 ec9805e05 d2c5e8e03 d3c9eb0b7 11824619e 58ecb881e c17a932b1 c52f870b7 1548a407c 87327f381 bd6807588 210bd5f4b d55061b2b 657a71765 50f76cb1f f3c3424d6 2898bbfc6 b0d666e7d ee4f07324 8c00c0baf 09569f155 88c30afea 6f50bb358 |
| `docs/quasar/QUANT-PLANNER.md` | A | docs | quasar | 1 | c021933f2 |
| `docs/quasar/SUPPORT-MATRIX.md` | A | docs | quasar | 2 | 2898bbfc6 650e6b146 |
| `docs/quasar/TUNING.md` | A | docs | quasar | 3 | 07fa589ac 06d3b0f11 650e6b146 |
| `docs/quasar/UPSTREAM-PR-ALIGNMENT.md` | A | docs | quasar | 4 | b0d666e7d ee4f07324 f15e8e954 a9535544d |
| `docs/quasar/UPSTREAM-SYNC-20261120.md` | A | docs | quasar | 27 | 70306423d c6d4da53c f94a57831 9016aff15 1d83df9eb bfb9200f7 febf8890e 50ec8e5c2 7e94c6eaf 7eb400df2 2026b0c43 6c0e7a170 02a29255e 87327f381 750c8585b 6be5ec950 bea894535 e742b5dcf 344af018c 5f518fe98 3ae57da40 0fd262c1d 3c10396cb 8bae02dd6 d921c834e fc3ec8017 a3b74d0aa |
| `docs/quasar/UPSTREAM-SYNC-20261125.md` | A | docs | quasar | 8 | 9a11dfb87 7bca7a8a1 8ff8f2a1a ec9805e05 90289c4ad 85ab3143c e460e4f7c 58ecb881e |
| `docs/quasar/UPSTREAM-SYNC-20261209.md` | A | docs | quasar | 3 | 30ed0506f 460586493 458b544e1 |
| `docs/quasar/VULKAN-RDNA4-MATMUL-TUNING.md` | A | docs | quasar | 2 | ad78f1cc0 b43451baa |
| `docs/speculative.md` | M | docs | turboquant+quasar | 5 | 350091b12 |
| `examples/CMakeLists.txt` | M | tools / examples | turboquant+quasar | 4 | 40d541c52 |
| `examples/drama3/backbone.cpp` | A | tools / examples | turboquant | 2 |  |
| `examples/drama3/check_runtime.py` | A | tools / examples | turboquant | 1 |  |
| `examples/drama3/CMakeLists.txt` | A | tools / examples | turboquant | 1 |  |
| `examples/drama3/compare_teacher.py` | A | tools / examples | turboquant | 2 |  |
| `examples/drama3/encode_reference.py` | A | tools / examples | turboquant | 2 |  |
| `examples/drama3/external_audio.py` | A | tools / examples | turboquant | 8 |  |
| `examples/drama3/packed_to_gguf.py` | A | tools / examples | turboquant | 1 |  |
| `examples/drama3/prepare_backbone.py` | A | tools / examples | turboquant | 1 |  |
| `examples/drama3/README.md` | A | tools / examples | turboquant | 9 |  |
| `examples/drama3/requirements-runtime.lock` | A | tools / examples | turboquant | 2 |  |
| `examples/drama3/runtime_assets.py` | A | tools / examples | turboquant | 1 |  |
| `examples/drama3/setup_runtime.sh` | A | tools / examples | turboquant | 2 |  |
| `examples/drama3/test_conversion.py` | A | tools / examples | turboquant | 3 |  |
| `examples/drama3/test_native_bridge.py` | A | tools / examples | turboquant | 2 |  |
| `examples/drama3/test_runtime_assets.py` | A | tools / examples | turboquant | 1 |  |
| `examples/moe-trace/CMakeLists.txt` | A | tools / examples | quasar | 1 | 40d541c52 |
| `examples/moe-trace/moe-trace.cpp` | A | tools / examples | quasar | 1 | 40d541c52 |
| `examples/moe-trace/README.md` | A | tools / examples | quasar | 1 | 40d541c52 |
| `examples/speculative-simple/speculative-simple.cpp` | M | tools / examples | turboquant | 1 |  |
| `examples/speculative/speculative.cpp` | M | tools / examples | quasar | 1 | bfc897ded |
| `examples/turboanchorkv/CMakeLists.txt` | A | tools / examples | turboquant | 1 |  |
| `examples/turboanchorkv/make-needle-prompt.py` | A | tools / examples | turboquant | 1 |  |
| `examples/turboanchorkv/README.md` | A | tools / examples | turboquant | 3 |  |
| `examples/turboanchorkv/turboanchorkv.cpp` | A | tools / examples | turboquant | 2 |  |
| `ggml/include/ggml-cpu.h` | M | ggml core / ABI | quasar | 2 | 6a2060788 734e701c5 |
| `ggml/include/ggml-cuda.h` | M | ggml core / ABI | turboquant | 4 |  |
| `ggml/include/ggml.h` | M | ggml core / ABI | turboquant+quasar | 18 | 58ecb881e a76f3ecc9 d0d59e479 4ebf3a90e 40dc6a6e3 734e701c5 71644d293 08fcf8571 |
| `ggml/include/ggml-rpc.h` | M | ggml core / ABI | turboquant+quasar | 4 | 58ecb881e d0d59e479 |
| `ggml/include/ggml-vulkan.h` | M | ggml core / ABI | turboquant | 2 |  |
| `ggml/src/CMakeLists.txt` | M | ggml other | turboquant+quasar | 2 | 08fcf8571 |
| `ggml/src/ggml-backend.cpp` | M | ggml backend / scheduler | turboquant+quasar | 10 | cafec44b8 71644d293 3c5732ad2 8aa6ff1af 5f750d864 592cf9420 |
| `ggml/src/ggml-backend-meta.cpp` | M | ggml backend / scheduler | turboquant+quasar | 6 | d0d59e479 |
| `ggml/src/ggml-backend-reg.cpp` | M | ggml backend / scheduler | turboquant | 0 |  |
| `ggml/src/ggml.c` | M | ggml core / ABI | turboquant+quasar | 15 | a76f3ecc9 d0d59e479 40dc6a6e3 ef3abd577 71644d293 08fcf8571 |
| `ggml/src/ggml-common.h` | M | ggml core / ABI | turboquant+quasar | 12 | a76f3ecc9 4ebf3a90e ebe98f789 08fcf8571 |
| `ggml/src/ggml-cpu/CMakeLists.txt` | M | CPU / quants | quasar | 2 | 30d4e83dc 08fcf8571 |
| `ggml/src/ggml-cpu/ggml-cpu.c` | M | CPU / quants | turboquant+quasar | 27 | a76f3ecc9 d0d59e479 0dd9e1561 ebe98f789 a2a89ce50 30d4e83dc 1873b7fcd 46a2b6931 734e701c5 71644d293 592cf9420 08fcf8571 |
| `ggml/src/ggml-cpu/ggml-cpu.cpp` | M | CPU / quants | quasar | 2 | 0dd9e1561 71644d293 |
| `ggml/src/ggml-cpu/ggml-cpu-impl.h` | M | CPU / quants | turboquant | 1 |  |
| `ggml/src/ggml-cpu/iqk-quants-avx2.cpp` | A | CPU / quants | quasar | 4 | a76f3ecc9 06d3b0f11 2a918a589 30d4e83dc |
| `ggml/src/ggml-cpu/iqk-quants.cpp` | A | CPU / quants | quasar | 3 | a76f3ecc9 6a2060788 08fcf8571 |
| `ggml/src/ggml-cpu/iqk-quants.h` | A | CPU / quants | quasar | 4 | a76f3ecc9 06d3b0f11 30d4e83dc 08fcf8571 |
| `ggml/src/ggml-cpu/ops.cpp` | M | CPU / quants | turboquant+quasar | 20 | bee519e68 a76f3ecc9 d0d59e479 40dc6a6e3 08fcf8571 |
| `ggml/src/ggml-cpu/ops.h` | M | CPU / quants | turboquant+quasar | 2 | d0d59e479 |
| `ggml/src/ggml-cpu/tiled/tiled.cpp` | M | CPU / quants | quasar | 1 | 71644d293 |
| `ggml/src/ggml-cuda/add-id.cu` | M | CUDA / HIP | quasar | 1 | 6c0e7a170 |
| `ggml/src/ggml-cuda/chain.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/chain.cuh` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/CMakeLists.txt` | M | CUDA / HIP | turboquant+quasar | 5 | dca71bca5 a9db4156d |
| `ggml/src/ggml-cuda/common.cuh` | M | CUDA / HIP | turboquant+quasar | 23 | 7eb400df2 40dc6a6e3 f84e1571f ef3abd577 71644d293 |
| `ggml/src/ggml-cuda/convert.cu` | M | CUDA / HIP | turboquant+quasar | 10 | dca71bca5 |
| `ggml/src/ggml-cuda/convrot.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/convrot.cuh` | A | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/cpy.cu` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/cpy-utils.cuh` | M | CUDA / HIP | quasar | 1 | 50ec8e5c2 |
| `ggml/src/ggml-cuda/dequantize.cuh` | M | CUDA / HIP | turboquant | 4 |  |
| `ggml/src/ggml-cuda/dsv4-hc.cu` | M | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/fattn-common.cuh` | M | CUDA / HIP | turboquant | 8 |  |
| `ggml/src/ggml-cuda/fattn.cu` | M | CUDA / HIP | turboquant+quasar | 27 | 40dc6a6e3 a9db4156d |
| `ggml/src/ggml-cuda/fattn.cuh` | M | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | M | CUDA / HIP | turboquant+quasar | 15 | a3b74d0aa f939163f2 40dc6a6e3 a9db4156d |
| `ggml/src/ggml-cuda/fattn-mma-turbo.cuh` | A | CUDA / HIP | turboquant+quasar | 6 | a9db4156d |
| `ggml/src/ggml-cuda/fattn-swizzle.cuh` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/fattn-tile.cu` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/fattn-vec.cuh` | M | CUDA / HIP | turboquant+quasar | 15 | 40dc6a6e3 |
| `ggml/src/ggml-cuda/fusion.cu` | A | CUDA / HIP | quasar | 1 | 1f4d8aaf5 |
| `ggml/src/ggml-cuda/gated_delta_net_replay.cu` | A | CUDA / HIP | quasar | 1 | 937f0f92c |
| `ggml/src/ggml-cuda/gated_delta_net_replay.cuh` | A | CUDA / HIP | quasar | 1 | 937f0f92c |
| `ggml/src/ggml-cuda/getrows.cu` | M | CUDA / HIP | turboquant+quasar | 3 | dca71bca5 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | M | CUDA / HIP | turboquant+quasar | 96 | 1f4d8aaf5 7eb400df2 6c0e7a170 4dbb010c2 02a29255e 750c8585b d1ccb87a9 0eec5ed91 f939163f2 93284bdf8 e6e06894c 181a8800d 58f87bded 1472628e8 baa13daec 937f0f92c d0d59e479 40dc6a6e3 f84e1571f 5a11325f1 32643394c ef3abd577 fb71d80ba a2a89ce50 057a51d80 734e701c5 71644d293 dca71bca5 |
| `ggml/src/ggml-cuda/ggml-cuda-kv-stream-testing.h` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/graph-prefill.h` | A | CUDA / HIP | quasar | 1 | fb71d80ba |
| `ggml/src/ggml-cuda/iqk/iqk-common.cuh` | A | CUDA / HIP | quasar | 2 | 1c2b5c434 dca71bca5 |
| `ggml/src/ggml-cuda/iqk/iqk-convert.cu` | A | CUDA / HIP | quasar | 2 | 1c2b5c434 dca71bca5 |
| `ggml/src/ggml-cuda/iqk/iqk.cuh` | A | CUDA / HIP | quasar | 4 | 1c2b5c434 baa13daec a2a89ce50 dca71bca5 |
| `ggml/src/ggml-cuda/iqk/iqk-mmq.cuh` | A | CUDA / HIP | quasar | 4 | 1c2b5c434 baa13daec ccc3f8404 32643394c |
| `ggml/src/ggml-cuda/iqk/iqk-mmvq.cu` | A | CUDA / HIP | quasar | 5 | 6c0e7a170 1c2b5c434 baa13daec a2a89ce50 dca71bca5 |
| `ggml/src/ggml-cuda/kv-stream-span-tuner.h` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/mmf.cu` | M | CUDA / HIP | quasar | 1 | 6c0e7a170 |
| `ggml/src/ggml-cuda/mmid.cu` | M | CUDA / HIP | quasar | 2 | 6c0e7a170 057a51d80 |
| `ggml/src/ggml-cuda/mmid.cuh` | M | CUDA / HIP | quasar | 2 | 6c0e7a170 750c8585b |
| `ggml/src/ggml-cuda/mmq-config-ampere.cuh` | M | CUDA / HIP | quasar | 2 | 1c2b5c434 32643394c |
| `ggml/src/ggml-cuda/mmq-config-cdna.cuh` | M | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/mmq-config-rdna2.cuh` | M | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/mmq-config-rdna3.cuh` | M | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/mmq-config-rdna4.cuh` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/mmq.cu` | M | CUDA / HIP | turboquant+quasar | 12 | 58ecb881e 6c0e7a170 4dbb010c2 750c8585b 1c2b5c434 32643394c 71644d293 |
| `ggml/src/ggml-cuda/mmq.cuh` | M | CUDA / HIP | turboquant+quasar | 16 | 4dbb010c2 750c8585b cef9e272b 181a8800d c899e6e12 1c2b5c434 baa13daec ccc3f8404 32643394c 71644d293 |
| `ggml/src/ggml-cuda/mmq-load-tiles.cuh` | M | CUDA / HIP | turboquant+quasar | 15 | 85ab3143c ccc3f8404 |
| `ggml/src/ggml-cuda/mmq-pq2-j128.cuh` | M | CUDA / HIP | quasar | 1 | 750c8585b |
| `ggml/src/ggml-cuda/mmv-cr.cu` | A | CUDA / HIP | turboquant | 7 |  |
| `ggml/src/ggml-cuda/mmv-cr.cuh` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/mmvf.cu` | M | CUDA / HIP | turboquant+quasar | 8 | 6c0e7a170 ef3abd577 |
| `ggml/src/ggml-cuda/mmvq.cu` | M | CUDA / HIP | turboquant+quasar | 15 | cd26680a5 6c0e7a170 ef3abd577 057a51d80 71644d293 |
| `ggml/src/ggml-cuda/mmvq.cuh` | M | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/mmvq-ptq1_0.cuh` | M | CUDA / HIP | quasar | 1 | 0eec5ed91 |
| `ggml/src/ggml-cuda/mmvq-tq.cu` | A | CUDA / HIP | turboquant+quasar | 42 | 6c0e7a170 f84e1571f 5a11325f1 057a51d80 734e701c5 |
| `ggml/src/ggml-cuda/mmvq-tq.cuh` | A | CUDA / HIP | turboquant+quasar | 6 | f84e1571f 5a11325f1 |
| `ggml/src/ggml-cuda/moe-devsort.cu` | A | CUDA / HIP | turboquant+quasar | 3 | 4dbb010c2 |
| `ggml/src/ggml-cuda/moe-devsort.cuh` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/out-prod.cu` | M | CUDA / HIP | quasar | 1 | 7ca962298 |
| `ggml/src/ggml-cuda/quantize.cu` | M | CUDA / HIP | turboquant+quasar | 3 | 4dbb010c2 |
| `ggml/src/ggml-cuda/set-rows.cu` | M | CUDA / HIP | turboquant+quasar | 9 | d0d59e479 |
| `ggml/src/ggml-cuda/set-rows.cuh` | M | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_16.cu` | D | CUDA / HIP | turboquant | 0 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_16.cu` | D | CUDA / HIP | turboquant | 0 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_16.cu` | D | CUDA / HIP | turboquant | 0 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq128-ncols1_1-ncols2_8.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq128-ncols1_2-ncols2_4.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq128-ncols1_2-ncols2_8.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq128-ncols1_4-ncols2_2.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq128-ncols1_4-ncols2_4.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq128-ncols1_4-ncols2_8.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq128-ncols1_8-ncols2_1.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq256-ncols1_1-ncols2_8.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq256-ncols1_2-ncols2_4.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq256-ncols1_2-ncols2_8.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq256-ncols1_4-ncols2_2.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq256-ncols1_4-ncols2_4.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq256-ncols1_4-ncols2_8.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-mma-turbo-instance-dkq256-ncols1_8-ncols2_1.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-tile-instance-f16-f16-dkq640-dv512.cu` | A | CUDA / HIP | merge | 0 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-f16-turbo2_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-f16-turbo3_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-f16-turbo4_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-f16-turbo5_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-f16-turbo6_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-bf16.cu` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-f16.cu` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-q8_0.cu` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-turbo2_0.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-turbo3_0.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-turbo4_0.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-turbo5_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-turbo6_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo2_0-f16.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo2_0-q8_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo2_0-turbo2_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo2_0-turbo3_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo2_0-turbo4_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo2_0-turbo5_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo2_0-turbo6_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo3_0-f16.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo3_0-q8_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo3_0-turbo2_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo3_0-turbo3_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo3_0-turbo4_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo3_0-turbo5_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo3_0-turbo6_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo4_0-f16.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo4_0-q8_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo4_0-turbo2_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo4_0-turbo3_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo4_0-turbo4_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo4_0-turbo5_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo4_0-turbo6_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo5_0-f16.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo5_0-q8_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo5_0-turbo2_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo5_0-turbo3_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo5_0-turbo4_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo5_0-turbo5_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo5_0-turbo6_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo6_0-f16.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo6_0-q8_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo6_0-turbo2_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo6_0-turbo3_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo6_0-turbo4_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo6_0-turbo5_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-turbo6_0-turbo6_0.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/generate_cu_files.py` | M | CUDA / HIP | turboquant+quasar | 5 | 1c2b5c434 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq1_kt.cu` | A | CUDA / HIP | quasar | 1 | 1c2b5c434 |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_kl.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_ks.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_kt.cu` | A | CUDA / HIP | quasar | 1 | 1c2b5c434 |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_ks.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_kt.cu` | A | CUDA / HIP | quasar | 1 | 1c2b5c434 |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_ks.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_kss.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_kt.cu` | A | CUDA / HIP | quasar | 1 | 1c2b5c434 |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq5_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq5_ks.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq6_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-q6_0.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-tq3_1s.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-tq3_4s.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-tq4_1s.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/top-k.cu` | M | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/turbo-innerq.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/turbo-innerq.cuh` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/turbo-quant.cuh` | A | CUDA / HIP | turboquant+quasar | 5 | d0d59e479 |
| `ggml/src/ggml-cuda/vendors/hip.h` | M | CUDA / HIP | turboquant | 5 |  |
| `ggml/src/ggml-cuda/vendors/musa.h` | M | CUDA / HIP | turboquant | 4 |  |
| `ggml/src/ggml-hip/CMakeLists.txt` | M | CUDA / HIP | turboquant+quasar | 7 | dca71bca5 a9db4156d |
| `ggml/src/ggml-impl.h` | M | ggml core / ABI | quasar | 2 | ef3abd577 71644d293 |
| `ggml/src/ggml-iqk-quants.cpp` | A | ggml other | quasar | 3 | 7e94c6eaf a76f3ecc9 08fcf8571 |
| `ggml/src/ggml-iqk-quants.h` | A | ggml other | quasar | 2 | a76f3ecc9 08fcf8571 |
| `ggml/src/ggml-metal/CMakeLists.txt` | M | Metal | turboquant | 1 |  |
| `ggml/src/ggml-metal/ggml-metal.cpp` | M | Metal | turboquant | 4 |  |
| `ggml/src/ggml-metal/ggml-metal-device.cpp` | M | Metal | turboquant+quasar | 5 | d0d59e479 |
| `ggml/src/ggml-metal/ggml-metal-device.h` | M | Metal | turboquant+quasar | 5 | d0d59e479 |
| `ggml/src/ggml-metal/ggml-metal-device.m` | M | Metal | turboquant+quasar | 9 | 0fa56a2d6 d0d59e479 3b92069ad |
| `ggml/src/ggml-metal/ggml-metal-impl.h` | M | Metal | turboquant+quasar | 5 | d0d59e479 |
| `ggml/src/ggml-metal/ggml-metal-ops.cpp` | M | Metal | turboquant+quasar | 8 | d0d59e479 |
| `ggml/src/ggml-metal/ggml-metal-ops.h` | M | Metal | turboquant+quasar | 4 | d0d59e479 |
| `ggml/src/ggml-metal/kernels/fa_turbo.metal` | A | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/kernels/fa_vec_turbo.metal` | A | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/kernels/turbo.h` | A | Metal | quasar | 1 | ebe98f789 |
| `ggml/src/ggml-metal/kernels/turbo.metal` | A | Metal | quasar | 1 | d0d59e479 |
| `ggml/src/ggml-metal/turbo-matrices.h` | A | Metal | turboquant | 1 |  |
| `ggml/src/ggml-musa/CMakeLists.txt` | M | CUDA / HIP | quasar | 2 | dca71bca5 a9db4156d |
| `ggml/src/ggml-openvino/dev_doc/MTP-SAMPLING-GRAPH.md` | D | ggml other | merge | 0 |  |
| `ggml/src/ggml-openvino/dev_doc/OPENVINO-RECURRENT-CACHE.md` | D | ggml other | merge | 0 |  |
| `ggml/src/ggml-quants.c` | M | CPU / quants | turboquant+quasar | 7 | 4ebf3a90e 08fcf8571 |
| `ggml/src/ggml-quants.h` | M | CPU / quants | turboquant+quasar | 8 | bee519e68 08fcf8571 |
| `ggml/src/ggml-rpc/ggml-rpc.cpp` | M | ggml other | turboquant | 0 |  |
| `ggml/src/ggml-sycl/CMakeLists.txt` | M | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/common.hpp` | M | SYCL | turboquant | 2 |  |
| `ggml/src/ggml-sycl/convert.cpp` | M | SYCL | turboquant | 2 |  |
| `ggml/src/ggml-sycl/cpy.cpp` | M | SYCL | turboquant+quasar | 2 | d0d59e479 |
| `ggml/src/ggml-sycl/fattn-common.hpp` | M | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/fattn.cpp` | M | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/fattn-vec.hpp` | M | SYCL | turboquant | 3 |  |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | M | SYCL | turboquant+quasar | 6 | d0d59e479 |
| `ggml/src/ggml-sycl/mmvq.cpp` | M | SYCL | turboquant | 2 |  |
| `ggml/src/ggml-sycl/set_rows.cpp` | M | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-f16-turbo2_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-f16-turbo3_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-f16-turbo4_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-q8_0-turbo2_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-q8_0-turbo3_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-q8_0-turbo4_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo2_0-f16.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo2_0-q8_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo2_0-turbo2_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo2_0-turbo3_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo2_0-turbo4_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo3_0-f16.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo3_0-q8_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo3_0-turbo2_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo3_0-turbo3_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo3_0-turbo4_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo4_0-f16.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo4_0-q8_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo4_0-turbo2_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo4_0-turbo3_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/template-instances/fattn-vec-instance-turbo4_0-turbo4_0.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/turbo-quant.hpp` | A | SYCL | turboquant+quasar | 2 | d0d59e479 |
| `ggml/src/ggml-turbo-quant.c` | A | CPU / quants | turboquant+quasar | 10 | bee519e68 ebe98f789 |
| `ggml/src/ggml-vulkan/CMakeLists.txt` | M | Vulkan | turboquant+quasar | 2 | dd3e11953 |
| `ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp` | M | Vulkan | quasar | 2 | ec9805e05 1aa6ae5bd |
| `ggml/src/ggml-vulkan/ggml-vulkan-common.h` | M | Vulkan | quasar | 3 | ec9805e05 1aa6ae5bd 211c41e74 |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | M | Vulkan | turboquant+quasar | 48 | ec9805e05 58ecb881e 1b4ee7511 35088c0e1 6be777cc2 de65df229 86d864c39 d0d59e479 1aa6ae5bd 13acea70f a56cea108 14b9af788 cb71f1127 dd3e11953 ad78f1cc0 211c41e74 53ff840f2 b43451baa cc65cd155 2ffd5bae6 cd9bf865c |
| `ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h` | M | Vulkan | quasar | 4 | de65df229 a56cea108 cb71f1127 211c41e74 |
| `ggml/src/ggml-vulkan/ggml-vulkan-replay.cpp` | A | Vulkan | quasar | 1 | dd3e11953 |
| `ggml/src/ggml-vulkan/ggml-vulkan-replay.h` | A | Vulkan | quasar | 1 | dd3e11953 |
| `ggml/src/ggml-vulkan/ggml-vulkan-types.h` | M | Vulkan | quasar | 4 | d0d59e479 a56cea108 dd3e11953 211c41e74 |
| `ggml/src/ggml-vulkan/vulkan-shaders/copy_from_quant.comp` | M | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/copy_to_quant.comp` | M | Vulkan | turboquant+quasar | 6 | febf8890e |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs_cm2.glsl` | M | Vulkan | turboquant | 3 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl` | M | Vulkan | turboquant | 5 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_tq3_1s.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_tq4_1s.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_turbo2_0.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_turbo3_0.comp` | A | Vulkan | turboquant | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_turbo4_0.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/fa_types.glsl` | M | Vulkan | merge | 0 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl` | M | Vulkan | turboquant | 0 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp` | M | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm2.comp` | M | Vulkan | turboquant | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` | M | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_dequant.glsl` | M | Vulkan | turboquant | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/fwht.comp` | M | Vulkan | quasar | 1 | 211c41e74 |
| `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp` | M | Vulkan | turboquant+quasar | 5 | b45cecb60 de65df229 cb71f1127 211c41e74 |
| `ggml/src/ggml-vulkan/vulkan-shaders/generic_binary_head.glsl` | M | Vulkan | quasar | 1 | a56cea108 |
| `ggml/src/ggml-vulkan/vulkan-shaders/ggml_type_ids.glsl` | M | Vulkan | quasar | 1 | 58ecb881e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq1_m.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq1_s.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq2_s.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq2_xs.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq2_xxs.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq3_s.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq3_xxs.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq4_xs.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_ptq1_0.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q2_k.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q3_k.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q5_k.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_ptq1_0.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq1_0.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq2_0.comp` | M | Vulkan | quasar | 1 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq3_1s.comp` | A | Vulkan | turboquant+quasar | 2 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq4_1s.comp` | A | Vulkan | turboquant+quasar | 2 | b6eda6c4e |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl` | M | Vulkan | turboquant+quasar | 2 | b722317b9 |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp` | M | Vulkan | quasar | 1 | b43451baa |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1_funcs.glsl` | M | Vulkan | quasar | 2 | 49c49d50c b43451baa |
| `ggml/src/ggml-vulkan/vulkan-shaders/ptq1_0.glsl` | M | Vulkan | quasar | 1 | b722317b9 |
| `ggml/src/ggml-vulkan/vulkan-shaders/rms_norm.comp` | M | Vulkan | quasar | 1 | a56cea108 |
| `ggml/src/ggml-vulkan/vulkan-shaders/rms_norm_partials.comp` | M | Vulkan | quasar | 1 | a56cea108 |
| `ggml/src/ggml-vulkan/vulkan-shaders/types.glsl` | M | Vulkan | turboquant | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` | M | Vulkan | turboquant+quasar | 17 | d0d59e479 a56cea108 ebe98f789 211c41e74 b43451baa |
| `ggml/src/gguf.cpp` | M | ggml core / ABI | quasar | 6 | 11e664cb0 37d50821b e565bde8b 7b1d66378 cc65cd155 bc427dd50 |
| `gguf-py/gguf/constants.py` | M | python / conversion | turboquant+quasar | 22 | 58ecb881e c96cc2b13 d3284882c 0fa56a2d6 064047dd0 08fcf8571 |
| `gguf-py/gguf/gguf_writer.py` | M | python / conversion | turboquant+quasar | 5 | d3284882c |
| `gguf-py/gguf/quants.py` | M | python / conversion | turboquant+quasar | 2 | 08fcf8571 |
| `gguf-py/gguf/tensor_mapping.py` | M | python / conversion | turboquant | 4 |  |
| `.github/actions/windows-setup-openvino/action.yml` | D | CI / packaging | turboquant | 1 |  |
| `.github/FUNDING.yml` | A | CI / packaging | turboquant | 1 |  |
| `.github/workflows/build-apple.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/build-cache.yml` | M | CI / packaging | turboquant | 0 |  |
| `.github/workflows/build-cann.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/build-cuda-ubuntu.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/build-openvino.yml` | M | CI / packaging | turboquant | 0 |  |
| `.github/workflows/build-vulkan.yml` | M | CI / packaging | turboquant | 0 |  |
| `.github/workflows/build-wasm.yml` | M | CI / packaging | turboquant | 0 |  |
| `.github/workflows/build-webgpu.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/docker.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/hip-quality-check.yml` | M | CI / packaging | turboquant | 0 |  |
| `.github/workflows/release.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/server-self-hosted.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/tqp-linux-release.yml` | A | CI / packaging | turboquant | 1 |  |
| `.github/workflows/tqp-release.yml` | A | CI / packaging | turboquant | 2 |  |
| `.github/workflows/ui-publish.yml` | M | CI / packaging | turboquant | 1 |  |
| `include/llama.h` | M | llama runtime / API | turboquant+quasar | 20 | 9510feb33 93e078b84 0fa56a2d6 4ebf3a90e 175fb16bf 82d76e3fa 00cf14285 08fcf8571 |
| `README.md` | M | docs | turboquant+quasar | 5 | 657a71765 2898bbfc6 ba866d0aa 69acf5eb4 8c00c0baf |
| `scripts/hip/gcn-cdna-vgpr-check.py` | D | scripts | turboquant | 0 |  |
| `scripts/ik-compat/gen-ricursive-gguf.py` | A | scripts | quasar | 1 | d3284882c |
| `scripts/ik-compat/ik-mtp-dump.cpp` | A | scripts | quasar | 1 | 3210d2d3a |
| `scripts/ppl_test.sh` | A | scripts | turboquant | 1 |  |
| `scripts/quasar-bench-full-context.py` | A | scripts | quasar | 1 | 8fa327aac |
| `scripts/quasar-bench-moe.sh` | A | scripts | quasar | 1 | a679fa971 |
| `scripts/quasar-bench-prompt-cache.py` | A | scripts | quasar | 1 | 8fa327aac |
| `scripts/quasar-bench-slot-restore.py` | A | scripts | quasar | 1 | 8fa327aac |
| `scripts/quasar-bench-ternary-kv.py` | A | scripts | quasar | 1 | 8fa327aac |
| `scripts/quasar-bench-vram.py` | A | scripts | quasar | 1 | 8fa327aac |
| `scripts/quasar-codegen-bench.py` | A | scripts | quasar | 1 | 09b437404 |
| `scripts/quasar-gate.sh` | A | scripts | quasar | 1 | 19f423bfb |
| `scripts/quasar-p0-bench.sh` | A | scripts | quasar | 1 | 9ab12832d |
| `scripts/quasar-patch-surface.sh` | A | scripts | quasar | 4 | 1548a407c b0d666e7d ee4f07324 6f50bb358 |
| `scripts/quasar-serve-bonsai.sh` | A | scripts | quasar | 4 | a71e2bc5a eecf29cc5 3703a8ae1 09b437404 |
| `scripts/sync-upstreams.prs` | A | scripts | quasar | 1 | ae0936215 |
| `scripts/sync-upstreams.prs.state` | A | scripts | quasar | 2 | 6b50aa37e ae0936215 |
| `scripts/sync-upstreams.sh` | A | scripts | quasar | 2 | ae0936215 049bddd76 |
| `scripts/sync-upstreams.state` | A | scripts | quasar | 9 | 58ecb881e 70306423d cafec44b8 1d83df9eb 7eb400df2 6b50aa37e 0df73421c 6be5ec950 049bddd76 |
| `scripts/sync_vendor.py` | M | scripts | quasar | 1 | 8fa327aac |
| `scripts/test-quasar-bench-ternary-kv.py` | A | scripts | quasar | 1 | 8fa327aac |
| `scripts/test-quasar-bench-vram.py` | A | scripts | quasar | 1 | 8fa327aac |
| `skills/add-new-model/SKILL.md` | M | docs | turboquant | 1 |  |
| `skills/code-review/SKILL.md` | M | docs | turboquant | 1 |  |
| `src/CMakeLists.txt` | M | llama runtime / API | turboquant+quasar | 13 | 9510feb33 93e078b84 4ebf3a90e 175fb16bf 1aa6ae5bd 057a51d80 55d4213a4 ea44a8fcd 82d76e3fa b0e0f76ff |
| `src/llama-arch.cpp` | M | models / loader | turboquant+quasar | 13 | c96cc2b13 d3284882c |
| `src/llama-arch.h` | M | models / loader | turboquant+quasar | 14 | c96cc2b13 d3284882c |
| `src/llama-batch.cpp` | M | llama runtime / API | quasar | 1 | f1db47f50 |
| `src/llama-batch.h` | M | llama runtime / API | turboquant | 1 |  |
| `src/llama-chat.cpp` | M | llama runtime / API | turboquant | 1 |  |
| `src/llama-chat.h` | M | llama runtime / API | turboquant | 1 |  |
| `src/llama-context.cpp` | M | llama runtime / API | turboquant+quasar | 56 | 8fa327aac cafec44b8 87327f381 c96cc2b13 7f4f5fec6 93e078b84 9d4b5e383 4ebf3a90e 40dc6a6e3 175fb16bf 94857331e 14b9af788 057a51d80 ea44a8fcd 82d76e3fa 44affe576 3c5732ad2 8aa6ff1af 704e233d0 592cf9420 |
| `src/llama-context.h` | M | llama runtime / API | turboquant+quasar | 11 | 4ebf3a90e 14b9af788 057a51d80 ea44a8fcd 82d76e3fa 8aa6ff1af 704e233d0 |
| `src/llama-cparams.h` | M | llama runtime / API | turboquant+quasar | 6 | 93e078b84 |
| `src/llama.cpp` | M | llama runtime / API | turboquant+quasar | 6 | 64843d495 ea44a8fcd 82d76e3fa 00cf14285 |
| `src/llama-expert-cache.cpp` | A | expert residency | quasar | 3 | 64843d495 d3a9596af b0e0f76ff |
| `src/llama-expert-cache.h` | A | expert residency | quasar | 6 | 64843d495 ac1a2d2fa d3a9596af 55d4213a4 ea44a8fcd b0e0f76ff |
| `src/llama-expert-catalog.cpp` | A | expert residency | quasar | 2 | ac1a2d2fa b0e0f76ff |
| `src/llama-expert-catalog.h` | A | expert residency | quasar | 2 | ac1a2d2fa b0e0f76ff |
| `src/llama-expert-cost.cpp` | A | expert residency | quasar | 2 | 46a2b6931 ea44a8fcd |
| `src/llama-expert-cost.h` | A | expert residency | quasar | 2 | 46a2b6931 ea44a8fcd |
| `src/llama-expert-io.cpp` | A | expert residency | quasar | 2 | 7b4cab60e b0e0f76ff |
| `src/llama-expert-io.h` | A | expert residency | quasar | 2 | 7b4cab60e b0e0f76ff |
| `src/llama-expert-opts.cpp` | A | expert residency | quasar | 4 | 681a4b502 bb133c04c 7f4f5fec6 175fb16bf |
| `src/llama-expert-opts.h` | A | expert residency | quasar | 3 | 681a4b502 7f4f5fec6 175fb16bf |
| `src/llama-expert-prefetch.cpp` | A | expert residency | quasar | 2 | 175fb16bf 55d4213a4 |
| `src/llama-expert-prefetch.h` | A | expert residency | quasar | 2 | 175fb16bf 55d4213a4 |
| `src/llama-expert-residency.cpp` | A | expert residency | quasar | 6 | 7b4cab60e 64843d495 d3a9596af 55d4213a4 ea44a8fcd b0e0f76ff |
| `src/llama-expert-residency.h` | A | expert residency | quasar | 5 | 64843d495 d3a9596af 55d4213a4 ea44a8fcd b0e0f76ff |
| `src/llama-expert-runtime.cpp` | A | expert residency | quasar | 11 | 681a4b502 bb133c04c 9d4b5e383 175fb16bf ac1a2d2fa d3a9596af 55d4213a4 46a2b6931 b0b32337c ea44a8fcd 82d76e3fa |
| `src/llama-expert-runtime.h` | A | expert residency | quasar | 8 | bb133c04c 9d4b5e383 175fb16bf ac1a2d2fa d3a9596af b0b32337c ea44a8fcd 82d76e3fa |
| `src/llama-ext.h` | M | llama runtime / API | turboquant | 6 |  |
| `src/llama-graph.cpp` | M | llama runtime / API | turboquant+quasar | 30 | 3714972a9 aa1491ef6 87327f381 e6e06894c 05fec613f 466e388a4 93e078b84 d324b1b36 4ebf3a90e 40dc6a6e3 057a51d80 d3a9596af 55d4213a4 b0b32337c ea44a8fcd 82d76e3fa |
| `src/llama-graph.h` | M | llama runtime / API | turboquant+quasar | 9 | 3714972a9 4ebf3a90e 057a51d80 82d76e3fa |
| `src/llama-host-pin.cpp` | A | llama runtime / API | quasar | 2 | 3e33422f6 1aa6ae5bd |
| `src/llama-host-pin.h` | A | llama runtime / API | quasar | 2 | 3e33422f6 1aa6ae5bd |
| `src/llama-hparams.cpp` | M | llama runtime / API | turboquant | 7 |  |
| `src/llama-hparams.h` | M | llama runtime / API | turboquant | 11 |  |
| `src/llama-impl.cpp` | M | llama runtime / API | quasar | 1 | 3c5732ad2 |
| `src/llama-impl.h` | M | llama runtime / API | turboquant+quasar | 2 | 3c5732ad2 |
| `src/llama-kv-cache.cpp` | M | KV cache / memory | turboquant+quasar | 44 | 11e664cb0 e6e06894c 4ebf3a90e 40dc6a6e3 |
| `src/llama-kv-cache-dsa-iswa.h` | M | KV cache / memory | turboquant | 1 |  |
| `src/llama-kv-cache-dsv4.cpp` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-kv-cache-dsv4.h` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-kv-cache.h` | M | KV cache / memory | turboquant+quasar | 14 | 4ebf3a90e |
| `src/llama-kv-cache-iswa.cpp` | M | KV cache / memory | turboquant | 2 |  |
| `src/llama-kv-cache-iswa.h` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-kv-cells.h` | M | KV cache / memory | turboquant | 1 |  |
| `src/llama-kv-policy.cpp` | A | KV cache / memory | quasar | 1 | 4ebf3a90e |
| `src/llama-kv-policy.h` | A | KV cache / memory | quasar | 2 | 61cd36547 4ebf3a90e |
| `src/llama-kv-stream-config.cpp` | A | KV cache / memory | turboquant | 4 |  |
| `src/llama-kv-stream-config.h` | A | KV cache / memory | turboquant | 4 |  |
| `src/llama-kv-stream-plan.cpp` | A | KV cache / memory | turboquant | 2 |  |
| `src/llama-kv-stream-plan.h` | A | KV cache / memory | turboquant | 2 |  |
| `src/llama-memory.h` | M | KV cache / memory | turboquant+quasar | 5 | 4ebf3a90e |
| `src/llama-memory-hybrid.cpp` | M | KV cache / memory | turboquant+quasar | 6 | 4ebf3a90e |
| `src/llama-memory-hybrid.h` | M | KV cache / memory | turboquant+quasar | 6 | 4ebf3a90e |
| `src/llama-memory-hybrid-idx.cpp` | M | KV cache / memory | turboquant | 0 |  |
| `src/llama-memory-hybrid-idx.h` | M | KV cache / memory | turboquant | 6 |  |
| `src/llama-memory-hybrid-iswa.cpp` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-memory-hybrid-iswa.h` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-memory-recurrent.cpp` | M | KV cache / memory | turboquant+quasar | 5 | d324b1b36 |
| `src/llama-memory-recurrent.h` | M | KV cache / memory | turboquant | 4 |  |
| `src/llama-mmap.cpp` | M | llama runtime / API | turboquant | 0 |  |
| `src/llama-mmap.h` | M | llama runtime / API | turboquant | 0 |  |
| `src/llama-model.cpp` | M | models / loader | turboquant+quasar | 38 | e6e06894c c96cc2b13 d3284882c 3e33422f6 64843d495 82d76e3fa 00cf14285 |
| `src/llama-model.h` | M | models / loader | turboquant+quasar | 15 | d3284882c 64843d495 ea44a8fcd 82d76e3fa 00cf14285 |
| `src/llama-model-loader.cpp` | M | models / loader | turboquant+quasar | 12 | 0fa56a2d6 5a11325f1 08fcf8571 bc427dd50 |
| `src/llama-model-loader.h` | M | models / loader | turboquant+quasar | 4 | 5a11325f1 bc427dd50 |
| `src/llama-model-saver.cpp` | M | models / loader | turboquant | 0 |  |
| `src/llama-model-saver.h` | M | models / loader | turboquant | 1 |  |
| `src/llama-moe-cache.cpp` | M | llama runtime / API | quasar | 7 | fb61a8d0e 87327f381 7f4f5fec6 3e33422f6 1aa6ae5bd 057a51d80 3c5732ad2 |
| `src/llama-moe-cache.h` | M | llama runtime / API | quasar | 3 | 87327f381 7f4f5fec6 057a51d80 |
| `src/llama-moe-cache-lru.h` | A | llama runtime / API | quasar | 1 | 87327f381 |
| `src/llama-moe-offload.cpp` | A | llama runtime / API | quasar | 6 | 87327f381 bb133c04c bea894535 9d4b5e383 175fb16bf 057a51d80 |
| `src/llama-moe-offload.h` | A | llama runtime / API | quasar | 3 | 87327f381 9d4b5e383 057a51d80 |
| `src/llama-quant.cpp` | M | llama runtime / API | turboquant+quasar | 16 | 9ce60df2b 9510feb33 cf12027e5 0fa56a2d6 08fcf8571 |
| `src/llama-quant-estimate.cpp` | A | llama runtime / API | quasar | 1 | 9510feb33 |
| `src/llama-quant-estimate.h` | A | llama runtime / API | quasar | 1 | 9510feb33 |
| `src/llama-ser.cpp` | A | llama runtime / API | quasar | 5 | 6c0e7a170 02a29255e 05fec613f 466e388a4 93e078b84 |
| `src/llama-ser.h` | A | llama runtime / API | quasar | 5 | 6c0e7a170 02a29255e 05fec613f 466e388a4 93e078b84 |
| `src/llama-vocab.cpp` | M | models / loader | turboquant | 2 |  |
| `src/llama-vocab.h` | M | models / loader | turboquant | 0 |  |
| `src/models/deepseek41.cpp` | M | models / loader | quasar | 1 | bc427dd50 |
| `src/models/deepseek4.cpp` | M | models / loader | turboquant | 0 |  |
| `src/models/delta-net-base.cpp` | M | models / loader | turboquant+quasar | 5 | d324b1b36 |
| `src/models/dflash.cpp` | M | models / loader | turboquant | 6 |  |
| `src/models/eagle3.cpp` | M | models / loader | turboquant | 0 |  |
| `src/models/gemma4.cpp` | M | models / loader | turboquant+quasar | 2 | 20e6dc5a0 |
| `src/models/glm4.cpp` | M | models / loader | quasar | 3 | f1db47f50 bb1da9904 734d3307d |
| `src/models/glm-dsa.cpp` | M | models / loader | turboquant | 1 |  |
| `src/models/laguna.cpp` | M | models / loader | turboquant | 1 |  |
| `src/models/models.h` | M | models / loader | turboquant+quasar | 24 | c96cc2b13 734d3307d d3284882c 211c41e74 |
| `src/models/muse-glimmer.cpp` | M | models / loader | turboquant | 0 |  |
| `src/models/qwen35.cpp` | M | models / loader | turboquant+quasar | 7 | 3714972a9 8eee78a9d cb71f1127 211c41e74 |
| `src/models/qwen35moe.cpp` | M | models / loader | turboquant | 1 |  |
| `src/models/qwen4exp.cpp` | M | models / loader | turboquant | 0 |  |
| `src/models/spark2-5.cpp` | M | models / loader | turboquant | 0 |  |
| `src/turbo-rotation-data-32.h` | A | llama runtime / API | turboquant | 1 |  |
| `src/turbo-rotation-data.h` | A | llama runtime / API | turboquant | 1 |  |
| `tests/CMakeLists.txt` | M | tests | turboquant+quasar | 37 | 8fa327aac bee519e68 81f702f17 3ae57da40 3210d2d3a 466e388a4 9510feb33 7f4f5fec6 94366d4e0 20e6dc5a0 bfc897ded 93e078b84 088ad429b 19c5e8459 fb71d80ba 6a2060788 55d4213a4 d1bec9d05 c45e71207 e14d05b8e bc427dd50 |
| `tests/llama-kv-stream-softmax.cpp` | A | tests | turboquant | 1 |  |
| `tests/llama-kv-stream-softmax.h` | A | tests | turboquant | 1 |  |
| `tests/test-arg-parser.cpp` | M | tests | turboquant | 6 |  |
| `tests/test-backend-ops.cpp` | M | tests | turboquant+quasar | 68 | f1db47f50 58ecb881e 9588a91e4 7ca962298 9016aff15 bfb9200f7 7eb400df2 6c0e7a170 4dbb010c2 750c8585b d1ccb87a9 3c10396cb 5d03dfe24 c899e6e12 baa13daec 0fa56a2d6 ccc3f8404 f928949ff 86d864c39 d0d59e479 40dc6a6e3 a56cea108 32643394c ef3abd577 a2a89ce50 12e4cfb29 c45e71207 08fcf8571 |
| `tests/test-backend-sched.cpp` | A | tests | quasar | 1 | cafec44b8 |
| `tests/test-chat.cpp` | M | tests | turboquant+quasar | 4 | 8fa327aac |
| `tests/test-cpu-workbuf.cpp` | A | tests | quasar | 1 | 94366d4e0 |
| `tests/test-cuda-graph-prefill.cpp` | A | tests | quasar | 1 | fb71d80ba |
| `tests/test-drama3-rope.cpp` | A | tests | turboquant | 1 |  |
| `tests/test-expert-cost.cpp` | A | tests | quasar | 2 | 46a2b6931 d1bec9d05 |
| `tests/test-expert-prefetch.cpp` | A | tests | quasar | 1 | 55d4213a4 |
| `tests/test-expert-residency.cpp` | A | tests | quasar | 4 | 7b4cab60e d3a9596af 55d4213a4 e14d05b8e |
| `tests/test-gguf.cpp` | M | tests | quasar | 2 | 37d50821b e6e06894c |
| `tests/test-gguf-ik-compat.cpp` | A | tests | quasar | 4 | e565bde8b 0fa56a2d6 7b1d66378 bc427dd50 |
| `tests/test-glm-ocr-mtp.cpp` | A | tests | quasar | 2 | c98bd6d60 3210d2d3a |
| `tests/test-iqk-moe.cpp` | A | tests | quasar | 2 | 06d3b0f11 6a2060788 |
| `tests/test-jinja.cpp` | M | tests | quasar | 1 | 8fa327aac |
| `tests/test-json-schema.cpp` | M | tests | quasar | 1 | 8fa327aac |
| `tests/test-kv-mean-center.cpp` | M | tests | quasar | 1 | 3ae57da40 |
| `tests/test-kv-stream-bench-config.cpp` | A | tests | turboquant | 1 |  |
| `tests/test-kv-stream-config.cpp` | A | tests | turboquant | 4 |  |
| `tests/test-kv-stream-cuda-attn.cpp` | A | tests | turboquant | 8 |  |
| `tests/test-kv-stream-cuda-buffer.cpp` | A | tests | turboquant | 4 |  |
| `tests/test-kv-stream-cuda-set-rows.cpp` | A | tests | turboquant+quasar | 8 | e6e06894c |
| `tests/test-kv-stream-plan.cpp` | A | tests | turboquant | 2 |  |
| `tests/test-kv-stream-softmax.cpp` | A | tests | turboquant | 1 |  |
| `tests/test-llama-archs.cpp` | M | tests | turboquant+quasar | 20 | e6e06894c 0285aabe7 d3284882c 20e6dc5a0 cc65cd155 5481282ba d3a9596af 55d4213a4 46a2b6931 b0b32337c d1bec9d05 54c4ec4e0 |
| `tests/test-moe-cache-policy.cpp` | A | tests | quasar | 2 | 87327f381 7f4f5fec6 |
| `tests/test-mul-mat-id-table.cpp` | A | tests | quasar | 3 | a2a89ce50 12e4cfb29 c45e71207 |
| `tests/test-peg-parser.cpp` | M | tests | quasar | 1 | 8fa327aac |
| `tests/test-quant-estimate.cpp` | A | tests | quasar | 1 | 9510feb33 |
| `tests/test-quantize-fns.cpp` | M | tests | turboquant+quasar | 14 | 0fa56a2d6 d0d59e479 40dc6a6e3 08fcf8571 |
| `tests/test-repack-lossless.cpp` | A | tests | quasar | 1 | 19c5e8459 |
| `tests/test-ser.cpp` | A | tests | quasar | 5 | 6c0e7a170 02a29255e 05fec613f 466e388a4 93e078b84 |
| `tests/test-server-component.cpp` | M | tests | quasar | 4 | 728e7ee85 ce0d954eb 8fa327aac d2c5e8e03 |
| `tests/test-server-quasar-cache.cpp` | A | tests | quasar | 7 | 8fa327aac 8bae02dd6 d921c834e 1ebfce90a 22fdc0202 2dec13e8e 088ad429b |
| `tests/test-sha256.c` | A | tests | quasar | 1 | 8fa327aac |
| `tests/test-speculative-adaptive.cpp` | A | tests | turboquant+quasar | 2 | 350091b12 |
| `tests/test-speculative-draft-params.cpp` | A | tests | quasar | 2 | 28b0d73a5 bfc897ded |
| `tests/test-suffix-tree.cpp` | A | tests | quasar | 1 | 81f702f17 |
| `tests/test-turbo-quant.c` | A | tests | turboquant | 7 |  |
| `tests/test-turbo-set-rows.cpp` | A | tests | quasar | 1 | bee519e68 |
| `tools/cli/cli-context.cpp` | M | tools / examples | turboquant | 1 |  |
| `tools/cli/README.md` | M | tools / examples | turboquant+quasar | 4 | 07fa589ac |
| `tools/CMakeLists.txt` | M | tools / examples | turboquant+quasar | 2 | 5fe234372 |
| `tools/completion/README.md` | M | tools / examples | turboquant+quasar | 3 | 07fa589ac |
| `tools/fit-params/fit-params.cpp` | M | tools / examples | turboquant | 1 |  |
| `tools/kv-stream-bench/CMakeLists.txt` | A | tools / examples | turboquant | 1 |  |
| `tools/kv-stream-bench/kv-stream-bench-config.cpp` | A | tools / examples | turboquant | 1 |  |
| `tools/kv-stream-bench/kv-stream-bench-config.h` | A | tools / examples | turboquant | 1 |  |
| `tools/kv-stream-bench/main.cpp` | A | tools / examples | turboquant | 1 |  |
| `tools/llama-bench/llama-bench.cpp` | M | tools / examples | turboquant+quasar | 11 | 7fd5bda2b |
| `tools/mtmd/clip.cpp` | D | tools / examples | turboquant | 1 |  |
| `tools/mtmd/clip-impl.h` | D | tools / examples | turboquant | 1 |  |
| `tools/mtmd/clip-model.h` | D | tools / examples | turboquant | 1 |  |
| `tools/mtmd/CMakeLists.txt` | M | tools / examples | turboquant | 0 |  |
| `tools/mtmd/models/models.h` | M | tools / examples | turboquant | 0 |  |
| `tools/mtmd/models/muse-glimmer.cpp` | M | tools / examples | turboquant | 1 |  |
| `tools/mtmd/mtmd.cpp` | M | tools / examples | turboquant+quasar | 1 | 8fa327aac |
| `tools/mtmd/mtmd-image.cpp` | M | tools / examples | turboquant | 1 |  |
| `tools/mtmd/mtmd-image.h` | M | tools / examples | turboquant | 1 |  |
| `tools/perplexity/perplexity.cpp` | M | tools / examples | turboquant | 2 |  |
| `tools/quantize/quantize.cpp` | M | tools / examples | turboquant+quasar | 6 | 9510feb33 0fa56a2d6 08fcf8571 |
| `tools/quantize/README.md` | M | tools / examples | quasar | 1 | 210bd5f4b |
| `tools/quant-plan/hardware/amd-rdna-24g.json` | A | tools / examples | quasar | 1 | ddf9914cf |
| `tools/quant-plan/hardware/dual-gpu-128g.json` | A | tools / examples | quasar | 1 | ddf9914cf |
| `tools/quant-plan/hardware/quasar-server.json` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/quant-plan/hardware/single-gpu-16g.json` | A | tools / examples | quasar | 1 | ddf9914cf |
| `tools/quant-plan/llama-quant-plan.py` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/quant-plan/models/deepseek-v4.1-flash.json` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/quant-plan/models/kimi-k3.json` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/quant-plan/models/qwen3-30b-a3b.json` | A | tools / examples | quasar | 1 | ddf9914cf |
| `tools/quant-plan/test_quant_plan.py` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/server/CMakeLists.txt` | M | tools / examples | quasar | 1 | 088ad429b |
| `tools/server/README-dev.md` | M | tools / examples | quasar | 1 | d3c9eb0b7 |
| `tools/server/README.md` | M | tools / examples | turboquant+quasar | 6 | d2c5e8e03 f3c3424d6 07fa589ac |
| `tools/server/server-chat.cpp` | M | tools / examples | turboquant | 0 |  |
| `tools/server/server-common.cpp` | M | tools / examples | turboquant+quasar | 5 | 728e7ee85 8fa327aac d2c5e8e03 c17a932b1 |
| `tools/server/server-common.h` | M | tools / examples | quasar | 4 | 8fa327aac d2c5e8e03 d3c9eb0b7 c17a932b1 |
| `tools/server/server-context.cpp` | M | tools / examples | turboquant+quasar | 29 | 8fa327aac 544d3cb47 d2c5e8e03 d3c9eb0b7 11824619e c17a932b1 c52f870b7 a78b70bff 8bae02dd6 d921c834e c315ff5bd 22fdc0202 2dec13e8e 09b437404 |
| `tools/server/server.cpp` | M | tools / examples | quasar | 1 | d3c9eb0b7 |
| `tools/server/server-quasar-cache.cpp` | A | tools / examples | quasar | 4 | 8fa327aac 22fdc0202 2dec13e8e 088ad429b |
| `tools/server/server-quasar-cache.h` | A | tools / examples | quasar | 4 | 8fa327aac 22fdc0202 2dec13e8e 088ad429b |
| `tools/server/server-queue.cpp` | M | tools / examples | quasar | 1 | d3c9eb0b7 |
| `tools/server/server-queue.h` | M | tools / examples | quasar | 1 | d3c9eb0b7 |
| `tools/server/server-schema.cpp` | M | tools / examples | quasar | 1 | 8fa327aac |
| `tools/server/server-schema.h` | M | tools / examples | quasar | 1 | 8fa327aac |
| `tools/server/server-slot-sched.cpp` | A | tools / examples | quasar | 7 | 8fa327aac 322779ec1 d2c5e8e03 c17a932b1 c52f870b7 8bae02dd6 d921c834e |
| `tools/server/server-slot-sched.h` | A | tools / examples | quasar | 4 | d2c5e8e03 c52f870b7 8bae02dd6 d921c834e |
| `tools/server/server-task.cpp` | M | tools / examples | turboquant+quasar | 6 | 8fa327aac d2c5e8e03 22fdc0202 2dec13e8e 088ad429b |
| `tools/server/server-task.h` | M | tools / examples | quasar | 5 | da01c6d16 8fa327aac d2c5e8e03 22fdc0202 2dec13e8e |
| `tools/server/tests/unit/test_cache_disk.py` | A | tools / examples | quasar | 1 | d2c5e8e03 |
| `tools/server/tests/unit/test_compat_anthropic.py` | M | tools / examples | turboquant | 1 |  |
| `tools/server/tests/unit/test_completion.py` | M | tools / examples | quasar | 3 | 8fa327aac c17a932b1 c52f870b7 |
| `tools/server/tests/unit/test_sleep.py` | M | tools / examples | quasar | 2 | d3c9eb0b7 c17a932b1 |
| `tools/server/tests/unit/test_slot_save.py` | M | tools / examples | quasar | 1 | 8fa327aac |
| `tools/server/tests/unit/test_speculative.py` | M | tools / examples | quasar | 1 | 11824619e |
| `tools/server/tests/unit/test_template.py` | M | tools / examples | quasar | 1 | c17a932b1 |
| `tools/server/tests/utils.py` | M | tools / examples | quasar | 1 | d2c5e8e03 |
| `tools/sweep-bench/CMakeLists.txt` | A | tools / examples | quasar | 1 | 5fe234372 |
| `tools/sweep-bench/README.md` | A | tools / examples | quasar | 1 | 5fe234372 |
| `tools/sweep-bench/sweep-bench.cpp` | A | tools / examples | quasar | 2 | 650922771 5fe234372 |
| `tools/sweep-bench/sweep-bench-plot.py` | A | tools / examples | quasar | 1 | 5fe234372 |
| `vendor/cpp-httplib/CMakeLists.txt` | M | other | turboquant | 0 |  |
| `vendor/hash/sha256-block-update.patch` | A | other | quasar | 1 | 8fa327aac |
| `vendor/hash/sha256/sha256.c` | M | other | quasar | 1 | 8fa327aac |

3529 more files differ from prismml/prism only through the direct merge of ggml/master (upstream code PrismML has not taken yet); not listed.

### Churn: the 20 most-touched files

Non-merge commits since the PrismML merge base (d22d40328) per file, ggml-org master's own commits excluded.

| file | commits |
|---|---:|
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 96 |
| `tests/test-backend-ops.cpp` | 68 |
| `src/llama-context.cpp` | 56 |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | 48 |
| `src/llama-kv-cache.cpp` | 44 |
| `ggml/src/ggml-cuda/mmvq-tq.cu` | 42 |
| `src/llama-model.cpp` | 38 |
| `common/arg.cpp` | 37 |
| `tests/CMakeLists.txt` | 37 |
| `AGENTS.md` | 35 |
| `src/llama-graph.cpp` | 30 |
| `tools/server/server-context.cpp` | 29 |
| `docs/quasar/UPSTREAM-SYNC-20261120.md` | 27 |
| `ggml/src/ggml-cpu/ggml-cpu.c` | 27 |
| `ggml/src/ggml-cuda/fattn.cu` | 27 |
| `common/speculative.cpp` | 25 |
| `src/models/models.h` | 24 |
| `docs/quasar/PATCH-SURFACE.md` | 23 |
| `ggml/src/ggml-cuda/common.cuh` | 23 |
| `gguf-py/gguf/constants.py` | 22 |
