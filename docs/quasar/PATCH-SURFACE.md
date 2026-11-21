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
- **EOG text stays out of the response** (ik_llama.cpp #2828): `process_token()` in
  `tools/server/server-context.cpp` clears `text_to_send` of an end-of-generation token unless it is in
  the request's `preserved_tokens`. Upstream renders the piece with `--special`. Keep the hook on a sync.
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
  side; `LLAMA_ATTN_ROT_K_NROT` forces the K size (default 0 = upstream largest power of two).
- **Vulkan FA f32 accumulation** for every quantized K/V type (`ggml-vulkan.cpp`, f32acc predicate).
  q8_0 at head size 128 produced inf with f16 accumulation on RADV (reproduced in test-backend-ops).
- **CUDA `quantize_q8_1`** stores `ds.y = d * sum(q)` (TheTom `6000b3c66`, matches the CPU reference).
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
| 53 | TURBO2_0 | TheTom, moved off 43 | runtime KV only |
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
| | COUNT 144 today → 159 with the ik types | | |

ik_llama runtime-only types (97–99, 136, 147–151) and repacked `_R*` types are never written to or
read from GGUF. Known-but-unsupported ik IDs must fail with a clear error at load.

Other enums:

- `ggml_ftype`: PrismML PQ2_0 = 128, PTQ1_0 = 129; ConvRot Q8_CR/Q5_CR/Q6_CR = 130–132
  (29 reserved for upstream F8_E4M3).
- `llama_ftype` for the ik trellis types: IQ1_KT = 156 (ik's value), IQ2_KT/IQ3_KT/IQ4_KT = 164-166 (ik's 151-153 are
  taken by TQ3_1S/TQ4_1S/Q8_CR here; `general.file_type` is display-only).
- `llama_ftype`: PrismML PQ2_0 = 141, PQ2_0_LEGACY = 142, PTQ1_0 = 143; TheTom TQ3_1S = 150,
  TQ4_1S = 151, Q8_CR = 152, Q5_CR = 153, Q6_CR = 154 (42 reserved for upstream F8_E4M3).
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

**Churn** is the number of non-merge commits touching the file since the merge base with PrismML's
`prism` branch (`git log --no-merges <base>..main -- <file>`, computed by the script). It is the
sync-cost proxy: high-churn files are where upstream syncs conflict. The `files` column of the
"Which side wins" table counts files per area, not commits; use the churn table at the end of the
appendix for touch counts.

<!-- generated by scripts/quasar-patch-surface.sh main (ee4f07324) vs prismml/prism (5628c7338) -->

| file | st | area | origin | churn | quasar commits |
|---|---|---|---|---:|---|
| `AGENTS.md` | M | docs | turboquant | 8 |  |
| `bench/baselines/helios-CPU-llama-dense.json` | A | other | quasar | 1 | 19f423bfb |
| `bench/baselines/helios-Vulkan0-llama-dense.json` | A | other | quasar | 1 | 19f423bfb |
| `bench/baselines/README.md` | A | docs | quasar | 1 | 19f423bfb |
| `benchmarks/benchmark_kv_memory.py` | A | other | turboquant | 1 |  |
| `benchmarks/benchmark_kv_stream.py` | A | other | turboquant | 4 |  |
| `benchmarks/benchmark_kv_type_matrix.py` | A | other | turboquant | 1 |  |
| `benchmarks/README.md` | A | docs | turboquant | 4 |  |
| `CMakeLists.txt` | M | other | quasar | 1 | b0e0f76ff |
| `common/arg.cpp` | M | common / CLI | turboquant+quasar | 26 | 09b437404 057a51d80 d3a9596af 55d4213a4 46a2b6931 82d76e3fa 00cf14285 73d5a3f10 |
| `common/chat-auto-parser-generator.cpp` | M | common / CLI | turboquant | 1 |  |
| `common/CMakeLists.txt` | M | common / CLI | quasar | 1 | 73d5a3f10 |
| `common/common.cpp` | M | common / CLI | turboquant+quasar | 14 | 82d76e3fa 00cf14285 |
| `common/common.h` | M | common / CLI | turboquant+quasar | 13 | 09b437404 82d76e3fa 00cf14285 73d5a3f10 |
| `common/fit.cpp` | M | common / CLI | turboquant+quasar | 1 | 6fee21304 |
| `common/speculative-adaptive.h` | A | common / CLI | turboquant | 1 |  |
| `common/speculative.cpp` | M | common / CLI | turboquant+quasar | 19 | 650922771 73d5a3f10 |
| `common/suffix-tree.cpp` | A | common / CLI | quasar | 1 | 73d5a3f10 |
| `common/suffix-tree.h` | A | common / CLI | quasar | 1 | 73d5a3f10 |
| `conversion/fish_omni.py` | A | python / conversion | turboquant | 1 |  |
| `conversion/__init__.py` | M | python / conversion | turboquant | 7 |  |
| `conversion/laguna.py` | M | python / conversion | turboquant | 1 |  |
| `docs/KV-cache-quantization.md` | A | docs | turboquant | 4 |  |
| `docs/kv-stream.md` | A | docs | turboquant | 12 |  |
| `docs/quality-benchmarks.md` | A | docs | turboquant | 1 |  |
| `docs/quasar/assets/banner-dark.svg` | A | docs | quasar | 1 | 8c00c0baf |
| `docs/quasar/assets/banner.svg` | A | docs | quasar | 1 | 8c00c0baf |
| `docs/quasar/assets/bench-dark.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/bench.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/divider-dark.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/divider.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/gen_assets.py` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/tiers-dark.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/assets/tiers.svg` | A | docs | quasar | 1 | 69acf5eb4 |
| `docs/quasar/CUDA-PREFILL-GRAPHS.md` | A | docs | quasar | 1 | fb71d80ba |
| `docs/quasar/LOCAL-SERVING.md` | A | docs | quasar | 3 | 1fc4797d8 3703a8ae1 09b437404 |
| `docs/quasar/P0-BENCH.md` | A | docs | quasar | 1 | 9ab12832d |
| `docs/quasar/PATCH-SURFACE.md` | A | docs | quasar | 5 | ee4f07324 8c00c0baf 09569f155 88c30afea 6f50bb358 |
| `docs/quasar/QUANT-PLANNER.md` | A | docs | quasar | 1 | c021933f2 |
| `docs/quasar/UPSTREAM-PR-ALIGNMENT.md` | A | docs | quasar | 3 | ee4f07324 f15e8e954 a9535544d |
| `docs/quasar/VULKAN-RDNA4-MATMUL-TUNING.md` | A | docs | quasar | 2 | ad78f1cc0 b43451baa |
| `docs/speculative.md` | M | docs | turboquant | 4 |  |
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
| `examples/turboanchorkv/CMakeLists.txt` | A | tools / examples | turboquant | 1 |  |
| `examples/turboanchorkv/make-needle-prompt.py` | A | tools / examples | turboquant | 1 |  |
| `examples/turboanchorkv/README.md` | A | tools / examples | turboquant | 3 |  |
| `examples/turboanchorkv/turboanchorkv.cpp` | A | tools / examples | turboquant | 2 |  |
| `ggml/include/ggml-cpu.h` | M | ggml core / ABI | quasar | 2 | 6a2060788 734e701c5 |
| `ggml/include/ggml-cuda.h` | M | ggml core / ABI | turboquant | 4 |  |
| `ggml/include/ggml.h` | M | ggml core / ABI | turboquant+quasar | 12 | 734e701c5 71644d293 08fcf8571 |
| `ggml/include/ggml-rpc.h` | M | ggml core / ABI | turboquant | 2 |  |
| `ggml/include/ggml-vulkan.h` | M | ggml core / ABI | turboquant | 2 |  |
| `ggml/src/CMakeLists.txt` | M | ggml other | turboquant+quasar | 2 | 08fcf8571 |
| `ggml/src/ggml-backend.cpp` | M | ggml backend / scheduler | turboquant+quasar | 9 | 71644d293 3c5732ad2 8aa6ff1af 5f750d864 592cf9420 |
| `ggml/src/ggml-backend-meta.cpp` | M | ggml backend / scheduler | turboquant | 5 |  |
| `ggml/src/ggml.c` | M | ggml core / ABI | turboquant+quasar | 11 | ef3abd577 71644d293 08fcf8571 |
| `ggml/src/ggml-common.h` | M | ggml core / ABI | turboquant+quasar | 7 | 08fcf8571 |
| `ggml/src/ggml-cpu/CMakeLists.txt` | M | CPU / quants | quasar | 2 | 30d4e83dc 08fcf8571 |
| `ggml/src/ggml-cpu/ggml-cpu.c` | M | CPU / quants | turboquant+quasar | 22 | a2a89ce50 30d4e83dc 1873b7fcd 46a2b6931 734e701c5 71644d293 592cf9420 08fcf8571 |
| `ggml/src/ggml-cpu/ggml-cpu.cpp` | M | CPU / quants | quasar | 1 | 71644d293 |
| `ggml/src/ggml-cpu/ggml-cpu-impl.h` | M | CPU / quants | turboquant | 1 |  |
| `ggml/src/ggml-cpu/iqk-quants-avx2.cpp` | A | CPU / quants | quasar | 1 | 30d4e83dc |
| `ggml/src/ggml-cpu/iqk-quants.cpp` | A | CPU / quants | quasar | 2 | 6a2060788 08fcf8571 |
| `ggml/src/ggml-cpu/iqk-quants.h` | A | CPU / quants | quasar | 2 | 30d4e83dc 08fcf8571 |
| `ggml/src/ggml-cpu/ops.cpp` | M | CPU / quants | turboquant+quasar | 15 | 08fcf8571 |
| `ggml/src/ggml-cpu/ops.h` | M | CPU / quants | turboquant | 1 |  |
| `ggml/src/ggml-cpu/tiled/tiled.cpp` | M | CPU / quants | quasar | 1 | 71644d293 |
| `ggml/src/ggml-cuda/chain.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/chain.cuh` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/CMakeLists.txt` | M | CUDA / HIP | turboquant+quasar | 5 | dca71bca5 a9db4156d |
| `ggml/src/ggml-cuda/common.cuh` | M | CUDA / HIP | turboquant+quasar | 18 | ef3abd577 71644d293 |
| `ggml/src/ggml-cuda/convert.cu` | M | CUDA / HIP | turboquant+quasar | 9 | dca71bca5 |
| `ggml/src/ggml-cuda/convrot.cu` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/convrot.cuh` | A | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/cpy.cu` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/dequantize.cuh` | M | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/dsv4-hc.cu` | M | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/fattn-common.cuh` | M | CUDA / HIP | turboquant | 8 |  |
| `ggml/src/ggml-cuda/fattn.cu` | M | CUDA / HIP | turboquant+quasar | 26 | a9db4156d |
| `ggml/src/ggml-cuda/fattn.cuh` | M | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | M | CUDA / HIP | turboquant+quasar | 1 | a9db4156d |
| `ggml/src/ggml-cuda/fattn-mma-turbo.cuh` | A | CUDA / HIP | turboquant+quasar | 6 | a9db4156d |
| `ggml/src/ggml-cuda/fattn-swizzle.cuh` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/fattn-tile.cu` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/fattn-vec.cuh` | M | CUDA / HIP | turboquant | 14 |  |
| `ggml/src/ggml-cuda/getrows.cu` | M | CUDA / HIP | turboquant+quasar | 2 | dca71bca5 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | M | CUDA / HIP | turboquant+quasar | 70 | 32643394c ef3abd577 fb71d80ba a2a89ce50 057a51d80 734e701c5 71644d293 dca71bca5 |
| `ggml/src/ggml-cuda/ggml-cuda-kv-stream-testing.h` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/graph-prefill.h` | A | CUDA / HIP | quasar | 1 | fb71d80ba |
| `ggml/src/ggml-cuda/iqk/iqk-common.cuh` | A | CUDA / HIP | quasar | 1 | dca71bca5 |
| `ggml/src/ggml-cuda/iqk/iqk-convert.cu` | A | CUDA / HIP | quasar | 1 | dca71bca5 |
| `ggml/src/ggml-cuda/iqk/iqk.cuh` | A | CUDA / HIP | quasar | 2 | a2a89ce50 dca71bca5 |
| `ggml/src/ggml-cuda/iqk/iqk-mmq.cuh` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/iqk/iqk-mmvq.cu` | A | CUDA / HIP | quasar | 2 | a2a89ce50 dca71bca5 |
| `ggml/src/ggml-cuda/kv-stream-span-tuner.h` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/mmid.cu` | M | CUDA / HIP | quasar | 1 | 057a51d80 |
| `ggml/src/ggml-cuda/mmq-config-ampere.cuh` | M | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/mmq-config-cdna.cuh` | M | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/mmq-config-rdna2.cuh` | M | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/mmq-config-rdna3.cuh` | M | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/mmq.cu` | M | CUDA / HIP | turboquant+quasar | 5 | 32643394c 71644d293 |
| `ggml/src/ggml-cuda/mmq.cuh` | M | CUDA / HIP | turboquant+quasar | 6 | 32643394c 71644d293 |
| `ggml/src/ggml-cuda/mmq-load-tiles.cuh` | M | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/mmv-cr.cu` | A | CUDA / HIP | turboquant | 7 |  |
| `ggml/src/ggml-cuda/mmv-cr.cuh` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/mmvf.cu` | M | CUDA / HIP | turboquant+quasar | 7 | ef3abd577 |
| `ggml/src/ggml-cuda/mmvq.cu` | M | CUDA / HIP | turboquant+quasar | 11 | ef3abd577 057a51d80 71644d293 |
| `ggml/src/ggml-cuda/mmvq.cuh` | M | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/mmvq-tq.cu` | A | CUDA / HIP | turboquant+quasar | 28 | 057a51d80 734e701c5 |
| `ggml/src/ggml-cuda/mmvq-tq.cuh` | A | CUDA / HIP | turboquant | 3 |  |
| `ggml/src/ggml-cuda/moe-devsort.cu` | A | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/moe-devsort.cuh` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/quantize.cu` | M | CUDA / HIP | turboquant | 2 |  |
| `ggml/src/ggml-cuda/set-rows.cu` | M | CUDA / HIP | turboquant | 8 |  |
| `ggml/src/ggml-cuda/set-rows.cuh` | M | CUDA / HIP | turboquant | 1 |  |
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
| `ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq640-dv512.cu` | A | CUDA / HIP | turboquant | 1 |  |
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
| `ggml/src/ggml-cuda/template-instances/generate_cu_files.py` | M | CUDA / HIP | turboquant+quasar | 2 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_kl.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_ks.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_ks.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_ks.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_kss.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq5_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq5_ks.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-iq6_k.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-q6_0.cu` | A | CUDA / HIP | quasar | 1 | 32643394c |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-tq4_1s.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/top-k.cu` | M | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/turbo-innerq.cu` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/turbo-innerq.cuh` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/turbo-quant.cuh` | A | CUDA / HIP | turboquant | 4 |  |
| `ggml/src/ggml-cuda/turbo-wht.cu` | A | CUDA / HIP | turboquant | 5 |  |
| `ggml/src/ggml-cuda/turbo-wht.cuh` | A | CUDA / HIP | turboquant | 1 |  |
| `ggml/src/ggml-cuda/vendors/hip.h` | M | CUDA / HIP | turboquant | 5 |  |
| `ggml/src/ggml-cuda/vendors/musa.h` | M | CUDA / HIP | turboquant | 4 |  |
| `ggml/src/ggml-hip/CMakeLists.txt` | M | CUDA / HIP | turboquant+quasar | 7 | dca71bca5 a9db4156d |
| `ggml/src/ggml-impl.h` | M | ggml core / ABI | quasar | 2 | ef3abd577 71644d293 |
| `ggml/src/ggml-iqk-quants.cpp` | A | ggml other | quasar | 1 | 08fcf8571 |
| `ggml/src/ggml-iqk-quants.h` | A | ggml other | quasar | 1 | 08fcf8571 |
| `ggml/src/ggml-metal/CMakeLists.txt` | M | Metal | turboquant | 1 |  |
| `ggml/src/ggml-metal/ggml-metal-common.cpp` | M | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/ggml-metal.cpp` | M | Metal | turboquant | 4 |  |
| `ggml/src/ggml-metal/ggml-metal-device.cpp` | M | Metal | turboquant | 4 |  |
| `ggml/src/ggml-metal/ggml-metal-device.h` | M | Metal | turboquant | 4 |  |
| `ggml/src/ggml-metal/ggml-metal-device.m` | M | Metal | turboquant | 5 |  |
| `ggml/src/ggml-metal/ggml-metal-impl.h` | M | Metal | turboquant | 4 |  |
| `ggml/src/ggml-metal/ggml-metal-ops.cpp` | M | Metal | turboquant | 7 |  |
| `ggml/src/ggml-metal/ggml-metal-ops.h` | M | Metal | turboquant | 3 |  |
| `ggml/src/ggml-metal/kernels/fa_turbo.metal` | A | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/kernels/fa_vec_common.metal` | M | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/kernels/fa_vec_turbo.metal` | A | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/kernels/mul_mm.metal` | M | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/kernels/mul_mv.metal` | M | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/kernels/quantize.metal` | M | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/kernels/turbo.h` | A | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/kernels/turbo.metal` | A | Metal | merge | 0 |  |
| `ggml/src/ggml-metal/turbo-matrices.h` | A | Metal | turboquant | 1 |  |
| `ggml/src/ggml-metal/turbo-wht.h` | A | Metal | turboquant | 1 |  |
| `ggml/src/ggml-musa/CMakeLists.txt` | M | CUDA / HIP | quasar | 2 | dca71bca5 a9db4156d |
| `ggml/src/ggml-quants.c` | M | CPU / quants | turboquant+quasar | 5 | 08fcf8571 |
| `ggml/src/ggml-quants.h` | M | CPU / quants | turboquant+quasar | 6 | 08fcf8571 |
| `ggml/src/ggml-sycl/CMakeLists.txt` | M | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/common.hpp` | M | SYCL | turboquant | 2 |  |
| `ggml/src/ggml-sycl/convert.cpp` | M | SYCL | turboquant | 2 |  |
| `ggml/src/ggml-sycl/cpy.cpp` | M | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/fattn-common.hpp` | M | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/fattn.cpp` | M | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/fattn-vec.hpp` | M | SYCL | turboquant | 3 |  |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | M | SYCL | turboquant | 4 |  |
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
| `ggml/src/ggml-sycl/turbo-quant.hpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/turbo-wht.cpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-sycl/turbo-wht.hpp` | A | SYCL | turboquant | 1 |  |
| `ggml/src/ggml-turbo-quant.c` | A | CPU / quants | turboquant | 6 |  |
| `ggml/src/ggml-vulkan/CMakeLists.txt` | M | Vulkan | turboquant+quasar | 1 | dd3e11953 |
| `ggml/src/ggml-vulkan/ggml-vulkan-common.h` | M | Vulkan | quasar | 1 | 211c41e74 |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | M | Vulkan | turboquant+quasar | 33 | dd3e11953 ad78f1cc0 211c41e74 53ff840f2 b43451baa cc65cd155 2ffd5bae6 cd9bf865c |
| `ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h` | M | Vulkan | quasar | 1 | 211c41e74 |
| `ggml/src/ggml-vulkan/ggml-vulkan-replay.cpp` | A | Vulkan | quasar | 1 | dd3e11953 |
| `ggml/src/ggml-vulkan/ggml-vulkan-replay.h` | A | Vulkan | quasar | 1 | dd3e11953 |
| `ggml/src/ggml-vulkan/ggml-vulkan-types.h` | M | Vulkan | quasar | 2 | dd3e11953 211c41e74 |
| `ggml/src/ggml-vulkan/vulkan-shaders/copy_from_quant.comp` | M | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/copy_to_quant.comp` | M | Vulkan | turboquant | 5 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs_cm2.glsl` | M | Vulkan | turboquant | 3 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl` | M | Vulkan | turboquant | 5 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_tq3_1s.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_tq4_1s.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_turbo2_0.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_turbo3_0.comp` | A | Vulkan | turboquant | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/dequant_turbo4_0.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/fa_types.glsl` | M | Vulkan | merge | 0 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp` | M | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm2.comp` | M | Vulkan | turboquant | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` | M | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_dequant.glsl` | M | Vulkan | turboquant | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/fwht.comp` | M | Vulkan | quasar | 1 | 211c41e74 |
| `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp` | M | Vulkan | turboquant+quasar | 1 | 211c41e74 |
| `ggml/src/ggml-vulkan/vulkan-shaders/ggml_type_ids.glsl` | M | Vulkan | merge | 0 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq3_1s.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq4_1s.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl` | M | Vulkan | turboquant+quasar | 1 | b722317b9 |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp` | M | Vulkan | quasar | 1 | b43451baa |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1_funcs.glsl` | M | Vulkan | quasar | 1 | b43451baa |
| `ggml/src/ggml-vulkan/vulkan-shaders/ptq1_0.glsl` | M | Vulkan | quasar | 1 | b722317b9 |
| `ggml/src/ggml-vulkan/vulkan-shaders/tq_rotate_act.comp` | A | Vulkan | turboquant | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/turbo_wht.comp` | A | Vulkan | turboquant | 1 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/types.glsl` | M | Vulkan | turboquant | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` | M | Vulkan | turboquant+quasar | 14 | 211c41e74 b43451baa |
| `ggml/src/gguf.cpp` | M | ggml core / ABI | quasar | 2 | cc65cd155 bc427dd50 |
| `gguf-py/gguf/constants.py` | M | python / conversion | turboquant+quasar | 17 | 064047dd0 08fcf8571 |
| `gguf-py/gguf/gguf_writer.py` | M | python / conversion | turboquant | 4 |  |
| `gguf-py/gguf/quants.py` | M | python / conversion | turboquant+quasar | 2 | 08fcf8571 |
| `gguf-py/gguf/tensor_mapping.py` | M | python / conversion | turboquant | 4 |  |
| `.github/actions/windows-setup-openvino/action.yml` | D | CI / packaging | turboquant | 1 |  |
| `.github/FUNDING.yml` | A | CI / packaging | turboquant | 1 |  |
| `.github/labeler.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/build-apple.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/build-cann.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/build-openvino.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/docker.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/hip-quality-check.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/release.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/server-self-hosted.yml` | M | CI / packaging | turboquant | 1 |  |
| `.github/workflows/tqp-linux-release.yml` | A | CI / packaging | turboquant | 1 |  |
| `.github/workflows/tqp-release.yml` | A | CI / packaging | turboquant | 2 |  |
| `.github/workflows/ui-publish.yml` | M | CI / packaging | turboquant | 1 |  |
| `include/llama.h` | M | llama runtime / API | turboquant+quasar | 14 | 82d76e3fa 00cf14285 08fcf8571 |
| `README.md` | M | docs | quasar | 2 | 69acf5eb4 8c00c0baf |
| `scripts/hip/gcn-cdna-vgpr-check.py` | M | scripts | turboquant | 1 |  |
| `scripts/ppl_test.sh` | A | scripts | turboquant | 1 |  |
| `scripts/quasar-codegen-bench.py` | A | scripts | quasar | 1 | 09b437404 |
| `scripts/quasar-gate.sh` | A | scripts | quasar | 1 | 19f423bfb |
| `scripts/quasar-p0-bench.sh` | A | scripts | quasar | 1 | 9ab12832d |
| `scripts/quasar-patch-surface.sh` | A | scripts | quasar | 2 | ee4f07324 6f50bb358 |
| `scripts/quasar-serve-bonsai.sh` | A | scripts | quasar | 3 | eecf29cc5 3703a8ae1 09b437404 |
| `scripts/sync-upstreams.prs` | A | scripts | quasar | 1 | ae0936215 |
| `scripts/sync-upstreams.prs.state` | A | scripts | quasar | 1 | ae0936215 |
| `scripts/sync-upstreams.sh` | A | scripts | quasar | 2 | ae0936215 049bddd76 |
| `scripts/sync-upstreams.state` | A | scripts | quasar | 1 | 049bddd76 |
| `skills/add-new-model/SKILL.md` | M | docs | turboquant | 1 |  |
| `skills/code-review/SKILL.md` | M | docs | turboquant | 1 |  |
| `src/CMakeLists.txt` | M | llama runtime / API | turboquant+quasar | 8 | 057a51d80 55d4213a4 ea44a8fcd 82d76e3fa b0e0f76ff |
| `src/llama-batch.h` | M | llama runtime / API | turboquant | 1 |  |
| `src/llama-chat.cpp` | M | llama runtime / API | turboquant | 1 |  |
| `src/llama-chat.h` | M | llama runtime / API | turboquant | 1 |  |
| `src/llama-context.cpp` | M | llama runtime / API | turboquant+quasar | 44 | 057a51d80 ea44a8fcd 82d76e3fa 44affe576 3c5732ad2 8aa6ff1af 704e233d0 592cf9420 |
| `src/llama-context.h` | M | llama runtime / API | turboquant+quasar | 9 | 057a51d80 ea44a8fcd 82d76e3fa 8aa6ff1af 704e233d0 |
| `src/llama-cparams.h` | M | llama runtime / API | turboquant | 5 |  |
| `src/llama.cpp` | M | llama runtime / API | turboquant+quasar | 5 | ea44a8fcd 82d76e3fa 00cf14285 |
| `src/llama-expert-cache.cpp` | A | expert residency | quasar | 2 | d3a9596af b0e0f76ff |
| `src/llama-expert-cache.h` | A | expert residency | quasar | 4 | d3a9596af 55d4213a4 ea44a8fcd b0e0f76ff |
| `src/llama-expert-catalog.cpp` | A | expert residency | quasar | 1 | b0e0f76ff |
| `src/llama-expert-catalog.h` | A | expert residency | quasar | 1 | b0e0f76ff |
| `src/llama-expert-cost.cpp` | A | expert residency | quasar | 2 | 46a2b6931 ea44a8fcd |
| `src/llama-expert-cost.h` | A | expert residency | quasar | 2 | 46a2b6931 ea44a8fcd |
| `src/llama-expert-io.cpp` | A | expert residency | quasar | 1 | b0e0f76ff |
| `src/llama-expert-io.h` | A | expert residency | quasar | 1 | b0e0f76ff |
| `src/llama-expert-prefetch.cpp` | A | expert residency | quasar | 1 | 55d4213a4 |
| `src/llama-expert-prefetch.h` | A | expert residency | quasar | 1 | 55d4213a4 |
| `src/llama-expert-residency.cpp` | A | expert residency | quasar | 4 | d3a9596af 55d4213a4 ea44a8fcd b0e0f76ff |
| `src/llama-expert-residency.h` | A | expert residency | quasar | 4 | d3a9596af 55d4213a4 ea44a8fcd b0e0f76ff |
| `src/llama-expert-runtime.cpp` | A | expert residency | quasar | 6 | d3a9596af 55d4213a4 46a2b6931 b0b32337c ea44a8fcd 82d76e3fa |
| `src/llama-expert-runtime.h` | A | expert residency | quasar | 4 | d3a9596af b0b32337c ea44a8fcd 82d76e3fa |
| `src/llama-ext.h` | M | llama runtime / API | turboquant | 6 |  |
| `src/llama-graph.cpp` | M | llama runtime / API | turboquant+quasar | 20 | 057a51d80 d3a9596af 55d4213a4 b0b32337c ea44a8fcd 82d76e3fa |
| `src/llama-graph.h` | M | llama runtime / API | turboquant+quasar | 2 | 057a51d80 82d76e3fa |
| `src/llama-impl.cpp` | M | llama runtime / API | quasar | 1 | 3c5732ad2 |
| `src/llama-impl.h` | M | llama runtime / API | turboquant+quasar | 2 | 3c5732ad2 |
| `src/llama-kv-cache.cpp` | M | KV cache / memory | turboquant | 40 |  |
| `src/llama-kv-cache-dsv4.cpp` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-kv-cache-dsv4.h` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-kv-cache.h` | M | KV cache / memory | turboquant | 13 |  |
| `src/llama-kv-cache-iswa.cpp` | M | KV cache / memory | turboquant | 2 |  |
| `src/llama-kv-cache-iswa.h` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-kv-stream-config.cpp` | A | KV cache / memory | turboquant | 4 |  |
| `src/llama-kv-stream-config.h` | A | KV cache / memory | turboquant | 4 |  |
| `src/llama-kv-stream-plan.cpp` | A | KV cache / memory | turboquant | 2 |  |
| `src/llama-kv-stream-plan.h` | A | KV cache / memory | turboquant | 2 |  |
| `src/llama-memory.h` | M | KV cache / memory | turboquant | 4 |  |
| `src/llama-memory-hybrid.cpp` | M | KV cache / memory | turboquant | 5 |  |
| `src/llama-memory-hybrid.h` | M | KV cache / memory | turboquant | 5 |  |
| `src/llama-memory-hybrid-iswa.cpp` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-memory-hybrid-iswa.h` | M | KV cache / memory | turboquant | 3 |  |
| `src/llama-model.cpp` | M | models / loader | turboquant+quasar | 33 | 82d76e3fa 00cf14285 |
| `src/llama-model.h` | M | models / loader | turboquant+quasar | 3 | ea44a8fcd 82d76e3fa 00cf14285 |
| `src/llama-model-loader.cpp` | M | models / loader | turboquant+quasar | 8 | 08fcf8571 bc427dd50 |
| `src/llama-model-loader.h` | M | models / loader | turboquant+quasar | 1 | bc427dd50 |
| `src/llama-moe-cache.cpp` | M | llama runtime / API | quasar | 2 | 057a51d80 3c5732ad2 |
| `src/llama-moe-cache.h` | M | llama runtime / API | quasar | 1 | 057a51d80 |
| `src/llama-moe-offload.cpp` | A | llama runtime / API | quasar | 1 | 057a51d80 |
| `src/llama-moe-offload.h` | A | llama runtime / API | quasar | 1 | 057a51d80 |
| `src/llama-quant.cpp` | M | llama runtime / API | turboquant+quasar | 10 | 08fcf8571 |
| `src/llama-vocab.cpp` | M | models / loader | turboquant | 2 |  |
| `src/models/deepseek41.cpp` | M | models / loader | quasar | 1 | bc427dd50 |
| `src/models/glm-dsa.cpp` | M | models / loader | turboquant | 1 |  |
| `src/models/laguna.cpp` | M | models / loader | turboquant | 1 |  |
| `src/models/models.h` | M | models / loader | turboquant+quasar | 1 | 211c41e74 |
| `src/models/qwen35.cpp` | M | models / loader | turboquant+quasar | 1 | 211c41e74 |
| `src/models/qwen35moe.cpp` | M | models / loader | turboquant | 1 |  |
| `src/turbo-rotation-data-32.h` | A | llama runtime / API | turboquant | 1 |  |
| `src/turbo-rotation-data.h` | A | llama runtime / API | turboquant | 1 |  |
| `tests/CMakeLists.txt` | M | tests | turboquant+quasar | 21 | fb71d80ba 6a2060788 55d4213a4 d1bec9d05 c45e71207 e14d05b8e bc427dd50 |
| `tests/llama-kv-stream-softmax.cpp` | A | tests | turboquant | 1 |  |
| `tests/llama-kv-stream-softmax.h` | A | tests | turboquant | 1 |  |
| `tests/test-arg-parser.cpp` | M | tests | turboquant | 6 |  |
| `tests/test-backend-ops.cpp` | M | tests | turboquant+quasar | 42 | 32643394c ef3abd577 a2a89ce50 12e4cfb29 c45e71207 08fcf8571 |
| `tests/test-cuda-graph-prefill.cpp` | A | tests | quasar | 1 | fb71d80ba |
| `tests/test-drama3-rope.cpp` | A | tests | turboquant | 1 |  |
| `tests/test-expert-cost.cpp` | A | tests | quasar | 2 | 46a2b6931 d1bec9d05 |
| `tests/test-expert-prefetch.cpp` | A | tests | quasar | 1 | 55d4213a4 |
| `tests/test-expert-residency.cpp` | A | tests | quasar | 3 | d3a9596af 55d4213a4 e14d05b8e |
| `tests/test-gguf-ik-compat.cpp` | A | tests | quasar | 1 | bc427dd50 |
| `tests/test-iqk-moe.cpp` | A | tests | quasar | 1 | 6a2060788 |
| `tests/test-kv-stream-bench-config.cpp` | A | tests | turboquant | 1 |  |
| `tests/test-kv-stream-config.cpp` | A | tests | turboquant | 4 |  |
| `tests/test-kv-stream-cuda-attn.cpp` | A | tests | turboquant | 8 |  |
| `tests/test-kv-stream-cuda-buffer.cpp` | A | tests | turboquant | 4 |  |
| `tests/test-kv-stream-cuda-set-rows.cpp` | A | tests | turboquant | 7 |  |
| `tests/test-kv-stream-plan.cpp` | A | tests | turboquant | 2 |  |
| `tests/test-kv-stream-softmax.cpp` | A | tests | turboquant | 1 |  |
| `tests/test-llama-archs.cpp` | M | tests | turboquant+quasar | 8 | cc65cd155 5481282ba d3a9596af 55d4213a4 46a2b6931 b0b32337c d1bec9d05 54c4ec4e0 |
| `tests/test-mul-mat-id-table.cpp` | A | tests | quasar | 3 | a2a89ce50 12e4cfb29 c45e71207 |
| `tests/test-quantize-fns.cpp` | M | tests | turboquant+quasar | 4 | 08fcf8571 |
| `tests/test-speculative-adaptive.cpp` | A | tests | turboquant | 1 |  |
| `tests/test-turbo-quant.c` | A | tests | turboquant | 5 |  |
| `tools/cli/cli-context.cpp` | M | tools / examples | turboquant | 1 |  |
| `tools/cli/README.md` | M | tools / examples | turboquant | 3 |  |
| `tools/CMakeLists.txt` | M | tools / examples | turboquant+quasar | 2 | 5fe234372 |
| `tools/kv-stream-bench/CMakeLists.txt` | A | tools / examples | turboquant | 1 |  |
| `tools/kv-stream-bench/kv-stream-bench-config.cpp` | A | tools / examples | turboquant | 1 |  |
| `tools/kv-stream-bench/kv-stream-bench-config.h` | A | tools / examples | turboquant | 1 |  |
| `tools/kv-stream-bench/main.cpp` | A | tools / examples | turboquant | 1 |  |
| `tools/llama-bench/llama-bench.cpp` | M | tools / examples | turboquant | 10 |  |
| `tools/perplexity/perplexity.cpp` | M | tools / examples | turboquant | 2 |  |
| `tools/quantize/quantize.cpp` | M | tools / examples | turboquant+quasar | 3 | 08fcf8571 |
| `tools/quant-plan/hardware/quasar-server.json` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/quant-plan/llama-quant-plan.py` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/quant-plan/models/deepseek-v4.1-flash.json` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/quant-plan/models/kimi-k3.json` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/quant-plan/test_quant_plan.py` | A | tools / examples | quasar | 1 | c021933f2 |
| `tools/server/README.md` | M | tools / examples | turboquant | 3 |  |
| `tools/server/server-chat.cpp` | M | tools / examples | turboquant | 1 |  |
| `tools/server/server-context.cpp` | M | tools / examples | turboquant+quasar | 16 | 09b437404 |
| `tools/server/tests/unit/test_compat_anthropic.py` | M | tools / examples | turboquant | 1 |  |
| `tools/sweep-bench/CMakeLists.txt` | A | tools / examples | quasar | 1 | 5fe234372 |
| `tools/sweep-bench/README.md` | A | tools / examples | quasar | 1 | 5fe234372 |
| `tools/sweep-bench/sweep-bench.cpp` | A | tools / examples | quasar | 2 | 650922771 5fe234372 |
| `tools/sweep-bench/sweep-bench-plot.py` | A | tools / examples | quasar | 1 | 5fe234372 |

### Churn: the 20 most-touched files

Non-merge commits since the PrismML merge base (5628c7338) per file.

| file | commits |
|---|---:|
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 70 |
| `src/llama-context.cpp` | 44 |
| `tests/test-backend-ops.cpp` | 42 |
| `src/llama-kv-cache.cpp` | 40 |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | 33 |
| `src/llama-model.cpp` | 33 |
| `ggml/src/ggml-cuda/mmvq-tq.cu` | 28 |
| `common/arg.cpp` | 26 |
| `ggml/src/ggml-cuda/fattn.cu` | 26 |
| `ggml/src/ggml-cpu/ggml-cpu.c` | 22 |
| `tests/CMakeLists.txt` | 21 |
| `src/llama-graph.cpp` | 20 |
| `common/speculative.cpp` | 19 |
| `ggml/src/ggml-cuda/common.cuh` | 18 |
| `gguf-py/gguf/constants.py` | 17 |
| `tools/server/server-context.cpp` | 16 |
| `ggml/src/ggml-cpu/ops.cpp` | 15 |
| `common/common.cpp` | 14 |
| `ggml/src/ggml-cuda/fattn-vec.cuh` | 14 |
| `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` | 14 |
