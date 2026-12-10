# Upstream sync 2026-11-25

Branch `sync/upstreams-20261125` (worktree `~/Documents/GitHub/quasar-sync-1125`) on main `ca48eed20`.

| Source | Range | Result |
|---|---|---|
| TheTom (pending since 11-22) | `sync/upstreams-20261122` (`b67ae12a1`, 18 commits) | merged, no conflicts with main |
| PrismML `prism` | `d12ca13bb..856b1529e`, 85 commits | merged, 21 files resolved |
| TheTom `feature/turboquant-kv-cache` | `09b62b763..f7c3638e8`, 7 commits (TQ3_4S on CUDA) | merged, 8 files resolved |
| ggml-org `master` | `8d60873df..1d3aad2fd`, the first 31 of 129 commits (master at `9c003a97a`) | stage 1 merged on `sync/ggml-stage1-20261125`; the rest **deferred** (see below) |
| ik_llama.cpp | `11f5e7cf6..162147322`, 25 commits | triaged, nothing to port |
| InferSSD | `910afae91..897592f`, 21 commits | triaged, ports listed below |

## Decisions

**Type ids.** PrismML added PQ1_0 (binary Q1_0 codec, group 64, a weight type) at ggml id 144, which is
ik_llama.cpp IQ4_KS here. It also turned out that PQ2_0M had been given 159 in an earlier sync, which is ik's
Q1_0_G128_R8 (refused at load). Both now sit in the free 95-96 range (upstream ends at 43, TheTom at 53, ik
starts at 97): PQ1_0 = 95, PQ2_0M = 96, COUNT 159, so 159-161 are refused again. gguf.cpp maps type 144 to
PQ1_0 in a file whose `general.file_type` is 144 (LLAMA_FTYPE_MOSTLY_PQ1_0 on both sides; IQ4_KS files say
145), tested in test-gguf. ggml ftype PQ1_0 = 133 (PrismML 130 = Q8_CR here); llama ftype 144 as PrismML's
llama.h (its gguf-py says 130). RPC protocol patch 6 -> 7. Vulkan `ggml_type_ids.glsl` updated.

**Server.** PrismML ported upstream #28992 / #32828 / #30997 onto its server-task prompt cache; quasar keeps
the cache in `server-slot-sched`. #28992 is ported there as `find_better()` / `has_better()` and replaces
`TAG_QUASAR_CACHE_SHORT_MATCH`; the other two are covered by `TAG_QUASAR_UNIFIED_RESTORE`.

**Other resolutions.** qwen3-coder parser: PrismML 660022d4b (no tool-call lookahead before response-format
JSON) ported into quasar's shared `think_close`. Speculative: quasar `draft_cap()` plus PrismML's per-draft
cap. llama-context: quasar pipeline reserve and MTP device buffers kept with PrismML's
`LLAMA_MTP_PREFILL_LEAN` double buffer. CUDA: PrismML op timing with quasar's graph-capture signature; PQ2 J128
MMQ takes PTQ1_0 with quasar's `tile_spec` check; TQ3_4S joins the TQ weight checks, its MMQ cases take
quasar's `prec_src1` write-back, its MoE kernel keeps quasar's node-pointer expert table, TheTom's host-expert
admission stays removed (quasar residency owns expert placement).

**Found and fixed while building:** two union resolutions had dropped a closing token. `mmq.cu` lost the
`break` after the TQ3_1S case (TQ3_1S would have fallen into the PQ1_0 kernel); test-backend-ops lost a
closing brace. TheTom's TQ3_4S MMQ tile loader was written against the old loader signature; it now takes
quasar's `x_gate` argument and `GGML_PREC_Q8` config getters, as the TQ3_1S loader does. Merge-loss audit (lines only quasar had, gone after the merge): every hit is a deliberate
resolution or a line its upstream removed.

## ggml master: stage 1 merged, the rest deferred

Stage 1 (`8d60873df..1d3aad2fd`, 31 commits) stops before #32677, the Metal MUL_MAT refactor (tensor kernels
moved to `mul_mm_tensor.metal`, shorter template lists, BF16/F32 src1 variants). It collides with PrismML's own
Metal kernels (`kernel_mul_mm_pq2_0_f32_fewrow`, `kernel_mul_mm_w64`, the PQ/TQ instantiations), which cannot be
compiled here; PrismML owns them and will port them onto the refactor. Stage 1 has 7 conflicts:

- `common/parsers/qwen3-coder.cpp`: #29307 (token-aware parsing) with PrismML 660022d4b, the think close drops
  the tool-call lookahead when a response format is set.
- `tests/test-backend-ops.cpp`: #32820 compares only snapshot slot 0 for `n_seq_tokens > K`; quasar keeps
  comparing every slot (PrismML's GDN writes all of them and the MTP rollback reads them).
- `src/llama-impl.*`: #32574 moved `llama_clear_tensor_data` into `ggml_backend_tensor_memset`; quasar's
  `llama_tensor_is_host_weight` stays.
- `ggml-metal.cpp` (#31815, upstream's form of PrismML's iOS command-buffer split), includes, skill doc.

Auto-merged and checked: #32807 adds an INKLING2_LOOP-only early return to `sched_copy_experts`, quasar's general
check (ik_llama.cpp #2967) stays beside it; #32651 (RPC request helpers) keeps protocol 10.0.7; #32566 (zero
blocks in few-row MMQ quantization) is a two-line CUDA guard. Merge-loss audit: 8 quasar lines gone, all of them
rewritten in the resolutions above.

Stage 2 (branch `sync/ggml-stage2-20261125`, on stage 1): 2a `1d3aad2fd..30ec35ae2` and 2b `..c212d25ad`, 8
commits. CPU build and ctest 101/101 (with upstream's new test-quantize-target and quasar's test-quant-estimate);
CUDA/Vulkan not compiled, nothing run on a GPU.

- Metal (#32677, #32824, #32825): every ggml-metal file stays quasar's (PrismML's kernels); upstream's Metal work
  arrives through PrismML, which owns that code. Kept from it: the #32740 refusal of FLASH_ATTN_EXT with an
  indexed bias, so Metal never ignores a bias it does not implement.
- llama-quant (#33, target-size quantization): upstream's `fallback_type_for` / `tensor_type_fallback`, with
  quasar's ConvRot guard first and quasar's fallbacks (KT, Q1_0 -> PQ1_0, PTQ1_0/PQ2_0 -> Q4_0, TQ3_4S -> TQ3_1S)
  in `fallback_type_for`, which the target-size search also uses; quasar's estimated imatrix, imatrix exception
  for the token embedding / output, collapse warning and TQ ftypes beside upstream's search and imatrix report.
- llama-graph: the MoE amax rescale takes upstream's `llm_arch_mmid_down_bf16` (restores LAGUNA, which an earlier
  merge had dropped from quasar's moe_offload lambda).
- #32828 in server-slot-sched: ours (`TAG_QUASAR_UNIFIED_RESTORE`).

Stage 2 stops before #31669 (upstream GDN replay), which duplicates PrismML's replay: PATCH-SURFACE says PrismML
first for duplicate features, and the choice needs the Vulkan prefill comparison on the A4000.

The rest, `c212d25ad..9c003a97a` (90 commits), deferred: 43 files and 153 conflicting hunks (5 of them Metal),
mostly the GDN replay (CUDA, Vulkan, `llama-memory-recurrent`, `delta-net-base`) and the CUDA FA refactor.
Before stage 2: 50 files and 183 conflicting hunks against stage 1
(55 and 188 before it, so stage 1 removes little of the GPU work). The big ones: #32677 (Metal, above), #32901 (CUDA FA data-loading refactor) against the turbo FA
paths, #31669 (upstream GDN replay) against PrismML's replay, #32740 (FA bias). The FA and GDN ones need A4000
KLD and test-backend-ops runs to resolve safely. PrismML cherry-picks upstream (merge base still 2026-10-26), so
waiting for it does not shrink this range: do it in a GPU window.

## Validation

- CPU build and ctest: see the commit message of the sync's last commit. Known environment-only failures:
  test-tokenizers-ggml-vocabs (vocab files), test-jinja-py (jinja2), test-conversion-fp8 (numpy),
  test-kv-cache-scales (torch).
- **test-llama-context: qwen35-dense `replay` failed under `fill 0xff`, on main too; fixed** (aa1491ef6). The
  GDN rows mode (`build_rs_cache_view`) zeroed the `rs_z` state row with a scale by 0, which keeps NaN; it now
  uses `ggml_fill_inplace` like `build_rs`. Upstream at 8d60873df and at master pass the same case (no rows mode
  there). The whole test passes.
- Server unit tests of the quasar patches (stream headers, unified admission, effort mapping, short slot match,
  unified restore, sleep cache): pass on the merged tree.
- CUDA sm_86 (ggml-cuda, llama-server, test-backend-ops), Vulkan (same targets) and HIP gfx1201 (ggml-hip):
  compile clean. Nothing was run on a GPU; GPU validation
  (test-backend-ops CUDA and Vulkan on the A4000, TQ3_4S, PQ1_0 kernels, Bonsai KLD) is pending.

## GPU run list (A4000 window; the owner stops the nvidia-0 unit and its socket first)

On `sync/ggml-stage1-20261125` (it contains the sync branch and the Vulkan barrier), CUDA build with
`-DCMAKE_CUDA_ARCHITECTURES=86` and a Vulkan build, one at a time:

1. `test-backend-ops -b CUDA0` and `-b Vulkan0`, ops `MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `GATED_DELTA_NET`,
   `GET_ROWS`, `CPY`, `SET_ROWS`. New since the last GPU run: TQ3_4S (CUDA MMQ, tile loader fixed here), PQ1_0,
   the few-row MMQ zero-block guard (#32566), every snapshot slot of GATED_DELTA_NET.
2. Vulkan host barrier: the op runs above, then Bonsai 2 27B on Vulkan at temperature 0, the same prompt on this
   build and on main: same tokens, tg128 within noise (InferSSD measured no cost).
3. KLD of Bonsai 2 27B PQ2_0 against main's logits (`llama-perplexity --kl-divergence-base`), CUDA and Vulkan.
4. Server smoke on the production flags (`-np 2 --kv-unified`, turbo3, `draft-mtp,ngram-mod`): two agent turns
   with tool calls (the qwen3-coder parser is now token-aware, #29307) and a sleep/wake.

## ik_llama.cpp triage (162147322)

Nothing to port: the clamp fix (#2980) targets an early return our CPU clamp does not have; the n_kv hole fix
(#2964) targets ik's cell-probing KV cache (ours tracks `used_max_p1`); the in-place backend (#2594) and
pending-slot (#2970) fixes target ik-only scheduler and server code; the rest is Inkling2 / SenseNova model
work and ik's own CPU kernels.

## InferSSD triage (897592f, Apache-2.0: code portable with credit)

- **#399 (high)**: ggml-vulkan waits on a fence before host reads, but a fence does not make device writes
  visible to the host; it records a queue -> host barrier at graph end, before synchronous staging reads and
  in `ggml_vk_synchronize`. ggml master has the same gap; affects host-visible / host-pointer buffers.
  **Ported** (`TAG_QUASAR_VK_HOST_BARRIER`): the same three sites, the staging one in `ggml_vk_submit_sync`,
  which every synchronous read goes through (including the batched and pinned reads of #31418). Compiles;
  run test-backend-ops on Vulkan in the GPU window.
- **#390**: slot-start headers and SSE pings, the same fix as `TAG_QUASAR_STREAM_EARLY_HEADERS`.
- **#373** one prompt-cache state per conversation (replace older states of the same conversation),
  **#383** restore from prefix caches made elsewhere, **#377** share an app's leading context across
  conversations, **#389/#396/#382** normalize volatile client prompt parts: agent-serving backlog
  (`AGENT-SERVING-2026-11-25.md`).
- **#372** (stable Qwen3.6 history rendering via preserve_thinking): Bonsai 2's Qwen3.8 template already
  preserves reasoning by default.
