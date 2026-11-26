# Upstream sync 2026-11-25

Branch `sync/upstreams-20261125` (worktree `~/Documents/GitHub/quasar-sync-1125`) on main `ca48eed20`.

| Source | Range | Result |
|---|---|---|
| TheTom (pending since 11-22) | `sync/upstreams-20261122` (`b67ae12a1`, 18 commits) | merged, no conflicts with main |
| PrismML `prism` | `d12ca13bb..856b1529e`, 85 commits | merged, 21 files resolved |
| TheTom `feature/turboquant-kv-cache` | `09b62b763..f7c3638e8`, 7 commits (TQ3_4S on CUDA) | merged, 8 files resolved |
| ggml-org `master` | `8d60873df..5917b39ff`, 127 commits | **deferred** (see below) |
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

## ggml master: deferred

55 files, ~200 conflicting hunks. The big ones: #32901 (CUDA FA data-loading refactor) against the turbo FA
paths, #31669 (upstream GDN replay) against PrismML's replay, #32740 (FA bias). Both need A4000 KLD and
test-backend-ops runs to resolve safely. PrismML tracks upstream and owns the GDN replay choice, so this range
is smaller after PrismML absorbs it; otherwise do it in a GPU window.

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
