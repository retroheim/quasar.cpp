# Upstream PR alignment for expert residency

Snapshot: 2026-11-02. quasar `prism` at 19f423bfb (upstream base d854d98ba, 2026-10-26).
Our residency work: `feat/expert-residency-p1..p3` (P4 in progress), files `src/llama-expert-*`.
Tracked list: `scripts/sync-upstreams.prs`. Check it with `scripts/sync-upstreams.sh prs`.

## Summary

Upstream is converging on the same design we built, and it is doing so on top of `llama_moe_cache`
(#29887 single GPU, #30112 multi-GPU, both merged and in `prism`). The open PR #30966 by the
`llama_moe_cache` owner (2 approvals, waiting on ggerganov) adds a CPU branch for missed experts that
is structurally identical to our P3 stream mode: a device `MUL_MAT_ID` over cached experts, a CPU
`MUL_MAT_ID` over the misses selected through a per-layer map with `-1` for "not mine", and a
`ggml_add` of the two. So:

1. **Treat upstream `llama_moe_cache` as the base layer and make our residency a superset of it**,
   not a parallel system that "wins with a warning". Same graph hook, same flag names for the shared
   concepts, same id-masking convention. When #30966 lands, it should merge into our tree as a
   mostly additive change.
2. **Take two PRs now:** #29963 (pipeline parallelism with experts in host RAM, measured
   DeepSeek-V4-Flash Q8 prefill 711 → 1484 t/s on 3 GPUs) and #28544 (moe-trace tool). Also #31114
   (Vulkan MoE cache crash). #29963 conflicts only with dead code in our tree (TheTom's MoE-cache
   provider registry), which we were going to delete anyway.
3. **Keep our own design where upstream has nothing comparable or merge is unlikely:** the SSD/Optane
   tiers, pointer tables, cost model, prefetch. Use upstream's names where an upstream PR
   names the same concept (#25294 `--moe-stream*`, #21067 `--prefetch-weights`).

## Tracked PRs

Merge likelihood is a judgement from author, reviews, activity and size.

| PR | What it does | Status (2026-11-02) | Merge likelihood |
|---|---|---|---|
| #29887, #30112 | `llama_moe_cache`: VRAM cache for experts kept in host memory, split across GPUs like the layers; `--moe-cache-mib` | merged 2026-10-07 / 10-08, **in prism** | done |
| **#30966** | `llama_moe_cache`: misses computed on CPU (`--moe-cache-cpu-share`), CPU skips negative ids, split-input copy callback in the scheduler, tuning script | open, approved (pwilkin, sanmai), author am17an (cache owner), base 1 day old | **high, soon** |
| **#29963** | pipeline parallelism kept on when experts are in host RAM; each GPU uploads its own layers' experts; inputs uploaded once per device; fit changes | open, changes requested (no body), author asked for re-review 10-19 | medium-high |
| #21067 | scheduler prefetch of tensor overrides on a copy stream, overlapping layer N+1 upload with layer N compute (CUDA); `--prefetch-weights`, backend caps `copy_stream` | open, approved (pwilkin), author am17an, base 98 days old, needs rebase | medium-high |
| #25294 | SSD streaming of routed experts: per-layer device slot cache, CPU id-remap op, async O_DIRECT I/O pool, **wave prefill**; `--moe-stream*` | open, no approvals, 120-day-old base, repeatedly rebased by others | medium-low |
| #27861 | VRAM LRU over host experts (companion tensors with a zero slot, id→slot remap, second `MUL_MAT_ID` chain), insert cap per layer per step; global `ggml_set_moe_obs_callback`; `src[3]` mask on CPU `MUL_MAT_ID` | draft, 67 comments, overtaken by #29887 | low |
| #30594 | hybrid cache: profile-prefilled VRAM (STRP file), CPU computes misses, no uploads during generation; JSONL audit; mailbox no-sync tensor flag | open, 5 comments | low-medium |
| #30059 | "expert store": scheduler-level `resolve/prepare` callbacks for `MUL_MAT_ID` with host experts; LRU miss-only uploads | open, 11 comments | low-medium |
| #30971 | adaptive single-graph MoE offload, CPU core tuning, new CUDA kernels (pwilkin, asks how much complexity upstream accepts) | draft, discussion | low as-is; signals direction |
| #31469 | out-of-core RFC: io_uring expert pack pager, RAM victim cache, KICK/WAIT doorbell ops, trained router predictor | open RFC, 9k lines, 57 commits | very low; ideas |
| #26414 | mlock hottest experts under mmap (`--pin-hot-experts`) | open, idle since 09-24 | low |
| #26659 | register mmap'd weights as pinned host memory on CUDA/SYCL | draft, idle | low-medium |
| #25309 | map sparse mmap ranges per buffer (Metal) | draft, idle | low |
| #28544 | `examples/moe-trace`: CSV of routed (layer, expert) per token | open, idle | medium; applies cleanly |
| #31114 | Vulkan: skip maxStorageBufferRange pre-check for non-compute tensors (MoE cache crash) | draft, approved by jeffbolznv | medium-high; applies cleanly |
| #29892 / #29936 | RDNA4 prefill regression from #29182 / its revert | issue closed, revert merged 10-05, **in prism** | done |

## Overlap matrix

Rows are our components. "=" same idea, "~" partial overlap, blank none.

| Our component (phase) | #30966 | #29963 | #21067 | #25294 | #27861 | #30594 | #30059 | #31469 |
|---|---|---|---|---|---|---|---|---|
| expert catalog, GGUF byte ranges (P1) | | | | ~ (loader ranges) | | | | ~ (pack pager) |
| async I/O engine, io_uring + pread (P1) | | | | ~ (O_DIRECT pool) | | | | = (io_uring pager) |
| T1 pinned RAM cache, SLRU (P1) | | | | | | | | ~ (victim cache) |
| T2 Optane blob cache (P1) | | | | | | | | ~ (pack dir) |
| params / CLI `--expert-*` (P1) | ~ `--moe-cache-cpu-share` | | ~ `--prefetch-weights` | ~ `--moe-stream*` | ~ | ~ | ~ | ~ |
| `MUL_MAT_ID` per-expert pointer table (P2) | ~ (negative ids instead) | | | ~ (id remap op) | ~ (`src[3]` mask) | | ~ (sched resolve) | ~ (slot resolve ops) |
| T0 VRAM slots + promotion (P2) | = (`llama_moe_cache`) | | | = (device slots) | = (LRU) | ~ (profile fill) | = | = |
| graph hook in `build_moe_ffn` (P2/P3) | **=** | | | = | = | = | ~ (scheduler level) | = |
| stream mode: device branch + CPU branch summed (P3) | **=** | | | ~ (wave masking + sum) | | = (hybrid) | | |
| cost model: zero-copy / CPU / upload per expert (P3) | ~ (fixed share + tuning script) | | | | | ~ | | ~ (slack budgeting) |
| heat: recency + per-layer insert cap (P3) | ~ | | | | = | ~ (adaptive) | = | |
| shared T1 across GPUs (P3) | ~ (one cache per device) | ~ (per-GPU uploads) | | | | | | |
| pipeline parallelism kept on (P3) | | **=** | | | | | | |
| wave prefill (P4) | | | | **=** | | | | |
| upload route for busy experts in prefill (P4) | ~ (cache uploads) | ~ | ~ | ~ | | | | |
| prefetch, router lookahead (P4) | | | ~ (layer prefetch) | | | | | = (trained predictor) |
| eviction: recency + router score (P4) | ~ | | | ~ (EvictionStrategy ask) | ~ | ~ | ~ | |
| tests: `test-llama-archs -r`, table op tests | ~ | | | ~ (bit-exact) | | ~ (archs cases) | ~ | |

## Recommendations per overlap

**ADOPT theirs as the base**

- `llama_moe_cache` (#29887/#30112, + #30966 when it lands) as the T0 layer and the graph hook.
  Our T0 slot pool and promotion become the residency implementation behind that hook (see refactor 1).
  Reason: the cache owner is a maintainer, two of three PRs are merged, the third is approved, and its
  CPU split is our P3 design. A parallel system would conflict on every sync of `llama-graph.cpp` and
  `llama-context.cpp`.
- #30966's id-masking convention for the CPU branch: per-layer `cpu_map`, `ggml_get_rows` on the
  selected ids, `-1` = computed elsewhere, CPU `MUL_MAT_ID` skips negative ids with zero rows.
  Reason: it becomes ggml semantics once merged. Our NULL-table-entry convention stays as a second
  path for the device branch only.
- #30966's scheduler split-input copy callback as the place where we inject expert uploads
  (instead of our own eval callback). Reason: same timing guarantees ("weights in host buffers are
  copied after all other inputs of the split"), and it is where upstream will add features.
- #29963 now. It is independent of our code and gives the measured prefill win on 3 GPUs.
- #28544 (moe-trace) now. We need routing traces for the P4 predictor study anyway.
- #31114 now (two-line Vulkan fix, relevant to the 9070 XT path when the MoE cache is used).

**EXTEND theirs with ours**

- `--moe-cache-mib` = T0 budget. Our `--expert-vram-mib` becomes an alias. With residency on, the
  same budget feeds our T0 instead of being ignored.
- `--moe-cache-cpu-share` (#30966): honour it as a forced share that overrides the cost model.
  Unset (or a new `auto` value) means the cost model decides per expert. This keeps the upstream
  flag meaningful and makes the cost model an upgrade of it.
- #21067 prefetch: when it lands, P4's prefetch issues its uploads through
  `ggml_backend_sched_set_prefetch_weights` / the backend `copy_stream` cap rather than our own
  upload backends. Until then keep our upload path behind one function so the switch is local.
  Take its flag name `--prefetch-weights` (`-pw`) for the user-facing toggle.
- #25294 names for the SSD side: `--moe-stream` (enable streaming beyond RAM),
  `--moe-stream-direct` (O_DIRECT; our I/O engine already does this), `--moe-stream-io-threads`
  (I/O engine worker count). Its wave prefill is already being implemented in P4 from this PR's
  description (MIT, credit it).
- #30594 / buun / neurall idea of a persisted expert profile: add load/save of our heat table
  (`--moe-cache-profile` name) so T0 starts warm. Keep our own format unless #30594 is accepted.

**KEEP ours, diverge deliberately**

- Pointer tables on `MUL_MAT_ID` (`ggml_mul_mat_id_set_expert_table`, stored in `src[3]`). Nothing
  upstream gives zero-copy reads from pinned RAM or per-expert placement across T0/T1. Keep the
  accessor-only rule (never read `src[3]` directly) so the slot can move if upstream claims `src[3]`.
  #27861 uses `src[3]` for a CPU mask, but it is a draft that #29887 superseded.
- T1 RAM cache, T2 Optane blob cache, io_uring I/O engine, expert catalog. Upstream's cache only covers
  experts already resident in host memory, and #25294 is unlikely to land as is.
- Cost model and per-quant-type calibration. #30966 uses a fixed share plus an external tuning
  script. Ours is the automatic version.
- Prefetch predictor (clean-room from FATE) and eviction policy. Expose an eviction strategy
  interface, as the #25294 review asked for, so policies are swappable.
- #26414 (mlock hot experts): superseded by T1. #25309: Metal only. #31469, #30971: ideas only.

## Refactors to our code so upstream merges become near no-ops

Ordered by how much future conflict they remove.

1. **One MoE offload hook in `build_moe_ffn`.** Move our graph code to the branch upstream uses
   for `llama_moe_cache`. Introduce a small interface that both implement (upstream names:
   `get_experts(w)`, `get_cpu_map(il)`, `set_cpu_part(...)`) and have `llama_expert_runtime` provide
   it. The graph then has one call site whichever implementation is active. Drop the "residency wins
   with a warning" path. With residency enabled, `llama_moe_cache` is the residency runtime.
2. **Adopt the negative-id convention in the CPU branch** (and in our CPU `MUL_MAT_ID` table path):
   `-1` ids give zero rows. Then the #30966 ggml change is a no-op for us.
3. **[Done, 592cf9420]** **Delete TheTom's dead MoE-cache provider registry** (`ggml/src/ggml-backend-moe-cache.h`, `ggml/src/ggml-moe-cache-common.h` if nothing else includes it, `moe_cache_scope` and
   `t_moe_cache_active` in `ggml-backend.cpp`, CPU hooks in `ggml-cpu.c`, `docs/backend/MOE-CACHE.md`).
   Nothing registers a provider; its remaining includes are in `ggml-backend.cpp`, `ggml-backend-reg.cpp`,
   `ggml-cpu.c` and `src/llama-context.cpp`. This is the only reason #29963 conflicts with our tree, and it also
   conflicts with #30594 and #30059.
4. **Flag aliases:** `--expert-vram-mib` → `--moe-cache-mib`; add `--moe-cache-cpu-share` semantics,
   `--moe-stream`, `--moe-stream-direct`, `--moe-stream-io-threads`, `--prefetch-weights`. Keep the
   `--expert-ram-mib` / `--expert-blob-dir` / `--expert-blob-mib` flags (no upstream equivalent).
5. **Params in `llama_context_params` next to `moe_cache_size`.** Our `expert_*` fields sit in
   `llama_model_params`. Upstream's cache params live in the context params. Keep the model-level
   RAM/blob tiers (they are shared by all contexts), but move the T0 budget to `moe_cache_size`.
6. **Stats through one struct** shaped like #30594's `llama_moe_cache_stats` (hits, misses, upload
   bytes, CPU bytes, slots) plus our tier fields, so tools print one format.
7. **Upload path behind one function** so #21067's copy stream can replace our upload backends.

## Integration recipe

Branch: `quasar-pr/integration`, recreated from `main` on each sync (it was `prism` until
2026-11-03, when `main` became the integration line). Steps 1 and 4 below are historical: done once.

1. Remove TheTom's dead MoE-cache registry (refactor 3), on `prism` itself. Verify the gate.
2. Cherry-pick the PRs' own commits, not their heads. A PR head drags in whatever upstream it was
   based on: #30966's base is 143 upstream commits ahead of our base. Use
   `git cherry-pick -x $(git rev-list --reverse --no-merges refs/remotes/pr/<n> ^ggml/master)`.
   Order and expected result (trial runs on 2026-11-02):

   | Order | PR | onto `prism` | onto prism's pure upstream base d854d98ba |
   |---|---|---|---|
   | 1 | #28544 | clean | clean |
   | 2 | #31114 | clean | clean |
   | 3 | #29963 | conflict in `ggml-backend.cpp` (TheTom registry only) | clean |
   | 4 | #30966 | conflicts: `common.{h,cpp}`, `llama.h`, `llama-context.cpp`, `llama-graph.{h,cpp}`, `llama-moe-cache.{h,cpp}` | conflicts in `llama-context.cpp`, `llama-moe-cache.*` (needs the 143 newer upstream commits) |
   | 5 | #21067 | conflicts in `ggml-backend*`, `llama-context.cpp`, `llama-cparams.h`, `llama-bench.cpp` | same: stale branch, needs the author's rebase |

   After step 1, steps 1–3 should apply cleanly. **Do not hand-merge #30966.** Wait for it to land
   upstream and arrive through the next PrismML sync (PrismML merges upstream within about two weeks),
   or `--with-ggml` once it lands. Its prerequisites come with it. #21067 waits for its own rebase.
3. Rebase the residency branches onto `quasar-pr/integration`:
   `git rebase --onto quasar-pr/integration prism feat/expert-residency-p4`. Expected conflicts:
   `src/llama-graph.cpp` (`build_moe_ffn`, both #30966 and us), `src/llama-context.cpp` (cache setup,
   pipeline parallel decision from #29963 vs our residency checks), `common/arg.cpp` (flags),
   `include/llama.h` (context params), `ggml/src/ggml-cpu/ggml-cpu.c` (`MUL_MAT_ID`: negative ids vs
   our table). Refactors 1, 2 and 4 shrink each of these to a few lines. rerere records them for the
   next round.
4. Run `scripts/quasar-gate.sh` (CPU + Vulkan here, CUDA on the server) and
   `test-llama-archs -r` before moving `prism`.

## Applied in `quasar-pr/integration` (2026-11-02)

Base: `prism` @ `592cf9420` (TheTom's unused MoE-cache provider registry removed first, recipe step 1).
PR commits cherry-picked with `-x` (original authors kept), in this order:

| PR | PR head at pick | PR commit | our commit | notes |
|---|---|---|---|---|
| #28544 moe-trace | `879f4d67a` | `879f4d67a` | `40d541c52` | clean |
| #31114 Vulkan MoE cache crash | `b765816ac` | `799dfba05` | `cd9bf865c` | clean |
| | | `b765816ac` | `2ffd5bae6` | clean |
| #29963 pipeline parallel with host weights | `5547b255c` | `4999b2e0c` | `5f750d864` | clean |
| | | `6fd039bbb` | `704e233d0` | conflict: PrismML reformatted the `process_ubatch` signature; kept PrismML's signature, took the PR's body |
| | | `9f58a8008` | `8aa6ff1af` | conflict: PR moves `ggml_backend_sched_is_host_weight` earlier; kept PrismML's ARC-LAB sync-trace helpers, dropped the old definition |
| | | `33a51bce7` | `6fee21304` | clean |
| | | `c3426b569` | `3c5732ad2` | clean |
| | | `5547b255c` | `44affe576` | clean |

Both resolutions are recorded by rerere. When upstream merges these PRs, the next
PrismML sync should resolve to the same content; if a later revision of a PR
changes (the watch reports "head changed since review"), re-pick from the new
head on a fresh integration branch rather than stacking fixups.

## Conflicts with PrismML / TheTom changes in `prism`

Trial applies of each PR onto `prism` and onto its pure upstream base show which conflicts our fork
causes:

- `ggml/src/ggml-backend.cpp`: TheTom's dead MoE-cache provider registry (`cache_scope`). Hits #29963,
  #30594, #30059. Fixed by refactor 3.
- `common/common.{h,cpp}`, `include/llama.h`: TheTom's kv-stream/turbo params and our flags sit next to
  the `moe_cache_*` params. Hits #30966, #27861, #31469. Context-only conflicts.
- `src/llama-graph.cpp` (`build_moe_ffn`): PrismML/TheTom edits near the MoE path plus ours. Hits
  #30966, #27861, #30594, #31469. Refactor 1 is the fix on our side.
- `ggml/src/ggml-cpu/ggml-cpu.c` (`MUL_MAT_ID`): our table path. Hits #27861, #30594. Refactor 2.

The other conflicts (#25294, #21067, #26659, #25309, #26414) also happen on pure upstream: those
branches are stale and need their authors' rebases before they are worth taking.

## Watch process

- `scripts/sync-upstreams.sh prs` fetches every tracked PR head to `refs/remotes/pr/<n>` and shows
  state, head, whether it changed since our last review, and how old its base is.
- After reviewing a change, `scripts/sync-upstreams.sh ack '#<n>'` (or `ack prs` for all) and commit
  `scripts/sync-upstreams.prs.state`.
- When a tracked PR merges, re-check this document's row for it and drop our duplicate code in the
  same sync.
