# Upstream sync 2026-12-09

Branch `sync/family-20261209` (worktree `~/Documents/GitHub/quasar-sync-1209`), from `sync/ggml-stage2-20261125`.
It lands every branch the 11-25 sync left pushed but unmerged, then brings quasar up to all of its parents.

| Source | Range | Result |
|---|---|---|
| 11-25 sync | `sync/upstreams-20261125`, `sync/ggml-stage1/2-20261125`, `fix/audit-20261125`, `feat/cache-disk` | merged, no conflicts |
| origin/main | PR #1 `optimize/serving-hash` (`8fa327aac`) | merged, 7 files resolved |
| PrismML `prism` | `856b1529e..d22d40328`, 87 commits | merged, 75 files resolved |
| TheTom `feature/turboquant-kv-cache` | `f7c3638e8` | nothing new since the 11-25 sync |
| ggml-org `master` | `c212d25ad..3a4d30417`, 473 commits | merged; GDN replay (#31669) recorded with `-s ours` |
| ik_llama.cpp | | ideas only (licence rule), not part of this sync |

## Decisions

**GDN stays PrismML's.** Upstream #31669 replaced the gated delta net rollback snapshots with a replay of the pending
tokens, and about 20 later commits build on it (Vulkan chunked replay #32721, coopmat2 GDN #32860, SYCL replay #32944,
WebGPU replay pipelines #33289, OpenVINO and Hexagon GDN). PATCH-SURFACE puts PrismML first for duplicate features, and
the production model (Bonsai 2, a qwen35 hybrid on Vulkan) runs PrismML's GDN with MTP rollback, which can only change
after an A4000 KLD and prefill comparison. So `d35dc4d9e` (#31669) was merged with `-s ours` first, and in the master
merge every GDN hunk kept quasar's side: the CUDA/SYCL/Vulkan GDN kernels, `delta-net-base`, `llama-memory-recurrent`,
the GDN parts of `llama-graph`, `llama-context`, the models and `test-backend-ops`. Other changes in those files landed.
Hexagon, OpenVINO, OpenCL and WebGPU took upstream's files whole: quasar does not build them, and their GDN now follows
upstream's replay API, which quasar's `ggml.c` does not provide (they will not build until GDN is reconciled).
Revisit in a GPU window: adopting upstream's replay would drop the per-sync GDN conflicts.

**DFlash/DSpark stay PrismML's.** As in the 11-20 sync, upstream's #32016 variant refactor (`dflash2.cpp`,
`lilicorr.cpp`, `--spec-type draft-dflash2/lilicorr`) stays out; PrismML's DFly/TreeFlash/DSpark are kept.

**Metal stays PrismML's** (as in stage 2): conflicted Metal files and `tests/fusion/MTL.csv` keep quasar's side;
`mul_mm_tensor.metal` (upstream's #32677 refactor) stays deleted.

**Weight scales.** Upstream #28898 attaches FP8/NVFP4 weight scales through `model.w_scales` (`create_tensor` loads
`<name>.scale` / `.input_scale` itself) and `ggml_mul_mat[_id]_ext`. The fork's explicit `*_s` arguments are gone
(`build_lora_mm(w, cur)`; DFlash, DSpark, GLM4 MTP, the qwen35 head), so each scale is applied once.

**Expert table slot.** `ggml_mul_mat_id_ext` keeps its scales in `src[3]`/`src[4]`, which was the slot of quasar's
per-expert pointer table. The table now lives in `src[GGML_MAX_SRC - 1]`; every reader goes through
`ggml_mul_mat_id_get_expert_table()`.

## Resolutions by area

- **PR #1 (serving-hash) vs the 11-25 branches:** upstream's token-aware trie (#29307) wins over PR #1's ASCII skip
  (a delimiter can be a token now); the disk cache's `hash_range()` chain, PR #1's overflow-safe `spill_sizes_fit()`,
  PR #1's cached counters through `pop_oldest()`, the disk-cache metrics tables.
- **PrismML:** tiered KV (`--kv-vram-cells`) beside quasar's block KV streaming (a cache that asks for both throws;
  tiered KV stays off with layer-adaptive turbo KV); CUDA phase arena and tiered buffers side by side; PrismML's
  whole-block FA guard skips the turbo types; tiered staging before the fused turbo MMA path.
- **CUDA:** the fork's fusions moved into upstream's new `fusion.cu`; `mul_mat`/`mul_mat_id` return `bool` for
  upstream's scale fold; quantize kernels take BF16 src1 in the fork layouts; MMQ keeps `tile_spec`, requant and
  `x_gate` and gains upstream's JIWZ order (dense only). Upstream's GDN prologue fusion stays out (GDN rule).
- **CUDA FA:** upstream's #32901 loader refactor is the base; the fork's q4_0/q8_0/turbo loaders sit beside it;
  native q4_0/q8_0 MMA is off with `kv_rows` and when upstream's sparse q8_0 decode (#33682) applies; the D=640 tile
  instance follows the new `f16-f16` naming; CMake globs the fork instances explicitly.
- **Vulkan:** fork pipelines (turbo, TQ, PQ2_0M MMQ/FA, int-dot flags, host-read barrier) beside upstream's F8_E4M3 and
  `ssm_scan` d96; PQ2_0 joins Q2_0's `a_tile` path; GDN shaders and their shader list are quasar's.
- **ggml-backend:** upstream's per-split host-weight copies (#33256) with the fork's MUL_MAT_ID re-listing and
  host-weight rules; RPC protocol 11.x patch 1 (fork type ids differ from upstream's).
- **llama-graph / llama-context:** upstream's FA argument order (`kq_mask, kv_rows, bias, bias_idxs`) with turbo Q
  rotation and KV scales; upstream's in-place recurrent reads (#30139) stay out with the rest of the GDN work; MTP
  chain, kv_stream, tiered KV, SER and KV policy unchanged; the pipeline-parallel sync on graph reuse is gone
  (upstream #30685).
- **MoE cache:** upstream's LRU decay tables with quasar's SLRU; the in-graph lookup is off under
  `--moe-cache-policy slru`; experts quasar already pinned are not pinned twice.
- **Server:** quasar's slot scheduler and prompt cache stay; upstream's idle-slot refactor, checkpoint thinning
  (#34101) and temp-0 replay (#33373) are ported into them.
- **Models:** DFlash/DSpark as above (upstream's Inkling-2-Mini DFlash2 pieces ported); qwen35 keeps the ARC-LAB draft
  head (skipped when the model has a `d2t` map) and takes upstream's d2t assert.
- **Docs:** `AGENTS.md`, `README.md`, `CONTRIBUTING.md` stay quasar's.

## Validation (CPU and compile checks; nothing ran on a GPU)

All builds went through `compile-slot` (-j2) on helios.

- **CPU** (Release, native, tests on): builds clean. ctest 106/107, excluding the known environment-only tests
  (test-tokenizers-ggml-vocabs, test-jinja-py, test-conversion-fp8, test-kv-cache-scales). The failure is
  `test-fp8-kv` (see below). Before that, the build and test runs found and fixed:
  - PrismML's PTQ1_0 fusion cases using an old test class name;
  - glm4 MTP with the removed scale arguments;
  - the pooled ubatch data still clearing `decision_order`;
  - `metric_item` lost with PR #1's macro;
  - the trie test using raw codepoints;
  - a **use-after-free**: PR #1's `format_rerank_template` kept a `string_view` of `get_media_marker()`, which
    returns a temporary `std::string` since this merge;
  - the duplicate `test-backend-tensor` registration.
- **Vulkan** (`ggml-vulkan`, `llama-server`, `test-backend-ops`, all shaders): builds clean.
- **CUDA sm_86**: these objects compile:
  - `ggml-cuda`, `fusion`, `fattn`, `fattn-tile`, `internal-ops`, `inkling2`, `mmq`, `mmvq`, `mmvf`, `mmf`,
    `quantize`, `gated_delta_net`, `concat`, `add-id`, `dsv4-hc`, `norm`, `ssm-conv`;
  - one instance of every FA/MMQ family, plus the q8_0 native MMA, turbo MMA, D=640 tile, turbo3 vec, PQ2_0 and
    TQ3_1S MMQ instances.

  A full `ggml-cuda` link was not done (hours at -j2).
- **HIP**: not compiled this time.

**`test-fp8-kv` (open).** Upstream master built on this machine passes it, so the divergence is quasar's. Per-config
nmse:
- quasar and upstream agree (~1e-15) on gemma3 for every config, and on llama-dense with F16 V;
- llama-dense with F8 V gives 1.03e-5 (scaled=0) and 9.7e-6 (scaled=2) on quasar, against 2e-15 upstream, with and
  without flash attention.

The fixtures are byte-identical between the two builds. These are equal to upstream for this path:
`build_attn` and `build_attn_mha` (apart from turbo no-ops), `cpy_v`/`get_v`, the CPU `set_rows`, `div`, `soft_max`
and F8 traits. `GGML_CPU_TILED_MM=0`, `GGML_CPU_IQK=0`, `GGML_CPU_DISABLE_FUSION=1` and `LLAMA_ATTN_ROT_DISABLE=1`
do not change it. Next suspects: the scheduler/eval-callback changes in `ggml-backend.cpp`, and the llama-only
context-shift check that runs after the attention loop. Production uses turbo/q8_0 KV, not F8.

**Carried over from earlier sessions:**
- The `llama-kv-mean-center` rotation-detection bug (thread #40) is fixed by PrismML 09bd58268, now merged.
- FortressOS `feat/quasar-cache-disk` is FortressOS's to land.
- The ASan/UBSan run from the 11-25 audit is still not done.

## Open after this sync

- **GPU validation** (owner's A4000 window; the owner stops the bonsai unit and its socket first), on top of the
  11-25 GPU run list: `test-backend-ops -b CUDA0` and `-b Vulkan0` for `MUL_MAT`, `MUL_MAT_ID` (with and without
  expert tables, NVFP4/F8 scales, the new skip-id cases: fork MUL_MAT_ID paths must skip id -1 themselves),
  `FLASH_ATTN_EXT` (turbo, q4_0/q8_0 native, PQ2_0M, kv_rows, indexed bias, D=640), `GATED_DELTA_NET`, `GET_ROWS`,
  `CPY`, `SET_ROWS`; Bonsai 2 27B KLD against main on Vulkan and CUDA; a server smoke on the production flags.
- **GDN:** decide in a GPU window whether to adopt upstream's replay (#31669 and follow-ups).
- **Not built here:** Metal, SYCL, Hexagon, OpenVINO, OpenCL, WebGPU. The last four took upstream's files, whose
  GDN expects the replay API.
- **Pre-existing, not fixed:** `GGML_CUDA_FA_QUANTS=all` stops CMake (no `f8_e4m3`/`pq2_0m` vec instances); the CUDA
  tile path has no D=640 branch in `launch_fattn_tile_switch_ncols2`.
