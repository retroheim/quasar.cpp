# InferSSD triage (6912c4fbd..8fa9ee1, 2026-11-20)

github.com/wici-ai/inferssd, Apache-2.0: code may be ported with attribution (unlike the AGPL sources, see PATCH-SURFACE.md).
Only the commits about expert residency, SSD/RAM/VRAM tiers, prefetch and KV growth are listed; UI, CI and the
Codex-compatible server are left out.

## Adopt, high

| InferSSD | idea | quasar target |
|---|---|---|
| #199, #198 | fill the VRAM tier at load and keep its hottest experts on shrink; price tier replacements per use, keep RAM copies as backups | `llama-expert-residency` / `llama-expert-cost`: admission and eviction cost model |
| #194, #170, #300 | fill the expert caches from the drive at load; seed the VRAM tier from the prefill; keep a prompt's tier seeds across passes and requests | residency warm start (today the tiers fill on first use) |
| #183, #201, #03b8d20 | read the next layer's predicted experts ahead during prefill; read each predicted expert only while the read pays off | `llama-expert-prefetch`: prefill lookahead and a cost gate on prefetch reads |
| #189 | read device tensors with direct I/O under mmap | `llama-expert-io` (we follow ggml #31469 for O_DIRECT too) |
| #154 | quantize a tier call's input once, multiply up and gate as one | the fused up/gate path for routed experts in the VRAM tier |

## Adopt, medium

| InferSSD | idea |
|---|---|
| #215, #214, #219, #225 | allocate the KV cache as it is used / grow it in place (Vulkan sparse buffers), cap one allocation at 32768 cells |
| #188, #200 | drop RAM copies of tier-held experts per token, retire residency leases |
| #190, #321, #316 | reuse the expert index while the model files are unchanged; one routed-expert layout for every executor |
| #297 | expert VRAM tier on AMD through ROCm (our 9070 XT box) |
| #212 | reclaim expert cache when cuBLAS handle allocation fails |

## Skip

macOS/Metal-only items (#208, #218), Windows laptop SSD (#155), Gemma PLE margin (#206), CI and docs.

## Ported (2026-11-21)

- **Warm start** (idea of #194 / #170, own implementation, `feat/expert-warm-start`): `--expert-opt heat_file=PATH`
  (`LLAMA_EXPERT_HEAT_FILE`) saves the selections of every expert of the bound layers when the context ends and seeds
  the heat of the next start with them (half weight per older run, the most used expert at 1, decaying like any heat).
  The first batch promotes the seeded experts into T0 without the per-batch upload budget; the stream mode also queues
  the hottest experts that fit in half of T1 as prefetch loads. InferSSD fills its tiers with each layer's first
  experts when it has nothing better; we only seed from saved selections (no file: no change). A file whose layers,
  expert counts or expert sizes do not match the model is ignored with a warning.
  Qwen3-30B-A3B IQ4_XS, A4000, resident (`-cmoe --expert-ram-mib 20000 --expert-vram-mib 6000`), `llama-batched-bench
  -npp 128 -ntg 64`: cold T0 hit rate 28.3%, decode 22.9-23.7 tok/s; heat saved from 1024 tokens of other text
  (wikitext) 60.9%, 29.8-30.4 tok/s (+28%); heat saved from the same prompt 88.2%, 29.5 tok/s. KLD unchanged (0.002002
  with and without, 8-token ubatches). Stream mode (`--expert-ram-mib 8000 --expert-vram-mib 2000`): 1673 experts
  queued for T1, prompt 40 -> 50 and 18 -> 31 tok/s, decode inconclusive (the box was at a load average of 30-70 and
  one cold run decoded at 2.2 tok/s); its T0 hit rate does not change, because the seeded heat decays before the T1
  loads land. #300 (seeds that survive a prompt's passes) is how our heat already behaves within one process.
- **Fused up/gate through the expert tables** (idea of #154, `feat/mmq-fused-table`): decode (MMVQ/MMVF) already read
  the up and gate weights through their pointer tables in one fused call; the fused gate/up/GLU MMQ kernel (upstream
  #31188), which batches of 9-31 tokens take through the tables (parallel sequences, speculative verification), now
  reads the gate weights through their own table too instead of refusing table nodes. Qwen3-30B-A3B IQ4_XS resident,
  16 parallel sequences: decode 49.3 vs 45.3 tok/s (median of 3), perplexity with 16-token ubatches 19.8 vs 22.4 s per
  pass, KLD identical (0.001858). On the way: test-backend-ops treated every -1 id as unsupported on CUDA, so the
  skipped-id table cases never ran there; run, they crashed (sorted fallback) or wrote wrong rows (MMQ: the linear
  tiles past the selected rows read uninitialized memory, the quantize scatter wrote slots of -1 ids). Fixed: tile
  specs and the inverse map start empty, the scatter skips -1, the sorted fallback sends -1 slots to a zero row. No
  production path sent -1 to CUDA table nodes (missing experts point at a zero matrix), so this was latent.
- Prefetch cost gate (#201) and prefill lookahead (#183): not ported yet. #201's rule (read a predicted expert while
  p(use) beats the share of its read left at the end of the measured idle window) needs per-rank use statistics,
  measured read times and idle windows in `llama-expert-residency`; our router lookahead already reads ahead in prefill
  graphs (`prefetch_depth`).

## 8fa9ee1..846ceac (2026-11-21)

| InferSSD | idea | for quasar |
|---|---|---|
| #349 | estimate the demand reads' contention before a decode prefetch read | extends the #201 value rule (open item above) |
| #365 | run an op on the GPU whose cache holds its weights | our stream-mode pinning of the device / CPU branches already does this for residency |
| #353, #356, #345 | place dense layers by free GPU memory, stream the rest from the drive | medium: a dense-layer stream mode would serve dense models larger than RAM + VRAM; none of ours today |
| #359 | grow KV and indexer caches as they are used | medium, with #215/#214 above |
| #325, #364 | reserve cuBLAS / sort workspaces and a prompt pass's memory up front | medium: same family as #212 (reclaim on cuBLAS allocation failure) |
| #322 | queue a split's device-to-host reads and synchronize once | upstream's scheduler input prefetch (merged with #30966) covers the CPU-split case |
| #354, #357, #351, #363 | cost-line fitting per layer, shared-buffer accounting, refuse an unplaceable graph, mlock model buffers | low / already present (`--mlock`) |

Skipped: Metal (#352, #350, #338), docs/README, PLE loading for Gemma (#296), server message placement (#355), node matching (#358), backend-free queries (#309).

## 846ceac..4cb86d2 (2026-11-22)

Nothing to adopt: 838a56e (#370) lets a long-running server skip the per-layer event log that only InferSSD's benchmarks read (we write no such log), 4cb86d2 (#371) lists the server log lines InferSSD's desktop app reads.

## 4cb86d2..910afae (2026-11-22)

| InferSSD | idea | for quasar |
|---|---|---|
| #366 | let the attention KV cache outgrow memory: past its resident cells it moves to a private file mapping in `kv.spill_directory`, the scheduler stages the spilled views on the layers' own devices, trimming back restores the device buffers; context fitting budgets resident cells + staging | medium, with #359 / #215 above: our spill directory only holds server prompt-cache checkpoints, a long-context mode that pages the live KV from the drive would be new. Needs a quiet box to judge the decode cost |
