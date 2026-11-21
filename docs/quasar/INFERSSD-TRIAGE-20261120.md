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
