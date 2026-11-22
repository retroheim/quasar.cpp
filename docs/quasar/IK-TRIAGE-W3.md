# ik_llama.cpp triage, wave 3 (308fb08df..06a141f3b, 2026-11-20)

ik main moved ~100 commits past the wave-2 review point. History is rewritten, so these are ports, never merges
(see IK-TRIAGE.md). Verdicts are against quasar `main` after the 2026-11-20 upstream sync
(UPSTREAM-SYNC-20261120.md). Size: S < 100 lines, M < 500, L more.

## First-pass "high" list, checked against the code (2026-11-20)

None of these port: each patches ik-only code that quasar does not carry.

| ik PR | what | result |
|---|---|---|
| #2937, #2885, #2947 | fixes to ik's `GGML_OP_FUSED_UP_GATE` / `ggml_cuda_moe_up_gate_unary` | N/A: our B6 port runs through upstream's MUL_MAT(_VEC) fusion, not ik's op |
| #2941 | `llm_build_context::build_s_copy` row width | N/A: ik's recurrent cache layout; ours is upstream `llama-memory-recurrent` |
| #2942 | ik per-step speculative restore on a hybrid cache | N/A: PrismML's MTP restore path differs; recheck if hybrid-cache MTP misbehaves |
| #2870 | ik server checkpoint positions | N/A: quasar runs upstream's server checkpoints (`--checkpoint-every-nt`, slot scheduler) |
| #2946 | stage q8_0/q4_0 KV tiles in MMA decode | already covered: PrismML's MMA path loads quantized KV (`flash_attn_ext_f16_load_tile_kv`); a speed A/B vs ik's staging is the only open question |

## Port, medium (needs design against our residency / upstream state)

| ik PR | what | note |
|---|---|---|
| #2883, #2938 | MoE cache CPU share, periodic GPU refresh at share 1.0 | same idea as upstream #30966, which we deferred: port both together onto `llama-moe-offload` |
| #2915 | reuse MoE-cache experts for prompt processing | residency prefill path |
| #2933, #2921, #2904 | scheduler help with offloads, split inputs copied without the scheduler / async | partial-offload speed; check against upstream `ggml_backend_sched_prefetch_inputs` (now merged) |
| #2940 | fuse MULTI_ADD and SCALE on CUDA | needs ik's MULTI_ADD op |
| #2918 | native FP8 weights F8_E4M3_KS / B128 | upstream F8_E4M3 just landed; decide on ids before adding ik's |
| #2924 | faster KQ mask / QSA bias fill for prompt processing | CPU-side prefill |
| #2894, #2912 | estimated imatrix 2, skip embeddings | follow-up to the ported `--estimate-imatrix` |

## Skip

- #2850, #2949 Nemotron-H / Mamba-2: upstream already has Nemotron-H.
- #2914, #2737 (reverted), #2900, #2903 new archs: take them from upstream when they land there.
- #2886, #2890 AVX-512 only; #2944 NEON only; #2880 Blackwell only; #2884 P100 only.
- #2929 remove split mode 'attn', #2926 warmup API, typo/doc rounds, jinja, mtmd, convert scripts: ik-internal.

## Addendum 2026-11-21 (06a141f3b..13b44efd2, 10 commits)

| ik PR | what | result |
|---|---|---|
| #2957, #2966 | fused multi-add / mul-unary / scale op and its bound check | N/A: needs ik's MULTI_ADD op (see #2940 above) |
| #2960 | retire Q4_0_4_4 / Q4_0_4_8 / Q4_0_8_8 | N/A: not in this tree (upstream removed them earlier) |
| #2954 | expand q8_0/q4_0 KV tiles in place in MMA decode | follow-up of #2946: same open speed A/B against PrismML's quantized-KV MMA path |
| #2955, #2950, #2952, b1e78c235 | scheduler input copies, merged layers, gemma4 per-layer inputs | N/A: ik's scheduler and model code |
| 2ecf12ddc | Raon-1 nano load / MTP fixes | N/A: ik-only arch |
| 876846478 | dup byte count, K-shift with -khad, quantized V without FA | N/A: ik's dup path and -khad option (our K rotation is upstream's) |

## Addendum 2026-11-22 (3ed960ed3..11f5e7cf6, 1 commit)

| ik | change | for quasar |
|---|---|---|
| #2967 | scheduler: a host expert tensor that feeds MUL_MAT_ID nodes in several splits is an input of each of them | **ported**: our scheduler (upstream's) made the device copy once, in the first split, and the copy callback (`llama_context::sched_copy_experts`, upstream #29943) fills it with that split's experts only, so a later split with other ids read experts never uploaded. Hit by looped MoE layers (`inkling2_loop`, which we have from upstream) with the experts in host memory. `test-backend-sched` `test_host_experts_two_splits` reproduces it (out 32 instead of 224, one callback call) and passes now. The callback also uploads all experts when another node of the same split reads them with other ids (computed inside the split, so unknown when the split starts) |
| #2967 | Inkling 2 Mini (`inkling2_loop`) model, converter, chat format | N/A: upstream's `inkling2` / `inkling2_loop` are in the tree already |
| #2967 | flash attention with a relative-position bias table (CPU, iqk, CUDA) | medium: upstream's Inkling 2 gathers the bias into a full `kq_b` tensor ([n_kv, n_tokens, n_head], GET_ROWS from the per-layer table) for `build_attn`; reading the table inside FA saves materializing it. Only worth it if Inkling serving matters |
| #2967 | `llama_get_logits_ith` row offset in size_t, `tojson(sort_keys)`, softcap in place, no BOS piece in /props without BOS | already fine here (int64 row index, upstream jinja has sort_keys) or N/A (ik's allocator / server) |
