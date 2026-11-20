# ik_llama.cpp triage, wave 3 (308fb08df..06a141f3b, 2026-11-20)

ik main moved ~100 commits past the wave-2 review point. History is rewritten, so these are ports, never merges
(see IK-TRIAGE.md). Verdicts are against quasar `main` after the 2026-11-20 upstream sync
(UPSTREAM-SYNC-20261120.md). Size: S < 100 lines, M < 500, L more.

## Port, high (fixes to code we already ported, or small and on our hardware)

| ik PR | what | why | size |
|---|---|---|---|
| #2937 | CUDA fused up/gate: fall back correctly for types without MMQ | fixes our B6 fused up/gate port | S |
| #2885 | skip the fused up-gate for SWIGLU_OAI / SITU when it would fall back | same path as B6 | S |
| #2947 | CUDA: do not elide the fused MoE intermediate when another node reads it | correctness of the fused MoE path | S |
| #2942 | per-step speculative restore must not move KV cell seq_id of a hybrid cache | MTP on hybrid (Qwen3.5/Bonsai) models | S |
| #2941 | copy recurrent state rows by their own width in `build_s_copy` | recurrent state correctness | S |
| #2946 | CUDA FA: stage q8_0/q4_0 KV tiles in MMA decode | decode speed with quantized KV on sm_86 | M |
| #2870 | server: fix checkpoint positions, skip the KV scan until one is due | server checkpoints (overlaps upstream `--checkpoint-every-nt`) | S |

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
