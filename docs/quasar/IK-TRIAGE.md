# ik_llama.cpp triage (2026-11-09)

Compared: ik_llama.cpp `main` @ 35e0be560 (PR #2823, 2026-11-02) vs quasar `merge/ik` HEAD 27ea36c65.
Evidence rule: every verdict cites an ik PR benchmark (PR #, hardware) or a code fact (`file:line`).
UNVERIFIED = not measured on our hardware yet. Each port lands with a KLD gate (see quasar design rule).

## Status summary (2026-11-09, after the A4000 gate)

All ports live on `feat/ik-ports-2026-11` (not pushed, not on `main`). CPU: `ctest` shows the same 3 failures as base d046adb8d
(`test-gguf` 80/105, `test-drama3-rope`, `test-llama-context`), none from the ports. GPU: RTX A4000 only, `IK-GPU-GATE-A4000.md`.

| item | state | evidence |
|---|---|---|
| A2 gguf trellis guard, NVFP4 id guard | in | `test-gguf-ik-compat` |
| B1 MMQ requant | in, **on** for Q3_K, IQ2_K, IQ3_K (`GGML_CUDA_MMQ_REQUANT=0` opts out); IQ2_XS, IQ2_S, IQ4_K, IQ5_K keep the exact loader | A4000: 386/386 + 150/150; pp512 +3.9%/+8.5%/+7.2% on the three, KLD change -0.05%/+0.28%/-0.51%; IQ2_S/IQ2_XS 2.75x/2.93x of the KLD noise floor (bar 2.5x); IQ4_K/IQ5_K +1.33..+2.78% KLD vs requant off (bar 1.5%) |
| B2 CPU AVX2 tiles | in, on | CPU tests; 16-thread bench still blocked (C-list) |
| B3 ring all-reduce, C1 `-sm` compare | not started | needs the multi-GPU host (2x3090) |
| B4 CPU R8 GEMM prefill | not started | C3 bench first |
| B5 `-ser` | in, off unless `-ser` | CPU KLD ordering unique < skip < dup; A4000: auto = `unique`, KLD matches CPU, no Xid; since 2026-11-21 auto = `dup` on CUDA (repeated ids work after upstream #31047), also with the MoE cache / expert residency |
| B6 fused iqk up/gate | in, **on** (mat-vec and, since the gate, MMQ) | A4000: 84/84, KLD bit-identical, pp512 +4.5..+12.5%, tg128 +4.8..+8.5% |
| B7 IQ1..4_KT | in | A4000: MUL_MAT 68/68, MUL_MAT_ID 28/28, GET_ROWS 32/32; IQ4_KT -9% pp/-18% tg vs IQ4_KS |
| B8 server cache fixes, B9 `--cache-spill-dir` | in (spill off) | `test-server-quasar-cache` |
| wave 2: EOG `--special`, draft offload reset, Ripple arch, gemma4 row prune | in (gemma4 row prune superseded by upstream's version, 2026-11-20) | see section E |
| wave 2: `GGML_CUDA_MMQ_ID_BLOCKS` | in, **on** (NVIDIA); **superseded 2026-11-21** by upstream #31047 (linear MoE tiles: the default launch picks the same one-block-per-tile grid), switch removed, see `UPSTREAM-SYNC-20261120.md` | A4000: 1421/1421, KLD identical, pp512 +3.0% |
| wave 2: `--moe-cache-policy classlru` | in, **opt-in** | A4000: identical text, hit rate +0..+2.9 pts, no speed claim |
| wave 2: `--estimate-imatrix` | in, off | `IK-TRIAGE-W2-QUANT.md` KLD tables |
| ik #2834 IQ4_KSS fix | rejected | KLD worse |
| Xing4.0 arch `xing4_0` (#2832, #2847, #2863, #2866) | **superseded 2026-11-20** by upstream ggml-org #31589 (our port removed, see UPSTREAM-SYNC-20261120.md); was: in (5 commits, additive); HF converter and MTP layer not ported; **correctness vs a real checkpoint UNVERIFIED** | 20 random-weight fixtures vs ik's own `llama-perplexity` agree to 3e-6..8e-5 per chunk (1.7e-4 on a saturated-clamp fixture); `test-llama-archs` 144/144; A4000 vs CPU NMSE 1.7e-8; `IK-PORT-XING4.md` |
| GLM-OCR MTP draft head (#2814) | in (5 commits); no behaviour change without a nextn layer (byte-identical logits); **accept rate / speedup UNVERIFIED** (no real checkpoint) | draft-head logits vs ik 1.3e-8..1.6e-8 NMSE, top-1 24/24; CPU vs A4000 1.1e-7; `test-glm-ocr-mtp` 62 checks CPU / 86 with CUDA0; `IK-PORT-GLM-OCR-MTP.md` |

Known limits found on the way: a token whose top-k lists one expert twice breaks the CUDA MMQ `MUL_MAT_ID` path (wrong output, sometimes
an illegal read) on base `main` as well, so `-ser` avoids repeated ids on CUDA/HIP/MUSA; the PTQ1_0 fused `glu_op=6, m=1` case is wrong
on base as well. Both are in `IK-GPU-GATE-A4000.md` (F1, F2, follow-up).

## 0. Merge strategy: abort `merge/ik`, port as commits

| claim | evidence |
|---|---|
| The merged branch is stale | MERGE_HEAD = `ik/fix_ring_reduction` (2026-01-07, ~PR #1112); ik main is at #2823 |
| ik main can't be git-merged | `git merge-base --all HEAD ik_llama/main` is empty: ik rewrote its history |
| A literal merge is unworkable | 951 unmerged files; merge base is upstream #7790 (June 2024); 10,150 commits on our side |
| Our policy already forbids it | docs/quasar/PATCH-SURFACE.md: "Port features from hard forks (ik_llama, InferSSD) as our own commits; do not add them as merge sources" |
| The branch's only payload is ring reduction | ring reduce = ik #1092/#1114; re-implement it as an AllReduce provider (B3) |

## A. Correctness fixes (do now)

| # | item | verdict | evidence | cost |
|---|---|---|---|---|
| A1 | IQ4_KSS quantizer "fix" | **REJECTED after measurement** | ik #2834 (merged 2026-11-04) changes `diff0` to the passed table and negates the scale for `vm`. Measured on Qwen3-1.7B BF16 → IQ4_KSS `--pure` + imatrix (48 chunks wiki.train), KLD vs BF16 over 24×512 wiki.test tokens: current 0.1161 / ln-PPL 0.079 / top-1 85.3%; full #2834 0.1191 / 0.112 / 84.9%; `diff0` half only 0.1178 / 0.081; sign half only 0.1139 / 0.094. The full fix is worse (ln-PPL +0.032 ≈ 2σ); the halves are within noise. Code unchanged | — |
| A1b | IQ4_KSS without an imatrix | note; mitigated by A6 | `--pure`, no imatrix: KLD 2.98, PPL 288 (BF16 16.19). ik's own quantize + perplexity: PPL 312, so it is inherent to the type, not our port. IQ4_KS no-imatrix 0.36 and IQ4_XS 0.15 for comparison. Never ship IQ4_KSS without an imatrix; `--estimate-imatrix` (A6) takes it to 0.26 | — |
| A2 | Agention/Gyro GGUF type-ID hazard | **DONE** `7b1d66378` | ik stores TQ2_T/TQK6/TQK7/TQP5-7 as 144-149 and remaps them when `agention.trellis.state_bits` is present (ik `ggml.c:32449-32480`); for us 144/145/146 = IQ4_KS/IQ2_KS/IQ4_KSS. Such files are now refused; test-gguf-ik-compat fails 3/3 with the guard disabled | S |
| A3 | Arch-name aliases (`cohere2_moe` …) | **SKIP until a real file shows up** | Tensor sets compatible (ik `cohere2_moe` ⊂ our `cohere2moe`), but every hparam key is prefixed with the arch name, so an alias needs a key-prefix remap plus a per-key hparam check; no ik-converted file to test with | M |
| A4 | llama ftype labels | SKIP | `general.file_type` is display-only; weight decoding uses tensor types | — |
| A5 | Engine parity check | info | Same IQ4_KSS file: ours PPL 17.12 vs ik 17.37 (imatrix); `GGML_CPU_IQK=0` gives an identical PPL (278.92) to the iqk AVX2 path | — |
| A6 | Estimated imatrix (ik #2862) | **PORTED, opt-in** `feat/ik-w2-quant` (`llama-quantize --estimate-imatrix`, new `src/llama-quant-estimate.{h,cpp}`); docs/quasar/IK-TRIAGE-W2-QUANT.md | Mean KLD on Qwen3-1.7B `--pure`, none / estimated / real imatrix: IQ4_KSS 2.976 / 0.260 / 0.116, IQ4_KS 0.362 / 0.134 / 0.079, IQ3_KS 1.838 / 0.564 / 0.323, IQ2_KL 4.97 / 2.18 / 0.75, IQ4_XS 0.150 / 0.137 / 0.096, IQ2_KS 9.8 / 7.2 / 2.0, IQ2_XXS refused / 11.1 / 2.9. Adds nothing on top of a real imatrix; does not lift the "requires an imatrix" refusal; warns for IQ2_KS/IQ2_KL/IQ3_KS/IQ4_KSS without either. Real MoE and GPU-free only: MoE coupling is unit-tested, not measured | S |
| A7 | Tied embedding + `--pure` abort | **FIXED** `feat/ik-w2-quant` | `tensor_requires_imatrix()` exempted token_embd/output; IQ2_XXS/XS/IQ1_S then hit `GGML_ASSERT(imatrix != NULL)` (SIGABRT). Now the "Missing importance matrix" error | S |
| A8 | NVFP4 type 168 (ik #2858) | **GUARD ONLY**; type not ported (verdict in IK-TRIAGE-W2-QUANT.md) | ik `NVFP4_KS` = id 168 (ours stops at 159: refused, now by name, `static_assert(GGML_TYPE_COUNT <= 162)`); mainline NVFP4 is id 40 in both and loads natively. KLD: row scale 0.1855 vs upstream NVFP4 0.1847 (+-0.005), i.e. no win; with ik's imatrix quantizer 0.124, still behind Q4_K (0.080) and IQ4_XS (0.096) | S |

## B. Performance ports (ranked: evidence × relevance / cost)

| # | item | verdict | evidence | cost | gate |
|---|---|---|---|---|---|
| B1 | CUDA MMQ: requant 16-blocks → Q8_0 in the tile loader | **PORTED, default ON since the A4000 gate** (Q3_K, IQ2_K, IQ3_K; the other four types excluded on KLD, `GGML_CUDA_MMQ_REQUANT=0` opts out) `feat/ik-mmq-requant` ccc3f8404; builds sm_86 + HIP unchanged; run-book docs/quasar/MMQ-REQUANT.md | sm_86 A2000, `mul_mat_q` time: Q3_K −7.3%, IQ2_XS −19.7%, IQ2_S −17.1%, IQ2_K −16.1%, IQ3_K −18.3%, IQ4_K −21.2%, IQ5_K −14.0%; KLD +0.0–1.4%; IQ4_K pp512 +9.5%. Our port 32643394c: "requant fast variants are not ported" | M | env knob + per-type KLD; NVIDIA only |
| B2 | CPU AVX2 tiles for Q3_K, IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M | **PORTED** `feat/ik-cpu-tiles` 06d3b0f11; Q2_K dropped (tile 45 vs vec_dot 95 GF/s at n=1) | Correct: test-backend-ops MUL_MAT/MUL_MAT_ID all pass, max rel err vs vec_dot ≤6.4e-6. Scope is n=2-7 only: upstream `GGML_CPU_TILED_MM` already takes n≥8 and n=1 stays vec_dot. Single pinned thread, n=4 GF/s vec_dot→tile: Q3_K 37→45, IQ2_XXS 19→39, IQ2_XS 26→44, IQ2_S 19→34, IQ3_XXS 12→29, IQ3_S 14→27, IQ1_S 21→37, IQ1_M 18→23; Qwen3-1.7B IQ2_XS pp4 at 1 thread 17.9/19.5 vs 11.3/10.0 t/s. **16-thread speed UNVERIFIED**: box loaded (load avg 27-80), interleaved runs varied up to 10x. The shared tile loop changed for the existing types too (outputs still match) | M | quiet-box `test-backend-ops perf` n=2..5, iqk on/off, before merging |
| B3 | 3-GPU PCIe ring all-reduce for `-sm tensor` | idea port: ik #1092/#1114 as a provider in `allreduce.cu` | ik #1092, 4×3090: +10–15% PP with NCCL+P2P, ~+40% without | M | bench first (C1) |
| B4 | CPU convert-on-the-fly R8 GEMM for prefill (batch ≥32/expert) | MERGE: keep our small-batch tiles, add ik converters | ik #534 (7950X): IQ4_XS pp512 178→363; #531: IQ2_XS 109→346. ik-vs-ik on Zen4; gain vs upstream CPU_REPACK on Zen3 UNVERIFIED | L | bench Q4_K vs CPU_REPACK first |
| B5 | Smart expert reduction (`-ser Kmin,t`) | **PORTED, default off** `feat/ik-ser` 93e078b84 (core, env `LLAMA_ARG_SER`), 7fd5bda2b (llama-bench `-ser`); own impl as plain ggml ops, no new kernel. **speedup on CPU and Vulkan only; on CUDA/HIP/MUSA it runs with spare experts (KLD cost, no speedup) and is off with the MoE cache / expert residency; GPU runs PENDING** | ik #239: TG +5-7% at Kmin=4,t=0.2 (not reproduced here, see B5 notes below). Mechanism: a dropped slot gets weight 0 plus one of three ids: -1 (skipped by MUL_MAT_ID/ADD_ID; CPU and Vulkan), the id of slot 0 (a repeated id; CPU and Vulkan with the MoE cache / residency), or a spare expert not selected for the token (any backend, no speedup). A repeated id breaks CUDA/HIP (`mm_ids_helper`, found on the A4000), so those never get one. KLD on Qwen3-30B-A3B IQ4_XS: Kmin=6,t=0.1 0.008 (top-1 96.1%), Kmin=4,t=0.2 0.023 (95.0%), Kmin=5,t=0.3 0.042 (93.5%), CPU 4x512. Speed gain UNVERIFIED | M | KLD (lossy by design); per-setting numbers below |
| B6 | Fused up/gate for iqk types (MMQ + mat-vec) | **PORTED, default on, GPU gate PENDING** `feat/ik-fused-upgate` baa13daec (+ follow-up: `GGML_CUDA_IQK_FUSION=0` A/B knob, MMQ fusion counter); builds sm_86 (nvcc) and HIP gfx1201; run-book docs/quasar/IK-FUSED-UPGATE.md | Root cause: a deliberate `ggml_cuda_is_iqk_type()` reject (`ggml-cuda.cu:2699` shape check, `:3050` MMQ), the `ggml_cuda_mmq_fusion_supported` whitelist (`mmq.cuh:484`) and iqk loaders that ignored `x_gate` (`iqk-mmq.cuh:21`); not a missing instantiation (`mul_mat_q_switch_fusion` already builds `has_fusion` kernels). MMQ is dense only (`mmq.cu:266` "TODO MoE support"); MoE fuses on the mat-vec path (ik #229 `-fmoe` design). Measured: ROCm RX 9070 XT, `MUL_MAT_VEC_FUSION` 12 iqk types, fused mat-vec cases 72/72 match CPU and fire; the 12 MMQ-sized cases cannot fire on HIP; `MUL_MAT` 209/209, `MUL_MAT_ID` 140/140. **Fused MMQ kernels never run; speed and KLD not measured** (GPU use suspended). Two GPU resets while benchmarking on gfx1201 (`llama-bench -p 512`, one with fusion off): not caused by this change, see the doc | S–M | **PENDING on the A4000 (sm_86)**: test-backend-ops fused cases (84 expected), pp512/tg128 `GGML_CUDA_IQK_FUSION=0` vs `1`, KLD on vs off |
| B7 | IQ1_KT..IQ4_KT trellis types | **PORTED** `feat/ik-kt-types` a76f3ecc9 (core + CPU AVX2), 0fa56a2d6 (llama/gguf-py/tests), 1c2b5c434 (CUDA, compile-only), 2898bbfc6 (docs) | Same type ids as ik (153-155, 158), quantized files byte-identical to ik's (310/310 tensors, all four types). Measured table in "B7 measurements" below: IQ1_KT and IQ2_KT clearly beat the i-quants at equal bpw, IQ3_KT is level with IQ3_KS at 0.06 bpw less, IQ4_KT is worse than IQ4_KS (-0.25 bpw). CPU: AVX2 vec_dot/tiles, exact vs scalar dequant+dot (1.5e-8 rel, n=1..33). CUDA: nvcc sm_86 + HIP syntax compile, device code host-emulated, never run on a GPU. Not ported: ik tail rows (row % 256 != 0), AVX-512/NEON kernels, Vulkan/Metal (fall back to CPU) | L | KLD vs i-quant neighbours (PQ2_0 / TQ*_1S not measured) |
| B8 | Server: drop checkpoints before whole states; leave thinking tokens out of slot match | **PORTED** `feat/ik-server-cache` 088ad429b, 2dec13e8e; `--reasoning-tokens` default none. Manual run: 2nd turn f_keep 0.454 → 1.000, no 61 MiB re-cache; 12 unit tests pass | #2641; #1079. Ours: `server-task.cpp:1905` drops whole states only; `server-context.cpp:1817` plain similarity | S each | — |
| B9 | Context checkpoint spill to disk (Optane target) | **PORTED** `feat/ik-ckpt-spill` 22fdc0202; `--cache-spill-dir PATH` (default off) + `--cache-spill-max-mib N` (default 8192). Own format and index (token-prefix hash, ctx identity, checksum, tmp+rename, LRU cap, pid-owned files), hooks in the slot-cap eviction, `server_prompt_cache` trim/alloc and the checkpoint search; ik reuses its slot-file loader. Measured on CPU (`-ngl 0`, Ternary-Bonsai-2-2B PTQ1_0 = qwen35 hybrid, load avg 20-80, spill dir on the root NVMe, **not Optane**): 19.27 MiB per checkpoint file at 1.4k and 6.7k tokens (the recurrent state does not grow); write 7-19 ms; restore with the page cache dropped 22-36 ms read, 27-44 ms total (warm 9-13 ms) vs re-prefill of the same 1425-token prefix 19.8-54.8 s (6696 tokens: 16 ms vs 75-105 s). Greedy, 32 tokens x top-5 logprobs: disk restore vs RAM restore **bit-identical** (max abs dlogprob 0) with the slot cap evicting (scenario 1) and with `--cache-ram` trimming a cached state (scenario 2); vs cold re-prefill the same 32 tokens but chosen-token dlogprob up to 0.056, top-5 ids differ in the tail, identical for RAM restore, so it is the resume itself (different batch split of the recurrent update), not the spill. Flag unset: no hook acts, full re-prefill as before. 28 quasar-cache tests pass (15 new, 78 assertions) | #2446; #2433 (bit-exactness) | S-M | Optane and GPU runs UNVERIFIED; GDN replay (F14) not combined with spill |

### B5 notes: smart expert reduction (`-ser`)

Setup. Qwen3-30B-A3B-Instruct-2507 IQ4_XS (128 experts, top-8), wiki.test.raw, `-c 512`. Primary table: CPU only (`-ngl 0`, 16 threads, 4 chunks), base logits from the same build with SER off. Dropped slots use id -1 (the CPU default). Mean KLD +- stderr, PPL(Q) against base 6.0473 +- 0.516:

| setting | PPL | KLD | KLD p99 | max KLD | top-1 same |
|---|---:|---:|---:|---:|---:|
| off (base) | 6.0473 | 0 | 0 | 0 | 100% |
| `1,1e-6` (graph on, nothing dropped) | 6.0473 | 0.000000 | 0.000037 | 0.000057 | 100.00% |
| `6,0.1` | 6.0566 | 0.00821 +- 0.00095 | 0.061 | 0.81 | 96.08% |
| `4,0.2` (ik's recommendation) | 6.1115 | 0.02297 +- 0.00221 | 0.270 | 1.13 | 95.00% |
| `4,0.2`, `LLAMA_SER_SKIP_IDS=0` (slot-0 ids) | 6.1159 | 0.02316 +- 0.00265 | 0.237 | 1.21 | 94.80% |
| `5,0.3` | 6.2448 | 0.04231 +- 0.00400 | 0.515 | 2.36 | 93.53% |

The `1,1e-6` row shows the SER graph is exact when it drops nothing. The two `4,0.2` rows agree within the stderr but are not bit-identical: the drop test is a hard threshold, so a last-bit difference (a different row grouping per expert changes the CPU summation order; likely cause, not isolated) flips borderline experts in later layers.

Second data point, Vulkan on the RX 9070 XT, measured before the no-GPU rule (`-ngl 99 -ncmoe 14`, 10 chunks, base PPL 7.5959): `4,0.2` KLD 0.0169 +- 0.0014 (top-1 94.86%); `6,0.1` 0.0029 (97.14%); `5,0.1` 0.0034 (97.33%); `5,0.3` 0.0317 (93.14%). With ids -1 and with slot-0 ids the `4,0.2` run is identical in every digit. The `1,1e-6` run reads 0.0016, not 0: the SER nodes stop the fused softmax+top-k path, and `GGML_VK_DISABLE_FUSION=1` gives 0.001591 for both the base and the `1,1e-6` run (identical down to the max KLD), so that 0.0016 is the Vulkan fusion floor and sits inside every Vulkan SER number above.

SER off is bit-identical to the tree before the change: the logits file written by `llama-perplexity --kl-divergence-base` (Vulkan, 10 chunks, 775 MB) is `cmp`-identical between a build of 5a700694a and this branch. With SER off no node is added (`ids_mm == selected_experts`, `src/llama-graph.cpp:2503`).

Speed. UNVERIFIED. The box ran at load average 55-95 throughout, and repeated runs of the same setting moved by more than any SER effect:

| run | off | `4,0.2` | `6,0.1` | `5,0.3` |
|---|---:|---:|---:|---:|
| CPU, 6 threads, tg24, t/s (3 reps each, alternating order) | 11.58, 8.76, 9.78 | 10.04, 10.02 | 7.68 | - |
| CPU, 6 threads, pp32, t/s | 30.4, 27.9, 32.2 | 25.8, 31.8 | 30.0 | - |
| Vulkan `-ncmoe 4 -fa 1` pp512, t/s (two orders) | 1423, 1584 | 1500, 1640 | 1563, 1634 | 1474, 1558 |
| Vulkan `-ncmoe 4 -fa 1` tg128, t/s | 9.3, 11.7 | 9.2, 12.1 | 9.5, 12.3 | 9.6, 11.7 |

An earlier CPU tg8 pair read 5.9 and 9.3 off against 6.9 and 12.8 with `4,0.2` (stddev up to 6.8). All differences are inside the reported stddev (0.3 to 3.7 t/s on tg). Neither ik's +5-7% nor a loss shows up. A 16-thread CPU run read 0.21 t/s tg32, the thread pool starving on the loaded box, so it is dropped. The average number of experts kept per token was not measured.

How a dropped slot is passed to MUL_MAT_ID. Three modes, picked per graph by `llama_ser_pick_ids` (`src/llama-ser.cpp`) from what each backend of the schedule takes, forced with `LLAMA_SER_IDS=skip|dup|unique`:

| backend | -1 (skip) | repeated id in a token | evidence |
|---|---|---|---|
| CPU | yes, writes a zero row | yes | `ggml-cpu.c:2046`, `repack.cpp:5161`, `spacemit/ime.cpp:687`, `ops.cpp:780` (ADD_ID); rows are grouped per slot |
| Vulkan | yes | yes (a Vulkan run with slot-0 ids was identical to -1 in every digit) | `mul_mat_vec_base.glsl:78` (`expert_skip`), `add_id.comp:38`, `ggml-vulkan.cpp:8052` (count_experts zeroes the rows), `:17258` marker `ggml_backend_mul_mat_id_skip_ids` |
| CUDA / HIP / MUSA | only for pointer-table nodes (expert residency) | **no** until 2026-11-21, **yes** since the tile_spec port (marker `ggml_backend_mul_mat_id_dup_ids`) | -1: `mmvq.cu:796`, `:1321` return early only `if (use_expert_table)`; `ggml-cuda.cu:3470`, `:3490` clear dst only for table nodes; upstream `test-backend-ops.cpp:1236` `backend_lacks_skipped_ids`. Repeats: see below |
| Metal, SYCL, others | not checked | not checked | treated like CUDA |

- `skip` (-1): all backends take it, no MoE cache / residency. Saves the work of the dropped slots.
- `unique`: the id at rank k+i of the full descending sort that `build_moe_ffn` already computes (a second view of the argsort behind the top-k view), an expert that is not selected for the token. Any backend takes it, no id repeats, weight stays 0, so the output equals the other modes. The slot is still computed: no speedup. Needs n_expert >= 2k and a top-k view of an argsort (`llama-graph.cpp`, `ser_sorted`), else SER is off.
- `dup` (id of slot 0): only with the MoE cache or expert residency on CPU/Vulkan, where it costs no miss or upload.
- Off with one warning: any other backend with the MoE cache or expert residency. A spare expert there is not resident (a miss and an upload per dropped slot, which defeats the point), -1 breaks the slot map (`get_rows(slot_map, ids)`, `llama-moe-offload.cpp:44`) and the residency remap (`:129`), and a repeated id breaks the CUDA ids helper.

CUDA/HIP duplicate-id limitation. `mm_ids_helper` (`ggml-cuda/mmid.cu`, used by MMQ and MMF for batches above `MMVQ_MAX_BATCH_SIZE`, so 9 tokens and up) keeps one `(token, slot)` record per token and expert (`iex_used`, `mmid.cu:49-59` and `:77-94`), but `nex_prev` counts every slot of the token (`:52`, `:78`). By reading the code (not stepped through a debugger), a token that lists an expert twice therefore leaves a hole in the compact rows (never written, or written by two lanes to the same `store[]` entry), the expert bounds disagree with the rows, the second slot's output is wrong and the stale row indices can read out of bounds. A4000 result (`IK-GPU-GATE-A4000.md`): `test_mul_mat_id_table` with `dup=1`, n=64 gives an error of about 0.33 for q4_0, q6_0, iq4_ks and, on the iqk types, `illegal memory access` (Xid 31). It is the MMQ ids path, not the iqk types or the pointer table. Upstream already keeps `test_mul_mat_id_dup` off for this (`[TAG_MUL_MAT_ID_DUPLICATE_ID]`, `test-backend-ops.cpp:14267`); the `test_mul_mat_id_table` `dup=true` cases (`:14292`) are not supported by the CUDA/HIP MMQ path either. The first version of the slot-0 mode ran into exactly this: it was only exercised on CPU and Vulkan. `test-ser` now asserts that the unique mode never repeats an id in a token and that the dup mode does (an emulation of a backend that keeps one slot per expert), and checks the mode per backend set (CUDA-like backends never get `dup`).

Update 2026-11-21: the linear MoE tiles of upstream #31047 (ported in 750c8585b) replace `mm_ids_helper`'s per-expert bounds,
and with them the hole above: `test_mul_mat_id` / `test_mul_mat_id_table` with `dup=1` pass on the A4000 (61 cases, whole
op, no filter). CUDA now gets `dup` in auto mode, also with the MoE cache and expert residency (numbers in
`UPSTREAM-SYNC-20261120.md`, "`-ser` on CUDA after the port"); that also settles "fewer misses" below for the cache: 11% less
uploaded at `-ser 4,0.2`.

Interaction with residency. `skip` and `unique` are never used with an offload. With `dup` (CPU/Vulkan) a dropped expert is not in the id list, so it cannot cause a residency miss or an upload; the duplicate of slot 0 is already selected. Not run: both offload paths need a GPU (`--moe-cache-mib`, `--expert-ram-mib`), so "fewer misses" stays UNVERIFIED, and so does the warning path on CUDA with an offload. Found on the way: the copy-experts callback (`llama-context.cpp:4272`) asserted `id >= 0`, so -1 ids aborted any hybrid CPU/GPU run; it now skips -1.

KLD of the three modes on CPU (4x512, `4,0.2`, base PPL 6.0473): skip 0.0230 +- 0.0022 (top-1 95.00%), unique 0.0212 +- 0.0020 (94.80%), dup 0.0232 +- 0.0027 (94.80%). Equal within the error; not bit-identical, because each mode groups the rows of an expert differently and the drop test is a hard threshold.

Draft models. A draft context (separate draft model, MTP, ngram) does not inherit `-ser`: `common_speculative_reset_draft_offload_defaults` (`common/speculative.cpp`) clears it, checked by `test-speculative-draft-params`.

Gaps and follow-ups.
- CUDA/HIP: `unique` is correct but computes the dropped slots, so there is no speedup, only the KLD cost, and `-ser` is off with the MoE cache / expert residency there. A speedup needs `-1` on the plain (non-table) MUL_MAT_ID paths: `mm_ids_helper` already skips negative ids (`mmid.cu:52`, `:78`), the kernels need the dst rows of skipped slots cleared (as `ggml_cuda_mul_mat_id` does for table nodes) and the sorted-id builder in `ggml-cuda.cu` needs to accept -1. ik does it in its argsort kernel (`ik argsort.cu:83`). Not done and not tested here: no GPU. `unique` also adds a second consumer to the argsort, which may stop a backend from fusing argsort + top-k view; unchecked.
- The SER graph is about a dozen small ops per MoE layer and breaks the fused router path on Vulkan. A fused op (ik's `argsort_thresh`) would remove both.
- `test-backend-ops -o MUL_MAT_ID` on Vulkan0 was started and killed by the no-GPU rule: no result. On a CPU-only build the harness skips the CPU backend (it is the reference). `test-ser` (28 cases: ids -1, repeated and spare against a C++ reference, plus the mode choice) and `test-mul-mat-id-table` (118 cases) pass on CPU.
- Not supported (SER stays off): LLAMA4, GROVEMOE, and callers that pass their own `selected_experts`.

### B7 measurements: trellis types vs neighbours (Qwen3-1.7B BF16, CPU)

Setup: `llama-quantize --imatrix <48 chunks wiki.train> --pure <type>` (every tensor, token embedding included, in the
one type), KLD against the BF16 logits over 24 x 512 wiki.test tokens (`llama-perplexity --kl-divergence`, CPU, 8 threads).
BF16 PPL 15.82. bpw is the whole file (quantize log). The standard error of the mean KLD is 1-3% of the value (at most 0.036),
that of the top-1 rate 0.3-0.65 points.

| type | bpw | mean KLD | PPL(Q) | PPL ratio | top-1 same |
|---|---|---|---|---|---|
| IQ1_S (embd IQ1_M) ¹ | 1.60 | 6.964 | 6986 | 441.7 | 7.4% |
| IQ1_M | 1.75 | 5.447 | 1740 | 110.0 | 17.3% |
| **IQ1_KT** | 1.77 | **3.392** | 235.5 | 14.89 | 28.2% |
| IQ2_XXS (embd IQ2_KS) ¹ | 2.09 | 2.932 | 140.9 | 8.91 | 32.3% |
| **IQ2_KT** | 2.14 | **1.370** | 38.57 | 2.44 | 51.8% |
| IQ2_KS | 2.20 | 1.954 | 59.49 | 3.76 | 40.7% |
| IQ2_XS (embd IQ2_KS) ¹ | 2.29 | 1.971 | 60.41 | 3.82 | 43.9% |
| IQ3_XXS | 3.06 | 0.498 | 20.98 | 1.33 | 69.7% |
| **IQ3_KT** | 3.14 | **0.316** | 18.76 | 1.19 | 75.1% |
| IQ3_KS | 3.20 | 0.323 | 18.82 | 1.19 | 75.6% |
| **IQ4_KT** | 4.02 | **0.1006** | 16.81 | 1.063 | 86.2% |
| IQ4_KS | 4.27 | 0.0791 | 16.62 | 1.051 | 88.4% |

¹ IQ1_S, IQ2_XXS and IQ2_XS abort under `--pure` because the tied token embedding has no imatrix entry (existing behaviour of
those types); the embedding got the named non-imatrix type instead, so their bpw is not strictly "pure".

Reading it: at 1.75-2.2 bpw the trellis types are far better than the i-quants (IQ1_KT KLD 3.39 vs IQ1_M 5.45 at +0.02 bpw;
IQ2_KT 1.37 vs IQ2_KS 1.95 and IQ2_XS 1.97 at 0.06-0.15 bpw less). IQ3_KT matches IQ3_KS within error at 0.06 bpw less.
IQ4_KT is 0.25 bpw smaller than IQ4_KS but its KLD is 27% higher, so it is not an obvious win over IQ4_KS in this test.
One small model, one imatrix, one seed: absolute KLD at 2 bpw is large because every tensor (embedding and output
included) is 2-bit; treat the ranking, not the absolute values, as the result.

Engine parity against the ik build (same imatrix, same `--pure`, ik `llama-perplexity` on its own file, 24 x 512 chunks):

| type | ours PPL | ik PPL | quantized file vs ik |
|---|---|---|---|
| IQ1_KT | 235.50 +/- 12.6 | 240.37 +/- 12.6 | byte-identical (310/310 tensors) |
| IQ2_KT | 38.566 +/- 1.71 | 38.571 +/- 1.72 | byte-identical |
| IQ3_KT | 18.763 +/- 0.86 | 18.838 +/- 0.86 | byte-identical |
| IQ4_KT | 16.811 +/- 0.77 | 16.832 +/- 0.77 | byte-identical |

The quantizer output is bit-for-bit ik's. The residual PPL gap (0.1-2%, far below the +/- 5% statistical error, ik
slightly higher every time) comes from the CPU matmul: ik's AVX2 path quantizes activations to its own Q8_2_X4 format, ours
uses Q8_K. Not isolated by experiment; what was checked is that our AVX2 trellis kernels equal a scalar dequantize + dot
on the same Q8_K activations to 1.5e-8 relative for n = 1, 2, 3, 8, 16, 33 columns (all four types).
Quantizing is slow for the same reason as in ik (codebook search): 254 / 445 / 1250 / 821 s for IQ1/2/3/4_KT with 8 threads
on a box at load 20-80 (ik: 251 / 424 / 1275 / 797 s), against 20-60 s for IQ3_KS/IQ4_KS.

CUDA was not run (compile-only by instruction): nvcc 12.4 for sm_86 builds iqk-convert, iqk-mmvq, the four MMQ
instances, mmq.cu and ggml-cuda.cu; the three files a HIP build compiles pass a gfx1100 syntax compile. The device
code (MMQ tile loaders, MMVQ vec_dots, dequantize kernels) was also run on the host with dp4a/vsub4/vcmpne4 shims and
agrees with the CPU dequantize (loader and dequantize exactly, vec_dot to 3e-8 relative).

## C. Benchmarks needed before deciding

| # | question | why |
|---|---|---|
| C1 | `-sm layer` vs `-sm tensor` (NCCL / internal / P2P, `-ts 24,24,16`) on the multi-GPU host | decides B3; `llama-moe-cache.cpp:280` throws under TENSOR, so hybrid TP also needs a residency fallback |
| C2 | `-muge` runtime up/gate merge | ik #2822: +6–7% PP on 2×3090, but measured against ik's own fmoe; residency keys on separate gate/up tensors |
| C3 | B4 vs upstream CPU_REPACK on the 16-core AVX2 desktop CPU | all ik numbers are ik-vs-ik on Zen4 |

## D. Keep ours / skip (ours equal or better, or not our hardware)

| ik feature | decision | evidence |
|---|---|---|
| split mode graph (re-port) | KEEP upstream `-sm tensor` | ik's whitelist lacks DEEPSEEK4/41 (0 hits in ik `src/llama.cpp`), has no Kimi K3, and refuses Prism/Bonsai; ik disables graph scheduling with `-ot` (#1060); re-port would touch every `build_*` |
| `-fmoe`, fused up·act(gate) MMVQ | KEEP ours | MMQ up/gate/GLU fusion + `GGML_CUDA_Q8CACHE` (`ggml-cuda.cu:3036-3075`, 6037-6049) |
| `-khad/-vhad`, q8_KV, per-layer KV types | KEEP TurboQuant | WHT turbo2-6 + layer-adaptive; #1527: V-Hadamard "very modest"; #208: Q8_KV CPU-only |
| `-mla`, FlashMLA-3, `-amb` | KEEP upstream MLA FA | `fattn.cu:2913-2966` 576/512 MMA |
| MTP / spec autotune / DFlash | KEEP ours (superset) | `common/speculative.cpp:1865`, GDN replay |
| `-ooae`, prefetch/defer experts | KEEP residency | `llama-expert-prefetch.cpp`, moe-cache; ik #698 "only useful for GPT-OSS" |
| `-rtr` + stored `_R4/_R8` types | SKIP | CPU-only layouts; breaks mmap + moe-cache raw uploads; IQ4_KS_R16 has no CUDA kernel (#2521) |
| `GGML_OP_FMA` sigmoid fusions (#2823) | SKIP | +1–2% on one ik-only model; `GGML_CUDA_FUSE_CHAIN` covers most of it |
| AVX-512/VNNI paths | SKIP | Zen3 has neither |
| Gyro/Agention trellis types | SKIP (guard only, A2) | no quantizer, no PPL/KLD data, license UNVERIFIED |
| W4A4 NVFP4 MMQ on Blackwell (ik #2868) | SKIP | needs sm_120 FP4 tensor cores; fleet is sm_86 and RDNA4; depends on the NVFP4_KS type (A8) |

## E. Server / speculative wave (ik 35e0be560..308fb08df)

Eight server, speculative and checkpoint commits triaged on `feat/ik-w2-server`: two ported (#2828 EOG text
with `--special`, #2838 draft offload reset in `llama-speculative`), one already fixed by design with a regression
test (#2827, including our B9 spill restore), five not applicable or skipped (#2772, #2853, #2867, #2841, #2824).
Per-item evidence and the run log: `docs/quasar/IK-TRIAGE-W2-SERVER.md`.

## E2. MoE cache / kernel wave (ik 35e0be560..308fb08df)

MoE cache policy (#2861), the fused up/gate work buffer (#2871), the iqk top-k and FA fixes, threading (#2829), MoE MMQ launch
(#2831) and the DeepSeek-V4/4.1 fixes are triaged in [IK-TRIAGE-W2-MOE.md](IK-TRIAGE-W2-MOE.md): ClassLRU ported as an opt-in with
a trace-simulation table, MoE MMQ launch ported as a default-off knob (compile-only), the rest not applicable to our tree with the
evidence.

Wave 3 (ik 308fb08df..06a141f3b): see IK-TRIAGE-W3.md.
