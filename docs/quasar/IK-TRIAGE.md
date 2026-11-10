# ik_llama.cpp triage (2026-11-09)

Compared: ik_llama.cpp `main` @ 35e0be560 (PR #2823, 2026-11-02) vs quasar `merge/ik` HEAD 27ea36c65.
Evidence rule: every verdict cites an ik PR benchmark (PR #, hardware) or a code fact (`file:line`).
UNVERIFIED = not measured on our hardware yet. Each port lands with a KLD gate (see quasar design rule).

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
| A1b | IQ4_KSS without an imatrix | note only | `--pure`, no imatrix: KLD 2.98, PPL 288 (BF16 16.19). ik's own quantize + perplexity: PPL 312, so it is inherent to the type, not our port. IQ4_KS no-imatrix 0.36 and IQ4_XS 0.15 for comparison. Never ship IQ4_KSS without an imatrix | — |
| A2 | Agention/Gyro GGUF type-ID hazard | **DONE** `7b1d66378` | ik stores TQ2_T/TQK6/TQK7/TQP5-7 as 144-149 and remaps them when `agention.trellis.state_bits` is present (ik `ggml.c:32449-32480`); for us 144/145/146 = IQ4_KS/IQ2_KS/IQ4_KSS. Such files are now refused; test-gguf-ik-compat fails 3/3 with the guard disabled | S |
| A3 | Arch-name aliases (`cohere2_moe` …) | **SKIP until a real file shows up** | Tensor sets compatible (ik `cohere2_moe` ⊂ our `cohere2moe`), but every hparam key is prefixed with the arch name, so an alias needs a key-prefix remap plus a per-key hparam check; no ik-converted file to test with | M |
| A4 | llama ftype labels | SKIP | `general.file_type` is display-only; weight decoding uses tensor types | — |
| A5 | Engine parity check | info | Same IQ4_KSS file: ours PPL 17.12 vs ik 17.37 (imatrix); `GGML_CPU_IQK=0` gives an identical PPL (278.92) to the iqk AVX2 path | — |

## B. Performance ports (ranked: evidence × relevance / cost)

| # | item | verdict | evidence | cost | gate |
|---|---|---|---|---|---|
| B1 | CUDA MMQ: requant 16-blocks → Q8_0 in the tile loader | **PORTED, default off** `feat/ik-mmq-requant` ccc3f8404 (`GGML_CUDA_MMQ_REQUANT=1`); builds sm_86 + HIP unchanged; never run on a GPU (aurora unreachable); run-book docs/quasar/MMQ-REQUANT.md | sm_86 A2000, `mul_mat_q` time: Q3_K −7.3%, IQ2_XS −19.7%, IQ2_S −17.1%, IQ2_K −16.1%, IQ3_K −18.3%, IQ4_K −21.2%, IQ5_K −14.0%; KLD +0.0–1.4%; IQ4_K pp512 +9.5%. Our port 32643394c: "requant fast variants are not ported" | M | env knob + per-type KLD; NVIDIA only |
| B2 | CPU AVX2 tiles for Q3_K, IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M | **PORTED** `feat/ik-cpu-tiles` 06d3b0f11; Q2_K dropped (tile 45 vs vec_dot 95 GF/s at n=1) | Correct: test-backend-ops MUL_MAT/MUL_MAT_ID all pass, max rel err vs vec_dot ≤6.4e-6. Scope is n=2-7 only: upstream `GGML_CPU_TILED_MM` already takes n≥8 and n=1 stays vec_dot. Single pinned thread, n=4 GF/s vec_dot→tile: Q3_K 37→45, IQ2_XXS 19→39, IQ2_XS 26→44, IQ2_S 19→34, IQ3_XXS 12→29, IQ3_S 14→27, IQ1_S 21→37, IQ1_M 18→23; Qwen3-1.7B IQ2_XS pp4 at 1 thread 17.9/19.5 vs 11.3/10.0 t/s. **16-thread speed UNVERIFIED**: box loaded (load avg 27-80), interleaved runs varied up to 10x. The shared tile loop changed for the existing types too (outputs still match) | M | quiet-box `test-backend-ops perf` n=2..5, iqk on/off, before merging |
| B3 | 3-GPU PCIe ring all-reduce for `-sm tensor` | idea port: ik #1092/#1114 as a provider in `allreduce.cu` | ik #1092, 4×3090: +10–15% PP with NCCL+P2P, ~+40% without | M | bench first (C1) |
| B4 | CPU convert-on-the-fly R8 GEMM for prefill (batch ≥32/expert) | MERGE: keep our small-batch tiles, add ik converters | ik #534 (7950X): IQ4_XS pp512 178→363; #531: IQ2_XS 109→346. ik-vs-ik on Zen4; gain vs upstream CPU_REPACK on Zen3 UNVERIFIED | L | bench Q4_K vs CPU_REPACK first |
| B5 | Smart expert reduction (`-ser`) | MERGE idea, own impl | ik #239: TG +5–7% at Kmin=4,t=0.2. Fewer experts also means fewer residency misses (UNVERIFIED) | M | KLD (lossy by design) |
| B6 | Fused up/gate MMQ for iqk types | KEEP ours, extend it | `ggml-cuda.cu:3050` rejects iqk types from `ggml_cuda_should_fuse_mul_mat_q` | S–M | UNVERIFIED gain |
| B7 | IQ1_KT..IQ4_KT trellis types | **PORTED** `feat/ik-kt-types` a76f3ecc9 (core + CPU AVX2), 0fa56a2d6 (llama/gguf-py/tests), 1c2b5c434 (CUDA, compile-only), 2898bbfc6 (docs) | Same type ids as ik (153-155, 158), quantized files byte-identical to ik's (310/310 tensors, all four types). Measured table in "B7 measurements" below: IQ1_KT and IQ2_KT clearly beat the i-quants at equal bpw, IQ3_KT is level with IQ3_KS at 0.06 bpw less, IQ4_KT is worse than IQ4_KS (-0.25 bpw). CPU: AVX2 vec_dot/tiles, exact vs scalar dequant+dot (1.5e-8 rel, n=1..33). CUDA: nvcc sm_86 + HIP syntax compile, device code host-emulated, never run on a GPU. Not ported: ik tail rows (row % 256 != 0), AVX-512/NEON kernels, Vulkan/Metal (fall back to CPU) | L | KLD vs i-quant neighbours (PQ2_0 / TQ*_1S not measured) |
| B8 | Server: drop checkpoints before whole states; leave thinking tokens out of slot match | **PORTED** `feat/ik-server-cache` 088ad429b, 2dec13e8e; `--reasoning-tokens` default none. Manual run: 2nd turn f_keep 0.454 → 1.000, no 61 MiB re-cache; 12 unit tests pass | #2641; #1079. Ours: `server-task.cpp:1905` drops whole states only; `server-context.cpp:1817` plain similarity | S each | — |
| B9 | Context checkpoint spill to Optane | MERGE idea | #2446: ~70 ms disk restore; bit-exactness open (#2433) | S–M | bit-exact vs GDN replay |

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
| C1 | `-sm layer` vs `-sm tensor` (NCCL / internal / P2P, `-ts 24,24,16`) on aurora | decides B3; `llama-moe-cache.cpp:280` throws under TENSOR, so hybrid TP also needs a residency fallback |
| C2 | `-muge` runtime up/gate merge | ik #2822: +6–7% PP on 2×3090, but measured against ik's own fmoe; residency keys on separate gate/up tensors |
| C3 | B4 vs upstream CPU_REPACK on the 5950X | all ik numbers are ik-vs-ik on Zen4 |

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
