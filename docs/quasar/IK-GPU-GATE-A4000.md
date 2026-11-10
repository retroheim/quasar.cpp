# GPU gate for the ik_llama.cpp ports on the RTX A4000 (sm_86)

Date 2026-11-09, branch `feat/ik-ports-2026-11` at `cf22e7ec5` (all ports merged, nothing pushed). Card: NVIDIA RTX A4000, 16 GB,
PCI 05:00.0, driver 595.112.07, the only GPU the CUDA runtime sees (`CUDA_VISIBLE_DEVICES=0`). Build: nvcc 12.4, Release,
`CMAKE_CUDA_ARCHITECTURES=86`, `build-cuda-int`. No source file was edited. The AMD card was never touched. Machine: shared,
load average 23-60 from other jobs the whole time, so every timing below is interleaved A/B with the spread shown.

**Gate status: G1-G5 all ran. The `-ser` part of G4 was skipped on purpose (see Findings, F1).** The summary table is first, the
evidence tables follow in gate order, the findings (including what is wrong in the tree) come before the verdicts.

## Summary

| gate | result |
|---|---|
| G1a B6 fused up/gate (`MUL_MAT_VEC_FUSION`, 12 iqk types) | **84/84** with `GGML_CUDA_IQK_MMQ_FUSION=1` (the 12 MMQ-sized cases fire); 72/84 without it (exactly the 12 MMQ cases, "did not fire", as designed); 84/84 with `GGML_CUDA_DISABLE_FUSION=1`; unfused `MUL_MAT` 209/209, `MUL_MAT_ID` 119/119 (`dup=1` cases excluded, F1) |
| G1b B1 requant | `MUL_MAT` 386/386 and `MUL_MAT_ID` 150/150, both with `GGML_CUDA_MMQ_REQUANT=0` and `=1` |
| G1c KT types | `MUL_MAT` 68/68, `MUL_MAT_ID` 28/28, `GET_ROWS` 32/32 (and 68/68 with requant on) |
| G1d `GGML_CUDA_MMQ_ID_BLOCKS` | whole-op `MUL_MAT_ID` (dup excluded) **1421/1421** with `=0` and with `=1`, the 6 new cases present and passing in both |
| G2 KLD on the GPU | fused vs unfused and MMQ-fusion on/off: bit-identical KLD; requant: within the bar for 5 of 7 types, IQ2_XS / IQ2_S marginally above the 2.5x noise-floor bar (F4); GPU KLD is 6-10% below the CPU number for the same file (F5) |
| G3 speed | table below. Highlights: fused mat-vec tg128 +8.5% (IQ4_KS), +4.8% (IQ3_K); requant pp512 +2..+14%; MMQ fusion pp512 +3..+8% |
| G4 MoE | `GGML_CUDA_MMQ_ID_BLOCKS` +3.0% pp512, +2.5% pp2048, flat elsewhere, KLD identical; ClassLRU: identical text, +0..+2.9 points hit rate, speed inconclusive; `-ser` skipped |
| G5 CUDA graphs + TurboQuant KV | graphs **are captured and reused** with `-ctk q8_0 -ctv turbo3` (1 warmup, 22 reuses in 23 decode steps, 0 "disabling" lines); output text identical and KLD at the float floor vs `GGML_CUDA_DISABLE_GRAPHS=1`; tg128 217.8 vs 176.2 t/s |

Per-knob verdicts (rules from the brief) are in the last section.

## Hardware and safety log

* Two `NVRM: Xid 31` lines at 20:56:19 and 20:56:47 (`test-backend-op`, pids 2297008 and 2305701, `FAULT_PDE ACCESS_TYPE_VIRT_READ`).
  Both came from my own `test-backend-ops` process faulting (an out-of-bounds device read, `CUDA error: illegal memory access`
  then `ggml_abort`), the first run was stopped there and reported. Root cause is F1. No other Xid, hang, reset or reboot happened
  during the whole session (journal checked after every batch). The card was idle (210 MHz, 14-47 MiB) afterwards each time.
* Not Xid, but in the kernel journal: `NVRM: GPU0 ... Out of memory [NV_ERR_NO_MEMORY] ... _kgmmuClientShadowFaultBufferPagesAllocate: Allocation
  failed with big page size, retrying with default page size` at 22:16:24-25 (plus one `nvAssertOkFailedNoLog ... pRmApi->Alloc ... isSystemMemory`
  assertion) and at 22:18:03. That is the driver failing a host (system) memory allocation while a CUDA process started, at the time of the
  pruned-MoE benchmark with 6 GB of free RAM and 15 GB of mapped model; it fell back and retried. No command of mine failed
  (every llama-bench call of that batch returned all samples), and I cannot rule out that the process was another job's. No reset, no Xid.
* Conditions: 33-73 C (peak during the kernel perf loop), 90-135 W peak (TDP 140), SM clock 1515-1905 MHz, memory 405-7001 MHz.
  One batch (the IQ4_KS speed A/B) used 8 s between runs instead of 20 s; the rest used 15-20 s.
* `test-backend-ops` runs 1-150 s, `llama-bench` calls 10-30 s, `llama-perplexity` 5-17 s. Longest single GPU job: the
  whole-op `MUL_MAT_ID` run (125 s and 153 s).

## Findings

**F1. Duplicate expert ids in a token's top-k break MUL_MAT_ID on the CUDA MMQ path (not our ports).** Found by the Xid 31
above: `test_mul_mat_id_table(..., dup=true)` for Q6_0, `n=64`, aborts with an illegal read; the first `dup=1` cases (`n=1`, `n=8`,
mat-vec path) pass. Root cause (coordinator, reproduced): `ggml/src/ggml-cuda/mmid.cu` `mm_ids_helper` stores at most one
(token, slot) per (token, expert), so a token whose top-k repeats an expert gives inconsistent expert bounds, wrong output
(ERR 0.33-0.35 on q4_0, q6_0 and iq4_ks alike with `-p "type_a=q4_0,type_b=f32,n_mats=16,n_used=4,b=0,m=128,n=64,k=256,table=1,dup=1"`)
and sometimes an illegal read. It only triggers on the MMQ path (n > 8). A base-commit build to confirm "pre-existing" is
pending on the coordinator's side. Consequences for this gate: every whole-op `MUL_MAT_ID` run uses `-p '^(?!.*dup=1)'` (negative
lookahead; 119 iqk cases ran, 21 dup cases excluded, none of the logs contains `dup=1`), and the `-ser` part of G4 is skipped
because SER generates exactly such duplicate ids (a fix is being made; re-run requested afterwards).

**F2. `MUL_MAT_VEC_FUSION` full sweep on CUDA: 1204/1708 pass, 504 fail.** 502 are "fusion 'mul_mat_glu' did not fire" for
non-iqk types (f32, f16, q8_0, q4_0/1, q4_K, q6_K, mxfp4, nvfp4, pq2_0, ptq1_0, q1_0, q2_0, iq2_xxs, q2_K, q3_K, q5_K), the same
class as the ROCm sweep (~590 there); 12 of them are the iqk MMQ-sized cases that must not fire without
`GGML_CUDA_IQK_MMQ_FUSION=1`. **2 are numeric**: `type=ptq1_0,glu_op=6,m=1,n=32,k=256,use_id=0,n_mats=16,n_used=8,
batch_dims=[1,1]` with `with_bias=0` and `=1` (`[ADD] ERR = 0.32-0.37` and `0.53-0.59 > 0.005`, magnitude differs run to run),
reproduced in isolation, passes with `GGML_CUDA_DISABLE_FUSION=1`. PTQ1_0 is a fork type, not an ik port, and the failing
case is not an iqk case; it needs the base-commit comparison (pass counts above are for the merged tree only). Logs:
`g1_fullfusion_default.log`, `g1_ptq1_repro*.log` in the session scratchpad.

**F3. The fused iqk paths do fire in real graphs.** Fused vs unfused KLD is bit-identical (F-table in G2), so the evidence that
the fusion engages is the speed: tg128 (1 column, fused mat-vec) is +8.5% for IQ4_KS and +4.8% for IQ3_K against
`GGML_CUDA_IQK_FUSION=0`. At 8 columns (`-b 8 -ub 8`) the fused mat-vec is -2.1% for IQ4_KS and +3.4% for IQ3_K.

**F4. Requant KLD bar.** Direct requant-on vs requant-off KLD (same model, `-ub 512`) against the `-ub 256` noise floor: Q3_K
0.99x, IQ3_K 1.52x, IQ2_K 1.52x, IQ4_K 1.65x, IQ5_K 1.80x, **IQ2_S 2.75x, IQ2_XS 2.93x**. The run-book bar is ~2.5x (ik saw
0.95-2.43x). The change against BF16 is small for all seven (-0.5% .. +1.33%, bar 1.5%), so the two IQ2 types miss only the
noise-floor bar, by a modest margin, and their absolute KLD shift is 0.5%.

**F5. The GPU reports lower KLD than the CPU for the same file.** Same file, same `ref.kld`, 24 chunks: IQ4_KS CPU 0.0791 (the
number in the triage) vs GPU 0.0713 (-10%); IQ4_XS (an upstream type, control) CPU 0.0956 vs GPU 0.0899 (-6%); IQ4_KT GPU 0.0937 vs
CPU 0.1006 (-7%); IQ2_KT GPU 1.3607 vs CPU 1.370 (-0.7%). The CPU quantizes activations to Q8_K (256-wide blocks), the CUDA
paths to q8_1 (32-wide), which is the likely cause; the direction (GPU closer to BF16) and the upstream control say it is not a
port defect. Use GPU numbers only against GPU numbers.

**F6. Tooling notes.** `llama-completion` hides model-load and cache stats lines unless `-v` is given (the
`llama_moe_cache: ... hit rate` lines and `GGML_CUDA_GRAPH_DEBUG` output only appear with `-v`). The quantize ftype `IQ2_S` produces
IQ2_XS tensors (the file is identical to the `IQ2_XS` one except the header); a real IQ2_S-type model needs ftype `IQ2_M` (used below).
`--token-embedding-type q4_k` was needed for IQ2_XS / IQ2_M / IQ2_K because `token_embd` has no imatrix.

## G1 correctness (test-backend-ops, CUDA0)

| # | command (env) | passed |
|---|---|---|
| 1 | `-o MUL_MAT_VEC_FUSION -p "type=(q6_0\|iq[2-6]_k\|iq[2-5]_ks\|iq4_kss\|iq2_kl),"` with `GGML_CUDA_IQK_MMQ_FUSION=1` | **84/84** |
| 2 | same, `GGML_CUDA_IQK_MMQ_FUSION=0` | 72/84 (12 MMQ cases "did not fire", expected) |
| 3 | same, `GGML_CUDA_DISABLE_FUSION=1` | **84/84** |
| 4 | same, `GGML_CUDA_IQK_FUSION=0` | 0/84 by design (fired-guard) |
| 5 | `-o MUL_MAT -p "type_a=(q6_0\|iq[2-6]_k\|iq[2-5]_ks\|iq4_kss\|iq2_kl),"` (also with `GGML_CUDA_IQK_MMQ_FUSION=1`) | **209/209** (both) |
| 6 | `-o MUL_MAT_ID -p '^(?!.*dup=1)type_a=(q6_0\|...\|iq2_kl),'` (also with `GGML_CUDA_IQK_MMQ_FUSION=1`) | **119/119** (both); with the dup cases: abort, F1 |
| 7 | B1: `-o MUL_MAT -p "type_a=(q3_K\|iq2_xs\|iq2_s\|iq2_k\|iq3_k\|iq4_k\|iq5_k)"`, `GGML_CUDA_MMQ_REQUANT=0` / `=1` | **386/386** / **386/386** (cases with n = 64 and 512 take the requant loaders) |
| 8 | B1: `-o MUL_MAT_ID` same types, dup excluded, `=0` / `=1` | **150/150** / **150/150** |
| 9 | KT: `-o MUL_MAT -p "type_a=iq[1-4]_kt"` (also with `GGML_CUDA_MMQ_REQUANT=1`) | **68/68** (both) |
| 10 | KT: `-o MUL_MAT_ID -p '^(?!.*dup=1)type_a=iq[1-4]_kt'` | **28/28** |
| 11 | KT: `-o GET_ROWS -p "type=iq[1-4]_kt"` | **32/32** |
| 12 | `-o MUL_MAT_ID -p '^(?!.*dup=1)'` with `GGML_CUDA_MMQ_ID_BLOCKS=0` / `=1` (whole op, includes the 6 new `n_mats=128,n_used=8,b=0,m=768` cases) | **1421/1421** / **1421/1421** |
| 13 | `-o MUL_MAT_VEC_FUSION` (all types, default env) | 1204/1708, F2 |

Kernel speed, run-book step 2 (`test-backend-ops perf -o MUL_MAT -p "type_a=(...),type_b=f32,m=4096,n=512,"`, 4096x512x14336, us/run,
two runs per side, interleaved rq0, rq1, rq0, rq1):

| type | requant off | requant on | change |
|---|---|---|---|
| q3_K | 1818.2 / 1852.7 | 1767.6 / 1788.6 | -3.1% |
| iq2_xs | 1721.5 / 1751.2 | 1453.5 / 1473.8 | -15.7% |
| iq2_s | 1763.8 / 1810.8 | 1495.6 / 1508.2 | -16.0% |
| iq2_k | 1783.2 / 1763.4 | 1650.4 / 1648.1 | -7.0% |
| iq3_k | 1718.8 / 1760.9 | 1649.1 / 1645.2 | -5.3% |
| iq4_k | 1738.7 / 1752.4 | 1501.5 / 1512.1 | -13.7% |
| iq5_k | 2400.7 / 2448.5 | 2479.8 / 2388.7 | +0.4% (noise; ik's min_J for IQ5_K is 48) |

ik reported -7% (Q3_K) to -21% (IQ4_K) on an A2000; we see -3% to -16%, so the effect exists on the A4000 but is smaller for Q3_K.

## G2 KLD on the GPU (Qwen3-1.7B, `--pure` + imatrix, `-c 512 --chunks 24 -ngl 99 -fa 1`, `ref.kld`)

24 chunks (not 8) so the numbers compare with the CPU table; standard error of the mean KLD is 2-4%.

| model | bpw (file) | mean KLD (GPU) | PPL(Q) | top-1 same | known CPU |
|---|---|---|---|---|---|
| IQ4_KS | 4.27 | 0.0713 +- 0.0021 | 16.595 | 88.68% | 0.0791 (re-measured on this file: 0.0791 +- 0.0023, 16.624, 88.40%) |
| IQ4_XS (control) | 4.25 | 0.0899 +- 0.0029 | 16.580 | 87.37% | 0.096 (re-measured on this file: 0.0956 +- 0.0029) |
| IQ4_KT | 4.02 | 0.0937 +- 0.0026 | 16.812 | 86.29% | 0.1006 |
| IQ2_KT | 2.14 | 1.3607 +- 0.0191 | 38.41 | 52.14% | 1.370 |
| IQ4_K | 4.5 | 0.0547 +- 0.0017 | 16.555 | 89.94% | n/a |
| IQ3_K | 3.4 | 0.2290 +- 0.0058 | 18.820 | 78.71% | n/a |
| IQ2_KL | 2.7 | 0.7435 +- 0.0128 | 25.249 | 62.44% | n/a |
| IQ2_XS (token_embd q4_K) | 2.3 | 1.5115 +- 0.0204 | 41.567 | 51.60% | n/a |

Fused vs unfused (`GGML_CUDA_IQK_FUSION` 0 vs 1, `GGML_CUDA_IQK_MMQ_FUSION` 0 vs 1), mean KLD vs BF16:

| model | default (ub 512, MMQ) | `IQK_FUSION=0` | `IQK_MMQ_FUSION=1` | `-b 8 -ub 8` fusion 1 / 0 |
|---|---|---|---|---|
| IQ4_KS | 0.071288 | 0.071288 | 0.071288 | 0.071297 / 0.071297 |
| IQ3_K | 0.228988 | 0.228988 | 0.228988 | 0.228153 / 0.228153 |
| IQ2_KL | 0.743471 | 0.743471 | n/a | n/a |

Direct fused-vs-unfused (the unfused run is the base): IQ4_KS ub 512 fused: KLD 0.000000, max 6.3e-5; `IQ4_KS` MMQ fusion: same;
the unfused run against itself: same (the floor of the stored logits). `-b 8 -ub 8` (8 chunks): -0.000000, max 5.7e-5. So the paths
agree to the float floor, with identical PPL to 6 digits. Pass bar met for both the MMQ and the mat-vec fusion.

Requant (`GGML_CUDA_MMQ_REQUANT`), bars: direct KLD within ~2.5x of the `-ub 256` floor, KLD vs BF16 within 1.5%:

| type | KLD vs BF16 off | on | change | direct on-vs-off KLD | `-ub 256` floor | ratio |
|---|---|---|---|---|---|---|
| Q3_K | 0.391716 | 0.393822 | +0.54% | 0.002092 | 0.002111 | 0.99x |
| IQ2_K | 0.929914 | 0.932505 | +0.28% | 0.002836 | 0.001871 | 1.52x |
| IQ3_K | 0.228988 | 0.227858 | -0.49% | 0.003180 | 0.002093 | 1.52x |
| IQ4_K | 0.054688 | 0.055414 | **+1.33%** | 0.003069 | 0.001862 | 1.65x |
| IQ5_K | 0.016446 | 0.016447 | +0.00% | 0.003780 | 0.002105 | 1.80x |
| IQ2_M (real IQ2_S type) | 1.069526 | 1.074603 | +0.47% | 0.003497 | 0.001273 | **2.75x** |
| IQ2_XS | 1.511540 | 1.518849 | +0.48% | 0.003480 | 0.001188 | **2.93x** |

KT types are unaffected by the knob (IQ4_KT KLD identical to the last digit with it on). The off-vs-off self comparison is exactly 0.

## G3 speed (llama-bench `-ngl 99 -fa 1`, 3 outer interleaved rounds x `-r 3` = 9 samples per cell, mean +- sd, t/s)

pp512 and tg128 (`-p 512 -n 128`):

| model | variant | pp512 | vs base | tg128 | vs base |
|---|---|---|---|---|---|
| IQ4_KS | base | 8335 +- 160 | | 250.6 +- 1.8 | |
| | `IQK_MMQ_FUSION=1` | 8465 +- 265 | +1.6% | 243.5 +- 7.2 | -2.8% (noise, MMQ not used by tg) |
| | `IQK_FUSION=0` | 8166 +- 369 | -2.0% | 230.9 +- 7.6 | **-7.9%** |
| IQ3_K | base | 8259 +- 306 | | 233.6 +- 4.5 | |
| | `MMQ_REQUANT=1` | 8850 +- 258 | **+7.2%** | 233.6 +- 5.0 | 0.0% |
| | `IQK_MMQ_FUSION=1` | 8940 +- 211 | **+8.3%** | 235.8 +- 3.3 | +1.0% |
| | `IQK_FUSION=0` | 8292 +- 425 | +0.4% | 223.0 +- 5.1 | **-4.5%** |
| IQ4_K | base | 8385 +- 248 | | 249.8 +- 3.4 | |
| | `MMQ_REQUANT=1` | 8792 +- 443 | +4.9% | 246.0 +- 5.7 | -1.5% |
| | `IQK_MMQ_FUSION=1` | 8657 +- 457 | +3.2% | 240.6 +- 9.7 | -3.7% |
| | both | 9189 +- 444 | **+9.6%** | 244.1 +- 6.2 | -2.3% |
| IQ2_XS | base | 8432 +- 211 | | 266.8 +- 9.2 | |
| | `MMQ_REQUANT=1` | 9438 +- 288 | **+11.9%** | 267.8 +- 5.0 | +0.4% |
| IQ2_KL | base | 8939 +- 279 | | 197.4 +- 7.5 | |
| | `IQK_MMQ_FUSION=1` | 9392 +- 407 | +5.1% | 200.4 +- 5.3 | +1.5% |
| | `IQK_FUSION=0` | 8904 +- 310 | -0.4% | 197.0 +- 3.3 | -0.2% |
| IQ4_XS (neighbour of IQ4_KS) | base | 8398 +- 407 | | 248.8 +- 11.3 | |
| IQ2_XS (neighbour of the KT types) | base | 8432 +- 211 | | 266.8 +- 9.2 | |
| IQ4_KT | base | 7603 +- 316 | **-9% vs IQ4_KS** | 205.7 +- 13.2 | **-18% vs IQ4_KS** |
| IQ2_KT | base | 8040 +- 390 | -4.7% vs IQ2_XS | 276.1 +- 18.3 | +3.5% vs IQ2_XS |

pp512 only, requant on/off for the other requant types (`-p 512 -n 0 -r 3`, 3 rounds, 9 samples; Q3_K .. IQ2_M are the files of G2):

| type | base | `MMQ_REQUANT=1` | change (mean / median) |
|---|---|---|---|
| Q3_K | 8290 +- 127 | 8617 +- 209 | +3.9% / +4.7% |
| IQ2_K | 8591 +- 211 | 9317 +- 120 | **+8.5%** / +8.1% |
| IQ5_K | 6902 +- 215 | 7037 +- 237 | +2.0% / +3.2% (inside noise) |
| IQ2_M (real IQ2_S type) | 8275 +- 301 | 9465 +- 268 | **+14.4%** / +13.8% |

(with the 3 types of the table above: IQ2_XS +11.9%, IQ3_K +7.2%, IQ4_K +4.9%; tg128 is unchanged for every type, as expected.)

pp512 repeats for MMQ fusion (`-p 512 -n 0 -r 3`, 5 rounds, 15 samples): IQ4_KS base 8071 +- 452 vs fused 8431 +- 438 (**+4.5%**, median +4.6%);
IQ4_K base 8395 +- 279 vs fused 8944 +- 239 (**+6.5%**, median +6.1%). Together with the first batch the MMQ fusion is +3..+8% on all four
types measured (IQ4_KS +1.6% / +4.5%, IQ4_K +3.2% / +6.5%, IQ3_K +8.3% / +12.5% with requant, IQ2_KL +5.1%); no cell is negative.

IQ3_K "both knobs" repeat (`-p 512 -n 0`): base 7850 +- 572, requant + MMQ fusion 8831 +- 507 (**+12.5%**).

Small batch (`-p 128 -n 0 -b 8 -ub 8 -r 3`, 8-column fused mat-vec), `IQK_FUSION` 1 (default) vs 0:

| model | fusion 1 | fusion 0 | fusion 1 vs 0 |
|---|---|---|---|
| IQ4_KS | 1128.8 +- 4.8 | 1152.6 +- 8.1 | **-2.1%** (small spread, real) |
| IQ3_K | 992.5 +- 4.0 | 960.2 +- 8.3 | **+3.4%** |

Reading: noise is 2-5% per cell (box load 23-60), so only differences above ~4% (or the small-batch cells, sd < 1%) are claimed.
The requant gain is visible for every type measured; the KT types are slower than their i-quant neighbours (-9% pp, -18% tg at 4 bpw)
and level or slightly ahead at 2 bpw.

## G4 MoE (Qwen3-30B-A3B IQ4_XS, 15.25 GiB, 48 layers x 128 experts, top-8)

The model does not fit the 16 GB card. Two setups: (a) a 24-layer copy made with `llama-quantize --allow-requantize --prune-layers 24..47 ... COPY`
(7.8 GiB, 8.0 GB VRAM, fully resident, MMQ for every expert; output is garbage but valid for speed and equality), used for the
`GGML_CUDA_MMQ_ID_BLOCKS` tests; (b) the real file with experts on the CPU (`-ncmoe 14`: 11.8 GB VRAM peak; `-ot exps=CPU --moe-cache-mib N`:
5.4 GB peak at N = 4096) for the cache tests. The pruned copy was deleted afterwards.

`GGML_CUDA_MMQ_ID_BLOCKS` on the pruned model (`llama-bench -ngl 99 -fa 1 -b 2048 -ub 2048 -r 5`, interleaved 0/1/1/0..., 20 samples per cell):

| test | blocks=0 | blocks=1 | change |
|---|---|---|---|
| pp16 | 714.3 +- 30.6 | 722.1 +- 27.4 | +1.1% (noise) |
| pp64 | 1115.4 +- 47.0 | 1119.6 +- 38.7 | +0.4% (noise) |
| pp512 | 3649.8 +- 29.2 | 3760.4 +- 29.7 | **+3.0%** (sd 0.8%) |
| pp2048 | 5782.8 +- 96.5 | 5926.0 +- 60.2 | **+2.5%** (sd 1-1.7%) |
| tg32 (first run, 15 samples) | 237.7 +- 3.5 | 237.8 +- 5.4 | 0.0% |

A first, noisier run (15 samples, one bad round in the "off" arm) read +11.3% pp512 and +5.6% pp2048; it is superseded by the table above.
KLD on/off (4 chunks wiki.test, `-ub 512`, base written with blocks=0): mean KLD -0.000000, max 3.6e-5, top-1 100%, identical to the self comparison.
Real model with `-ncmoe 14` (pp512 / tg32, 9 samples): pp512 412.6 +- 68.0 vs 448.0 +- 58.2 and tg32 14.9 +- 14.5 vs 17.0 +- 13.4:
CPU-bound and swamped by noise (sd 13-98%), no conclusion. No `ncu`/`nsys`/`compute-sanitizer` on the box, so the 768-block grid was not
observed; the speed change and the identical output are the only evidence that the path was taken.

ClassLRU vs SLRU (`llama-completion -ngl 99 -ot exps=CPU --moe-cache-mib N --moe-cache-policy P -n 96 --temp 0 -t 8`, prompt "Write a short
story about a lighthouse keeper.", `-v` to get the stats lines, two rounds each, interleaved):

One sequence, `-n 96` (hit rate = `ubatch <= 8` line of the exit stats; the three cache sizes are 10%, 25% and 52% of the 15.4 GB of experts):

| cache | SLRU hit rate | ClassLRU hit rate | gain | tg t/s SLRU (rounds 1, 2) | tg t/s ClassLRU (rounds 1, 2) | text |
|---|---|---|---|---|---|---|
| 1536 MiB | 57.51% | 59.13% | **+1.6 pts** | 6.2, 6.4 | 8.0, 12.0 | identical |
| 4096 MiB | 86.57% | 86.97% | +0.4 pts | 19.2, 26.6 | 30.7, 26.2 | identical |
| 8192 MiB | 94.43% | 94.43% | 0.0 | 58.1, 63.3 | 47.4, 62.7 | identical |

The 12 generations (3 sizes x 2 policies x 2 rounds) are byte-identical, and the hit counts are identical between rounds (the policy is
deterministic). The tg numbers swing by 25-90% between rounds of the same setting (CPU experts on a box at load 30-50), so no speed
conclusion is possible from them.

Parallel sequences (`llama-batched-bench -npp 64 -ntg 32 -npl 1,2,4 -c 1024 -t 8 -fa on`, 4096 MiB cache, two rounds each): whole-run hit rate
SLRU 80.21% vs ClassLRU 83.06% (**+2.9 pts**; device hits 77.67% vs 80.43%); S_TG t/s at 1 / 2 / 4 sequences: SLRU 27.1 / 22.4 / 25.9 and
24.5 / 28.7 / 30.2; ClassLRU 25.1 / 29.3 / 41.8 and 23.2 / 22.4 / 29.3 (ranges overlap; no gain or loss can be claimed). The simulation in
`IK-TRIAGE-W2-MOE.md` predicted +33..39 points with 2-4 sequences; the measured gain at 25% is far smaller, but the run is short (96 or 32 generated
tokens) and cold-start dominated.

`-ser`: **skipped** (F1).

## G5 CUDA graphs with TurboQuant KV (IQ4_KS Qwen3-1.7B, `-ctk q8_0 -ctv turbo3`)

* `GGML_CUDA_GRAPH_DEBUG=1 llama-completion ... -n 24 -v`: `CUDA graph warmup complete` x1, `CUDA Graph id N reused` x22 (23 decode tokens),
  `disabling CUDA graphs` x0, `update failed` x0. USE_GRAPHS = 1 in `system_info`. So the Hadamard (`attn_inp_k_rot`) rotation matmuls
  do not disable capture, as the code reading in `IK-TRIAGE-W2-SERVER.md` item 8 predicted.
* Output with graphs vs `GGML_CUDA_DISABLE_GRAPHS=1`, `-n 48 --temp 0`: identical text. Logits (`llama-perplexity -b 1 -ub 1 -ctk q8_0 -ctv turbo3`,
  3 chunks, graphs-off run as the base): KLD 0.000001, max 5.2e-5, top-1 100%, same as the graphs-off self comparison.
* tg128 (`llama-bench -p 0 -n 128 -ctk q8_0 -ctv turbo3`, 9 samples): graphs 217.8 +- 6.2, graphs disabled 176.2 +- 22.1 (+23.6% with graphs).

## Knob verdicts

| knob | verdict | numbers behind it |
|---|---|---|
| `GGML_CUDA_IQK_MMQ_FUSION` | **FLIP DEFAULT ON** (NVIDIA Turing+, iqk types) | correctness 84/84 (12 types, MMQ-sized case fires), unfused ops unchanged (209/209, 119/119); KLD bit-identical to unfused on IQ4_KS, IQ3_K, IQ2_KL (and `-b 8` path); pp512 +4.5% (IQ4_KS, 15 samples), +6.5% (IQ4_K), +8.3% / +12.5% (IQ3_K), +5.1% (IQ2_KL); no negative cell; tg unaffected. Evidence is for Qwen3-1.7B shapes (FFN 2048x6144) on one card; the gain per cell is 1-2 sd, the sign is positive in all 7 measured cells |
| `GGML_CUDA_MMQ_REQUANT` | **KEEP OPT-IN** | correctness 386/386 + 150/150; pp512 +2.0% (IQ5_K, noise) .. +14.4% (IQ2_M), kernel -3% .. -16%; KLD vs BF16 -0.5% .. +1.33% (bar 1.5%); but the direct requant-vs-off KLD is 2.75x (IQ2_S) and 2.93x (IQ2_XS) of the `-ub 256` floor, above the ~2.5x bar, and the run-book says to flip only when all seven types pass. Fix that needs no code: set `ggml_cuda_mmq_requant_min_J` to 0 for IQ2_XS and IQ2_S; the other five types (Q3_K 0.99x, IQ2_K 1.52x, IQ3_K 1.52x, IQ4_K 1.65x, IQ5_K 1.80x) are inside the bar and gain +2..+9% (IQ4_K is the closest to the 1.5% BF16 bar at +1.33%), after which a default-on is supported by these numbers |
| `GGML_CUDA_MMQ_ID_BLOCKS` | **FLIP DEFAULT ON** (NVIDIA) | whole-op `MUL_MAT_ID` 1421/1421 with and without; KLD identical (max 3.6e-5, the floor); pruned Qwen3-30B-A3B, fully resident: pp512 +3.0% (20 samples, sd 0.8%), pp2048 +2.5%, pp16 +1.1% and pp64 +0.4% (noise), tg32 0.0%; no shape slower. The gain is below ik's +4..12% and one model shape on one card was measured (128 experts, 768x2048), the 3090 is untested; the path was inferred from speed, not seen in a profiler |
| `--moe-cache-policy classlru` | **KEEP OPT-IN** | identical text in 12/12 runs; hit rate +1.6 pts (10% cache), +0.4 (25%), 0.0 (52%), +2.9 pts with 1/2/4 sequences at 25%; tg swings 25-90% round to round so no speed claim; the gain is real but small and the speed benefit is unproven |
| (not asked) `GGML_CUDA_IQK_FUSION` mat-vec fusion, already on | **keep on** | tg128 +8.5% (IQ4_KS), +4.8% (IQ3_K); at 8 columns IQ4_KS is -2.1% and IQ3_K +3.4% |

## Not run / limits

* `-ser` (F1). A base-commit comparison of the non-iqk `MUL_MAT_VEC_FUSION` count and of F1/F2 (needs a base build).
* `ncu`/`nsys`/`compute-sanitizer` are not on the box: the MMQ-ID-blocks grid shape and the faulting kernel of F1 were not observed directly.
* One card, one dense model (Qwen3-1.7B) and one MoE shape; the 3090s were not visible to the CUDA runtime in this session.
* CPU KLD numbers for IQ2_KL, IQ3_K, IQ4_K were not re-measured; IQ1_KT and IQ3_KT were not made.
* The real-MoE partial-offload timings (cache and blocks) are dominated by CPU noise and carry no conclusion by themselves.

## Coordinator follow-up (same day, after the gate)

* **F1 is pre-existing.** Base `main` d046adb8d built for CUDA sm_86 (no ik port in it): `test-backend-ops -b CUDA0 -o MUL_MAT_ID -p
  "type_a=q4_0,type_b=f32,n_mats=16,n_used=4,b=0,m=128,n=64,k=256,table=1,dup=1"` gives `ERR = 0.354502058` FAIL, the same
  0.33-0.35 as the merged tree. Repeated expert ids on the CUDA MMQ path were never supported (`mm_ids_helper`).
* **F2 numeric case is pre-existing.** Same base build, `-o MUL_MAT_VEC_FUSION -p "type=ptq1_0"`:
  `type=ptq1_0,glu_op=6,m=1,n=32,k=256,...,with_gate=1` gives `[ADD] ERR = 0.413088356` FAIL, the same case class as the merged tree.
  PTQ1_0 is a fork type; not caused by the ik ports.
* **`-ser` on the A4000** (merged tree incl. `feat/ik-ser` 5d03dfe24; a 24-layer copy of Qwen3-30B-A3B IQ4_XS, `llama-quantize
  --allow-requantize --prune-layers 24,...,47`, fully resident; 6 x 512 tokens of wiki.test, so every MoE matmul is on the MMQ
  path; the copy produces garbage text, PPL ~8e5, so absolute KLD says nothing about quality, only GPU-vs-CPU agreement is read):

  | run (vs the same device's non-SER run) | mean KLD | same top-p |
  |---|---|---|
  | GPU `-ser 4,0.5` (auto) | 0.3167 | 57.58% |
  | GPU `-ser 4,0.5`, `LLAMA_SER_IDS=unique` | 0.3167 (identical to auto: auto = unique on CUDA) | 57.58% |
  | CPU unique | 0.3224 | 57.65% |
  | CPU auto (skip) | 0.3206 | 57.91% |

  No crash and no Xid; `dup` mode was deliberately not run on CUDA (F1). GPU `-ser` against the CPU `-ser unique` base is 0.0656,
  against 0.0128 for GPU vs CPU without `-ser`: on a garbage model near-tied router scores flip with float noise and SER amplifies
  that, so this number is not a pass/fail on its own; the same-device KLDs above agree to 2% and are the evidence.
* **Defaults flipped** (this commit): `GGML_CUDA_IQK_MMQ_FUSION` and `GGML_CUDA_MMQ_ID_BLOCKS` are on by default (`=0` opts out), per
  the verdicts above (both output-preserving: KLD identical). Re-checked on the rebuilt tree with no env set: `MUL_MAT_VEC_FUSION`
  iqk types 84/84, with `GGML_CUDA_IQK_MMQ_FUSION=0` 72/84 (the 12 MMQ-sized cases do not fire, as designed), whole-op `MUL_MAT_ID`
  (dup=1 excluded) 1421/1421.
  `GGML_CUDA_MMQ_REQUANT` stays opt-in (changes numerics; IQ2_S 2.75x and IQ2_XS 2.93x of the noise floor, bar 2.5x). Dropping those
  two types from `ggml_cuda_mmq_requant_min_J` would leave five types inside the bar; left for the maintainer to decide.
