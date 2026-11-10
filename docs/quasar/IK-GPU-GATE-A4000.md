# GPU gate for the ik_llama.cpp ports on the RTX A4000 (sm_86): STOPPED after Xid 31

Date 2026-11-09, branch `feat/ik-ports-2026-11` at `cf22e7ec5` (all ports merged, nothing pushed). Card: NVIDIA RTX A4000, 16 GB,
PCI 05:00.0, driver 595.112.07, the only GPU the CUDA runtime sees (`CUDA_VISIBLE_DEVICES=0`). Build: CUDA 12.4 nvcc, Release,
`CMAKE_CUDA_ARCHITECTURES=86`, targets `test-backend-ops llama-bench llama-perplexity llama-quantize llama-cli llama-server
llama-completion llama-batched-bench`. No source file was edited. The AMD card was never touched.

**Status: the gate run was halted on purpose.** The run-book rule for this session is "on an Xid error, a hang, a driver reset
or a reboot: stop all GPU work and report". Two `NVRM: Xid 31` lines appeared while running G1a (`MUL_MAT_ID` on the iqk types), so
G1b-G5 were NOT run. Everything below is what was measured before the stop. No speed, KLD, MoE or CUDA-graph number exists yet,
and none of the four knob verdicts can be a "FLIP DEFAULT ON".

## The anomaly

| item | value |
|---|---|
| trigger | `test-backend-ops -b CUDA0 -o MUL_MAT_ID -p "type_a=(q6_0\|iq[2-6]_k\|iq[2-5]_ks\|iq4_kss\|iq2_kl),"`, run twice (default env, and `GGML_CUDA_IQK_MMQ_FUSION=1`), same result both times |
| journal | `20:56:19 NVRM: Xid (PCI:0000:05:00): 31, pid=2297008, name=test-backend-op, channel 0x0000000c ... MMU Fault: ENGINE GRAPHICS GPC3 GPCCLIENT_T1_2 faulted @ 0x7c12_ac52f000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_READ`; `20:56:47` the same with pid 2305701, fault @ `0x79c0_4a954000` |
| process | `CUDA error: an illegal memory access was encountered` at `ggml-cuda.cu:121`, `ggml_abort`, exit 134. Raised from `ggml_backend_compare_graph_backend` (the harness's first sync after the case) |
| nature | Xid 31 is a GPU MMU fault caused by a kernel of the faulting process reading an unmapped address (an out-of-bounds device read). It is an application error, not a hardware or driver fault: the card was idle afterwards (210 MHz, 14 MiB used, 38-41 C, 6-14 W), no reset, no hang, no other Xid, no other process hit. The two faults are in the user's own test process only |
| last case that printed | `MUL_MAT_ID(type_a=q6_0,type_b=f32,n_mats=16,n_used=4,b=0,m=128,n=8,k=256,table=1,dup=1): OK` (the harness flushes per case). The next case in `tests/test-backend-ops.cpp:14293-14295` is `n=64, dup=1`, i.e. `test_mul_mat_id_table(Q6_0, F32, 16, 4, false, 128, 64, 256, dup=true)`: the per-expert pointer table (tiered expert residency) with repeated expert ids inside a token's top-k, 64 tokens, which `ggml_cuda_mul_mat_id` sends to the iqk MMQ branch (`ne2 > MMVQ_MAX_BATCH_SIZE`, `ggml-cuda.cu:3535`) |
| what passed first | 43 `OK` lines in that run: every non-table `MUL_MAT_ID` case of q6_0 / IQ2_K ... that the filter selects up to the table block, and the first 7 table cases of Q6_0 (n=1, 4, 32, 128; b=1 n=32; dup n=1 and n=8) |

What is NOT known (the GPU stop stops the bisection):
* whether this is specific to the iqk types or generic to the table + `dup` + MMQ path. My filter only selected the iqk
  types, so the earlier F16/Q4_0/Q8_0/Q4_K/Q6_K `dup` cases of the same generator were not executed;
* whether it predates the ports (the table cases for the iqk types come from `32643394c`, "cuda : MMQ for the ik_llama.cpp quant
  types") or comes from B6 (`baa13daec`, which touched the iqk loaders and the table path of the iqk mat-vec) or B1;
* which iqk type besides Q6_0 would fault (Q6_0 is first in the generator, the run died there).

Suggested next steps for whoever resumes (all need a go-ahead from the user because of the stop rule):
1. Run the single case in isolation, short: `test-backend-ops -b CUDA0 -o MUL_MAT_ID -p 'type_a=q6_0.*n=64.*dup=1'`, then the
   same for `type_a=q4_0` and `type_a=f16` to see if it is iqk-only. `compute-sanitizer --tool memcheck` on that one case gives
   the faulting kernel and line (the card is quiet for it; it is slow but the case is tiny).
2. Build the base commit `5a700694a` (or `32643394c`) in a separate worktree and run the same case, to separate "pre-existing"
   from "introduced by B6/B1/B7".
3. Until that is understood, keep the gate runs off `-o MUL_MAT_ID` with `table=1,dup=1`, or exclude it with a narrower `-p`.

## G1a results (the only part that ran)

All commands `timeout 300-600`, 10 s pause between runs, GPU 33-41 C before and after, 15-16 s each. Logs were kept in the
session scratchpad (not committed).

| # | command (env) | result | reading |
|---|---|---|---|
| 1 | `GGML_CUDA_IQK_MMQ_FUSION=1 test-backend-ops -b CUDA0 -o MUL_MAT_VEC_FUSION -p "type=(q6_0\|iq[2-6]_k\|iq[2-5]_ks\|iq4_kss\|iq2_kl),"` | **84/84 passed**, CUDA0 OK, exit 0 | all 12 types x 7 cases pass the numerics (max_nmse_err 5e-3) AND the `mul_mat_glu` fired-guard, including the 12 MMQ-sized cases (`m=150,n=40960,k=256`), so the fused iqk MMQ kernels ran on a GPU for the first time and fired on sm_86 |
| 2 | same, `GGML_CUDA_IQK_MMQ_FUSION=0` (mat-vec fusion only) | 72/84 passed, exit 1 | the 12 failures are exactly the 12 `m=150,n=40960` cases, all `FAIL [fusion 'mul_mat_glu' did not fire]` (no MMQ fusion, expected by design; no numeric failure) |
| 3 | same, `GGML_CUDA_DISABLE_FUSION=1` | **84/84 passed** | numerics-only: the unfused path equals the CPU reference for all 84 |
| 4 | same, `GGML_CUDA_IQK_FUSION=0` | 0/84 passed | by design (the fired-guard trips when nothing fuses; the run-book says to use `GGML_CUDA_DISABLE_FUSION=1` for numerics) |
| 5 | `-o MUL_MAT -p "type_a=(q6_0\|iq[2-6]_k\|iq[2-5]_ks\|iq4_kss\|iq2_kl),"` | **209/209 passed** | unfused regression, same as the ROCm number |
| 6 | same with `GGML_CUDA_IQK_MMQ_FUSION=1` | **209/209 passed** | the opt-in knob does not change the unfused op |
| 7 | `-o MUL_MAT_ID` same filter | **aborted**, Xid 31 | see above; ROCm run was 140/140 |
| 8 | same with `GGML_CUDA_IQK_MMQ_FUSION=1` | **aborted**, same place, Xid 31 | not related to the fused MMQ knob (it crashes with it off too) |

Not run: the non-iqk `MUL_MAT_VEC_FUSION` pass-count comparison against the base commit (needs a base build; skipped after the stop).

## Gates not run (and why)

All of G1b (B1 requant correctness), G1c (KT types: `MUL_MAT` / `MUL_MAT_ID` / `GET_ROWS`), G1d (`GGML_CUDA_MMQ_ID_BLOCKS`, whose
run-book needs the whole `MUL_MAT_ID` op and would hit the same abort), G2 (KLD on the GPU), G3 (speed A/B), G4 (MoE:
`GGML_CUDA_MMQ_ID_BLOCKS`, `--moe-cache-policy classlru`, `-ser`) and G5 (CUDA graphs with TurboQuant KV): not run, because of the
Xid stop rule. No quant file or other large temporary file was created on disk by this run (only the logs and the build).

## Per-knob verdict at this point

| knob | verdict | numbers |
|---|---|---|
| `GGML_CUDA_IQK_MMQ_FUSION` | **KEEP OPT-IN** (correctness part passes; speed and KLD unmeasured) | 84/84 fused cases pass with it on, 72/84 without it only because the 12 MMQ-sized cases correctly do not fire; unfused op unchanged (209/209). Needs G2/G3 before it can be flipped |
| `GGML_CUDA_MMQ_REQUANT` | **KEEP OPT-IN** (not run) | no number |
| `GGML_CUDA_MMQ_ID_BLOCKS` | **KEEP OPT-IN** (not run) | no number; the whole-op `MUL_MAT_ID` run-book step is blocked by the abort above |
| `--moe-cache-policy classlru` | **KEEP OPT-IN** (not run) | no number |

Open defect to look at before anything else: `MUL_MAT_ID` with a per-expert pointer table, duplicate ids in a token's top-k, 64
tokens, on an iqk type (Q6_0 first) makes a kernel read out of bounds on sm_86 (`illegal memory access`, Xid 31).
