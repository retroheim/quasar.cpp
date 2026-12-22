# ik_llama.cpp triage, wave 2: MoE cache, CPU and kernel fixes (2026-11-09)

Compared: ik_llama.cpp `main` @ 308fb08df (2026-11-09) against the previous triage point 35e0be560 (`IK-TRIAGE.md`), and
quasar `feat/ik-ports-2026-11` @ e60830f1f. Branch `feat/ik-w2-moe`.
Evidence rule as in `IK-TRIAGE.md`: a verdict cites an ik PR number or a code fact (`file:line`). UNVERIFIED = not measured
on our hardware. This session ran with **no GPU use**: everything below was run on the CPU (`-ngl 0`) or only compiled
(nvcc sm_86), and what the GPU would have to confirm is listed per item.

## Verdicts

| # | ik commit | item | verdict | evidence |
|---|---|---|---|---|
| 1 | d24884751 #2861 | MoE cache policy, "ClassLRU" | **PORTED, opt-in** (`--moe-cache-policy classlru`, default `slru` = unchanged) `7f4f5fec6` | Trace simulation below: ClassLRU hits more than our SLRU on 7/7 traces at every cache size from 2% to 30% of the experts (+4.6 / +2.5 / +1.4 points at 10 / 20 / 30%), SLRU falls to 0% below the experts of one token (6.25% for Qwen3-30B-A3B), and with 2 or 4 parallel sequences the gap reaches +33..39 points. Speed on a GPU UNVERIFIED |
| 2 | 03227eb51 #2871 | fused up/gate work buffer sized by the wrong tensor | **NOT-APPLICABLE**; guard test added `94366d4e0` | The op does not exist here (0 hits for `FUSED_UP_GATE` under `ggml/` and `src/`). Our CPU up/gate are two `MUL_MAT_ID` nodes (or one with merged experts) and the conversion buffer is sized from `src1`, the activations (`ggml-cpu.c:3351-3369`, forward and its size assert `:2003-2019`). `test-cpu-workbuf`: 306 MUL_MAT / MUL_MAT_ID graphs over 17 weight types run in a buffer of exactly `work_size` ending at a PROT_NONE page and pass; shrinking it by 256 bytes crashes, so the test does see an under-sized plan |
| 3a | 469ee7a6b #2859 | indexed FA gather takes heads that share a row | **NOT-APPLICABLE** | The function is ik's `ggml/src/iqk/iqk_flash_attn.cpp`. We have no `ggml/src/iqk/`: our iqk code is quant kernels only (`ggml-iqk-quants.cpp`, `ggml-cpu/iqk-quants*.cpp`), and 0 hits for `iqk_flash_attn`, `iqk_indexer` or `ggml_indexer_topk` anywhere. Our DSA/indexer top-k is the generic `ggml_top_k` (`src/models/deepseek4.cpp:679`, `deepseek41.cpp:654,668`) |
| 3b | e894442cb #2857 | `iqk_bucket_topk` clamp and -inf not at the end | **NOT-APPLICABLE** | `iqk_bucket_topk` does not exist here (0 hits). It is the compaction + bucket count of ik's own `iqk_indexer_topk`; ours selects with `ggml_top_k`, which has no compaction step to desynchronise |
| 4 | 9c312c258 #2829 | small threading improvements | **NOT-APPLICABLE** (all three parts) | (a) "split leftover row units by tokens" and (b) "balance small matrices" change ik's static per-thread split in `iqk_mul_mat` / `iqk_moe_fused_up_gate` (convert-to-R8 GEMM path, our B4, not ported). Our `MUL_MAT` / `MUL_MAT_ID` take rows in chunks from an atomic counter (`ggml-cpu.c:1744-1797`, `:2134-2177`), the dynamic form of what (b) tries to approximate, and the iqk tiles (`:1497-1530`, `:1838-1860`) run inside those chunks. (c) `ggml_silu_inplace` on the conv output only pays when the backend fuses SSM_CONV + SILU; our CPU fuses only RMS_NORM + MUL (`ggml-cpu.c:3535-3567`) and `qwen35.cpp:530-534` builds the two ops separately. A CPU SSM_CONV+SILU fusion would be new work; speed UNVERIFIED (the box ran at load average 20-65 throughout, single-box timings are noise, so no timing was attempted) |
| 5 | 7cfc9ed1a #2831 | CUDA: one block per row tile and expert in MoE MMQ | **PORTED, default ON for NVIDIA since the A4000 gate** (`GGML_CUDA_MMQ_ID_BLOCKS=0` opts out; ported in `c899e6e12`). **Superseded 2026-11-21**: with upstream #31047's linear MoE tiles the default stream-k launch picks one block per tile on its own; the switch is removed (`UPSTREAM-SYNC-20261120.md`) | ik's change is in its own `mul_mat_q_id` (`mmq_id_common.cuh`); we have no such kernel, our MoE goes through `mul_mat_q` with `ids_dst` / `expert_bounds` (`mmq.cuh`). The idea ports to our stream-k kernel in ~25 lines (grid `nty*ntzw`, block-index swizzle for 4+ column tiles). ik PR: -2..+18% PP (typically +4..+12%) at 9..2048 tokens on GB10 and RTX 4070, none measured on Ampere. Builds for sm_86 (all `mmq.cuh` TUs); the work decomposition was checked on the host for 271 shapes. A4000 (sm_86) gate: 1421/1421 `MUL_MAT_ID`, KLD identical, pp512 +3.0% / pp2048 +2.5% on a 24-layer Qwen3-30B-A3B copy, small batches and tg flat (`IK-GPU-GATE-A4000.md`); 3090 and Ada/Blackwell not measured. Run-book below |
| 6a | 6e390bde1 #2843 | deepseek41: generate raw K rows instead of walking the KV ring | **NOT-APPLICABLE** | ik's `dsv4_build_raw_context` (`llama-dsv4.cpp`); 0 hits. Our DSV4/4.1 is the upstream implementation: `src/models/deepseek4.cpp`, `deepseek41.cpp`, `src/llama-kv-cache-dsv4.cpp`, ops `GGML_OP_DSV4_HC_COMB/PRE/POST` (`ggml.h:624-626`) |
| 6b | b37b64518 #2840 | deepseek41: reuse selected rows in the separate builder | **NOT-APPLICABLE** | ik's `ds4_attention_v41` in `build_deepseek4.cpp`; 0 hits |
| 6c | 9604bc9a2 #2819 | deepseek41: fuse candidate block/position selection | **NOT-APPLICABLE** | extends ik's fused `ggml_indexer_topk` op (+ `indexer_topk.cu`); 0 hits. We select with `ggml_top_k` (`deepseek41.cpp:654,668`) and a top-k mask op (`build_top_k_mask`, `deepseek4.cpp:685`) |
| 6d | cc616943c #2863 | clamp in `ggml_hc_pre` | **NOT-APPLICABLE** | The clamp (30.0) is used by ik's `build_xing4.cpp` only; the other callers pass 0 (no-op), DSV4 included. We have no `ggml_hc_pre` and no `xing4` arch (0 hits); our `ggml_dsv4_hc_comb` (`ggml.h:2826`) has no clamp parameter and no arch needs one |
| 6e | 719d709a6 #2848 | transposed comb in `ggml_hc_pre` | **NOT-APPLICABLE** | A layout switch for ik's xing4 graph (it dropped a `ggml_cont(ggml_permute())` there). Our `ggml_dsv4_hc_comb` defines its output as `[dst_hc, src_hc, n_tokens]` and `ggml_dsv4_hc_post` reads that layout (`ggml.h:2820-2865`); nothing to transpose |
| 7 | 2af2f5500 #2824 | CUDA graphs with Hadamard rotations | **SKIPPED** | covered by another agent (instructions) |

Not ported from #2861: `llama-moe-cache-share.h` / `test-moe-cache-shares` (the per-device budget split of the same ik file; the
test file is named after it, ClassLRU only borrowed the test binary). Our budget split is the upstream one.

## 1. MoE cache policy (#2861)

### What ClassLRU is

Not per-class shares of shared versus routed experts: "class" is a frequency bucket. Every (layer, expert) has a value
`crf` that a use raises (`crf = crf * 2^(-dt/128) + 1`, `dt` in tokens of that layer) and that survives eviction. A slot lives
in class `min(7, floor(log2(crf)))` of its expert, LRU order inside the class, and a miss evicts the first not-selected slot of
the class with the largest `age * 2^-class`. ik's default stays plain LRU; ClassLRU is the opt-in.

### What it is compared with

We have three eviction policies, only one of them is ClassLRU's counterpart:

| layer | file | policy | ClassLRU applies? |
|---|---|---|---|
| upstream MoE cache (`--moe-cache-mib`), device slots, demand fill in the copy callback | `src/llama-moe-cache.cpp` (SLRU; since 2026-11-21 a mode of upstream's ClassLRU lists in `src/llama-moe-cache-lru.h`) | recency only: probation + protected, a hit promotes | **yes, this is the port** |
| residency T0 (VRAM tier, pointer tables or slot remap) | `llama-expert-runtime.cpp:312-316,610-700` | per-expert `heat` decayed per batch (0.9) plus router weight, coldest resident replaced only if the candidate is hotter by `HEAT_MARGIN`, async promotion priced by the cost model | no: already frequency-aware, and not demand fill |
| residency T1 (RAM tier) | `llama-expert-cache.h` (`llama_expert_ram_cache`) | SLRU with a router-score window | no: byte budget, router weights, not slots |

T0 and T1 were not simulated: the traces carry no router weights and no timing, and T0's promotion is asynchronous. UNVERIFIED
that they do not have the same collapse (by construction they should not: the heat survives eviction).

### Method

`llama-moe-trace` (`examples/moe-trace`, CPU only, `-ngl 0 -t 3 -ub 1 -b 1`) on Qwen3-30B-A3B-Instruct-2507 IQ4_XS (48 layers,
128 experts, top-8, 6144 experts of about 2.7 MB) logged the selected experts of every layer for every token, one token per ubatch.
Seven recordings, prompt then greedy continuation:

| trace | text | tokens (ubatches) |
|---|---|---|
| A | wiki.test.raw bytes 200000-200900, +48 generated | 251 |
| B | wiki.train.raw 3000000-3000900, +48 | 290 |
| C | `src/llama-moe-cache.cpp` bytes 6000-6900 as of e60830f1f (C++), +48 | 272 |
| D | wiki.test.raw 700000-702300, +100 | 570 |
| E | wiki.train.raw 7000000-7002300, +100 | 573 |
| F | `ggml/src/ggml-cpu/ggml-cpu.c` 90000-92300 (C), +100 | 592 |
| G | "Explain in detail how TCP congestion control works ... Answer:" +400 generated | 428 |

`tests/test-moe-cache-policy.cpp --trace A.csv ...` replays them request by request in execution order (token by token, layers in
order, one pool of slots shared by all layers, as one device group of the cache) through the production `slru`, the production
`classlru`, plain LRU (ik's default, for reference) and Belady's farthest-next-use eviction (an upper bound, no policy can reach it).
Hit rate = experts found in the cache / distinct experts requested, per (ubatch, layer) request, as the cache counts hits, over the
whole trace including the cold start. `--seqs 2` / `--seqs 4` merge that many traces into one request stream, token *i* of every
sequence in the same ubatch (a server with parallel slots; the cache serves ubatches up to 16 tokens). Cache size is a fraction of
layers x experts; 6.25% = 384 slots is what one token touches in all layers.

### Results

Mean hit rate (%) over the 7 traces. "wins" = traces where ClassLRU is more than 0.05 points better than SLRU.

One sequence:

| cache | slots | LRU | SLRU (ours) | ClassLRU | ClassLRU - SLRU | min / max | wins | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2% | 123 | 0.0 | 0.0 | 15.1 | +15.1 | +12.7 / +17.5 | 7/7 | 28.7 |
| 5% | 307 | 0.0 | 0.0 | 36.0 | +36.0 | +31.7 / +40.5 | 7/7 | 55.6 |
| 8% | 492 | 44.6 | 19.7 | 50.2 | +30.5 | +17.2 / +42.4 | 7/7 | 67.4 |
| 10% | 614 | 50.2 | 51.9 | 56.5 | +4.6 | +2.3 / +7.1 | 7/7 | 72.5 |
| 15% | 922 | 63.4 | 64.6 | 67.9 | +3.2 | +2.4 / +5.7 | 7/7 | 81.1 |
| 20% | 1229 | 71.9 | 73.3 | 75.8 | +2.5 | +1.2 / +4.9 | 7/7 | 86.6 |
| 25% | 1536 | 78.8 | 80.0 | 82.1 | +2.1 | +1.1 / +3.8 | 7/7 | 90.3 |
| 30% | 1843 | 84.7 | 85.5 | 86.9 | +1.4 | +0.5 / +2.6 | 7/7 | 93.0 |
| 40% | 2458 | 92.4 | 92.6 | 93.0 | +0.5 | -0.4 / +1.5 | 5/7 | 95.8 |
| 50% | 3072 | 95.6 | 95.6 | 95.8 | +0.2 | +0.0 / +0.5 | 4/7 | 96.8 |

Two sequences per ubatch (7 pairs):

| cache | LRU | SLRU (ours) | ClassLRU | ClassLRU - SLRU | min / max | wins | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 0.0 | 0.0 | 20.9 | +20.9 | +19.9 / +21.8 | 7/7 | 38.5 |
| 10% | 0.2 | 3.2 | 39.3 | +36.1 | +32.3 / +37.9 | 7/7 | 61.1 |
| 15% | 48.4 | 20.4 | 53.4 | +33.0 | +18.5 / +42.5 | 7/7 | 72.4 |
| 20% | 58.9 | 59.9 | 63.9 | +4.0 | +3.5 / +4.9 | 7/7 | 79.5 |
| 25% | 66.7 | 67.8 | 71.5 | +3.7 | +3.3 / +4.5 | 7/7 | 84.5 |
| 30% | 73.5 | 74.3 | 77.6 | +3.3 | +3.0 / +3.9 | 7/7 | 88.2 |
| 40% | 83.7 | 84.5 | 86.7 | +2.2 | +1.5 / +3.2 | 7/7 | 93.2 |
| 50% | 91.2 | 91.5 | 92.7 | +1.1 | +0.5 / +2.4 | 7/7 | 96.0 |

Four sequences per ubatch (7 quadruples):

| cache | LRU | SLRU (ours) | ClassLRU | ClassLRU - SLRU | min / max | wins | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 0.0 | 0.0 | 10.8 | +10.8 | +9.6 / +12.4 | 7/7 | 20.7 |
| 10% | 0.0 | 0.8 | 15.3 | +14.4 | +12.3 / +16.6 | 7/7 | 43.0 |
| 15% | 0.0 | 2.2 | 35.7 | +33.5 | +31.2 / +36.1 | 7/7 | 59.4 |
| 20% | 1.2 | 6.9 | 46.2 | +39.2 | +34.1 / +41.4 | 7/7 | 69.3 |
| 25% | 54.8 | 22.1 | 56.2 | +34.0 | +32.6 / +35.1 | 7/7 | 76.4 |
| 30% | 55.9 | 61.1 | 65.8 | +4.7 | +3.3 / +6.3 | 7/7 | 81.8 |
| 40% | 72.8 | 74.1 | 78.0 | +3.9 | +3.6 / +4.3 | 7/7 | 89.0 |
| 50% | 83.4 | 84.0 | 86.8 | +2.8 | +2.3 / +3.3 | 7/7 | 93.5 |

Per trace, one sequence (SLRU / ClassLRU):

| trace | 10% | 20% | 30% |
|---|---:|---:|---:|
| A | 50.4 / 54.3 | 72.4 / 74.6 | 84.9 / 85.8 |
| B | 51.3 / 55.0 | 72.1 / 73.3 | 85.0 / 85.5 |
| C | 58.3 / 62.4 | 78.2 / 80.1 | 87.7 / 88.7 |
| D | 54.2 / 56.5 | 73.2 / 75.6 | 86.1 / 87.7 |
| E | 48.7 / 54.6 | 72.0 / 74.6 | 83.0 / 85.6 |
| F | 53.8 / 60.9 | 75.7 / 80.6 | 89.0 / 91.3 |
| G | 46.5 / 51.5 | 69.7 / 71.9 | 82.6 / 83.8 |

Half-life of the use count (one sequence, mean over the traces; the port uses 128): 32 / 128 / 512 tokens give 56.7 / 56.5 / 56.2
at 10%, 75.8 / 75.8 / 75.8 at 20%, 86.7 / 86.9 / 86.9 at 30%: insensitive, no tuning needed.

### Reading

- Where the cache is smaller than what one ubatch touches in all layers (about 6.25% for one token, 12.5% for two sequences, 25%
  for four) every recency policy collapses: the layers run in sequence, so the reuse distance of an expert is the fills of all
  other layers, longer than the cache. LRU and SLRU hit 0% (SLRU's protected half is never reached because nothing is hit
  while it sits in probation). ClassLRU keeps the frequently used experts and still hits 11-36% there. The 8% / 15% / 25% rows
  with SLRU far below LRU are the same effect at the edge (SLRU's probation half is smaller than the working set).
- Above that point there is no collapse, and ClassLRU still wins consistently: +4.6 / +3.2 / +2.5 / +1.4 points at 10 / 15 / 20 /
  30% (one sequence), +2 to +5 with 2 and 4 sequences, on every trace. At 40-50% almost everything fits and the policies meet.
- Relative to what a miss costs: at a 20% cache SLRU misses 26.7% of the 384 expert lookups per token, ClassLRU 24.2% (-9% misses).
  At about 2.7 MB per expert that is 273 MB versus 248 MB uploaded per token, 26 MB less, about 1 ms per token at 25 GB/s of
  PCIe 4.0 x16 (arithmetic, not a measurement; whether the uploads are on the critical path is the GPU question).
- The realistic operating points in this fork's measurements are `--moe-cache-mib 4096` and `8192` for a 16.4 GB model (25% and
  50%, `BENCH-MOE-AMD-HOST.md`): there the gain is +2 and +0.2 points for one sequence. The policy matters most for models much
  larger than the VRAM (cache below 15%) and for servers with parallel slots.
- Limits: one model (128 experts, top-8, 48 layers), traces of 250-600 tokens (cold start included in every number), one pool for
  all layers (multi-GPU splits the layers, so each pool is smaller), hit rate is not speed. The simulator is deterministic and takes
  a second per trace; rerun it on any other model's `llama-moe-trace` output.

### Decision and what stays open

Ported as an opt-in because the logic is clear (frequency survives the layer cycle) and the numbers agree on every trace. Default
stays `slru`: the change cannot alter an output (it only decides which slot number holds which expert; the bytes behind every id that
`MUL_MAT_ID` reads are the same, and each output row is computed from one expert independently of the others), but nothing has run on a GPU. Run-book for the GPU (PENDING):

1. Same output: `llama-completion -m MODEL -ngl 99 -ot exps=CPU --moe-cache-mib N --moe-cache-policy slru|classlru -n 64 --temp 0 -s 1`
   twice, the text must be identical. With `-b 16 -ub 16` (the cache serves ubatches up to `LLAMA_MOE_CACHE_MAX_BATCH`, 16)
   `llama-perplexity --chunks 4` must print the same PPL to every digit.
2. Hit rate: the exit log line `llama_moe_cache: ... hit rate` for N = 10%, 20%, 30% of the expert bytes, one sequence and
   `-np 2` / `-np 4` with `llama-server` or `llama-batched-bench`; expect the order of the tables above (ClassLRU higher).
3. Speed: tg128 of `llama-bench -p 0 -n 128` (and `llama-batched-bench -npp 64 -ntg 64 -npl 1,2,4`), interleaved A/B, quiet box,
   on the 3090s (CUDA) and the RX 9070 XT (Vulkan; the cache works on both). Only then consider making `classlru` the default.

Reproduce the tables: build `llama-moe-trace` and `test-moe-cache-policy`, record with
`MOE_TRACE_OUT=a.csv llama-moe-trace -m MODEL -f prompt.txt -n 48 -ngl 0 -t 3 -ub 1 -b 1` (one process per trace, 3 threads each
is faster than one 8-thread process on a loaded box), then
`test-moe-cache-policy --trace a.csv --trace b.csv ... --fracs 0.05,0.1,0.2,0.3 --seqs 1 --halflife 32,512`.
Without arguments the binary is the ctest self test (invariants of both policies, 9 equivalence runs against an independent copy
of ik's code, trace parser).

## 2. #2871 fused up/gate work buffer

ik's `ggml_graph_plan` reserved the F32 -> vec_dot conversion of `MOE_FUSED_UP_GATE` from the gate weights (`src[1]`, NULL with
merged up/gate, same type as vec_dot for BF16) while the forward converts the activations (`src[2]`). Ours has no such op, so
there is no code to fix. The property is still worth guarding, so `tests/test-cpu-workbuf.cpp` runs MUL_MAT and MUL_MAT_ID (plain
and broadcast activations, 1/7/33 rows, 1 and 3 threads, F32 F16 BF16 Q4_0 Q8_0 Q4_K Q6_K Q3_K IQ4_XS IQ4_NL IQ2_XXS IQ2_XS IQ3_S
IQ1_S IQ4_KS IQ2_KS IQ3_K) inside a buffer of exactly the planned size ending at a guard page. 306 graphs pass; with the guard moved
256 bytes in it segfaults (`TEST_WORKBUF_SHRINK=256`), with 64 bytes it passes (alignment slack), so the plan is tight.

## 5. #2831 MoE MMQ launch (run-book)

What changes by default (`GGML_CUDA_MMQ_ID_BLOCKS=0` opts out), NVIDIA only, only when `ids_dst` is set (MoE) and `nty*ntzw` blocks fill at least
90% of the block slots of their waves (`nty` = row tiles, `ntzw` = experts): the stream-k grid becomes one block per (row tile,
expert) instead of `nsm` blocks, each block runs every column tile of its expert over the whole K range, so there are no partial
tiles and no fixup kernel. From four column tiles up (`ntx >= 4`, more than 384 tokens per expert at `J = 128`) consecutive blocks
take the row tiles of one expert, so they share that expert's activation tiles in L2; below that the order is unchanged.

Our `mul_mat_q` already had two thirds of it: one block per tile when the tiles fill 90% of the waves (`mmq.cuh:2057-2063`, which
ik tried in its #1687 and reverted in #1700, hence the different grid here) and column tiles innermost for L2 sharing. What is new is
the `nty*ntzw` grid and the swizzle. Numerics: every tile still sums its whole K range in one block in the same order, so a layer that
already ran one block per tile is bit-identical; a layer that ran the `nsm`-block stream-k split adds its partial tiles in the fixup
kernel today, which the new grid does not need, so those can differ in the last bits. That is why it is a knob and not the default.

Compile check (no GPU): nvcc 12.4, sm_86, all 41 `mmq-instance-*.cu`, `mmq.cu` and `ggml-cuda.cu` build; no warning from `mmq.cuh` (the only one, a `-Wsequence-point` in `ggml-cuda.cu:7351`, is unrelated and predates this change). Host
emulation of the block -> tile decomposition (`kbc` ranges, swizzle) for 271 shapes (1-17 row tiles, 1-128 experts, 1-16 column tiles):
every block owns whole tiles of one (row tile, expert), all tiles are covered exactly once, no block needs the fixup, consecutive blocks
are consecutive row tiles of one expert for `ntx >= 4`.

New `test-backend-ops` cases (MUL_MAT_ID, Q4_K / IQ4_XS / Q8_0, 128 experts, 8 used, 768 rows, k = 512, n = 512 and 8192): 768 blocks fill
>= 90% of the waves of 48 SMs (A4000, 16 waves, 100%) and of 82 SMs (3090, 10 waves, 94%); n = 8192 gives about 512 columns per expert, so
`ntx >= 4`.

Run-book for the A4000 / 3090 (PENDING, needs the GPU):

1. Correctness, both settings must pass with the same nmse:
   `GGML_CUDA_MMQ_ID_BLOCKS=0 test-backend-ops test -b CUDA0 -o MUL_MAT_ID` and `GGML_CUDA_MMQ_ID_BLOCKS=1 test-backend-ops test -b CUDA0 -o MUL_MAT_ID`
   (the new cases: `-p 'n_mats=128,n_used=8,b=0,m=768'`).
2. That the path was taken: `ncu` / `nsys` shows grids of 768 blocks (`mul_mat_q<...>`) instead of `nsm`, and no `mul_mat_q_stream_k_fixup` launches for those
   calls.
3. Speed, interleaved off / on / on / off: `llama-bench -m Qwen3-30B-A3B IQ4_XS -ngl 99 -ot exps=CPU` is not enough (experts on the CPU); use the model fully
   on the GPU or `--moe-cache-mib` and `-p 9,16,64,128,512,2048 -n 0 -b 2048 -ub 2048 -fa 1 -r 10`, as ik's PR did. ik saw -2..+18% (typically +4..+12%) at 9..2048
   tokens on GB10 and an RTX 4070; a loss on any shape keeps the knob off.
4. KLD of on versus off against the CPU reference on a 4-chunk `llama-perplexity --kl-divergence`: expect equal within 1e-5.

## 6. Repeated expert ids on CUDA/HIP (found by the `-ser` port)

`MUL_MAT_ID` on CUDA/HIP/MUSA does not take an expert id that appears twice in one token's top-k, once the batch is above
`MMVQ_MAX_BATCH_SIZE` (MMQ/MMF path): `mm_ids_helper` in `ggml-cuda/mmid.cu` keeps one slot per token and expert, so the rows are
wrong and the stale indices can read out of bounds (Xid 31 on the A4000 with `test_mul_mat_id_table` `dup=1`, n=64). Nothing in the
tree produces repeated ids on its own (top-k ids are distinct, the MoE cache and residency remap one-to-one), but any new feature that
lists an expert twice, as the first `-ser` slot-0 mode did, must avoid CUDA/HIP. `-ser` now picks spare experts there. Details and
evidence: `IK-TRIAGE.md`, section "B5 notes".
