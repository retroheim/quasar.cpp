# CPU threading for MoE experts on the CPU

Measured on the AMD host: a 16-core AVX2 desktop CPU (16 cores / 32 SMT threads), RX 9070 XT (Vulkan), Qwen3-30B-A3B-Instruct-2507
IQ4_XS with experts on the CPU (`-ngl 99 -ot exps=CPU`). The machine carried background load (load average 12–30)
during all runs, so single runs vary by ±2–3 tok/s; decisions rest on interleaved A/B rounds.

## Where decode time goes

`GGML_CPU_PROFILE=1` / `=2` (added here, off by default) at `-t 8`, 129 decode tokens:

| part | per token |
|---|---|
| CPU graph compute (49 splits: per layer `MUL_MAT_ID` gate, up, `SWIGLU`, `MUL_MAT_ID` down) | 31.4 ms |
| everything else (Vulkan work, 98 split transitions) | 19.3 ms |
| total | 50.7 ms (19.7 tok/s) |

Per op: `MUL_MAT_ID` 248 µs per call (8 experts × 0.84 MB of IQ4_XS weights ≈ 27 GB/s), `GLU` 2.8 µs. Barriers
between nodes are a few percent. The "94% barrier wait" in `perf` (BENCH-MOE-AMD-HOST.md finding 3) is mostly idle
team threads spinning while the GPU part runs, not lost compute. Decode on this path is bandwidth bound: 8 and 16
threads give the same speed. A fused gate/up/GLU/down op would save at most a few percent, so it was not built.

## The 32-thread collapse

At `-t 32` decode fell to 1–2 tok/s (prefill was fine). The team oversubscribes the SMT siblings next to the GPU
host thread; a preempted thread holds the others at a spinning barrier for a scheduler quantum, and OpenMP's region
barriers spin between the 49 CPU splits per token. `OMP_WAIT_POLICY=passive` fixes it (16 tok/s) but costs ~10%
at 8–16 threads. The non-OpenMP ggml threadpool collapses too and is slower overall (11–16 tok/s).

Fixes (`ggml/src/ggml-cpu`):

1. **Decode team sizing.** Graphs where every matmul has at most 4 src1 columns run with at most the number of
   physical cores in the process' affinity (sysfs SMT topology). Prefill keeps the requested team.
   `GGML_CPU_DECODE_THREADS=<n>` sets the cap, `0` disables it.
2. **Hybrid barrier.** One atomic barrier for OpenMP and non-OpenMP builds: spin `GGML_CPU_BARRIER_SPIN` iterations
   (default 4096, ~50 µs), then `sched_yield`. `GGML_CPU_OMP_BARRIER=1` restores `#pragma omp barrier`.

## Results

Interleaved A/B, `-ot exps=CPU`, decode tok/s (two rounds each):

| threads | old | new |
|---|---|---|
| 8 | 19.7 / 18.3 | 20.7 / 19.9 (hybrid barrier) |
| 16 | 20.0 / 20.2 | 21.0 / 20.8 (hybrid barrier) |
| 32 | 2.3 / 2.3 | **21.5 / 20.9** (decode cap) |

Prefill pp512 at `-t 32`: 285–288 (old) vs 282–290 (new): unchanged.

Single pass, same conditions:

| config | old | new |
|---|---|---|
| `-ot exps=CPU -t 32` tg | 1.2 | 20.9 |
| `-ngl 0 -t 32` tg (CPU only) | 0.3 | 13.5 |
| `-ngl 0 -t 16` tg | 13.2 | 12.6 |
| `-ot exps=CPU -t 8/16/32` pp4096 | 292 / 286 / 298 | 274 / 285 / 285 |

Correctness: KLD of new vs old threading on Qwen3-30B, 10 chunks × 512: mean 0, max 4.7e-5, same top token 100%.
`test-backend-ops` MUL_MAT / MUL_MAT_ID / GLU OK; `test-llama-archs -r` 44/44.

## Found on the way (outside ggml-cpu)

With mmap, prefill with experts on the CPU reached ~200–290 t/s; with `-lm none` it reached 536 t/s. Without mmap
the loader puts CPU weights in the GPU backend's pinned host buffer, so the scheduler's large-batch offload of
`MUL_MAT_ID` DMAs straight from it instead of copying mmap pages through staging (BENCH-MOE-AMD-HOST.md finding 4).
Pinning or registering the mmap'd expert pages for the offload path would give mmap users the same prefill.
