# Vulkan matmul tuning on RDNA4 (RX 9070 XT, RADV)

Notes from the prefill investigation for PrismML ternary/2-bit types. Measured with
`test-backend-ops perf -b Vulkan0 -o MUL_MAT`, shape m=4096 n=512 k=14336 (TFLOPS).

## int8 coopmat MMQ for PQ2_0 / PTQ1_0

`mul_mmq_cm1_funcs.glsl` has int8 loaders for PQ2_0 (2-bit codes expanded to int8 c-1)
and PTQ1_0 (base-3 trits decoded to int8), using 32-value k-blocks that share the
group-128 scale. They pass `test-backend-ops` on RDNA4, but on RDNA4 the f16 coopmat
dequant path is faster:

| type   | f16 coopmat (default) | int8 coopmat MMQ |
|--------|-----------------------|------------------|
| PQ2_0  | 62                    | 50               |
| PTQ1_0 | 53                    | 41               |

So they are registered only off RDNA4 (RDNA3), like Q4_1/Q5_1/Q4_K/Q5_K. Not
benchmarked on RDNA3.

## Large-tile lead (not shipped)

The RDNA4 `l_warptile`/`l_warptile_mmq` (256 threads, 128x128, WM=64, WN=64) leaves a
lot of throughput unused. Sweeping it through a temporary override gave:

| tile (threads,BM,BN,BK,WM,WN,WMITER) | f16 | PQ2_0 | PTQ1_0 |
|---------------------------------------|-----|-------|--------|
| 256,128,128,32,64,64,2 (default)      | 61  | 62    | 53     |
| 256,128,128,32,64,32,2                | 80  | 89    | 69     |
| 256,128,256,32,64,64,2                | 63  | 89    | 74     |
| 512,256,256,32,32,32,2                | 76  | 155   | 109    |

With WN=32, every upstream type (f16/bf16, K-quants, i-quants) still passes
`test-backend-ops MUL_MAT`, but PQ2_0, PTQ1_0 (PrismML) and TQ3_1S/TQ4_1S (TurboQuant)
fail on some shapes, including full tiles (e.g. PQ2_0 m=4096 n=512 k=17408, TQ3_1S
m=1536 n=256 k=1536). The fault is in those types' `load_a_to_shmem` paths under the
WN=32 thread layout, not in the tile config itself. The 512,256,256 numbers are
therefore not trustworthy until the loaders are fixed.

Also note: `l_mmq_wg_denoms` is shared between the f16-dequant mmq tiles and the int
mmq tiles, so a real change must give each tile family its own denominators (the
override changed both and broke Q4_0's int path as a side effect).

Next step: fix the Prism/TQ `load_a_to_shmem` loaders for WN=32, then add an RDNA4
tile set (validated per type) — PQ2_0 prefill has ~1.4–2.5x kernel headroom here.
