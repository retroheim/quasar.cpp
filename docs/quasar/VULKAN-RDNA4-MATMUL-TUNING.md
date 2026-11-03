# Vulkan matmul tuning on RDNA4 (RX 9070 XT, RADV)

Notes from the prefill investigation for PrismML ternary/2-bit types. Kernel numbers are
`test-backend-ops perf -b Vulkan0 -o MUL_MAT`, shape m=4096 n=512 k=14336 (TFLOPS);
run-to-run noise on this box is about ±8%.

## The earlier "large-tile lead" was an artifact

An earlier sweep reported WN=32 (and 512,256,256 tiles) as 1.4-2.5x faster. Those layouts
did not match the number of subgroups the shader actually ran with, so part of each output
tile was never computed. `perf` mode does not check results, so it measured less work.

The coopmat1 matmul lays its warps out as (BM/WM) x (BN/WN) and takes `warp_i` from
`gl_SubgroupID`, so `BLOCK_SIZE / subgroup_size` must equal `(BM/WM)*(BN/WN)`. RADV picks
wave32 or wave64 per shader unless a size is required, and the default RDNA4 warptile says
WARP=64. That is why WN=32 "worked" for some types (RADV happened to compile them wave32)
and failed for PQ2_0/PTQ1_0 (compiled wave64): it is not a loader bug.

Fix shipped: RDNA4 coopmat1 pipelines are pinned to their warptile WARP (as on Intel), so
the layout no longer depends on RADV's per-shader choice. `GGML_VK_DISABLE_RDNA4_CM1_PIN=1`
restores the unpinned behavior. Measured neutral end to end (Bonsai-2 27B/9B, below).

## Correct-layout sweep (validated in normal mode first)

| tile (threads,BM,BN,WM,WN,WMITER,WARP) | f16 | PQ2_0 | PTQ1_0 | Q4_K | TQ4_1S |
|----------------------------------------|-----|-------|--------|------|--------|
| 256,128,128,64,64,2,64 (default)       | 55-66 | 64-69 | 53-57 | 54-58 | 40-43 |
| 256,128,128,64,32,2,32                 | 64  | 63    | 53     | 52   | 39     |
| 256,128,128,32,64,2,32                 | 65  | 65    | 51     | 54   | 42     |
| 128,128,128,64,64,2,32                 | 52  | 52    | 48     | 56   | 39     |
| 512,256,128,64,64,2,32                 | 41  | 43    | 33     | 38   | 30     |
| 512,128,256,64,64,2,32                 | 37  | 40    | 34     | 35   | 28     |
| 256,128,256,64,128,2,64                | 49  | 37    | 37     | 54   | 35     |
| 256,256,128,128,64,2,64                | 48  | 50    | 41     | 54   | 34     |
| 512,256,256,128,64,2,64                | 52  | 70-73 | 64-66  | 64-68 | 40-43 |
| 512,256,256,64,64,2,32                 | 63  | 66    | 53     | 59   | 38     |

512,256,256,128,64,2,64 for the quant (dequant) tile looked good in isolation, but end to
end on Bonsai-2 it was +1% (27B PTQ1_0), +2% (9B PQ2_0) and -4% (27B PQ2_0), so it is not
shipped. Prefill for these models is not limited by this kernel shape.

## int8 coopmat MMQ for PQ2_0 / PTQ1_0

`mul_mmq_cm1_funcs.glsl` has int8 loaders for PQ2_0 and PTQ1_0. They pass
`test-backend-ops`, but on RDNA4 the f16 coopmat dequant path is faster (PQ2_0 50 vs 62,
PTQ1_0 41 vs 53). They are opt-in on every device (`GGML_VK_INT8_COOPMAT_MMQ=1`) until
measured faster somewhere (not benchmarked on RDNA3).

## End to end (llama-bench -fa 1 -r 5, t/s), pinned vs unpinned

| model | pp512 | pp2048 | tg128 |
|-------|-------|--------|-------|
| 27B PTQ1_0 | 967 / 968 | 963 / 959 | 49.5 / 49.3 |
| 27B PQ2_0  | 1138 / 1125 | 1135 / 1132 | 44.9 / 44.1 |
| 9B PQ2_0-MTP | 3540 / 3536 | 3550 / 3538 | 112.7 / 110.5 |

KLD pinned vs unpinned on 27B PTQ1_0 and PQ2_0: mean ~0, max 1e-6.
