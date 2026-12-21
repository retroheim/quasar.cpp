# Fork sync 2026-12-21

PR #10 starts this update at `ef37955477`.

| Source | Range | Commits |
| --- | --- | ---: |
| PrismML prism | `cefef7c9d1..38ae4abd37` | 19 |
| TheTom feature/turboquant-kv-cache | `f7c3638e83..61bb11f5cb` | 46 |

The ggml-org merge base remains `d3178706c4`. The ik_llama and InferSSD sources remain watch-only.

## Integration decisions

- Keep the existing BPE rank storage and extend the RoPE and GET_ROWS tests. AMX uses byte offsets and maps repeated batch dimensions back to the weight matrix. Only single-matrix quantized weights use the AMX packer.
- Place rotation constants and InnerQ scales on each KV device. Streamed and tiered layers use ordinary device buffers for the constants. This costs about 81 KiB for each additional device with turbo layers.
- Keep Quasar's sparse attention, indexed bias and expert tables. Use the current HIP metrics workflow. HIP declines 640-wide tile attention and 512-wide Turbo5/6 attention. The CUDA 640-wide tile path requires grouped queries.
- Preserve the two-context test builder so the FP32 accumulator request reaches the backend. The four precision cases failed on Radeon before this adjustment and passed after it.

## Verification

The CPU build used RPC and strict scheduler allocation. All 112 CTests, 605 two-device RPC architecture cases, and 120 RPC shift cases passed. The focused backend matrix ran 68 cases on CPU and 58 on Radeon RX 9070 XT. Radeon declined 10 unsupported shapes. Separate Radeon runs passed 112 row-list, mask and replay cases, 9 native expert layouts, and 156 mixed Turbo5/6 attention cases. Prompt and decode smoke tests used Turbo3, Turbo5, and Turbo6.

The AMX offset and Hexagon layout checks ran on the host. Native AMX, Hexagon DSP, NVIDIA, heterogeneous GPUs, Metal and SYCL still need device coverage.
