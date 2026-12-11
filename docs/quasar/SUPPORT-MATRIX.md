# Support matrix

What works on which backend, and how sure we are. Status values mean exactly this:

| Status | Meaning |
|---|---|
| **Tested** | Run on real hardware here, or covered by passing `test-backend-ops` / unit tests on that backend |
| **Compiles** | Builds clean here but has never run on a GPU |
| **Untested** | Code exists; never built or run here |
| **No** | Not implemented, or the backend reports the op unsupported and the scheduler falls back |

Everything "Tested" ran on one AMD RDNA4 machine (RX 9070 XT, Vulkan/RADV, a 16-core AVX2 desktop CPU) and on x86
CPUs. **No NVIDIA GPU has run any of this code.** The CUDA column is therefore "Compiles" for
everything we touched (built for `sm_86`; the ik MMQ kernels also for `sm_61`/`70`/`75`/`89`).

## Matrix

| Feature | CPU | CUDA | Vulkan | HIP/ROCm | Metal | SYCL |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Expert residency: RAM and SSD tiers, CPU miss path | Tested | Compiles | Tested ¹ | Untested | Untested | Untested |
| Expert pointer tables (`MUL_MAT_ID` with a per-expert table) | Tested | Compiles | No ¹ | Untested | No | No |
| Pinned (DMA-able) expert load | n/a | Untested | Tested ² | Untested | n/a | Untested |
| TurboQuant KV: turbo2, turbo3, turbo4 | Tested | Compiles | Tested | Untested ³ | Untested ⁴ | Untested |
| TurboQuant KV: turbo5, turbo6 | Tested | Compiles | No | Untested | No | No |
| Fused turbo MMA flash-attention decode | n/a | Compiles | n/a | No ³ | n/a | n/a |
| TQ3\_1S / TQ4\_1S weights | Tested | Compiles ⁵ | Tested | Untested | Untested | Untested |
| ik\_llama quants: IQ2\_K to IQ6\_K, IQ\*\_KS, IQ4\_KSS, IQ2\_KL, Q6\_0 | Tested (AVX2 kernels) | Compiles (mat-vec, MMQ, dequant) | No | Untested | No ⁶ | No |
| ik\_llama trellis quants: IQ1\_KT to IQ4\_KT | Tested (AVX2 kernels) | Compiles (mat-vec, MMQ, dequant; device code host-emulated) | No | Untested | No ⁶ | No |
| PrismML ternary / 2-bit: PQ2\_0, PTQ1\_0 | Tested | Compiles | Tested | Untested | Untested | Untested |
| TQ1\_0 / TQ2\_0 on GPU (load-time repack to PTQ1\_0 / PQ2\_0) | Tested (repack bit-exact) | Compiles | native kernels | Untested | Untested | Untested |
| CUDA-graph prefill (`GGML_CUDA_PREFILL_GRAPHS`, opt-in) | n/a | Compiles | n/a | n/a | n/a | n/a |
| Vulkan command-buffer replay (`GGML_VK_GRAPH_REPLAY`, opt-in) | n/a | n/a | Tested | n/a | n/a | n/a |
| Speculative decoding: MTP, n-gram, draft model, suffix tree | Untested ⁷ | Untested ⁷ | Tested | Untested ⁷ | Untested ⁷ | Untested ⁷ |
| Prompt cache, checkpoints for hybrid models | Untested ⁷ | Untested ⁷ | Tested | Untested ⁷ | Untested ⁷ | Untested ⁷ |

### Notes

1. **Vulkan has no expert pointer tables.** With residency on, the RAM and SSD tiers run on the
   CPU for those layers, and VRAM caching goes through upstream's `llama_moe_cache`
   (`--moe-cache-mib`). Measured on RDNA4: Qwen3-30B IQ4_XS, 1,225 t/s prefill and 47.6 tok/s decode
   against 565 and 40.4 for upstream's cache alone. A slot-remap approach that works on every
   backend is planned (see [UPSTREAM-PR-ALIGNMENT.md](UPSTREAM-PR-ALIGNMENT.md), the audit finding on
   Vulkan residency).
2. Pinned load works on Vulkan through host-memory registration. The AMD driver refused to register
   host memory, so there the MoE cache copies through a pinned staging buffer.
3. HIP builds exclude the fused turbo MMA kernels (`fattn-mma-turbo-instance`) and use the vec
   kernels. The HIP build itself has not been run here.
4. The Metal turbo kernels were ported by hand into upstream's split shader layout and have never
   been compiled (no Mac available).
5. On CUDA, a TQ4\_1S tensor is converted to Q8\_0 at load time by default, because the Q8\_0
   kernels were judged about 2× faster for prefill (not measured on NVIDIA). The load log says so. `GGML_TQ_NATIVE=1` keeps the native TQ4\_1S kernels, `LLAMA_LOAD_REPACK=0` turns all load-time
   repacks off.
6. Metal reports the ik types as unsupported instead of failing, so those layers run on the CPU.
   ik quants also have no Vulkan or SYCL kernels; the loader still reads ik GGUFs and the scheduler
   places those tensors on a backend that supports them.
7. Host-side logic that should not depend on the backend, but it has only been run end to end on
   Vulkan. The controller and drafting unit tests run on the CPU.

### What is not covered

- **Windows and macOS** are untested. io_uring is Linux only and falls back to `pread` elsewhere; the
  generic CPU and Vulkan builds should work. Treat everything else as unknown.
- **Intel Arc, Qualcomm, RISC-V, and the other upstream backends** are whatever upstream ships; we
  did not change or test them.
- **AVX-512 and ARM CPU kernels** for the ik quants are not ported; only the AVX2 tiles are.
  PrismML's AVX-512 and ARM kernels for its own types come from its fork and were never run here.

## Validate a cell yourself

Replace `<dev>` with `CPU`, `CUDA0`, `Vulkan0` and so on (`test-backend-ops` lists devices).

```sh
# build tests for your backend first (see README)

# expert tables and the MoE offload path
build/bin/test-backend-ops -b <dev> -o MUL_MAT_ID -p "table=1"
build/bin/test-mul-mat-id-table
build/bin/test-expert-residency
build/bin/test-llama-archs -r /path/to/scratch        # residency on/off, all routes, must be bit-identical

# TurboQuant KV
build/bin/test-backend-ops -b <dev> -o FLASH_ATTN_EXT -p "turbo"
build/bin/test-backend-ops -b <dev> -o SET_ROWS

# ik quants (CPU/CUDA)
build/bin/test-quantize-fns
build/bin/test-backend-ops -b <dev> -o MUL_MAT -p "type_a=(q6_0|iq[2-6]_k|iq[2-5]_ks|iq4_kss|iq2_kl|iq[1-4]_kt)"

# PrismML ternary
build/bin/test-backend-ops -b <dev> -o MUL_MAT -p "type_a=(pq2_0|ptq1_0)"

# codec repack
build/bin/test-repack-lossless

# everything at once, with speed baselines for your host
scripts/quasar-gate.sh --build build --backend <dev>
```

For a real-model check, compare KL divergence against a baseline run of the same model on a backend
you trust:

```sh
llama-perplexity -m model.gguf -f text.txt --chunks 10 --kl-divergence-base base.bin
llama-perplexity -m model.gguf -f text.txt --chunks 10 --kl-divergence-base base.bin --kl-divergence \
    <the flags you want to validate>
```

A mean KLD near zero with the same top token on almost every position means the change is
behavior-preserving; a quant or KV type change will show a real, expected KLD.

## Switches

| Variable or flag | Effect |
|---|---|
| `LLAMA_LOAD_PINNED=0` | keep mmap instead of pinned expert load |
| `LLAMA_LOAD_REPACK=0` | disable load-time repacks (TQ4\_1S to Q8\_0, TQ1\_0 and TQ2\_0 to PTQ1\_0 and PQ2\_0) |
| `GGML_TQ_NATIVE=1` | keep TQ4\_1S native on CUDA |
| `GGML_TURBO_MMA_FUSED=0` | use the turbo vec kernels instead of the fused MMA decode (CUDA) |
| `GGML_CUDA_PREFILL_GRAPHS=<min tokens>` | enable CUDA-graph prefill |
| `GGML_VK_GRAPH_REPLAY=1` | enable Vulkan command-buffer replay |
| `GGML_VK_FENCE_SPIN_US=<µs>` | Vulkan fence spin time before blocking (default 200) |
| `GGML_CPU_IQK=0` | turn off the ik AVX2 tile kernels |
| `GGML_CPU_DECODE_THREADS=<n>` | cap the decode thread team |
| `LLAMA_EXPERT_COST_REFRESH=1`, `LLAMA_EXPERT_COST_SKIP=1` | re-measure or skip the startup cost benchmark |
