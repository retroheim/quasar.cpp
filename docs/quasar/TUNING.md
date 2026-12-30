# Tuning quasar.cpp for your rig

Quasar's defaults were tuned on two machines: **the AMD host** (RX 9070 XT 16 GB, Vulkan, a 16-core AVX2 desktop CPU)
and **the multi-GPU host** (2× RTX 3090 + RTX A4000, 128 GB RAM, Optane + NVMe). Everything below is how to carry
that to a different box. Numbers marked *measured* come from the AMD host and are listed in
[BENCH-MOE-AMD-HOST.md](BENCH-MOE-AMD-HOST.md), [CPU-THREADING.md](CPU-THREADING.md) and
[LOCAL-SERVING.md](LOCAL-SERVING.md). Planner numbers are estimates from a bandwidth model.
See [CUDA prefill calibration](../KV-cache-quantization.md#cuda-prefill-and-uniform-cache-tuning) for on-device CUDA comparisons.
See the [optimization worklist](OPTIMIZATION-PLAN.md) for remaining checks and paired request measurements.
Use the [Quasar Intelligence Efficiency Score (QIES v1.0)](INTELLIGENCE-EFFICIENCY.md) to compare graded workloads. A local tuning score uses the preset as its reference. Publish the reference with the score.

## The knobs

| Knob | Meaning | How to size it |
|---|---|---|
| `--moe-cache-mib N` | VRAM cache for experts that live in host memory. With several GPUs it is split like the layers (`--tensor-split`); with `--expert-ram-mib` it is the per-device tier unless `--expert-vram-mib` is set. | At most the VRAM that is **free** with your desktop and everything else running, minus KV cache and compute buffers. Check `nvidia-smi`, `radeontop` or `vulkaninfo` first. |
| `--expert-ram-mib N` | Host RAM tier for routed experts. | Roughly 60 to 80% of the RAM you can spare after the OS, other programs and the model's non-expert weights. |
| `--expert-blob-dir D`, `--expert-blob-mib N` | A directory and capacity on a second fast SSD that keeps experts evicted from the RAM tier. | Only with a second drive that is faster than the one holding the model (Optane, a spare NVMe). Use an ext4 or xfs mount, not compressed btrfs: the cache opens files with `O_DIRECT`. |
| `-lm`, `LLAMA_LOAD_PINNED` | Load mode. `auto` pins expert weights in host memory when the model fits in free RAM with headroom, so the GPU can DMA from them. | Leave on `auto`. Set `LLAMA_LOAD_PINNED=0` to keep mmap (instant load, no pinning, lower prefill). |
| `-t N` | CPU threads. | The number of **physical** cores. |
| `--prefetch-experts MODE` | `off`, `temporal`, `router`, `router+temporal`. Predicts the next layers' experts and loads them early. | `router+temporal` once the RAM or SSD tiers are in play; off by default. Measure on your model. |
| `-ser Kmin,t` | Smart expert reduction (ik_llama.cpp port). Drops the routed experts whose router score is below `t` x the top score, keeping at least `Kmin`. Lossy, off by default. | Measure KLD first; `docs/quasar/IK-TRIAGE.md` B5 has the Qwen3-30B-A3B numbers. |
| `--expert-opt K=V,...` | Routing and upload tuning: `route`, `prefill_route`, `prefill_min_tokens`, `upload_mib`, `upload_per_layer`, `heat_decay`, `prefetch_*`, ... | Defaults come from the startup benchmark. Change one at a time. |

### Free VRAM, not nameplate VRAM

On a 16 GB card shared with a desktop, `--moe-cache-mib 8192` decoded at 40.4 tok/s and
`--moe-cache-mib 12288` at 18.3 (measured, Qwen3-30B-A3B IQ4_XS, before the clamp described below):
the larger cache spilled out of VRAM and nothing said so. Quasar now clamps the cache to measured free
VRAM and warns, but headroom still matters: size the cache for the worst moment on your machine, such as
a browser with hardware acceleration open.

### Pinned load

When the model's expert weights fit in free RAM with headroom (the larger of 4 GiB or 12.5% of RAM),
`-lm auto` loads them into pinned host memory. On the AMD host test this took prefill from 565 to 1,163
t/s (pp4096) at the same decode speed (measured). The costs:

- Loading reads the whole file up front (about 23 s for 15.6 GB, against an instant mmap).
- Pinned pages cannot be reclaimed or swapped and do not appear in the process RSS, so RSS understates
  the real footprint. Check `free -g`.
- On AMD, the driver refused to register host memory, so with mmap kept the MoE cache copies through a
  pinned staging buffer.

If the machine is tight on RAM, set `LLAMA_LOAD_PINNED=0`.

### Threads for CPU experts

Decode on the CPU expert path is memory-bandwidth bound: 8 and 16 threads gave the same speed on a
16-core CPU (measured). At 32 SMT threads decode collapsed to about 1 to 2 tok/s because oversubscribed
threads were preempted at spinning barriers. Quasar now caps decode teams at the physical core count
(prefill keeps your `-t`); `GGML_CPU_DECODE_THREADS=<n>` overrides the cap and
`GGML_CPU_OMP_BARRIER=1` restores the old barrier. Still, set `-t` to your physical core count.

### The startup cost model

For every GPU it measures the host-to-GPU link rate; for the CPU, per-quant-type expert throughput; it
also uses the tier read rates. From those it chooses, per expert and per batch, a zero-copy read, an
upload to VRAM, or CPU compute. Results are cached in `$XDG_CACHE_HOME/llama.cpp/expert-cost.txt`
(default `~/.cache/llama.cpp/expert-cost.txt`).

- `LLAMA_EXPERT_COST_REFRESH=1` re-measures (after changing a GPU, riser, BIOS PCIe setting or driver).
- `LLAMA_EXPERT_COST_SKIP=1` uses built-in constants.
- The planner reads the same cache for CPU rates.

## The planner

`tools/quant-plan/llama-quant-plan.py` takes a hardware file and a model and prints a per-tensor quant plan, a
`llama-quantize` command and server flags. See [QUANT-PLANNER.md](QUANT-PLANNER.md) for the model.

```sh
python3 tools/quant-plan/llama-quant-plan.py \
    --hw tools/quant-plan/hardware/<rig>.json \
    --hf-config tools/quant-plan/models/<model>.json --profile balanced
# or, for a model you already have:  --gguf model.gguf
```

Example hardware files in `tools/quant-plan/hardware/`:

| File | Rig |
|---|---|
| `single-gpu-16g.json` | one 16 GB GPU, 8 cores, 64 GB RAM, one NVMe |
| `dual-gpu-128g.json` | two 24 GB NVIDIA GPUs, 16 cores, 128 GB RAM, one NVMe |
| `amd-rdna-24g.json` | one 24 GB RDNA GPU, 12 cores, 64 GB RAM, one NVMe |
| `quasar-server.json` | the multi-GPU host: 2× RTX 3090 + A4000, 128 GB RAM, Optane + NVMe |

To describe your own rig, copy the closest file and edit `gpus`, `cpu`, `ram` and `tiers`. Replace the
nominal link and SSD rates with measured ones. Example models: `deepseek-v4.1-flash.json`,
`kimi-k3.json`, `qwen3-30b-a3b.json`.

Two limits to know:

- **It does not know which quant types your backend can run.** It may recommend ik_llama types
  (`iq4_ks`, `iq2_ks`, ...). Those have CPU and CUDA kernels but **no Vulkan, Metal or SYCL kernels**
  (see [SUPPORT-MATRIX.md](SUPPORT-MATRIX.md)). On those backends pick the closest type it lists that
  your backend runs, for example `q4_K` or `iq4_xs`.
- **It needs at least one GPU** in the hardware file; a CPU-only description crashes it.

Its speeds are optimistic: they assume a dedicated GPU and a fixed memory efficiency. Treat them as an
upper bound and compare against `llama-bench`.

## Worked examples by rig class

### One 16 GB GPU, 64 GB RAM

Measured on the AMD host with Qwen3-30B-A3B-Instruct-2507 IQ4_XS (16.4 GB), RX 9070 XT shared with the
desktop (Vulkan), median of runs:

| Config | pp512 | pp4096 | decode |
|---|---:|---:|---:|
| `-ngl 99 -ot exps=CPU` | 214.5 | 250.9 | 18.2 |
| plus `--moe-cache-mib 8192` (mmap) | 339 | 565 | 40.4 |
| plus `--moe-cache-mib 8192` (pinned load) | 720 | 1,163 | 43.0 |
| `--moe-cache-mib 8192 --expert-ram-mib 8000` (pinned load) | 753 | 1,225 | 47.6 |

```sh
llama-server -m Qwen3-30B-A3B-Instruct-2507-IQ4_XS.gguf -ngl 99 \
    --moe-cache-mib 8192 --expert-ram-mib 8000
```

The planner for `single-gpu-16g.json` and the quality profile suggests `iq4_ks` experts (10.9 GiB
in VRAM, 3.5 GiB in RAM, 96% of expert reads from VRAM) with an estimate of 146 tok/s. That is not a
prediction for the AMD host: it assumes the whole 16 GB is free and the bandwidth model is optimistic. On a
Vulkan card use `iq4_xs` or `q4_K` instead of `iq4_ks`.

A DeepSeek-V4.1-Flash-class model (about 470 GB) on this rig is SSD-bound: the planner's aggressive
profile estimates about 6.6 tok/s with 15% of expert reads from NVMe. Expect single digits.

### Two to four NVIDIA GPUs, 128 GB RAM

The case the residency work targets. **Compiles but has not run on any NVIDIA GPU.** Treat the
following as the design intent and the planner's estimate only.

```sh
python3 tools/quant-plan/llama-quant-plan.py \
    --hw tools/quant-plan/hardware/dual-gpu-128g.json \
    --hf-config tools/quant-plan/models/deepseek-v4.1-flash.json --profile aggressive
```

| Plan (estimate) | Profile | Experts | Placement | Estimated decode |
|---|---|---|---|---|
| 2× 24 GB, 128 GB RAM, NVMe | aggressive | `iq2_ks` | 37.7 GiB VRAM, 100 GiB RAM, 0.7 GiB NVMe (82% / 18% / 0.1% of reads) | 42 tok/s |
| 2× 24 GB, 128 GB RAM, NVMe | balanced | `iq3_ks` | 35.9 GiB VRAM, 100 GiB RAM, 65.8 GiB NVMe (77% / 17% / 5.8%) | 13.5 tok/s, SSD-bound |
| the multi-GPU host (3 GPUs, Optane) | aggressive | `iq2_ks` | 38.2 GiB VRAM, 100 GiB RAM, 0.3 GiB Optane | 39 tok/s |

The pattern: if the experts fit in VRAM plus RAM, decode is fast; a few percent of reads that fall to
the SSD set the speed, so a smaller expert quant often beats a better one that spills. Aggressive
profiles carry a real quality cost (estimated KLD about 0.14 for `iq2_ks`); measure it with
`llama-perplexity --kl-divergence` before relying on it.

Multi-GPU notes: use `-ts` as the planner prints it so every GPU has similar free VRAM, expect the
slowest PCIe link (an x8 slot, a chipset-attached slot) to set that card's refill rate, and run with
`LLAMA_EXPERT_COST_REFRESH=1` once so the cost model sees the real link speeds.

### AMD RDNA GPU (Vulkan)

Tested on one RDNA4 card, not on RDNA2 or RDNA3. Vulkan has no expert pointer tables, so with a MoE
model the GPU cache comes from the upstream MoE cache (`--moe-cache-mib`), and the RAM and SSD tiers
run on the CPU. The AMD host table above is this case.

A 24 GB card changes the picture because a 30B-class MoE can fit entirely in VRAM. The planner for
`amd-rdna-24g.json` and the quality profile puts all 14.3 GiB of `iq4_ks` experts in VRAM; since Vulkan
cannot run ik types, take `iq4_xs` or `q4_K` and expect a fully VRAM-resident model with no residency
needed.

RDNA4 specifics (cooperative-matrix pinning, why the tile experiments did not pay off) are in
[VULKAN-RDNA4-MATMUL-TUNING.md](VULKAN-RDNA4-MATMUL-TUNING.md). Speculative decoding, parallel slots
and prompt-cache settings for dense models are in [LOCAL-SERVING.md](LOCAL-SERVING.md).

### CPU only

No planner file (it needs a GPU), so size by hand. Run with `-ngl 0 -t <physical cores>`. On the CPU
expert path decode is memory-bandwidth bound: measured on a 16-core AVX2 desktop CPU, Qwen3-30B-A3B IQ4_XS gave about
13.7 tok/s with plain mmap, and `MUL_MAT_ID` ran at roughly 27 GB/s. Faster RAM and fewer, larger
quantized experts help; more threads past the memory-bandwidth limit do not. For ik quant types the AVX2
tile kernels apply (`GGML_CPU_IQK=0` turns them off for comparison). Q3_K, Q5_K, Q6_K, IQ4_XS and the
IQ1/IQ2/IQ3 i-quants use the tiles for batches of 2-7 tokens (per expert for MoE; thresholds in
`iqk-quants.h`). Single-token decode keeps the upstream vec_dot kernels, and 8+ go to the tiled path.

`--expert-ram-mib` on a CPU-only box was slower than plain mmap in our test (9.7 against 13.7 tok/s), so
leave it off unless the model exceeds RAM.

## Check your changes

```sh
llama-bench -m model.gguf -ngl 99 -fa 1 -p 512,4096 -n 128 -r 3 --moe-cache-mib 8192   # baseline
llama-perplexity -m model.gguf -f text.txt --chunks 10 --kl-divergence-base base.bin    # then rerun with --kl-divergence
scripts/quasar-gate.sh --build build --backend <Vulkan0|CUDA0|CPU>                     # correctness and speed gate
```

Change one knob at a time and keep the KLD check: routing and placement never change the math, but a
different quant type does.


### Cross-fork speed check

Run this after a sync with a model both binaries support. The gate compares F16 and Q8_0 prompt processing and decode on the same device. It also checks Quasar against its own saved baselines, including Turbo3. A missing or mismatched peer result fails the check. Use a separate log directory per peer.

```sh
scripts/quasar-gate.sh --build build --backend CUDA0 --model model.gguf --no-correctness \
    --peer-bench ../llama.cpp/build/bin/llama-bench --log-dir build/vs-upstream --reps 5
```

The default allowed slowdown is 5%. The peer check never writes baselines. Use a separate quality check before deployment.
