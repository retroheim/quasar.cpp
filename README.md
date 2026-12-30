<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/banner-dark.svg">
    <img src="docs/quasar/assets/banner.svg" alt="Quasar: huge models on the hardware you already have" width="1280" height="320">
  </picture>

### LLM inference for huge models on hardware you already own

<sub><em>Ternary weights. Compressed KV. Experts that live where they run fastest.</em></sub>

<br/>

[![Based on llama.cpp](https://img.shields.io/badge/based_on-llama.cpp-cba6f7?style=for-the-badge&labelColor=11111b)](https://github.com/ggml-org/llama.cpp)
[![CUDA compiles](https://img.shields.io/badge/CUDA-compiles-a6e3a1?style=for-the-badge&logo=nvidia&logoColor=white&labelColor=11111b)](docs/quasar/SUPPORT-MATRIX.md)
[![Vulkan tested](https://img.shields.io/badge/Vulkan-tested-f38ba8?style=for-the-badge&logo=vulkan&logoColor=white&labelColor=11111b)](docs/quasar/SUPPORT-MATRIX.md)
[![CPU AVX2](https://img.shields.io/badge/CPU-AVX2-fab387?style=for-the-badge&labelColor=11111b)](docs/quasar/SUPPORT-MATRIX.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-89b4fa?style=for-the-badge&labelColor=11111b)](LICENSE)
[![Status](https://img.shields.io/badge/status-pre--validation-f9e2af?style=for-the-badge&labelColor=11111b)](#-status)

<br/>

**Linux first** · **Vulkan, CUDA and CPU** · **one 16 GB GPU to a multi-GPU server**
<br/>
<sub>Developed on an AMD desktop (RX 9070 XT, 16 GB, a 16-core AVX2 desktop CPU) and a multi-GPU server (2× RTX 3090 + RTX A4000, 128 GB RAM, Optane + NVMe). See <a href="#-reference-rigs">reference rigs</a> for what to expect on yours.</sub>

<br/>

<a href="#-why-quasar">Why</a> · <a href="#-how-it-works">How it works</a> · <a href="#-key-features">Features</a> · <a href="#-numbers">Numbers</a> · <a href="#-reference-rigs">Rigs</a> · <a href="#-quick-start">Quick start</a> · <a href="#-tuning-for-your-rig">Tuning</a> · <a href="#-support-matrix">Support</a> · <a href="#-lineage">Lineage</a> · <a href="#-roadmap">Roadmap</a>

<br/><br/>

<table>
<tr>
<td align="center" width="20%"><h2>2.2×</h2><sub>ternary prefill vs<br/>stock PrismML</sub></td>
<td align="center" width="20%"><h2>185</h2><sub>tok/s local codegen<br/>on one 16 GB GPU</sub></td>
<td align="center" width="20%"><h2>9×</h2><sub>faster first token<br/>on reused context</sub></td>
<td align="center" width="20%"><h2>4</h2><sub>expert tiers<br/>VRAM → NVMe</sub></td>
<td align="center" width="20%"><h2>24</h2><sub>low-bit weight and KV<br/>formats beyond upstream</sub></td>
</tr>
</table>

<sub>Measured on an RX 9070 XT with Ternary Bonsai 2 · CUDA figures pending server bring-up</sub>

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

## ✦ Why Quasar

Frontier-class open models are mixtures of experts, and they are big. DeepSeek-V4.1-Flash is about
470 GB at a practical quant, and even 30B-class MoEs overflow a 16 GB card. A typical enthusiast box
has 16 to 64 GB of VRAM and 64 to 128 GB of RAM. Stock llama.cpp can run such a model, but the
experts end up behind `mmap`, the page cache thrashes, and decode crawls.

The fixes exist, scattered across forks that no longer merge with each other. PrismML has the
ternary formats, TurboQuant has the compressed KV caches, ik_llama has the quant family and CPU
kernels, InferSSD streams experts from SSD, and open upstream PRs carry the rest. Each of them
solves one piece of the problem, and each one drifts further from the others every week.

**Quasar puts them in one tree and adds the missing piece:** a residency system that treats every
GPU, the host RAM, an optional fast SSD (Optane or a second NVMe) and the model file as one ladder
of caches, and keeps each expert on the fastest rung that has room for it. You size the rungs for
your machine; nothing is tied to one GPU vendor, GPU count or drive.

<br/>

## ✦ How it works

Three ideas, applied everywhere:

| | Idea | In practice |
|:-:|---|---|
| 🪐 | **Put every byte where it is cheapest to use** | Hot experts compute in VRAM. Warm ones are read zero-copy from pinned RAM or computed on the CPU. Cold ones stream from Optane and NVMe ahead of need. |
| 🧊 | **Make the bytes smaller** | Ternary and IQ\*\_K experts fit two to four times more of a model into the fast tiers; TurboQuant KV hands VRAM back to experts. |
| 🎯 | **Never change the math** | Every route is bit-exact with residency off. Speed comes from placement and kernels, not from approximation. |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/tiers-dark.svg">
  <img src="docs/quasar/assets/tiers.svg" alt="Example rig (the multi-GPU host): VRAM 64 GB at about 936 GB/s, pinned DDR4 about 100 GB at 50 GB/s, Optane about 110 GB at 2 GB/s, NVMe 4 TB at 5 GB/s" width="100%">
</picture>

For each routed expert, a cost model measured at startup picks the cheapest way to get the work
done:

```mermaid
flowchart LR
    R["router picks experts"] --> T{"in VRAM?"}
    T -- yes --> G["GPU matmul<br/>via pointer table"]
    T -- no --> C{"cost model"}
    C -- "pinned RAM, cheap read" --> Z["GPU reads<br/>zero-copy over PCIe"]
    C -- "busy expert, big batch" --> U["upload to VRAM<br/>then GPU"]
    C -- "few tokens" --> P["CPU computes<br/>AVX2 iqk kernel"]
    P -. miss in RAM .-> O["Optane blob cache"] -. miss .-> N["NVMe GGUF<br/>io_uring O_DIRECT"]
    G & Z & U & P --> S["sum → next layer"]
```

Residency on or off gives identical logits on the DeepSeek-V4.1 and Kimi K3 test models, for every
tested batch size and with each route forced. The one deliberate exception is the opt-in
`--moe-stream-skip-weight`, which drops low-weight misses.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

## ✦ Key Features

<table>
<tr>
<td width="50%" valign="top">

### 🪐 Tiered expert residency
- **Four tiers**: VRAM per GPU → pinned host RAM → Optane blob cache → NVMe, GGUF read directly
- **GPU-first expert matmuls** through per-expert pointer tables, with no host sync per layer
- **Cost model** per expert and per batch: zero-copy read, upload, or CPU compute
- **io_uring + O_DIRECT** reads into a 4 KiB-aligned pool, with a `pread` fallback
- **Wave prefill**: a batch that needs more experts than fit is split so each expert loads once
- **Prefetch** from router lookahead and temporal reuse; recency + router-score eviction
- **One offload interface** shared with upstream's `llama_moe_cache`

</td>
<td width="50%" valign="top">

### 🧊 Quantization
- **PrismML ternary / 2-bit**: `PTQ1_0`, `PQ2_0` (group-128), upstream `Q1_0`, `Q2_0`
- **ik_llama family**: `Q6_0`, `IQ2_K`…`IQ6_K`, `IQ*_KS`, `IQ4_KSS`, `IQ2_KL`, trellis `IQ1_KT`…`IQ4_KT` at ik's type IDs,
  so ik GGUFs load unchanged; checked byte-for-byte against an ik build
- **TurboQuant weights**: `TQ3_1S`, `TQ4_1S`, ConvRot `Q8/Q5/Q6_CR`
- **Quant-mix planner**: machine + model → per-tensor plan, `llama-quantize` command and server
  flags sized to your tiers

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🗜️ KV cache
- **TurboQuant** `turbo2`…`turbo6` KV types (Walsh-Hadamard rotation + PolarQuant)
- [Recommended compression preset](docs/KV-cache-quantization.md#usage) for compatible CPU and CUDA models: `--turbo-kv` (Turbo6 K, Turbo4 V). F16 remains the default.
- Auto-asymmetric policy for high-GQA models: q8_0 K with turbo V
- Upstream attention rotation for q8_0/q4_0 KV, skipped for turbo types
- Fused turbo MMA flash-attention decode on CUDA

</td>
<td width="50%" valign="top">

### ⚙️ Kernels
- **CUDA**: expert tables in MMVQ / MMQ / MMVF with fused gate/up + GLU, ik types in MMQ,
  capture-always CUDA-graph prefill (opt-in)
- **CUDA, ternary**: tensor core kernels for `PTQ1_0` on sm_86 Ampere cards, see
  [`CUDA-TERNARY-SPEED.md`](docs/quasar/CUDA-TERNARY-SPEED.md)
- **Vulkan**: 2× faster `PTQ1_0` prefill on RDNA4, fused gated-delta-net gates, RDNA4 coopmat
  subgroup pinning, opt-in command-buffer replay
- **CPU**: ik_llama AVX2 tile kernels (10–30× over the scalar path for ik types) and an iqk MoE
  kernel on the miss path

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🚀 Serving
- Speculative decoding with MTP heads, n-gram, DFlash and suffix trees, combinable
- `--spec-draft-max-slots` stops drafting once enough slots are busy that it no longer pays
- `--spec-draft-max-batch` shortens the drafts when several slots share one verification pass
- `--spec-ngram-max-batch` gives drafts copied from the context (n-gram, suffix) their own, wider limit
- Prompt-cache reuse with checkpoints for hybrid linear-attention models
- `scripts/quasar-serve-bonsai.sh`: the measured-best launch configs, one command

</td>
<td width="50%" valign="top">

### 🧭 Keeping up with upstream
- `scripts/sync-upstreams.sh` merges PrismML, then TurboQuant, and watches ik_llama, InferSSD and
  a list of open upstream PRs
- `scripts/quasar-gate.sh`: correctness + speed gate against stored per-host baselines
- [`PATCH-SURFACE.md`](docs/quasar/PATCH-SURFACE.md): every upstream file we touch, why, and which
  side wins a conflict
- New work lands as new files behind thin hooks, so syncs stay small

</td>
</tr>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

## ✦ Numbers

The **[Quasar Intelligence Efficiency Score (QIES v1.0)](docs/quasar/INTELLIGENCE-EFFICIENCY.md)** is our primary metric for graded engine comparisons.
QIES combines correct answers per joule, per dollar and per VRAM GB-second, with upstream llama.cpp at 100.
Report the component scores, accuracy and latency alongside QIES. A gain requires a score above 100 with no loss of accuracy or increase in latency.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/bench-dark.svg">
  <img src="docs/quasar/assets/bench.svg" alt="Benchmarks on an RX 9070 XT with Ternary Bonsai 2: 27B PTQ1_0 prefill 440 to 965 tokens/s, PQ2_0 1,064 to 1,139; 9B codegen decode 91 to 154 tokens/s; time to first token on a reused 8.4k context 2.8 s to 0.31 s" width="100%">
</picture>

<details>
<summary><b>Table view and method</b></summary>

<br/>

| Model | Metric | Baseline | quasar.cpp | Gain |
|---|---|---:|---:|---:|
| Bonsai 2 27B `PTQ1_0` | prefill pp512, t/s | 440 (stock PrismML) | 965 | 2.2× |
| Bonsai 2 27B `PQ2_0` | prefill pp512, t/s | 1,064 (stock PrismML) | 1,139 | 1.07× |
| Bonsai 2 27B `PTQ1_0` | decode tg128, tok/s | 46 (stock PrismML) | 49 | parity |
| Bonsai 2 9B `PQ2_0` + MTP | codegen decode, tok/s | 91 (plain) | 154 (MTP + n-gram), 185 when idle | 1.7× |
| Bonsai 2 9B | first token, reused 8.4k ctx, s | 2.8 (cold) | 0.31 (prompt cache) | 9× |
| Qwen3-30B-A3B `IQ4_XS` (16.4 GB, MoE) | prefill pp4096, t/s | 565 (upstream `--moe-cache-mib 8192`, mmap) | 1,225 (residency + cache, pinned load) | 2.2× |
| Qwen3-30B-A3B `IQ4_XS` (16.4 GB, MoE) | decode, tok/s | 40.4 (upstream `--moe-cache-mib 8192`) | 47.6 | 1.18× |

All rows: RX 9070 XT (16 GB, Vulkan/RADV) on a 16-core AVX2 desktop CPU, desktop sharing the GPU, `llama-bench -fa 1 -r 3..5`; codegen numbers from 4.2k-token
repo-context prompts with 384-token answers (`scripts/quasar-codegen-bench.py`). KL divergence
against stock PrismML is ≈ 0 for every quasar change measured here. Details in
[LOCAL-SERVING.md](docs/quasar/LOCAL-SERVING.md).

</details>

The [Qwen3 0.6B CPU comparison](docs/quasar/QWEN3-CPU-2026-12-22.md) covers upstream llama.cpp and Quasar with identical weights, including output quality and raw timing samples.

> [!NOTE]
> The CUDA paths (expert residency, fused turbo decode, ik MMQ, CUDA-graph prefill) compile and
> pass every CPU-side bit-exactness test, but **have not run on any NVIDIA GPU yet**. All
> measured numbers above are from one AMD/Vulkan machine. CUDA numbers will come from the
> [P0 benchmark](docs/quasar/P0-BENCH.md) during server bring-up. Until then, treat CUDA
> performance as unmeasured.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

## ✦ Reference rigs

Quasar is tuned on two machines, and the knobs are meant for others. Find the closest class to your
box; the last column is where to read more. "Expect" is what the design predicts, and only the
Vulkan single-GPU row has measurements behind it.

| Rig class | Expect | Start with | Read |
|---|---|---|---|
| **One 16 GB GPU, 64 GB RAM** (the AMD host class) | Models up to ~16 GB run fully on GPU; 30B-class MoEs run with experts in RAM and a VRAM cache. Measured: Qwen3-30B IQ4_XS 47.6 tok/s decode, 1,225 t/s prefill. | `-ngl 99 -ot exps=CPU --moe-cache-mib <≤ free VRAM>` plus `--expert-ram-mib` | [TUNING.md](docs/quasar/TUNING.md#one-16-gb-gpu-64-gb-ram) |
| **2 to 4 consumer NVIDIA GPUs, 128 GB RAM, NVMe** (the multi-GPU host class) | The target of the residency work: experts spread over every GPU's VRAM, then RAM, then NVMe. Compiles; **not yet run**. | `--moe-cache-mib` per device, `--expert-ram-mib`, optional `--expert-blob-dir` | [TUNING.md](docs/quasar/TUNING.md#two-to-four-nvidia-gpus-128-gb-ram), [P0-BENCH.md](docs/quasar/P0-BENCH.md) |
| **AMD RDNA GPU (Vulkan), 24 GB class** | Same model as the 16 GB case, more VRAM for experts. Vulkan has no expert tables, so VRAM caching goes through the upstream MoE cache; the RAM and SSD tiers still apply. Tested on RDNA4 only. | as above, `--moe-cache-mib` | [TUNING.md](docs/quasar/TUNING.md#amd-rdna-gpu-vulkan), [VULKAN-RDNA4-MATMUL-TUNING.md](docs/quasar/VULKAN-RDNA4-MATMUL-TUNING.md) |
| **CPU only** | Works through the CPU expert path with AVX2 kernels; decode is set by memory bandwidth. Measured: Qwen3-30B IQ4_XS about 13.7 tok/s with `-ngl 0` plain mmap on a 16-core AVX2 desktop CPU. | `-ngl 0 -t <physical cores>` | [TUNING.md](docs/quasar/TUNING.md#cpu-only), [CPU-THREADING.md](docs/quasar/CPU-THREADING.md) |
| **Apple / Metal** | Apple CI runs top-k and depthwise convolution on a virtual Metal device. Turbo and ternary kernels still need runtime validation. | n/a | [SUPPORT-MATRIX.md](docs/quasar/SUPPORT-MATRIX.md) |

Backend and feature status for every cell is in the [support matrix](#-support-matrix).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

## ✦ Quick start

**Build**, picking the backend that matches your GPU:

```bash
# NVIDIA (set the architecture list for your cards; only sm_86 has been compiled and tuned here)
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86" -DLLAMA_IO_URING=ON
# AMD, Intel and other Vulkan GPUs (RDNA4 is the tested one)
cmake -B build -DGGML_VULKAN=ON -DLLAMA_IO_URING=ON
# CPU only
cmake -B build -DLLAMA_IO_URING=ON
cmake --build build -j
```

`LLAMA_IO_URING` needs liburing on Linux. Without it, or on other systems, expert reads fall back to
`pread` on a thread pool. The io_uring and pinned-memory paths target Linux. See the [support matrix](docs/quasar/SUPPORT-MATRIX.md) for backend coverage.

**A local coding worker** on one 16 GB GPU, OpenAI-compatible (Ternary Bonsai 2 models from
[Hugging Face](https://huggingface.co/collections/prism-ml/bonsai-2)):

```bash
scripts/quasar-serve-bonsai.sh 9b      # Bonsai 2 9B, MTP + n-gram drafting, reasoning off  → :8091
scripts/quasar-serve-bonsai.sh both    # 9B on :8091 + 27B (reasoning on) on :8092
```

```bash
curl -s localhost:8091/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a C function that clamps x to [lo, hi]."}]
}' | jq -r '.choices[0].message.content'
```

`TQ3_4S` (3.50 bpw) is `TQ3_1S` with four 32-value sub-blocks sharing one fp16 scale and 6-bit sub-scales. It is a `llama-quantize` target (`llama-quantize model-f16.gguf model-tq3_4s.gguf TQ3_4S`) with CPU and CUDA/HIP kernels (fused decode, and int8 MMQ prefill on CDNA, RDNA2 and RDNA3; `GGML_TQ_MMQ=0` turns it off). Metal, Vulkan and SYCL do not claim its ops, so they run on the CPU.

**A MoE model bigger than your VRAM.** The measured example, a 16.4 GB 30B MoE on one 16 GB GPU
(see [Numbers](#-numbers)): experts stay in RAM, the GPU keeps a cache of the hot ones.

```bash
llama-server -m Qwen3-30B-A3B-Instruct-2507-IQ4_XS.gguf -ngl 99 \
    --moe-cache-mib 8192 \
    --expert-ram-mib 8000
```

Size `--moe-cache-mib` to what is actually free on the GPU, not to its nameplate (a desktop on the
same GPU can make a bigger cache slower; see [Tuning](#-tuning-for-your-rig)).

**A model far bigger than VRAM and RAM**, experts tiered across GPUs, RAM and a fast SSD. This is a
template, not a measured result; the numbers come from the planner for your hardware:

```bash
llama-server -m big-moe.gguf -ngl 99 \
    --moe-cache-mib 18000 \
    --expert-ram-mib 90000 \
    --expert-blob-dir /mnt/fast-ssd/experts --expert-blob-mib 100000 \
    --prefetch-experts router+temporal
```

**Let the planner size the quant mix and flags for your machine** (describe your rig in a JSON file,
examples in `tools/quant-plan/hardware/`):

```bash
python3 tools/quant-plan/llama-quant-plan.py \
    --hw tools/quant-plan/hardware/single-gpu-16g.json \
    --hf-config tools/quant-plan/models/qwen3-30b-a3b.json --profile balanced
```

<details>
<summary><b>Which ternary GGUF to use</b></summary>

<br/>

| File | Type ID | Notes |
|---|---|---|
| `*-PQ2_0.gguf` | 142 | PrismML group-128 2-bit; native here, fastest prefill |
| `*-PTQ1_0.gguf` | 143 | PrismML group-128 ternary; smallest, 2.2× faster prefill on RDNA4 |
| `*-Q2_0.gguf` (group-64) | 42 | Official upstream format; loads here and on mainline |
| legacy `*-Q2_0.gguf` (group-128 at id 42) | — | Older model repos; detected and rejected with a hint |

ik_llama GGUFs with `IQ*_K`, `IQ*_KS`, `IQ2_KL` or `IQ*_KT` tensors load unchanged (trellis rows must be a multiple of 256).

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

## ✦ Tuning for your rig

The short version. [TUNING.md](docs/quasar/TUNING.md) has worked examples per rig class.

| Knob | What to set | Why |
|---|---|---|
| `--moe-cache-mib` | At most the **free** VRAM left after weights, KV and compute buffers (check `nvidia-smi` / `radeontop` with your desktop running). With several GPUs it is split like the layers, or per device when `--expert-ram-mib` is set. | A cache that spills out of VRAM is silently slower. On a shared 16 GB card, 8 GB gave 40 tok/s and 12 GB gave 18. Quasar clamps to measured free VRAM and warns, but leave headroom. |
| `--moe-cache-policy` | Default `slru`. Try `classlru` if the cache is smaller than about 30% of the experts or you serve several parallel slots, and compare the exit-log hit rate and tg. | Which expert a cache miss evicts. SLRU only knows recency, so a cache smaller than what one ubatch touches in all layers hits 0%; ClassLRU also counts use. In trace simulation +1.4 to +4.6 points hit rate at 10-30% and no collapse below; GPU speed not yet measured, see [IK-TRIAGE-W2-MOE.md](docs/quasar/IK-TRIAGE-W2-MOE.md). |
| `--expert-ram-mib` | The RAM tier: roughly 60 to 80% of RAM you can spare after the OS, other apps and the model's non-expert weights. | It holds warm experts. Too large and the box swaps; the tier references the model's pages when it can, so it does not double memory. |
| `--expert-blob-dir`, `--expert-blob-mib` | Only if you have a second fast SSD (Optane or a spare NVMe). Directory on that drive and a capacity you can spare. | Keeps experts evicted from RAM so the next miss reads the SSD cache instead of the model file. Skip it on a single drive. |
| `-lm` (load mode) | Default `auto`: when the model fits in free RAM with headroom, expert weights load into **pinned** memory so the GPU can DMA from them. Force off with `LLAMA_LOAD_PINNED=0`. | Roughly doubled prefill in our test (565 to 1,163 t/s). Trade-off: slower load (about 23 s for 15.6 GB), and pinned pages cannot be reclaimed or swapped, so they do not show in RSS. |
| `-t` | Physical core count, not SMT threads, for CPU experts. | Decode on the CPU path is memory-bound; 8 and 16 threads gave the same speed, and 32 SMT threads on 16 cores collapsed decode (fixed by a decode thread cap, `GGML_CPU_DECODE_THREADS` overrides). |
| `--prefetch-experts` | `router+temporal` once RAM or SSD tiers are in play. | Loads the next layers' likely experts early. Off by default; measure it on your model. |
| `--expert-opt KEY=VALUE` | Advanced routing and upload tuning (`route`, `upload_mib`, `prefill_min_tokens`, ...). | Defaults come from a startup benchmark. |

**What the cost model measures at startup.** For each GPU the host-to-GPU link rate, and for the CPU
the per-quant-type expert throughput, plus tier read rates. It uses them to pick, per expert and per
batch, between a zero-copy read, an upload and CPU compute. Results are cached in
`$XDG_CACHE_HOME/llama.cpp/expert-cost.txt` (default `~/.cache/llama.cpp/`). Set
`LLAMA_EXPERT_COST_REFRESH=1` after changing hardware, drivers or BIOS settings, and
`LLAMA_EXPERT_COST_SKIP=1` to use built-in defaults.

**When to use the planner.** When a model does not fit your fast tiers at the quant you have. It
turns your rig description and the model into a per-tensor quant plan, a `llama-quantize` command
and matching server flags. Its speeds are bandwidth-model estimates and run optimistic (they assume
a dedicated, fully available GPU); confirm with `llama-bench` and `llama-perplexity
--kl-divergence`. It needs at least one GPU in the hardware file.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

## ✦ Support matrix

Status values mean exactly this. **Tested**: run on real hardware here, or covered by passing
backend-op tests on that backend. **Compiles**: builds clean here but has never run on a GPU.
**Untested**: code exists, never built or run here. **No**: not implemented or reported unsupported.
Everything measured here ran on one AMD RDNA4 + Vulkan machine and one x86 CPU.
[SUPPORT-MATRIX.md](docs/quasar/SUPPORT-MATRIX.md) has the notes and how to check a cell yourself.

| Feature | CPU | CUDA | Vulkan | HIP/ROCm | Metal | SYCL |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Expert residency (RAM/SSD tiers, CPU miss path) | Tested | Compiles | Tested ¹ | Untested | Untested | Untested |
| Expert pointer tables (GPU reads resident experts directly) | Tested | Compiles | No ¹ | Untested | No | No |
| TurboQuant KV (turbo2 to turbo4) | Tested | Compiles | Tested | Untested ² | Untested ³ | Untested |
| TurboQuant KV (turbo5, turbo6) | Tested | Compiles | No | Untested | No | No |
| ik_llama quants (IQ\*\_K, \*\_KS, IQ2\_KL, Q6\_0) | Tested (AVX2) | Compiles | No | Untested | No ⁴ | No |
| PrismML ternary (PQ2\_0, PTQ1\_0) | Tested | Compiles | Tested | Untested | Untested | Untested |
| CUDA-graph prefill (opt-in) | n/a | Compiles | n/a | n/a | n/a | n/a |
| Speculative decoding (MTP, n-gram, draft) | Untested ⁵ | Untested ⁵ | Tested | Untested ⁵ | Untested ⁵ | Untested ⁵ |

<sub>¹ Vulkan has no expert tables: the RAM and SSD tiers run on the CPU and VRAM caching goes through upstream's MoE cache. ² The fused turbo MMA decode kernel is excluded from HIP builds. ³ The Metal build passes CI. Turbo and ternary kernels still need runtime validation. ⁴ Metal reports these types unsupported instead of failing. ⁵ Host-side logic that should be backend independent; only run on Vulkan and CPU.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

## ✦ Lineage

Quasar stands on other people's work, and keeps their copyright notices in their files.

| Source | What Quasar takes | License |
|---|---|---|
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | The base, carried in through PrismML | MIT |
| [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) | Ternary/2-bit formats, FWHT, Hopper kernels, GDN replay, upstream tracking | MIT |
| [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) | TurboQuant KV, TQ weights, ConvRot, kv-stream | MIT |
| [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | IQ\*\_K quants, AVX2 iqk kernels, suffix-tree speculation, sweep-bench | MIT |
| [wici-ai/inferssd](https://github.com/wici-ai/inferssd) | SSD expert streaming: io_uring reader, slot table, staging | Apache-2.0 |
| [alesha-pro/llama.cpp](https://github.com/alesha-pro/llama.cpp) | Capture-always CUDA-graph prefill | MIT |
| Upstream PRs #28544, #29963, #31114 | Cherry-picked ahead of their merge | MIT |
| FATE, KoboldCpp | Ideas only, through clean-room specs; no AGPL code in this tree | — |

<br/>

## ✦ Docs

| Doc | What it covers |
|---|---|
| [TUNING.md](docs/quasar/TUNING.md) | Sizing the cache tiers, load mode and threads for your rig, with worked examples per rig class |
| [SUPPORT-MATRIX.md](docs/quasar/SUPPORT-MATRIX.md) | Backend and feature status with notes, and how to validate a cell yourself |
| [LOCAL-SERVING.md](docs/quasar/LOCAL-SERVING.md) | Speculative decoding, slots and prompt cache, with measured configs for Bonsai 2 |
| [QUANT-PLANNER.md](docs/quasar/QUANT-PLANNER.md) | Sizing a model's quant mix to your tiers |
| [P0-BENCH.md](docs/quasar/P0-BENCH.md) | Server-day baseline: quasar vs upstream vs ik_llama vs InferSSD |
| [CUDA-PREFILL-GRAPHS.md](docs/quasar/CUDA-PREFILL-GRAPHS.md) | CUDA-graph prefill: how it works and how to validate it |
| [VULKAN-RDNA4-MATMUL-TUNING.md](docs/quasar/VULKAN-RDNA4-MATMUL-TUNING.md) | What was tried on RDNA4 matmul, and which gains were real |
| [UPSTREAM-PR-ALIGNMENT.md](docs/quasar/UPSTREAM-PR-ALIGNMENT.md) | The open upstream PRs Quasar builds on, and how |
| [PATCH-SURFACE.md](docs/quasar/PATCH-SURFACE.md) | Every upstream file Quasar changes, why, and the type-ID ABI table |

Upstream llama.cpp documentation still applies: [build](docs/build.md),
[server](tools/server/README.md), [speculative decoding](docs/speculative.md).

<br/>

## ✦ Status

| Area | State |
|---|---|
| CPU + Vulkan | ✅ Built, tested and benchmarked on real models |
| CUDA | 🟡 Compiles clean (sm_86 targeted); first run on an NVIDIA GPU pending |
| Expert residency | 🟡 Bit-exact on test models for every route; verified on a real 30B MoE on Vulkan, CUDA expert tables and multi-GPU not yet run |
| Upstream sync | ✅ PrismML + TurboQuant merged Nov 2026; ggml/master arrives through PrismML |

## ✦ Roadmap

- [x] One tree: PrismML + TurboQuant + ik_llama ports + upstream PRs
- [x] Tiered expert residency P1–P4: catalog, tiers, pointer tables, cost model, wave prefill, prefetch
- [x] Local serving on RDNA4: ternary prefill, MTP + n-gram drafting, prompt cache
- [ ] Server bring-up on the multi-GPU host: kernel tests, single and multi-GPU, DeepSeek-V4.1-Flash P0 baseline
- [ ] Multi-GPU expert placement sized from measured link speed and hit-rate curves
- [ ] One memory budget across KV, experts and compute buffers
- [ ] Expert parallelism: one layer's experts spread across GPUs
- [ ] Vulkan VRAM tier for expert residency

<br/>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

<sub>MIT licensed, like the llama.cpp it is built on.</sub>

</div>
