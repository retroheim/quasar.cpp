<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/banner-dark.svg">
    <img src="docs/quasar/assets/banner.svg" alt="Quasar: huge models on the hardware you already have" width="1280" height="320">
  </picture>

### LLM inference for huge models on hardware you already own

<sub><em>Ternary weights. Compressed KV. Experts that live where they run fastest.</em></sub>

<br/>

[![Based on llama.cpp](https://img.shields.io/badge/based_on-llama.cpp-cba6f7?style=for-the-badge&labelColor=11111b)](https://github.com/ggml-org/llama.cpp)
[![CUDA sm_86](https://img.shields.io/badge/CUDA-sm__86-a6e3a1?style=for-the-badge&logo=nvidia&logoColor=white&labelColor=11111b)](docs/quasar/P0-BENCH.md)
[![Vulkan RDNA4](https://img.shields.io/badge/Vulkan-RDNA4-f38ba8?style=for-the-badge&logo=vulkan&logoColor=white&labelColor=11111b)](docs/quasar/LOCAL-SERVING.md)
[![CPU AVX2](https://img.shields.io/badge/CPU-AVX2-fab387?style=for-the-badge&labelColor=11111b)](#-kernels)
[![License: MIT](https://img.shields.io/badge/License-MIT-89b4fa?style=for-the-badge&labelColor=11111b)](LICENSE)
[![Status](https://img.shields.io/badge/status-pre--validation-f9e2af?style=for-the-badge&labelColor=11111b)](#-status)

<br/>

**`aurora` · 2× RTX 3090 + RTX A4000 · Ryzen 9 5950X · 128 GB DDR4 · Optane + 4 TB NVMe**
<br/>
**`helios` · Radeon RX 9070 XT (RDNA4, 16 GB) · Ryzen 9 5950X · 80 GB DDR4`**

<br/>

<a href="#-what-is-quasar">What is Quasar</a> · <a href="#-key-features">Features</a> · <a href="#-numbers">Numbers</a> · <a href="#-quick-start">Quick start</a> · <a href="#-lineage">Lineage</a> · <a href="#-docs">Docs</a>

</div>

<br/>

## ✦ What is Quasar?

Quasar is a llama.cpp fork that brings the best low-bit, KV-compression and offload work in the
llama.cpp ecosystem into one tree, then adds a **tiered expert residency** system on top, so that
mixture-of-experts models far larger than VRAM run as fast as one specific machine allows.

It merges four lines of work that had drifted apart:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)**, the base, carried through
  **[PrismML](https://github.com/PrismML-Eng/llama.cpp)**, which tracks upstream and adds the
  ternary and 2-bit formats behind the [Bonsai](https://huggingface.co/collections/prism-ml/bonsai-2) models.
- **[TurboQuant](https://github.com/TheTom/llama-cpp-turboquant)**: compressed KV caches, TQ weight
  formats and ConvRot.
- **[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)** ports: the IQ\*\_K quant family
  and its AVX2 CPU kernels.
- Selected **open upstream PRs**, cherry-picked early and built on, so that their eventual merge is
  a no-op sync rather than a conflict.

The goal is narrow: **the most out of fixed hardware.** Quasar does not assume a bigger GPU. It
assumes you have the one you have, and it moves weights to wherever they are cheapest to use.

<br/>

## ✦ Key Features

<table>
<tr>
<td width="50%">

### 🪐 Tiered expert residency
- **Four tiers**: VRAM per GPU → pinned host RAM → Optane blob cache → NVMe (GGUF read directly)
- **GPU-first expert matmuls** through per-expert pointer tables; a missed expert is read
  zero-copy, uploaded, or computed on the CPU, whichever the **cost model** says is faster
- **io_uring + O_DIRECT** reads, 4 KiB-aligned buffer pool, `pread` fallback
- **Wave prefill**: a batch that touches more experts than fit is processed in waves, each expert
  loaded once
- **Prefetch** from router lookahead plus temporal reuse; recency + router-score eviction
- **One offload interface** shared with upstream's `llama_moe_cache`

</td>
<td width="50%">

### 🧊 Quantization
- **PrismML ternary / 2-bit**: `PTQ1_0`, `PQ2_0` (group-128), upstream `Q1_0`, `Q2_0`
- **ik_llama**: `Q6_0`, `IQ2_K`…`IQ6_K`, `IQ*_KS`, `IQ4_KSS`, `IQ2_KL` at ik's type IDs, so ik
  GGUFs load unchanged
- **TurboQuant weights**: `TQ3_1S`, `TQ4_1S`, ConvRot `Q8/Q5/Q6_CR`
- **Quant-mix planner**: machine + model → a per-tensor plan, a `llama-quantize` command and
  server flags sized to your tiers

</td>
</tr>
<tr>
<td width="50%">

### 🗜️ KV cache
- **TurboQuant** `turbo2`…`turbo6` KV types (WHT + PolarQuant)
- Auto-asymmetric policy for high-GQA models (q8_0 K + turbo V)
- Upstream attention rotation for q8_0/q4_0 KV, skipped for turbo types
- Fused turbo MMA flash-attention decode on CUDA

</td>
<td width="50%">

### ⚙️ Kernels
- **CUDA**: expert tables in MMVQ/MMQ/MMVF with fused gate/up+GLU, ik types in MMQ,
  capture-always CUDA-graph prefill (opt-in)
- **Vulkan**: ~2× PTQ1_0 prefill on RDNA4, fused GDN gates, RDNA4 coopmat subgroup pinning,
  opt-in command-buffer replay
- **CPU**: ik_llama AVX2 tile kernels, an iqk MoE kernel for the CPU miss path
- **Upstream PRs in tree**: pipeline parallelism with host experts (#29963), moe-trace,
  Vulkan MoE cache fix

</td>
</tr>
<tr>
<td width="50%">

### 🚀 Serving
- Speculative decoding: MTP heads, n-gram, DFlash, suffix-tree, combinable
- `--spec-draft-max-slots` turns drafting off when enough slots are busy that it stops paying
- Prompt-cache reuse with checkpoints for hybrid linear-attention models
- `scripts/quasar-serve-bonsai.sh`: measured-best launch configs

</td>
<td width="50%">

### 🧭 Keeping up with upstream
- `scripts/sync-upstreams.sh`: PrismML first, then TurboQuant; watches ik_llama, InferSSD and a
  list of open upstream PRs
- `scripts/quasar-gate.sh`: correctness + speed gate against stored per-host baselines
- [`PATCH-SURFACE.md`](docs/quasar/PATCH-SURFACE.md): every upstream file we touch, why, and who
  wins a conflict
- `git rerere` records every conflict resolution

</td>
</tr>
</table>

<br/>

## ✦ How residency works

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

Routing never changes the math: residency on or off gives identical logits on the DeepSeek-V4.1
and Kimi K3 test models, for every tested batch size and with each route forced. The one
deliberate exception is the opt-in `--moe-stream-skip-weight`, which drops low-weight misses.

<br/>

## ✦ Numbers

Measured on **helios** (RX 9070 XT, Vulkan) with [Ternary Bonsai 2](https://huggingface.co/collections/prism-ml/bonsai-2),
against stock PrismML on the same machine. KLD against stock ≈ 0 throughout.

| Model | Prefill pp512 | Decode tg128 | vs stock PrismML |
|---|---:|---:|---|
| Bonsai 2 27B `PTQ1_0` | **~965 t/s** | ~49 tok/s | prefill **2.1×** (440 → 965) |
| Bonsai 2 27B `PQ2_0` | ~1,139 t/s | ~46 tok/s | parity |
| Bonsai 2 9B `PQ2_0` + MTP + n-gram, codegen | ~3,470 t/s | **~155–185 tok/s** | decode **1.7×** over plain |

Prompt-cache reuse on a shared 8.4k-token repo context: time to first token **2.8 s → 0.31 s**.

> [!NOTE]
> The CUDA paths (expert residency, fused turbo decode, ik MMQ, CUDA-graph prefill) compile for
> sm_86 and pass every CPU-side bit-exactness test, but **have not yet run on the 3090s**.
> Numbers for DeepSeek-V4.1-Flash on aurora come from the
> [P0 benchmark](docs/quasar/P0-BENCH.md) during server bring-up. Until then, treat CUDA
> performance as unmeasured.

<br/>

## ✦ Quick start

**Build** (pick one backend):

```bash
# CUDA (RTX 30-series: sm_86)
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_IO_URING=ON
# Vulkan (RDNA4 and others)
cmake -B build -DGGML_VULKAN=ON -DLLAMA_IO_URING=ON
cmake --build build -j
```

**Fast local codegen worker** (Bonsai 2 9B with MTP, reasoning off):

```bash
scripts/quasar-serve-bonsai.sh 9b      # :8091
scripts/quasar-serve-bonsai.sh both    # 9B on :8091 + 27B on :8092, one 16 GB GPU
```

**A model bigger than VRAM**, with experts tiered across GPUs, RAM and Optane:

```bash
llama-server -m DeepSeek-V4.1-Flash.gguf -ngl 99 \
    --moe-cache-mib 18000 \
    --expert-ram-mib 90000 \
    --expert-blob-dir /mnt/optane/experts --expert-blob-mib 100000 \
    --prefetch-experts
```

**Let the planner size it for you:**

```bash
python3 tools/quant-plan/llama-quant-plan.py \
    --hw tools/quant-plan/hardware/quasar-server.json \
    --hf-config tools/quant-plan/models/deepseek-v4.1-flash.json --profile balanced
```

Which ternary GGUF to use: `*-PQ2_0.gguf` (group-128, id 142) and `*-PTQ1_0.gguf` (id 143) are
native here. Official group-64 `Q2_0` (id 42) also loads. Legacy files that stored group-128 at
id 42 are detected and rejected with a hint.

<br/>

## ✦ Lineage

| Source | What Quasar takes | License |
|---|---|---|
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | The base; carried in through PrismML | MIT |
| [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) | Ternary/2-bit formats, FWHT, Hopper kernels, GDN replay, upstream tracking | MIT |
| [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) | TurboQuant KV, TQ weights, ConvRot, kv-stream | MIT |
| [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | IQ\*\_K quants, AVX2 iqk kernels, suffix-tree speculation, sweep-bench | MIT |
| [wici-ai/inferssd](https://github.com/wici-ai/inferssd) | SSD expert streaming ideas: io_uring reader, slot table, staging | Apache-2.0 |
| [alesha-pro/llama.cpp](https://github.com/alesha-pro/llama.cpp) | Capture-always CUDA-graph prefill | MIT |
| Upstream PRs #28544, #29963, #31114 | Cherry-picked ahead of merge | MIT |
| FATE, KoboldCpp | Ideas only, via clean-room specs: no AGPL code in this tree | — |

<br/>

## ✦ Docs

| Doc | What it covers |
|---|---|
| [LOCAL-SERVING.md](docs/quasar/LOCAL-SERVING.md) | Speculative decoding, slots, prompt cache: measured configs for Bonsai 2 |
| [QUANT-PLANNER.md](docs/quasar/QUANT-PLANNER.md) | Sizing a model's quant mix to your tiers |
| [P0-BENCH.md](docs/quasar/P0-BENCH.md) | Server-day baseline: quasar vs upstream vs ik_llama vs InferSSD |
| [CUDA-PREFILL-GRAPHS.md](docs/quasar/CUDA-PREFILL-GRAPHS.md) | CUDA-graph prefill: how it works, how to validate |
| [VULKAN-RDNA4-MATMUL-TUNING.md](docs/quasar/VULKAN-RDNA4-MATMUL-TUNING.md) | What was tried on RDNA4 matmul, and what was real |
| [UPSTREAM-PR-ALIGNMENT.md](docs/quasar/UPSTREAM-PR-ALIGNMENT.md) | Which open upstream PRs we build on, and how |
| [PATCH-SURFACE.md](docs/quasar/PATCH-SURFACE.md) | Every upstream file we change, why, and the type-ID ABI table |

Upstream llama.cpp documentation still applies: [build](docs/build.md),
[server](tools/server/README.md), [speculative decoding](docs/speculative.md).

<br/>

## ✦ Status

| Area | State |
|---|---|
| CPU + Vulkan | Built, tested, benchmarked on real models |
| CUDA sm_86 | Compiles clean; awaiting first run on aurora |
| Expert residency | Bit-exact on the test models for every route; awaiting a real MoE run |
| Upstream sync | PrismML + TurboQuant merged Nov 2026; ggml/master via PrismML |

<br/>

<div align="center">
<sub>MIT licensed, like the llama.cpp it is built on. Copyright notices of every upstream are kept in their files.</sub>
</div>
