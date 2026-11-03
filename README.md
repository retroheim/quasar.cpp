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
[![CPU AVX2](https://img.shields.io/badge/CPU-AVX2-fab387?style=for-the-badge&labelColor=11111b)](#-key-features)
[![License: MIT](https://img.shields.io/badge/License-MIT-89b4fa?style=for-the-badge&labelColor=11111b)](LICENSE)
[![Status](https://img.shields.io/badge/status-pre--validation-f9e2af?style=for-the-badge&labelColor=11111b)](#-status)

<br/>

**`aurora` · 2× RTX 3090 + RTX A4000 · Ryzen 9 5950X · 128 GB DDR4 · Optane + 4 TB NVMe**
<br/>
**`helios` · Radeon RX 9070 XT (RDNA4, 16 GB) · Ryzen 9 5950X · 80 GB DDR4**

<br/>

<a href="#-why-quasar">Why</a> · <a href="#-how-it-works">How it works</a> · <a href="#-key-features">Features</a> · <a href="#-numbers">Numbers</a> · <a href="#-quick-start">Quick start</a> · <a href="#-lineage">Lineage</a> · <a href="#-roadmap">Roadmap</a>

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
470 GB at a practical quant. A strong home server has maybe 64 GB of VRAM and 128 GB of RAM. Stock
llama.cpp can run such a model, but the experts end up behind `mmap`, the page cache thrashes,
and decode crawls at one to three tokens a second.

The fixes exist, scattered across forks that no longer merge with each other. PrismML has the
ternary formats, TurboQuant has the compressed KV caches, ik_llama has the quant family and CPU
kernels, InferSSD streams experts from SSD, and open upstream PRs carry the rest. Each of them
solves one piece of the problem, and each one drifts further from the others every week.

**Quasar puts them in one tree and adds the missing piece:** a residency system that treats every
GPU, the host RAM, an Optane drive and the NVMe as one ladder of caches, and keeps each expert on
the fastest rung that has room for it.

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
  <img src="docs/quasar/assets/tiers.svg" alt="Expert tiers on aurora: VRAM 64 GB at about 936 GB/s, pinned DDR4 about 100 GB at 50 GB/s, Optane about 110 GB at 2 GB/s, NVMe 4 TB at 5 GB/s" width="100%">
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
- **ik_llama family**: `Q6_0`, `IQ2_K`…`IQ6_K`, `IQ*_KS`, `IQ4_KSS`, `IQ2_KL` at ik's type IDs,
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
- Auto-asymmetric policy for high-GQA models: q8_0 K with turbo V
- Upstream attention rotation for q8_0/q4_0 KV, skipped for turbo types
- Fused turbo MMA flash-attention decode on CUDA

</td>
<td width="50%" valign="top">

### ⚙️ Kernels
- **CUDA**: expert tables in MMVQ / MMQ / MMVF with fused gate/up + GLU, ik types in MMQ,
  capture-always CUDA-graph prefill (opt-in)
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

`llama-bench -fa 1 -r 3..5` on an RX 9070 XT under RADV; codegen numbers from 4.2k-token
repo-context prompts with 384-token answers (`scripts/quasar-codegen-bench.py`). KL divergence
against stock PrismML is ≈ 0 for every quasar change measured here. Details in
[LOCAL-SERVING.md](docs/quasar/LOCAL-SERVING.md).

</details>

> [!NOTE]
> The CUDA paths (expert residency, fused turbo decode, ik MMQ, CUDA-graph prefill) compile for
> sm_86 and pass every CPU-side bit-exactness test, but **have not run on the 3090s yet**.
> DeepSeek-V4.1-Flash numbers on aurora come from the [P0 benchmark](docs/quasar/P0-BENCH.md)
> during server bring-up. Until then, treat CUDA performance as unmeasured.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/quasar/assets/divider-dark.svg">
  <img src="docs/quasar/assets/divider.svg" alt="" width="100%">
</picture>

## ✦ Quick start

**Build** (pick a backend):

```bash
# NVIDIA RTX 30-series (sm_86)
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_IO_URING=ON
# AMD RDNA4 and other Vulkan GPUs
cmake -B build -DGGML_VULKAN=ON -DLLAMA_IO_URING=ON
cmake --build build -j
```

**A local coding worker** on one 16 GB GPU, OpenAI-compatible:

```bash
scripts/quasar-serve-bonsai.sh 9b      # Bonsai 2 9B, MTP + n-gram drafting, reasoning off  → :8091
scripts/quasar-serve-bonsai.sh both    # 9B on :8091 + 27B (reasoning on) on :8092
```

```bash
curl -s localhost:8091/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a C function that clamps x to [lo, hi]."}]
}' | jq -r '.choices[0].message.content'
```

**A model far bigger than VRAM**, experts tiered across GPUs, RAM and Optane:

```bash
llama-server -m DeepSeek-V4.1-Flash.gguf -ngl 99 \
    --moe-cache-mib 18000 \
    --expert-ram-mib 90000 \
    --expert-blob-dir /mnt/optane/experts --expert-blob-mib 100000 \
    --prefetch-experts
```

**Let the planner size the quant mix and flags for your machine:**

```bash
python3 tools/quant-plan/llama-quant-plan.py \
    --hw tools/quant-plan/hardware/quasar-server.json \
    --hf-config tools/quant-plan/models/deepseek-v4.1-flash.json --profile balanced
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

ik_llama GGUFs with `IQ*_K`, `IQ*_KS` or `IQ2_KL` tensors load unchanged.

</details>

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
| CUDA sm_86 | 🟡 Compiles clean; first run on aurora pending |
| Expert residency | 🟡 Bit-exact on test models for every route; first real MoE run pending |
| Upstream sync | ✅ PrismML + TurboQuant merged Nov 2026; ggml/master arrives through PrismML |

## ✦ Roadmap

- [x] One tree: PrismML + TurboQuant + ik_llama ports + upstream PRs
- [x] Tiered expert residency P1–P4: catalog, tiers, pointer tables, cost model, wave prefill, prefetch
- [x] Local serving on RDNA4: ternary prefill, MTP + n-gram drafting, prompt cache
- [ ] Server bring-up on aurora: kernel tests, single and multi-GPU, DeepSeek-V4.1-Flash P0 baseline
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
