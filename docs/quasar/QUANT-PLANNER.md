# llama-quant-plan

`tools/quant-plan/llama-quant-plan.py` turns "this machine + this model" into a quantization plan and a
residency configuration. It picks per-tensor-class quant types so the hot part of a MoE model lands in the
fast tiers, estimates decode speed from a bandwidth model, and prints ready-to-run `llama-quantize` and
`llama-server` commands.

It is a planning aid. Every speed and quality number it prints is an estimate; confirm with `llama-bench`
and `llama-perplexity --kl-divergence` on the target machine.

## Usage

```sh
# from a GGUF (tensor list and metadata only, no weights are read)
python3 tools/quant-plan/llama-quant-plan.py --gguf model.gguf --profile balanced

# from a Hugging Face config, for a model that is not converted yet
python3 tools/quant-plan/llama-quant-plan.py --hf-config tools/quant-plan/models/deepseek-v4.1-flash.json --profile aggressive

# options
#   --hw FILE           hardware description (default: hardware/quasar-server.json)
#   --profile           aggressive | balanced | quality
#   --ctx N / -np N     context per sequence and parallel sequences (sizes the KV cache)
#   --hit-alpha A       LRU hit curve exponent (see below)
#   --cpu-cost-cache F  per-type CPU rates measured by llama-expert-cost (default ~/.cache/llama.cpp/expert-cost.txt)
#   --source-gguf/--out file names used in the printed quantize command
#   --json              machine-readable output
```

Standard library only: it does not need numpy or gguf-py.

## What it decides

| Class | Contents | Choice |
|---|---|---|
| routed | `ffn_{up,gate,down,gate_up}_exps` | fastest type whose estimated KLD is within the profile |
| shared, attention, embed, output, other | everything read on every token | profile's dense ladder, lowered until the dense part leaves at least 20% of VRAM for KV and experts |
| lookup | Engram / per-layer token embedding / n-gram tables | `q4_K`, left on the lazy/mmap path (a few rows per token) |
| small | norms, router, biases | `f32` |
| KV cache | | most precise of f16, q8_0, turbo4, turbo3, turbo2 that stays under 10% of VRAM (25% for dense models) |

Profiles cap the estimated routed-expert KLD: `aggressive` 0.15, `balanced` 0.06, `quality` 0.02. The KLD
table in the script is a rough guide assembled from public ik_llama.cpp, llama.cpp and PrismML material,
not a measurement of any particular model.

Ternary formats (PQ2_0, PTQ1_0, Q2_0) are offered only for ternary-trained models (detected from the
model name or the tensor types). For a ternary dense model the plan keeps the source weights, since
re-quantizing them would only lose precision.

## Placement and speed model

- **Layer split (`-ts`)**: the expert VRAM tier flag is one size per device, so the split gives every GPU the
  same free VRAM after its share of dense weights and KV. If a small card cannot reach that size without
  losing all of its layers, the split falls back to proportional, because an expert tier only helps on a GPU
  that owns layers.
- **Tiers**: routed experts fill VRAM (smallest per-GPU leftover x GPUs), then the RAM tier, then the Optane
  blob tier, then stay on NVMe.
- **Hit curve**: the share of expert reads served by a cache holding fraction `c` of all experts is
  `c^alpha`. `alpha = ln(0.81)/ln(0.25) ≈ 0.152` reproduces upstream PR #27861's measurement (LRU over 128
  of 512 experts hit about 81% on a real routing trace). Routing locality varies by model, so measure hit
  rates on the server and pass `--hit-alpha`.
- **Per-token time**: dense bytes and VRAM-resident expert bytes at the GPUs' memory bandwidth times an
  efficiency factor (split by layer share). RAM-tier experts at the faster of PCIe zero-copy and CPU
  compute (the runtime cost model makes the same choice). Optane and NVMe misses pay the read plus the
  CPU compute, with 30% of that assumed hidden by prefetch.

Calibration point: Ternary-Bonsai-2-27B PQ2_0 on one RX 9070 XT decodes at 41 tok/s measured; the planner
predicts 56 tok/s with the default `gpu_mem_efficiency` of 0.6, so that card runs at about 0.43 of its
memory bandwidth on this model. Set `gpu_mem_efficiency` per machine once measured.

## This server: DeepSeek-V4.1-Flash and Kimi K3

Hardware: `hardware/quasar-server.json` (2x RTX 3090, RTX A4000, a 16-core AVX2 desktop CPU, 100 GiB RAM tier, 110 GiB
Optane, NVMe), ctx 32768, one sequence, nominal link and SSD rates.

| Model | Profile | Routed | Dense | Est. KLD | Experts GiB VRAM/RAM/Optane/NVMe | Reads served VRAM/RAM/Optane/NVMe | Est. tok/s |
|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | aggressive | iq2_ks | q6_K | 0.14 | 38/100/0.3/0 | 82%/18%/0%/0% | 39 |
| DeepSeek-V4.1-Flash | balanced | iq3_ks | q8_0 | 0.05 | 37/100/65/0 | 77%/17%/6%/0% | 7.5 |
| DeepSeek-V4.1-Flash | quality | iq4_ks | q8_0 | 0.018 | 37/100/110/22 | 74%/16%/8%/1% | 4.0 |
| Kimi K3 | aggressive | iq2_ks | q6_K | 0.14 | 15/100/110/468 | 56%/20%/8%/16% | 0.85 |
| Kimi K3 | balanced | iq3_ks | q6_K | 0.05 | 15/100/110/785 | 53%/19%/8%/20% | 0.55 |
| Kimi K3 | quality | iq4_ks | q6_K | 0.018 | 15/100/110/1122 | 50%/18%/7%/24% | 0.39 |

What the table says:

- DeepSeek-V4.1-Flash has a cliff. At about 2.2 bpw the routed experts (138 GiB) just fit VRAM + RAM and decode
  is bandwidth-bound in fast memory. At 3.2 bpw and above, 6-8% of expert reads come from Optane at about 2 GB/s,
  and those reads dominate the token time. A mixed plan (the hottest experts at a higher type) is the obvious
  next step for this model.
- Kimi K3 has 2.72T routed parameters, 16 active experts per token and about 43B dense parameters read on every
  token. Its routed experts are several times larger than VRAM + RAM + Optane at any usable type, so decode on
  this machine is NVMe-bound, under 1 tok/s by this model. It is a long-context batch model here, not an
  interactive one.

## Files

- `tools/quant-plan/llama-quant-plan.py`: the planner
- `tools/quant-plan/hardware/quasar-server.json`: hardware description (copy and edit for other machines)
- `tools/quant-plan/models/*.json`: HF-derived model descriptions with their assumptions listed
- `tools/quant-plan/test_quant_plan.py`: unit tests (`python3 -m unittest tools/quant-plan/test_quant_plan.py`)
