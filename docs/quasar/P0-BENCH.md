# P0 baseline benchmarks (server day)

The first measurements on the inference server, before any further residency tuning. Every later phase is judged
against these numbers.

**Hardware:** 2x RTX 3090 (x16 Gen4) + RTX A4000 (x8), Ryzen 9 5950X (AVX2), 128 GB DDR4-3600, Optane (T2), WD Black
4 TB (T3, model files).
**Models:** DeepSeek-V4.1-Flash and Kimi K3, same GGUF file for every engine where possible.
**Two workloads:**
1. single stream: prompt 4096, then 256 generated tokens (decode measured over tokens 129..256, after warm-up)
2. parallel: 4 and 8 sequences of prompt 2048 + 256 generated (the Claude-driven codegen worker)

## 0. Prepare

```bash
# Optane as the T2 blob cache instead of swap (once)
sudo swapoff /dev/<optane>            # keep swap on a WD Black partition instead
sudo mkfs.xfs -f /dev/<optane> && sudo mount -o noatime /dev/<optane> /mnt/optane

export MODEL_DS=/models/DeepSeek-V4.1-Flash/<file>.gguf
export MODEL_K3=/models/Kimi-K3/<file>.gguf
export OUT=$HOME/p0-$(date +%Y%m%d)
mkdir -p $OUT

# in a second terminal, for every run: I/O and GPU traffic
iostat -xm 1 > $OUT/iostat-<run>.log &
nvidia-smi dmon -s putm -d 1 > $OUT/gpu-<run>.log &
```

Drop the page cache before every cold run: `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`.

## 1. Stock upstream (ggml-org master, built separately)

```bash
# experts on CPU from mmap, everything else on the GPUs
llama-bench -m $MODEL_DS -ngl 999 -ot exps=CPU -fa 1 -p 4096 -n 256 -r 2 -o md        | tee $OUT/upstream-ds.md
llama-batched-bench -m $MODEL_DS -ngl 999 -ot exps=CPU -fa on -c 24576 -npp 2048 -ntg 256 -npl 1,4,8 \
    | tee $OUT/upstream-ds-batched.md
# upstream MoE cache (#29887/#30112), 16 GiB per GPU
llama-batched-bench -m $MODEL_DS -ngl 999 -ot exps=CPU -fa on --moe-cache-mib 16384 -c 24576 -npp 2048 -ntg 256 -npl 1,4,8 \
    | tee $OUT/upstream-ds-moecache.md
```

Repeat with `$MODEL_K3`.

## 2. ik_llama.cpp (built separately)

```bash
llama-bench -m $MODEL_DS -ngl 999 -ot exps=CPU -fa 1 -fmoe 1 -p 4096 -n 256 -r 2 -o md | tee $OUT/ik-ds.md
llama-sweep-bench -m $MODEL_DS -ngl 999 -ot exps=CPU -fa -fmoe -c 8192 | tee $OUT/ik-ds-sweep.md
```

ik_llama has no Kimi K3 support; skip it there.

## 3. InferSSD (DeepSeek only, one GPU)

```bash
CUDA_VISIBLE_DEVICES=0 inferssd-server -m $MODEL_DS --port 8091   # see the InferSSD docs for its expert-pack setup
# 4096-token prompt + 256 tokens through its OpenAI endpoint, timings from the response "timings" field
```

InferSSD supports neither Kimi K3 nor multi-GPU; its fast path is single-token decode only.

## 4. quasar.cpp

Run `scripts/quasar-p0-bench.sh` (it does all of the below and keeps the logs):

```bash
MODEL=$MODEL_DS OUT=$OUT/quasar-ds scripts/quasar-p0-bench.sh
MODEL=$MODEL_K3 OUT=$OUT/quasar-k3 scripts/quasar-p0-bench.sh
```

Configurations it runs, each as `llama-batched-bench -npp 2048 -ntg 256 -npl 1,4,8` plus a single-stream
`-npp 4096 -ntg 256 -npl 1`:

| name | flags |
|---|---|
| `mmap` | `-ot exps=CPU` (same as stock upstream, our build) |
| `moecache` | `-ot exps=CPU --moe-cache-mib 16384` |
| `res` | `--expert-ram-mib 92160 --expert-blob-dir /mnt/optane --expert-blob-mib 102400 --expert-vram-mib 16384` |
| `res-pf` | `res` + `--prefetch-experts router+temporal` |
| `res-cpu` | `res` + `--moe-stream-prefill-route cpu` (prefill uploads off) |
| `res-zc` | `res` with `LLAMA_EXPERT_ROUTE=zero-copy` |

The VRAM tier size is per GPU; leave room for KV and compute buffers (the log line `llama_expert_runtime: ... T0 N slots`
shows what it got). The first run also measures the cost-model constants into `~/.cache/llama.cpp/expert-cost.txt`.

## What to capture

From every quasar run (the script greps them into `summary.txt`):

- `llama_expert_cost_measure:` link and zero-copy GB/s per GPU, CPU GB/s per expert type, T2/T3 read rates
- `llama_expert_runtime:` mode (`resident` / `stream`), T0 slots per GPU, prefill scratch slots, the zero-copy budget
- `~llama_expert_runtime:` T0 hit rate, zero-copy rate, promotions, MiB uploaded, CPU experts, routes, in-graph
  uploads, waves, prefetch precision / recall / timely / late
- the residency manager stats (RAM hits, blob / GGUF loads and bytes, evictions, prefetch used / wasted)
- whether pipeline parallelism is on (`llama_context: pipeline parallelism enabled`)

From every engine: prompt t/s, generation t/s (single stream and aggregate at 4 / 8), peak RSS, iostat read MB/s on the
Optane and the WD Black, GPU PCIe RX MB/s.

## Reading the results

- Decode bound by T3: WD Black read MB/s near its limit while GPUs idle. Fix with a larger T2 / better prefetch.
- Decode bound by the CPU miss path: high `CPU experts`, low PCIe, CPU at 100%. The cost model may be sending too much
  to the CPU; compare `res` with `res-zc`.
- Prefill: compare `res` and `res-cpu`; the upload route should win for large ubatches.
- Prefetch: `res-pf` must not lose more than 2% prefill to `res`, and should raise decode when T2/T3 are active.
