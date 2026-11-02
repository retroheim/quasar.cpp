# CUDA graphs for prefill ubatches

Mechanism ported from [alesha-pro/llama.cpp](https://github.com/alesha-pro/llama.cpp) (branch `ds4-longctx`,
`DSV4_PREFILL_GRAPHS`, MIT), generalized from DeepSeek-V4 to any model.

## Why

CUDA graphs normally need two identical calls before they capture (the warmup gate in
`ggml_backend_cuda_graph_compute`). Prefill ubatches never pass that gate: input slots rotate, KV views
grow and op params change every ubatch, so prefill always ran as thousands of individual kernel launches.

Capture-always records the launches host-side and submits the whole split with one `cudaGraphLaunch`.
The capture is used once, immediately, and the property walk is skipped. The gain comes from launch
overhead and contention in the driver's command channels, so it is largest on multi-GPU hosts with long
prompts. alesha-pro measured +126% prefill at 32K context on 4x RTX 3090 for DeepSeek-V4-Flash.

## Usage

| `GGML_CUDA_PREFILL_GRAPHS` | Effect |
|---|---|
| unset or `0` | off (default) |
| `1` | capture graphs with a matmul over >= 64 tokens |
| `N` > 1 | capture graphs with a matmul over >= N tokens |

`DSV4_PREFILL_GRAPHS` is accepted as an alias.

Off by default because the win has only been measured on one model and rig, and capturing plus
instantiating a large graph costs host time that a short prefill may not earn back.

## Behaviour

- **Detection:** a split is a prefill split when one of its `MUL_MAT` (result `ne[1]`) or `MUL_MAT_ID`
  (result `ne[2]`) runs over at least the threshold of tokens (`ggml/src/ggml-cuda/graph-prefill.h`).
- **Compatibility:** the same check as decode graphs (`ggml_cuda_graph_check_compability`): splits with a
  syncing `MUL_MAT_ID` path or KV-stream nodes are never captured. Expert pointer tables are captured by
  address; their contents are updated between graphs, and every prefill capture is fresh anyway.
- **Bounded memory:** all prefill captures on a device share one reserved graph key, so ragged batch
  tails cannot grow the graph map, and a prefill capture can never overwrite and later replay as a
  decode graph. The executable is updated in place when the topology matches, re-instantiated otherwise.
- **One chunk:** a prefill split is captured as a single CUDA graph (`GGML_CUDA_GRAPH_CHUNK_SIZE` does not
  apply), so a failure always happens before anything has run.
- **Fallback:**
  - capture invalidated (a capture-illegal call surfacing at `cudaStreamEndCapture`): the split runs
    directly, and prefill capture stays off on that device.
  - instantiate, update or launch failure (e.g. out of device memory at long context): the split runs
    directly, and the next prefill split tries again.
  - a capture-illegal call that errors inside an op still aborts in that op's `CUDA_CHECK`.

## Validation on the server (3x sm_86)

```bash
# correctness: logits identical with and without capture
GGML_CUDA_PREFILL_GRAPHS=1 build-cuda/bin/test-llama-archs
build-cuda/bin/llama-perplexity -m MODEL -f wiki.test.raw -c 4096 --chunks 16 --kl-divergence-base base.kld
GGML_CUDA_PREFILL_GRAPHS=1 build-cuda/bin/llama-perplexity -m MODEL -f wiki.test.raw -c 4096 --chunks 16 \
    --kl-divergence-base base.kld --kl-divergence   # expect KLD ~0

# speed: off vs on, short to long prompts
for v in 0 1; do
  GGML_CUDA_PREFILL_GRAPHS=$v build-cuda/bin/llama-bench -m MODEL -ngl 99 -fa 1 -p 512,4096,32768 -n 0 -ub 512,2048 -r 3
done

# graph diagnostics
GGML_CUDA_GRAPH_DEBUG=1 GGML_CUDA_PREFILL_GRAPHS=1 build-cuda/bin/llama-bench -m MODEL -p 4096 -n 0 -r 1
```

Watch for the warning `prefill CUDA graph ... failed on device N`: it names which fallback was taken.

## Not ported

- **Fast Sinkhorn and two-pass fp8-KV quantize kernels** (`dsv4-hc-split-sinkhorn.cu`,
  `dsv4-fp8-kv-quantize.cu`): they target the DS4 fork's own op layout, which our upstream-based
  `deepseek41` graph does not use (`dsv4-hc.cu`).
- **Async H2D input staging**: debug-only and a no-op in the source.
- **Stable-topology allocator changes** (`DSV4_STABLE_TOPO`, `GGML_GALLOC_STICKY`): model-specific, and
  capture-always does not need stable topology.
