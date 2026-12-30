# Fast ternary models on one CUDA card

What the CUDA kernels and server options for PTQ1_0 models do, and how to turn them on. Unless otherwise stated, measurements use Bonsai 2 27B
PTQ1_0 with its MTP head on an RTX A4000 (sm_86, 16 GB), `--turbo-kv`, flash attention. Other cards were not measured.

The tensor core mat-vec kernels run on sm_86 only. The norm, rotation and gate fusions run on NVIDIA Turing and newer, and the replay cache write on any CUDA or HIP card: they give the same results, but their speed was measured on sm_86 only.

## Reading prompts

`GGML_CUDA_PREFILL_OPT=1` turns on the prefill kernels that give the same bits as the default ones. On sm_86 this now
includes the J=128 mat-mul kernel, which was compiled for sm_90+ only.

`GGML_CUDA_MMQ_SCALE128=1` gives activations one scale per 128 values instead of one per 32. A PTQ1_0 block is then
summed in integers and scaled once. This changes the rounding, so it is off by default.

| 4096 tokens, micro-batch 512 | first run | second run (hot card) |
|---|---:|---:|
| before | 687 t/s | 601 t/s |
| `GGML_CUDA_PREFILL_OPT=1` | 776 t/s | 719 t/s |
| and `GGML_CUDA_MMQ_SCALE128=1` | 914 t/s | 892 t/s |

Perplexity with SCALE128 against without, chunks of 512 tokens (difference +- standard error, mean KLD):

| Text | Chunks | Perplexity | KLD |
|---|---:|---:|---:|
| code 1 | 24 | +0.007% +- 0.049% | 0.00064 |
| code 2 | 60 | +0.018% +- 0.032% | 0.00063 |
| prose 1 | 24 | +0.127% +- 0.070% | 0.00109 |
| prose 2 | 60 | -0.010% +- 0.031% | 0.00066 |

### Does extra KV precision cover the rounding cost?

On 2026-12-29 we tested the smaller Bonsai 2 9B PTQ1_0 on the A4000 with a local CUDA build reporting `e3511824ec`. The reference used the same weights with F16 KV and default activation scales. We scored eight 512-token chunks from the final 32,000 bytes of WikiText-2 test text (2,040 predictions). KV memory includes rotation buffers. The prefill optimization was on except in the first row.

| K/V | SCALE128 | MiB | Mean KL | Top token agreement | Perplexity |
|---|---|---:|---:|---:|---:|
| Turbo6/4 | off | 5.20 | 0.002292 | 97.549% | 18.6141 |
| Turbo6/4 | on | 5.20 | 0.002617 | 97.451% | 18.6584 |
| Turbo5/5 | off | 5.20 | 0.001384 | 98.529% | 18.6084 |
| Turbo5/5 | on | 5.20 | 0.001717 | 98.039% | 18.6437 |
| Turbo6/5 | on | 5.70 | 0.001192 | 98.431% | 18.6374 |
| Turbo6/6 | on | 6.20 | 0.000784 | 98.873% | 18.6388 |
| Q8_0/Q8_0 | off | 10.63 | 0.000260 | 99.216% | 18.5583 |
| Q8_0/Q8_0 | on | 10.63 | 0.000402 | 99.216% | 18.6055 |

Median pp512 in two opposite orders with four repetitions each was 2,865 tokens/s for the first row, 3,041 for Turbo5/5 and 3,611 for Turbo5/5 with SCALE128. All three measured 141-143 tokens/s at tg32. In a separate five-repetition check, Q8_0 with SCALE128 measured 3,506 tokens/s at pp512 and 141 at tg32.

Q8_0 with SCALE128 passed all three fidelity comparisons against the first row on this sample. At fixed Q8_0, SCALE128 still increased KL and perplexity. Treat small perplexity differences as sample estimates. Use [held-out calibration](../KV-cache-quantization.md#cuda-prefill-and-uniform-cache-tuning) and measure task accuracy before changing deployment settings.

On another four-chunk calibration sample the Q8_0 plus SCALE128 combination lowered KL from 0.002374 to 0.000348 and raised agreement from 97.843% to 98.824%, but perplexity rose from 19.3904 to 19.4257. It failed the strict calibration check. With a 67% KV budget the tuner chose Turbo6/4 with only `GGML_CUDA_PREFILL_OPT=1`. It increased pp512 by 5.2% and 6.9% in opposite orders, with unchanged reported KL, agreement and perplexity on four disjoint validation chunks.

### Isolating activation fusion

On the same 9B model and A4000, we compared three CUDA configurations with Turbo6/4 and standard activation scales. Each pass used three repetitions with a 2,048-token prompt, batch and microbatch 512, then separate 192-token generation runs. The second pass reversed the test order. Energy covers the GPU board.

| Prefill configuration | Prompt tokens/s, first / second | Prompt mJ/token, first / second | Decode tokens/s, first / second |
|---|---:|---:|---:|
| Device default (sm_86) | 2769 / 2658 | 49.81 / 51.84 | 142.2 / 137.4 |
| Activation fusion only | 2948 / 2871 | 47.43 / 49.71 | 141.8 / 139.9 |
| Full prefill optimization | 2831 / 2788 | 49.52 / 49.75 | 141.4 / 140.3 |

[Fused activation preparation](BENCH-GPU-VRAM.md#gpu-energy-per-token) reduced prompt energy per token by 4.1-4.8% against the device default. Decode had no consistent gain. The [calibrator](../KV-cache-quantization.md#cuda-prefill-and-uniform-cache-tuning) selected activation fusion alone with Turbo6/4 on a separate run. Two held-out 512-token chunks gave the same reported mean KL (0.002171), agreement (98.431%) and perplexity (32.024639) as stock. The saved logit files also matched byte for byte on a 2,048-token WikiText-2 chunk with batch and microbatch 512. Recheck other GPUs and models before using the flags.

For single-token PTQ1_0 decode, building with `PTQ1_0_PT_ROWS_1` set to 2 or 4 instead of 1 gave identical saved logit files at microbatch 1 on a 128-token sample. Both alternatives lost throughput in two opposite orders at tg256. Keep the one-row schedule on this card.

## Writing

- Tensor core mat-vecs for 4 to 16 columns, so a pass over 8 tokens costs about 27 ms and one over 16 about 40 ms.
- Fused gated-delta-net, norm, rotation and gate kernels, and turbo attention for 5 to 16 tokens per pass.
- Rollback of the recurrent state by replay instead of snapshots. `LLAMA_GDN_REPLAY=0` turns it off.
- MTP drafts of varying length (`--spec-draft-p-stop`), limited per pass (`--spec-draft-max-batch`).
- Longer drafts copied from the context (`--spec-ngram-max-batch`), useful when code is repeated or edited.

Edits of existing code went from 159 and 127 t/s (two tasks, MTP only) to 332 and 308 t/s with copied drafts. Normal
answers need as many passes as before.

### Mixed CUDA architectures

The PT8 activation layout and tensor core mat-vec for PTQ1_0 and PQ2_0 share the same dispatch check.
On sm_86 they require a compiled Ampere target compatible with the card.
For example, with `CMAKE_CUDA_ARCHITECTURES="61-virtual;75-real"` the A4000 uses the older PTX and skips PT8.
Adding `80-real` or `86-real` makes PT8 available for eligible 4 to 16 column inputs.
`GGML_CUDA_BATCH_INVARIANT=1` disables this path.

## Example

```sh
GGML_CUDA_PREFILL_OPT=1 GGML_CUDA_MMQ_SCALE128=1 LLAMA_MTP_PREFILL_LEAN=1 \
llama-server -m model-PTQ1_0-MTP.gguf -ngl 99 -fa on --turbo-kv -np 2 --kv-unified \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 7 --spec-draft-p-stop 0.45 \
  --spec-draft-sampling probabilistic --spec-draft-max-slots 2 --spec-draft-max-batch 8 \
  --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 15 --spec-ngram-max-batch 16
```

With `-c 262144` this uses up to 15.8 of 16.4 GB. Keep `-ngl 99`: with `-ngl -1` the fit step may move layers to the CPU.

See [speculative.md](../speculative.md) for the draft options.

## Defaults that changed on every GPU

- A GGUF of the qwen35 family with an embedded MTP head and no `draft_head` gets one at load time: the 65536 most useful rows of the output weight, at the cost of that much extra memory. It changes which tokens get drafted. `LLAMA_MTP_AUTO_DRAFT_HEAD=0` turns it off.
- The MTP pass that only adds tokens to the draft cache skips everything but K and V. `LLAMA_MTP_KV_ONLY=0` turns it off.
- The KV cache size is rounded up to 1024 cells instead of 256 when layers are offloaded.

## Chained MTP token lookups

With a supported single-head qwen35 MTP model, a chained draft feeds each greedy token ID into the next step in the same graph. The server still receives the draft IDs for verification. Use flash attention, a separate plain draft KV cache and at least two draft steps. Any single active drafting slot can use the chain, including a nonzero slot on a parallel server. Multiple simultaneous drafts stay batched. Probabilistic drafts that need candidate distributions use the sampler loop. Shared KV, multiple heads, a d2t vocabulary map and probability-based early stopping are incompatible. See [the Vulkan caveat](BENCH-HOST-AMD.md#experiments-that-did-not-help).

To test a full-vocabulary head on an idle GPU with enough memory, run the same prompt and fixed seed twice. Start with `LLAMA_MTP_CHAIN_GPU_EMBD=0`, then use `1`. Compare the generated IDs, accepted drafts, tokens per second and peak VRAM. A full table costs one copy of the embedding weight per draft context. The Bonsai 2 9B PQ2_0 MTP file tested here has 248,320 rows of 1,088 bytes, or 257.7 MiB. The original weight stays in place. The full table requires explicit opt-in. A trimmed draft head still copies only the rows it can select by default.

```sh
LLAMA_MTP_CHAIN=1 LLAMA_MTP_DRAFT_HEAD_OFF=1 LLAMA_MTP_CHAIN_GPU_EMBD=1 \
  llama-server -m model-with-mtp.gguf -ngl 99 -fa on -np 1 --temp 0 --top-k 1 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0 --spec-draft-p-stop 0 --verbose
```

Check the log for `MTP chained drafts on (full head)` and `full-vocab token_embd rows` on the intended device. Unsupported lookups or failed table allocations leave the original lookup in place. The server prepares the optional embedding table during initialization for eligible greedy chains of at least two steps. This can add startup time and reserves VRAM even if no request uses the chain. The log reports the preparation time in milliseconds. This step loads weights and runs even with `--no-warmup`. Direct callers that skip `llama_prepare_mtp_chain` still initialize on their first chained draft.

For cold measurements, restart the server between runs. Time process start to readiness, prompt evaluation and first decode separately. Repeat the same request on the same slot with `cache_prompt=false` to measure warm decode. Compare generated IDs and draft acceptance before comparing timings.

For a concurrency comparison, repeat with `-np 2 --kv-unified` and ordinary resident KV. Send a request to slot 1 alone, then two requests together, then one to slot 0. Record accepted drafts, per-request latency and total generated tokens divided by wall time. `LLAMA_MTP_PREFILL_LEAN=1` lets the draft head prepare the previous prompt chunk while the target works on the next one. Use a prompt longer than the batch size to exercise this path. Use a separate `-np 1` run for [block KV streaming](../kv-stream.md#verification-batches).

## Environment variables

| Variable | Effect |
|---|---|
| `LLAMA_MTP_CHAIN=1` | build supported greedy draft steps in one graph |
| `LLAMA_MTP_CHAIN_GPU_EMBD=0/1` | disable or request a device embedding copy for chained drafts. Unset enables copies for trimmed heads only |
| `LLAMA_MTP_AUTO_DRAFT_HEAD=N` | rows of the draft head made at load time (default 65536, below 1024 = none) |
| `LLAMA_MTP_DRAFT_HEAD_IDS=file` | token ids (raw int32) the made draft head keeps, instead of the default choice |
| `LLAMA_MTP_DRAFT_HEAD_OFF=1` | draft on the full vocabulary |
| `GGML_CUDA_GDN_FUSION=0` | no fused gated-delta-net conv chain |
| `GGML_CUDA_GDN_REPLAY_FUSION=0` | the replay op neither writes its cache rows nor takes raw gates |
| `GGML_CUDA_NORM_SWIGLU_FWHT_FUSION=0` | no fused norm, SwiGLU and rotation chain |
| `GGML_CUDA_ATTN_GATE_FWHT_FUSION=0` | no fused attention gate and rotation chain |
| `GGML_CUDA_NORM_FWHT_Q8=0` | the fused chains do not quantize for the next mat-vec |
| `GGML_CUDA_NORM_FWHT_MULTICTA=0` | one thread block per row in the fused norm and rotation kernel |
| `GGML_CUDA_PTQ1_MULTI_MM=0` | pair two `PTQ1_0` mat-vecs of one input only when both feed one GLU |
