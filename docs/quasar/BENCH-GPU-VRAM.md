# CUDA inference throughput and VRAM

RTX A4000, local Ternary Bonsai 2 27B PQ2_0 MTP GGUF, CUDA build `d046adb8d`. All layers ran on CUDA with flash attention. Speculative decoding was disabled. The sweep uses four host threads, batch 512, three repetitions, and separate 256-token prefill and 64-token decode tests at each resident depth.

Peak VRAM is the maximum per-process NVIDIA reading sampled during each invocation. KV and compute MiB are the largest corresponding CUDA buffers reported by the runtime. Prefill and decode values are medians. The resident depth is filled before each timed phase.

| Resident tokens | K / V | Microbatch | Peak MiB | KV MiB | Compute MiB | Prefill tok/s | Decode tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | F16 / F16 | 512 | 7,592 | 144.00 | 527.27 | 636.9 | 39.76 |
| 2,048 | Q8 / Q8 | 512 | 7,526 | 76.50 | 527.54 | 624.0 | 37.28 |
| 2,048 | Q8 / Turbo3 | 512 | 7,502 | 52.39 | 527.52 | 616.4 | 34.62 |
| 2,048 | Q8 / Turbo3 | 128 | 7,122 | 52.39 | 132.07 | 589.0 | 32.96 |
| 8,192 | F16 / F16 | 512 | 7,982 | 528.00 | 533.27 | 578.4 | 30.70 |
| 8,192 | Q8 / Q8 | 512 | 7,736 | 280.50 | 533.54 | 551.4 | 27.70 |
| 8,192 | Q8 / Turbo3 | 512 | 7,646 | 191.89 | 533.52 | 552.1 | 26.21 |
| 8,192 | Q8 / Turbo3 | 128 | 7,260 | 191.89 | 133.57 | 532.4 | 25.87 |

At 8,192 resident tokens, Q8/Turbo3 at microbatch 128 cut KV allocation by 64% and sampled peak VRAM by 722 MiB (9.0%). Prefill was 8.0% slower and decode was 15.7% slower. A follow-up sweep measured the middle microbatch at the same depth.

| K / V at microbatch 256 | Peak MiB | KV MiB | Compute MiB | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| F16 / F16 | 7,710 | 528.00 | 266.64 | 561.4 | 28.62 |
| Q8 / Q8 | 7,464 | 280.50 | 266.90 | 530.7 | 26.27 |
| Q8 / Turbo3 | 7,374 | 191.89 | 266.89 | 545.1 | 25.57 |

## Live server with a 65,536-token allocation

Both profiles started with one slot and all layers on the GPU. Process VRAM was sampled after the health check and before requests. Five cold/warm pairs streamed a grammar-constrained reply over localhost using a 967-token prompt. Cold requests disabled prompt caching. Warm requests reused 963 tokens. Both profiles produced the exact expected reply in all 20 requests.

| K / V | Microbatch | Ready VRAM MiB | Cold TTFT ms | Warm TTFT ms |
| --- | ---: | ---: | ---: | ---: |
| F16 / F16 | 512 | 11,202 | 1,812.8 | 223.6 |
| Q8 / Turbo3 | 128 | 8,678 | 1,875.5 | 225.1 |

The lower-memory profile saved 2,524 MiB (22.5%) at server readiness. TTFT is the median time to the first nonempty streamed text. The prompt was 967 tokens in this test.

## Quality against F16

`llama-perplexity` compared logits on two 2,048-token chunks of `docs/build.md`. The F16 reference used microbatch 512 and had perplexity 4.6694. This sample covers technical text at 2K context.

| K / V | Microbatch | Mean KL divergence | Perplexity ratio | Same top token |
| --- | ---: | ---: | ---: | ---: |
| F16 / F16 | 256 | 0.000138 | 1.000572 | 99.462% |
| Q8 / Q8 | 256 | 0.000147 | 0.999977 | 99.316% |
| Q8 / Turbo3 | 128 | 0.003814 | 1.001229 | 98.192% |

## Reproduce

On Linux, `pcie_path_at_peak` lists the GPU and upstream bridges at the first sample that reached peak process VRAM. Each entry reports the negotiated lane count, maximum width and current link speed. Unreadable links are omitted. Power management can lower the sampled speed. A bridge limited to x4 keeps the path at x4 even for an x16 card. The readings describe the host link. Measure decode and prefill separately to see whether those transfers limit throughput.

Use a CUDA build with the model and all CUDA libraries available to the process. `MODEL_GGUF` is the local model path.

```sh
python3 scripts/test-quasar-bench-vram.py
python3 scripts/quasar-bench-vram.py --bench build-cuda/bin/llama-bench \
    --model "$MODEL_GGUF" --depth 2048 --depth 8192 \
    --profile f16:f16:f16:512 --profile q8:q8_0:q8_0:512 \
    --profile mixed:q8_0:turbo3:512 --profile mixed-small:q8_0:turbo3:128
python3 scripts/quasar-bench-vram.py --bench build-cuda/bin/llama-bench \
    --model "$MODEL_GGUF" --depth 8192 \
    --profile f16-256:f16:f16:256 --profile q8-256:q8_0:q8_0:256 \
    --profile mixed-256:q8_0:turbo3:256

build-cuda/bin/llama-perplexity -m "$MODEL_GGUF" -f docs/build.md \
    -c 2048 --chunks 2 -ngl 99 -fa on --fit off -t 4 -b 512 -ub 512 \
    -ctk f16 -ctv f16 --save-all-logits baseline.bin
build-cuda/bin/llama-perplexity -m "$MODEL_GGUF" -f docs/build.md \
    -c 2048 --chunks 2 -ngl 99 -fa on --fit off -t 4 -b 512 -ub 128 \
    -ctk q8_0 -ctv turbo3 --kl-divergence --kl-divergence-base baseline.bin
```

For the live test, start `llama-server` with `-c 65536 -np 1 --fit off -ngl 99 -dev CUDA0 -fa on -b 512 -t 4` and the matching cache and microbatch flags. Send the prompt `Explain this technical log.\n` followed by 96 copies of `A cached block holds fixed tokens for comparison.\n` to `/completion`. Use `stream: true`, `n_predict: 24`, temperature zero, and grammar `root ::= "The measurement is complete."`. Alternate `cache_prompt: false` and `true`.

## GPU energy per token

On Linux with an NVIDIA board that exposes the NVML cumulative energy counter, use an otherwise idle GPU and long enough runs for the counter to advance. This example compares the fused rotation and quantization kernels with other prefill optimizations disabled.

```sh
GGML_CUDA_PREFILL_OPT=0 GGML_CUDA_FWHT_MMQ=1 GGML_CUDA_FWHT_MMQ_GLU=1 \
    python3 scripts/quasar-bench-vram.py --bench build-cuda/bin/llama-bench \
    --model "$MODEL_GGUF" --energy --gpu 0 --depth 0 --prompt 2048 --generate 192 \
    --batch 512 --threads 4 --repetitions 3 --profile fused:turbo6:turbo4:512
```

The script reads the board counter at the first timed repetition and at the JSON result for each workload. It reports joules per token and tokens per joule for prefill and decode separately. Model load and warmup are outside these intervals. The intervals include work between repetitions, including context restoration at nonzero depth. Use `--depth 0` to exclude restoration. The counter includes other GPU users and excludes host CPU energy. Repeat comparisons in reverse order to check for clock drift.

## F16 shared pool sizing

The 27B model, RTX A4000, and CUDA build above were reused. Both profiles had two slots, a 4,096-token ceiling per slot, unified F16 KV, batch and microbatch 512, and the same GPU offload and flash-attention settings. The only change was the shared pool allocation, from 65,536 to 8,192 tokens.

| Pool tokens | Ready VRAM MiB | VRAM after the request series MiB |
| ---: | ---: | ---: |
| 65,536 | 11,352 | 11,410 |
| 8,192 | 7,712 | 7,770 |

The smaller allocation saved 3,640 MiB. An ABBA live sweep included 512-token cold and warm prompts and a concurrent pair of distinct 3,840-token prompts. Both slots completed the near-limit requests and returned identical unconstrained greedy token IDs across allocations. Both profiles rejected a 4,097-token prompt with the context-limit error. Warm requests reused 508 prompt tokens in both profiles.

The concurrent pair's median completion time was 14.26 s at the larger pool and 14.36 s at the smaller pool. The card reached 93 C in a follow-up decode sweep and clock rates varied, so throughput was checked again in ABBA order with every run starting at 74 C and ending at 81 C. Each run used a 512-token prompt and 48 generated tokens. Token IDs matched across all four runs.

| Pool tokens | Cold TTFT ms | Warm TTFT ms | Cold decode tok/s | Warm decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 971.3 | 181.8 | 34.02 | 34.39 |
| 8,192 | 959.0 | 164.5 | 34.08 | 34.44 |

The table reports medians of two runs per allocation. Decode differed by less than 0.2%, and individual warm TTFT pairs moved in opposite directions. The concurrent near-limit run exercised actual context use, while the temperature-controlled run measured shorter requests.

The configuration applies when the service already caps each slot at 4,096 tokens. It reserves enough KV for both slots at their existing limit.

```sh
build-cuda/bin/llama-server -m "$MODEL_GGUF" --fit off -ngl 99 -dev CUDA0 \
    -fa on -b 512 -ub 512 -t 4 -ctk f16 -ctv f16 \
    --parallel 2 --kv-unified --kv-unified-per-slot 4096 -c 8192 \
    --cache-ram 0 --no-context-shift
```

Disabling CUDA graphs at 2,048 resident tokens with F16 KV saved 16 MiB of peak process memory in two A/B pairs. Decode moved in opposite directions across the two pairs. The shared-pool runs kept CUDA graphs enabled.

## 262,144-token context

The same 27B model and A4000 were tested with one 262,144-token CUDA slot, all layers offloaded, flash attention, batch 512, and microbatch 128. The capacity probe used a 967-token prompt.

| K / V | Ready VRAM MiB | Cold TTFT ms | Warm TTFT ms |
| --- | ---: | ---: | ---: |
| Q8 / Q8 | 15,698 | 1,785.7 | 201.1 |
| Q8 / Turbo6 | 15,494 | 1,862.0 | 248.7 |
| Q8 / Turbo3 | 13,958 | 1,839.2 | 202.5 |

Use the occupied-context benchmark for full-context comparisons. It requires a cold 262,080-token prefill, 64 returned generated token IDs, and zero cached prompt tokens. It records token digests, prompt progress, throughput, and sampled process VRAM.

The first Q8/Q8 run processed all 262,080 prompt tokens and generated 64 tokens with context shifting disabled. The server reported 222.99 prefill tok/s and 5.19 decode tok/s. Device-wide VRAM samples reached 15,753 MiB. The original benchmark parser included progress-event placeholders in the ID count, so this run has no verified generation digest or process-peak record. The parser now excludes progress events. Use `--no-stream` to read the full token list from the final response on builds that buffer streamed UTF-8 pieces.

The Q8/Turbo3 run used the same prompt IDs and completed the same token counts. The server reported 239.64 prefill tok/s and 4.30 decode tok/s. Peak sampled process VRAM was 14,000 MiB, and device-wide readings during steady prefill were 14,013 MiB. These are single runs on build `d046adb8d`. The missing Q8/Q8 digest leaves full-context generation equivalence unverified.

```sh
python3 scripts/quasar-bench-full-context.py \
    --server build-cuda/bin/llama-server --model "$MODEL_GGUF" \
    --corpus docs/build.md --log-dir full-context-logs \
    --profile q8:q8_0:q8_0:128 --profile mixed:q8_0:turbo3:128
```

## Bonsai ternary KV prototype

The same model saved two cold F16 slots from 1,024-token prefixes of `docs/build.md` and `common/chat.cpp`. Each snapshot exposes 16 attention layers, 1,024 rows per layer, and 1,024 elements per row on each of K and V. The prototype measures reconstruction of the original F16 activation rows and their packed payload size plus FP16 scales. Attention and generation quality are separate gates.

| Codec | Bits/value | K normalized MSE, text to code | V normalized MSE, text to code |
| --- | ---: | ---: | ---: |
| Q8 reference | 8.500 | 0.0040–0.0042% | 0.0045–0.0046% |
| Native CPU Turbo3 | 3.125 | 3.35–3.36% | 3.27–3.30% |
| Bonsai-style PQ2 absmax, 128 values per scale | 2.125 | 63.25–63.28% | 58.81–58.99% |
| WHT + fitted ternary, 16 values per scale | 3.000 | 15.83–15.92% | 15.09–15.12% |
| WHT + fitted ternary, 32 values per scale | 2.250 | 17.24–17.32% | 16.98–17.10% |
| WHT + fitted ternary, 128 values per scale | 1.750 | 18.58% | 18.75–18.80% |

The 1.75-bit candidate reduced packed bytes by 44% relative to Turbo3 while increasing V reconstruction error about 5.7x. The smallest measured reconstruction error among the ternary variants was about 4.6x Turbo3's V error and saved 4% of its storage. The ternary variants remain offline prototypes.

```sh
python3 scripts/test-quasar-bench-ternary-kv.py
python3 scripts/quasar-bench-ternary-kv.py slot.bin --layers 16 --cell-ext-bytes 12 \
    --ggml-base build-cuda/bin/libggml-base.so
```
