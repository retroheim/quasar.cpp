# Local serving: Ternary Bonsai 2 on a 16 GB GPU

Measured settings for running Ternary Bonsai 2 as a local code-generation worker (Claude
writes the spec, the local model writes the code). Hardware: RX 9070 XT (RDNA4, Vulkan/RADV),
Ryzen 9 5950X. Build: `quasar/residency` @09569f155 plus `--spec-draft-max-slots`
(this branch).

Launch:

```bash
scripts/quasar-serve-bonsai.sh 9b     # fast worker: MTP + ngram drafting, 4 slots, port 8091
scripts/quasar-serve-bonsai.sh 27b    # higher quality, ~2.5x slower
```

Endpoint: `http://127.0.0.1:8091/v1/chat/completions` (OpenAI-compatible). Pass
`"chat_template_kwargs": {"enable_thinking": false}` for direct code answers.

## Benchmark

`scripts/quasar-codegen-bench.py`: code-generation requests built from this repo's headers
(~4.2k-token prompts, 8.4k for the shared-context scenario), 384 output tokens, temperature 0
unless noted. "Decode" is per-request generation speed, "aggregate" is total generated tokens
over wall time including prompt processing.

### Speculative decoding (1 slot)

| Model / method | Decode tok/s | vs plain | Accept | TTFT |
|---|---|---|---|---|
| 9B plain | 91 | 1.00x | - | 1.45 s |
| 9B MTP, n_max 2 | 145 | 1.59x | 84% | 1.87 s |
| 9B MTP, n_max 3 | 136 | 1.49x | 72% | 1.93 s |
| 9B MTP, n_max 4 | 134 | 1.47x | 67% | 1.98 s |
| 9B DFlash2 draft | 128 | 1.40x | 83% | 3.56 s |
| 9B ngram-mod | 131 | 1.43x | 67% | 1.53 s |
| 9B suffix-tree | 79 | 0.86x | 40% | 1.55 s |
| 9B MTP + suffix | 103 | 1.13x | 53% | 2.01 s |
| **9B MTP + ngram-mod, n_max 2** | **154** | **1.69x** | 72% | 1.80 s |
| 9B MTP + ngram-mod, temp 0.6 top-p 0.95 | 172 (plain 97) | **1.78x** | 70% | 1.88 s |
| 27B PTQ1_0 plain | 42 | 1.00x | - | 5.29 s |
| 27B + ngram-mod | 42 | 1.00x | ~0% (rarely triggers) | 5.31 s |
| 27B + 9B as draft model | 18 | 0.43x | 27% | 6.87 s |

- MTP needs the GGUF with the built-in head (`...-9B-PQ2_0-MTP-Q8_0.gguf`). The 27B GGUF has none.
- MTP adds ~0.4 s TTFT on a 4k prompt (the head also processes the prompt); ngram-mod adds nothing.
- ngram-mod only proposes on long verbatim matches (48+ tokens), so it helps when the answer
  copies from the context (the 9B does this more than the 27B).
- Suffix-tree drafting is slower than no drafting on this workload.
- At temperature 0, drafted output can differ from plain decoding where the top two tokens are
  nearly tied (log-prob gaps of 0.02-0.07 at every divergence checked). This is the usual
  batch-vs-single numeric difference of the verify pass, not a draft bug.

### Parallel slots (9B, 8 requests, aggregate tok/s incl. prompt processing)

| Slots | Plain | MTP + ngram (always) | MTP + ngram, `--spec-draft-max-slots 2` |
|---|---|---|---|
| 1 | 65 | 80 | 80 |
| 2 | 73 | 85 | 85 |
| 4 | 85 | 65 | 84 |
| 8 | **119** | 88 | 102 |

Drafting helps one or two concurrent requests and hurts beyond that: the GPU is already busy
and the multi-column verify costs more than it saves. `--spec-draft-max-slots N` (new in this
branch) stops drafting while more than N slots are generating, which recovers almost all of the
plain throughput at 4 slots. With 8 busy slots plain decoding is still best, because drafting
switches back on as requests finish. Per-request decode at 8 slots is ~27 tok/s (~210 tok/s
decode across the batch).

### Prompt cache (shared repo context, different questions)

| 9B, 8.4k-token shared context | TTFT |
|---|---|
| Cold (first request) | 2.8 s |
| Warm (prefix reused, 7.9k of 8.4k tokens from cache) | **0.31 s (9x)** |
| Warm with `--cache-reuse 256` | 0.32 s (no extra gain) |

Prefix reuse works for these hybrid (linear-attention) models out of the box: context
checkpoints restore the recurrent state at the prefix. Known gap: two requests that start at
the same time on different slots cannot share a prefix held by another live slot; only the
request that lands on the slot holding it reuses it. Sending repeated-context requests one at a
time (or to the same slot via `id_slot`) gets the full benefit.

### Batch sizes

`-ub 1024` / `-ub 2048` with `-b 4096` changed prompt processing by less than 5% on both models;
the default (`-ub 512`) is kept.

## Recommended setup for a Claude-driven codegen worker

- **9B** (`scripts/quasar-serve-bonsai.sh 9b`): 4 slots, unified KV, MTP + ngram drafting capped
  at 2 active slots. One request: ~150-170 tok/s decode. Four in parallel: ~85 tok/s aggregate
  with long prompts.
- **27B** (`scripts/quasar-serve-bonsai.sh 27b`): no drafting; ~42 tok/s decode, ~5 s TTFT on a
  4k prompt. Use when quality matters more than speed.
- Put the shared repo context first and the question last so consecutive requests reuse the
  prefix.
- For a throughput-only batch job with 8 concurrent requests, run the 9B with `NP=8` and
  `--spec-type none`.

### bonsai-codegen-style usage

```bash
curl -s http://127.0.0.1:8091/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "<repo context>\n\n<task>"}],
  "temperature": 0.2, "max_tokens": 1024,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

## Reproducing

```bash
scripts/quasar-serve-bonsai.sh 9b &
python3 scripts/quasar-codegen-bench.py --url http://127.0.0.1:8091 --scenario distinct \
    --requests 8 --concurrency 4 --max-tokens 384 --no-think
python3 scripts/quasar-codegen-bench.py --url http://127.0.0.1:8091 --scenario shared \
    --requests 5 --concurrency 1 --max-tokens 256 --no-think
```
