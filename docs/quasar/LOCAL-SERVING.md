# Local serving: Ternary Bonsai 2 on a 16 GB GPU

Measured settings for running Ternary Bonsai 2 as a local code-generation worker (Claude
writes the spec, the local model writes the code). Hardware: RX 9070 XT (RDNA4, Vulkan/RADV),
a 16-core AVX2 desktop CPU. Build: `quasar/residency` @09569f155 plus `--spec-draft-max-slots`
(this branch).

Launch:

```bash
scripts/quasar-serve-bonsai.sh 9b     # fast worker: MTP + ngram drafting, 4 slots, port 8091
scripts/quasar-serve-bonsai.sh 27b    # higher quality, ~3.5x slower, port 8092
scripts/quasar-serve-bonsai.sh both   # both at once on one 16 GB GPU (8091 + 8092)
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
| 27B + 2B PTQ1_0 draft, n_max 3 / 5 | 24 / 23 | 0.57x | 26% / 18% | 5.8 s |
| 27B + 4B PTQ1_0 draft, n_max 3 / 5 | 25 / 23 | 0.59x | 36% / 22% | 6.4 s |
| 27B + 4B draft, `-ngld 99` | 26 | 0.62x | 36% | 6.4 s |
| 27B PQ2_0 plain | 40 | 1.00x | - | 4.46 s |
| 27B PQ2_0 + 2B draft, n_max 2, p_min 0.6 | 29 | 0.73x | 68% | 5.0 s |
| 9B + 2B PTQ1_0 draft, n_max 3 | 48 | 0.52x | 33% | 1.99 s |

### Why separate draft models lose on this GPU

All Bonsai 2 sizes share one tokenizer (248320 tokens, identical vocab/merges, same BOS/EOS),
so any of them can draft for any other. They still lose, because on Vulkan a forward pass has a
large fixed cost that does not shrink with model size (`llama-bench -p N -n 0`, ms per pass):

| Model | 1 tok | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| 27B PTQ1_0 | 21.5 | 24.5 | 25.9 | 33.7 | 39.0 | 50.2 |
| 27B PQ2_0 | 23.3 | 24.6 | 26.1 | 31.1 | 39.2 | 38.8 |
| 9B PQ2_0 | 9.8 | 10.4 | 10.9 | 11.7 | 12.6 | 13.5 |
| 4B PTQ1_0 | 6.4 | 7.6 | 7.5 | 9.3 | 11.1 | 12.5 |
| 2B PTQ1_0 | 4.0 | 4.5 | 4.3 | 5.3 | 6.1 | 6.5 |

A 2B draft token costs ~19% of a 27B step and a 4B one ~30%, while acceptance stays at 18-36%
(68% only with a strict p_min, which drafts rarely). Three draft passes plus a 4-token verify
cost more than the ~2 tokens they yield. MTP wins on the 9B because its head reuses the
target's hidden state (no separate forward pass) and verify of 2-3 tokens is nearly free there.
This should change once Vulkan dispatch overhead drops (non-matmul ops are ~35% of a decode
step); re-run these rows then.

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

**Re-measured 2026-11-03 on `main` @dfa53d393 (fix/w2-serving): the 4-slot result above no longer
holds.** Same model, `-np 4 --kv-unified -c 32768`, `scripts/quasar-codegen-bench.py` (4.3k-token
prompts, 384-token answers, temp 0), 3 requests per concurrency, two interleaved rounds, ranges
over the rounds:

| Concurrency | Plain: agg / per-req decode / TTFT | MTP+ngram, max-slots 2: agg / decode / TTFT | MTP+ngram, max-slots 4: agg / decode / TTFT |
|---|---|---|---|
| 1 | 78 / 111 / 1.36 s | 94-96 / 165 / 1.58-1.64 s | 93-96 / 164-167 / 1.58-1.67 s |
| 2 | 115 / 85 / 1.30 s | 160-165 / 141-150 / 1.10-1.13 s | 161-162 / 142-145 / 1.10-1.11 s |
| 4 | 148-150 / 56-64 / 1.79-1.86 s | 133-139 / 53-57 / 1.52-1.83 s | **160-188 / 129-131 / 1.03-1.19 s** |

With drafting on every slot, 4 concurrent requests decode at ~2x plain per request and
8-26% more aggregate. The earlier "drafting hurts at 4 slots" result was measured before the
Vulkan fusion/replay work and the speculative-decoding unification on `main`; the max-slots
gate now only costs throughput at 4 requests. `scripts/quasar-serve-bonsai.sh 9b` therefore sets
`--spec-draft-max-slots` to the slot count (override with `SPEC_MAX_SLOTS`). At temp 0, plain
decoding itself is only 6/12 run-to-run identical at 4 concurrent requests (continuous-batching
numerics); spec-vs-plain divergences start mid-answer like the near-ties above.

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
- **27B** (`scripts/quasar-serve-bonsai.sh 27b`, port 8092, 2 slots): no drafting; ~42 tok/s decode, ~5 s TTFT on a
  4k prompt. Use when quality matters more than speed.
- Put the shared repo context first and the question last so consecutive requests reuse the
  prefix.
- For a throughput-only batch job with 8 concurrent requests, run the 9B with `NP=8` and
  `--spec-type none`.
- **Both** (`scripts/quasar-serve-bonsai.sh both`): 9B on :8091 (4 slots, 32k context) and 27B on
  :8092 (2 slots, 32k context) at the same time. Route quick/mechanical tasks to :8091 and harder
  ones to :8092.

### Side-by-side serving (9B + 27B on one 16 GB 9070 XT)

VRAM per server (`mem_info_vram_used` delta over a 2.5 GiB idle desktop; ~13.4 GiB free):

| Server | Context / slots | VRAM |
|---|---|---|
| 9B MTP | 64k / 4 | 6.0 GiB |
| 9B MTP | 32k / 4 | 4.4 GiB |
| 9B MTP | 16k / 2 | 3.4 GiB |
| 27B PTQ1_0 | 32k / 2 | 7.8 GiB |
| 27B PTQ1_0 | 16k / 1 | 6.6 GiB |

The first attempt (9B 64k + 27B 32k = 13.8 GiB) overflowed into system memory: the 9B dropped
to 61 tok/s with 13.7 s TTFT. The `both` defaults (9B 32k/4 + 27B 32k/2, 12.2 GiB, 14.8 GiB
used in total) fit:

| Load | 9B decode | 9B aggregate | 27B decode | 27B aggregate |
|---|---|---|---|---|
| One server busy, other idle | 185 tok/s | 83 | 44 tok/s | 26 |
| Both busy (2 concurrent requests each) | 87 tok/s | 86 | 26 tok/s | 41 |

With both busy the GPU delivers ~127 tok/s of generated output in total, more than either
server alone, at the cost of per-request speed. Lower `CTX9` / `CTX27` if the desktop uses more
VRAM.

### bonsai-codegen-style usage

```bash
curl -s http://127.0.0.1:8091/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "<repo context>\n\n<task>"}],
  "temperature": 0.2, "max_tokens": 1024,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

## Where the per-token time goes (Vulkan, RX 9070 XT)

Measured with `GGML_VK_HOST_PROFILE=1` (host record+submit vs. sync wait, plus the GPU span from the
first to the last command of each decode graph), tg256, `-fa 1`:

| model | tok/s | host record+submit | GPU span | wall/token |
|---|---|---|---|---|
| 27B PTQ1_0 | 52.4 | 4.2 ms | 18.2 ms | 19.1 ms |
| 9B PQ2_0-MTP | 115.6 | 1.8 ms | 8.1 ms | 8.6 ms |
| 4B PTQ1_0 | 189.4 | 1.6 ms | 4.8 ms | 5.3 ms |
| 2B PTQ1_0 | 300.5 | 1.1 ms | 2.8 ms | 3.3 ms |

Recording overlaps GPU execution (submits are batched), so the GPU span is ~95% of wall time for
every model: decode is GPU-bound. The large fixed cost per forward pass that makes 2B/4B draft
models lose against the 27B is GPU-side (≈1,500 small dispatches and barriers per token), not host
recording.

**Command-buffer replay** (`GGML_VK_GRAPH_REPLAY=1`, opt-in, `ggml/src/ggml-vulkan/ggml-vulkan-replay.cpp`)
records a repeated graph once into persistent command buffers with their own descriptor sets and
re-submits them while every node and source keeps its op, params, shapes, strides and buffer
addresses. It cuts host CPU per decode token about 5x (27B: 4.2 → 0.85 ms) with identical output
(KLD vs stock 0, temp-0 text identical, spec-decoding acceptance unchanged), but tokens/s does not
move (27B 51.4 → 51.7, 2B 300 → 308, 4B 189 → 185, 9B 115.6 → 115.4). Turn it on when the CPU is
needed for something else (MoE CPU miss path, other services); `GGML_VK_REPLAY_STATS=1` logs
replay/capture counts at exit. Small drafts still lose for the 27B: the 2B costs ~17% of a 27B step
either way.

What is left for decode on this card is GPU-side dispatch count: a fused rms_norm+mul+sign+FWHT
kernel (129 rms_norm and 193 FWHT dispatches per 27B token) and a Vulkan rows path for the GDN
state (removes a 0.7 ms state gather when `n_rs_seq > 0`) are each worth roughly 3%.

## Reproducing

```bash
scripts/quasar-serve-bonsai.sh 9b &
python3 scripts/quasar-codegen-bench.py --url http://127.0.0.1:8091 --scenario distinct \
    --requests 8 --concurrency 4 --max-tokens 384 --no-think
python3 scripts/quasar-codegen-bench.py --url http://127.0.0.1:8091 --scenario shared \
    --requests 5 --concurrency 1 --max-tokens 256 --no-think
```
