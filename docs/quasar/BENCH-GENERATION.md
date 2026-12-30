# Generation and media benchmarks

## Stop matching

`test-server-component --bench-stop-matching` measures a generation step's stop checks over its unsent text. The reference copies that text and scans every stop phrase. The optimized path borrows a view, skips the check when the stop list is empty, and finishes as soon as the first possible byte position matches.

The benchmark covers empty stop lists, ordinary misses, an 8 KiB pending partial match, and 128-stop lists with an early hit, a late hit, or all misses. The late-hit cases cover longer candidate phrases and phrases of the same length. Every workload checks the result against the reference before timing.

CPU-only Release on CPU 10. Values are median nanoseconds per check from nine runs, each taking the median of 11 samples. Samples use 65,536 checks for short lists and 16,384 checks for 128-stop lists. The last column is the median within-run speed ratio.

| Workload | Copy | View | Paired speedup |
| --- | ---: | ---: | ---: |
| No stops | 11.353 | 2.498 | 4.85x |
| Three ordinary misses | 49.637 | 31.603 | 1.33x |
| Pending 8 KiB prefix | 223.066 | 113.478 | 1.98x |
| 128 stops, first hit | 261.991 | 8.515 | 30.77x |
| 128 stops, all misses | 742.374 | 792.413 | 1.05x |
| 128 stops, last hit after longer phrases | 244.697 | 179.685 | 1.25x |
| 128 stops, last hit after equal-length phrases | 800.688 | 572.392 | 0.99x |

The length filter avoids searching for full matches when the phrase exceeds the pending text. Cases that scan all equal-length candidates or miss every stop show little change in paired timings.

The component suite compares 62,328 full and partial stop checks, including embedded NUL bytes and different token boundaries. Live TinyStories 260K F32 and 15M Q4_0 CPU tests force output with a grammar and verify a split stop, a failed partial match, partial text flushed at EOS, and a UTF-8 stop. Each case compares streaming and non-streaming content and verifies the selected stop phrase.

## Chat parser input and UTF-8 checks

`test-server-component --bench-chat-parse` measures parsing an accumulated partial response. It covers plain text, reasoning with a generation prefix, a complete tool call, and a tool call containing a literal replacement character. The 8 KiB and 128 KiB fixtures verify content, reasoning, and tool-call counts before timing.

The parser builds its input by appending generated output to the generation prefix. It validates each tool field and checks the full input for malformed UTF-8 only when a field contains a replacement character. The tests cover literal replacement characters, malformed tool fields, and malformed content next to both clean and replacement-containing tool calls.

Two CPU A/B runs used the same benchmark executable and swapped the original and optimized common libraries. Each run alternated their order across nine pairs on CPU 10. The table shows the range of median paired speedups across both runs. Values above 1.00x mean lower parser time.

| Partial response | 8 KiB | 128 KiB |
| --- | ---: | ---: |
| Plain text | 1.28-1.31x | 1.29-1.45x |
| Reasoning with generation prefix | 1.26-1.29x | 1.25-1.38x |
| Tool call | 1.14-1.25x | 1.27-1.31x |
| Tool call with literal U+FFFD | 1.00x | 0.87-0.98x |

All five CPU suites below passed. Live chat completions on TinyStories 260K F32 and 15M Q4_0 matched expected output byte for byte in streamed and non-streamed mode for three grammar-forced fixtures per model.

## Streaming chat result updates

`test-server-component --bench-chat-deltas` measures partial result updates, including parsing and computing the delta. Each sample starts with 512 bytes, 8 KiB, or 128 KiB of accumulated plain text and times 16 successive 64-byte updates. Every update checks the exact emitted delta and accumulated size. Timing excludes construction of the partial result and its input chunk.

The result state moves the previous and current messages when computing deltas. The final result still owns its message. Tests cover UTF-8 content, an empty update, and a final chunk. A Qwen3.5 template fixture checks that split reasoning and tool arguments reconstruct exactly and that the generated tool ID stays the same through completion.

CPU-only Release A/B runs alternated the baseline and optimized binaries, using the same shared libraries. The table reports median paired speed ratios and the number of pairs in which the optimized binary was faster. The 512-byte and 8 KiB cases saw small gains. The 128 KiB result varied around parity.

| Accumulated text | CPU 10, 19 pairs | CPU 12, 31 pairs |
| --- | ---: | ---: |
| 512 B | 1.020x (16/19) | 1.012x (21/31) |
| 8 KiB | 1.009x (12/19) | 1.009x (21/31) |
| 128 KiB | 0.981x (7/19) | 1.004x (17/31) |

All five CPU suites and the six live chat fixtures passed after the change.

## PCM audio output

`test-server-component --bench-pcm-output` measures float-to-PCM16 conversion and conversion followed by Base64 encoding, the path used for Realtime audio deltas. The waveform fixtures use 240, 480, and 24,000 samples, corresponding to 10 ms, 20 ms, and one second at 24 kHz. Each fixture checks PCM bytes against the `lround` reference before timing. The component suite compares every half-step and its neighboring floats, non-finite inputs, and short buffers.

Conversion compares each scaled sample against exact half-step thresholds to round ties away from zero. CPU-only Release A/B results use 15 alternating baseline and optimized pairs pinned to CPU 10. Times are median microseconds per buffer. Speedup is the median paired ratio.

| Workload | Samples | Baseline (us) | Optimized (us) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| PCM16 | 240 | 0.796 | 0.335 | 2.38x |
| PCM16 | 480 | 1.574 | 0.657 | 2.40x |
| PCM16 | 24,000 | 78.189 | 32.494 | 2.41x |
| PCM16 + Base64 | 240 | 1.798 | 1.331 | 1.35x |
| PCM16 + Base64 | 480 | 3.557 | 2.671 | 1.33x |
| PCM16 + Base64 | 24,000 | 177.764 | 131.938 | 1.34x |

The optimized binary was faster in all 15 pairs for each workload. All five CPU suites passed. The audio timings cover buffer conversion and encoding.

## Media Base64 input

`test-server-component --bench-media-base64` calls `handle_media` with raw Base64 and media data URIs at 960 bytes, 64 KiB, and 1 MiB decoded. It checks every decoded byte of the generated fixtures before timing. Component tests cover binary data, padding, unpadded tails, invalid suffixes, URI syntax, and behavior when the prefix has no decoded bytes.

The decoder looks up alphabet bytes in a 256-entry table. The media loader reads data URI payloads through a string view and moves decoded buffers into the file list. CPU-only Release A/B runs alternated the baseline and optimized binaries for nine pairs each on CPUs 10 and 12. Each cell shows the median paired speedup. All 18 pairs improved at each size and input format.

| Decoded bytes | Raw, CPU 10 / 12 | Data URI, CPU 10 / 12 |
| ---: | ---: | ---: |
| 960 | 4.93x / 4.83x | 4.84x / 4.89x |
| 65,536 | 9.33x / 8.59x | 9.10x / 8.55x |
| 1,048,576 | 7.06x / 6.76x | 8.79x / 9.73x |

All five CPU suites passed. The benchmark covers media loading and decoding before model inference.

## Base64 response encoding

`test-server-component --bench-base64-output` measures encoding 480-byte PCM16 packets, 768- and 3,072-float embedding payloads, and a 1 MiB binary response. Each workload checks the encoded text against the iterator encoder before timing. The PCM audio benchmark above also measures the conversion and encoding path used by Realtime audio deltas.

The string-returning encoder sizes its output once and writes directly to that buffer. CPU-only Release A/B results use 11 alternating baseline and optimized pairs pinned to CPU 10. Times are median microseconds per buffer. Speedup is the median paired ratio.

| Input size | Baseline (us) | Optimized (us) | Speedup |
| ---: | ---: | ---: | ---: |
| 480 B | 1.156 | 0.450 | 2.54x |
| 3,072 B | 7.193 | 2.759 | 2.64x |
| 12,288 B | 29.078 | 11.119 | 2.65x |
| 1 MiB | 2,474.238 | 928.553 | 2.67x |

Each encoding workload improved in all 11 pairs. With the PCM converter held fixed, PCM16 conversion plus Base64 encoding improved by 1.78x, 1.88x, and 2.30x at 240, 480, and 24,000 samples. The PCM-only control stayed within 3% of parity by the median paired ratio.

All five CPU suites passed. The new tests cover known vectors, both alphabets, binary input, padding, and empty embeddings. Six live `/v1/embeddings` results on TinyStories 260K F32 and 15M Q4_0 matched the float response bytes and preserved response indexes and token usage.

## Batched embedding response assembly

`test-server-component --bench-embedding-response` measures assembly of OpenAI-compatible embedding responses from completed server tasks. It covers batches of 1 or 16 embeddings at 768 dimensions and 64 embeddings at 3,072 dimensions in float and Base64 formats. Every fixture verifies all payload values before timing. The benchmark excludes model inference, JSON text serialization, and HTTP transport.

The response formatter reads each task's float vector directly and fills the final response array in request order. The component test covers model naming, usage totals, indexes, empty vectors and batches, and exact Base64 bytes.

CPU-only Release A/B runs alternated the baseline and optimized binaries for 11 pairs on each CPU. Values are median paired speedups. Every pair improved in every workload.

| Batch x dimensions | Float, CPU 10 / 12 | Base64, CPU 10 / 12 |
| ---: | ---: | ---: |
| 1 x 768 | 2.27x / 2.28x | 33.21x / 28.22x |
| 16 x 768 | 2.14x / 2.14x | 34.64x / 34.14x |
| 64 x 3,072 | 2.06x / 2.04x | 24.41x / 23.50x |

All five CPU suites passed. Live TinyStories 260K F32 and 15M Q4_0 responses matched the baseline for float, Base64, and legacy `/embedding` requests with batches of 1, 2, and 8 at one and four server slots. Decoded Base64 bytes matched the float responses for all 44 embedding rows.

## JSON array construction

`test-server-component --bench-json-arrays` measures construction and cleanup of JSON arrays from float embeddings, token IDs, strings, token objects, and a nested batch of embeddings. Each workload checks its serialized output against an element-by-element reference before timing. Timings measure process CPU time to limit the effect of host scheduling. Serialization is outside the timed loop.

The JSON wrapper builds arrays directly in its backing library. Arrays of existing JSON values reserve storage and copy each value. Tests cover integer limits, float edge values, binary-safe strings, insertion order inside objects, and nested and empty arrays.

CPU-only Release A/B used the same executable and swapped the original and optimized common libraries. Each run alternated library order across nine pairs. Values are median paired speedups.

| Array workload | CPU 10 | CPU 12 |
| --- | ---: | ---: |
| Float embedding, 768 values | 2.02x | 2.04x |
| Float embedding, 3,072 values | 2.03x | 2.08x |
| Token IDs, 16,384 values | 2.10x | 1.91x |
| Strings, 1,024 values | 2.20x | 1.82x |
| Token objects, 1,024 values | 1.26x | 1.29x |
| Nested float embeddings, 64 x 768 | 2.14x | 2.27x |

The existing float embedding response assembly benchmark improved by 1.20x to 1.41x across the three batch shapes and both cores. All eight CPU suites passed. On TinyStories 260K F32 and 15M Q4_0, eight live tokenization fixtures matched the baseline with and without token pieces. Live float, Base64, and legacy embedding responses also matched for all 22 rows in the four-slot fixtures.

## Token-piece response assembly

`test-server-component --bench-token-pieces` measures assembly and cleanup of 256 or 16,384 token entries, using ASCII pieces, complete multibyte UTF-8, or incomplete UTF-8 pieces that need a byte array. Each fixture verifies every entry's ID, JSON type, and bytes before timing. The timed loop uses process CPU time and excludes tokenizer execution and JSON text serialization.

The formatter writes entries directly into the response array and assembles invalid pieces from unsigned bytes. UTF-8 tests cover scalar boundaries, overlong sequences, surrogate encodings, truncated pieces, and embedded NULs so malformed pieces survive serialization byte for byte.

CPU-only Release A/B alternated the baseline and optimized binaries for nine pairs per core. The table shows the median paired speedup and the number of pairs that improved.

| Piece type and count | CPU 10 | CPU 12 |
| --- | ---: | ---: |
| ASCII, 256 | 1.28x (9/9) | 1.26x (7/9) |
| UTF-8, 256 | 1.26x (9/9) | 1.24x (6/9) |
| Raw bytes, 256 | 1.39x (7/9) | 1.39x (8/9) |
| ASCII, 16,384 | 1.30x (7/9) | 1.27x (7/9) |
| UTF-8, 16,384 | 1.20x (6/9) | 1.23x (6/9) |
| Raw bytes, 16,384 | 1.38x (8/9) | 1.45x (8/9) |

All eight CPU suites passed. Eight live `/tokenize` fixtures across TinyStories 260K F32 and 15M Q4_0 matched baseline token IDs and pieces, including 144 byte-array pieces. The Windows console caller of the UTF-8 validator was outside this run.

## Server-sent event framing

`test-server-component --bench-sse` measures assembly of Chat Completions, Responses, and Anthropic SSE wire strings. It covers single events, 64-event batches, a 16 KiB text delta, and batches mixing named and unnamed events. The timed loop includes JSON serialization and framing, and each fixture checks exact wire bytes before timing.

The formatter appends frames directly to the output string and reserves space for the first frame. Tests verify event order, blank-line terminators, empty batches, Unicode replacement, and malformed Responses envelopes.

CPU-only Release A/B alternated the baseline and optimized binaries for nine pairs on each core. Values are median paired speedups. The smaller gain for the 16 KiB delta includes the cost of serializing that payload.

| Workload | CPU 10 | CPU 12 |
| --- | ---: | ---: |
| Chat Completions, single event | 1.97x | 1.97x |
| Chat Completions, 64 events | 1.20x | 1.14x |
| Chat Completions, 16 KiB delta | 1.03x | 1.04x |
| Responses, single event | 1.95x | 1.84x |
| Responses, 64 events | 1.27x | 1.31x |
| Anthropic, 64 mixed events | 1.28x | 1.26x |

All eight CPU suites passed. Six live HTTP streams across Chat Completions, Responses, and Anthropic Messages matched baseline event order and generated text on TinyStories 260K F32 and 15M Q4_0. Their streamed text matched the non-streamed responses.

## Rerank response assembly

`test-server-component --bench-rerank-response` measures sorting ranked documents and assembling Cohere-compatible or TEI responses. It covers 32 documents with top 8 and 2,048 documents with top 20 or a full response. TEI fixtures return document text. Every workload verifies the selected indexes, scores, and payload before timing. Timings use process CPU time and exclude inference, JSON text serialization, and HTTP transport.

The formatter sorts typed scores and indexes, then constructs JSON for the retained results. Component tests check ties across the top-N cutoff, usage for dropped results, empty lists, and exact document text in TEI responses.

CPU-only Release A/B alternated the baseline and optimized binaries for nine pairs per core. Values are median paired speedups. Every workload improved in every pair.

| Documents / returned | Cohere, CPU 10 / 12 | TEI with text, CPU 10 / 12 |
| ---: | ---: | ---: |
| 32 / 8 | 4.39x / 3.94x | 5.29x / 4.76x |
| 2,048 / 20 | 7.67x / 7.74x | 10.08x / 9.57x |
| 2,048 / 2,048 | 4.05x / 3.95x | 3.98x / 3.85x |

All eight CPU suites passed. Twenty-four live `/rerank` fixtures on TinyStories 260K F32 and 15M Q4_0 in rank pooling mode matched baseline responses across both formats and one- and four-slot server configurations. These model fixtures verify HTTP response compatibility.

## Rerank prompt preparation

`test-server-component --bench-rerank-prompt` measures rendering prompts for one query/document pair. It covers a short prompt, a 16 KiB document, an 8 KiB literal template, and repeated placeholders with media markers. Each workload verifies exact output bytes before timing. Timings use process CPU time and exclude tokenization and inference.

The formatter scans for placeholder openings, reserves the completed prompt size, and appends literal spans and media markers directly. Text rerank paths now send strings straight to the tokenizer. Component tests cover repeated placeholders, bounded template views, embedded NULs, and exact marker placement.

CPU-only Release A/B alternated the baseline and optimized binaries for nine pairs per core. Values are median paired speedups. The 8 KiB case isolates a mostly literal template and fell from 66-72 us to about 0.3 us per render.

| Prompt workload | CPU 10 | CPU 12 |
| --- | ---: | ---: |
| Short | 1.36x | 1.41x |
| 16 KiB document | 1.90x | 2.14x |
| 8 KiB literal template | 223.75x | 218.53x |
| Repeated placeholders with media | 1.54x | 1.52x |

All eight CPU suites passed. Twenty-four live text `/rerank` cases matched baseline responses across both formats, two TinyStories models, and one- and four-slot configurations. Template expansion and media markers were verified at the component level.

## Mixed prompt tokenization

`test-server-component --bench-mixed-tokenize MODEL.gguf` measures converting a parsed prompt array into tokens. It covers integer-only arrays and arrays that interleave text with explicit IDs, starting with either text or an ID. Each shape uses 256 or 8,192 elements and checks the complete output against individually tokenized segments before timing. Timings use process CPU time and exclude model loading, JSON parsing, and HTTP transport.

The formatter reserves token storage and traverses the input array once by index. A separate integer-only scan followed by bulk conversion was 7-13% slower for ID-only inputs and was dropped. CPU-only Release A/B on TinyStories 260K F32 alternated the baseline and optimized binaries for nine pairs per core. Values are median paired speedups.

| Input shape | Elements | CPU 10 | CPU 12 |
| --- | ---: | ---: | ---: |
| IDs only | 256 | 1.41x | 1.38x |
| IDs only | 8,192 | 1.38x | 1.36x |
| Mixed, text first | 256 | 1.09x | 1.04x |
| Mixed, text first | 8,192 | 1.06x | 1.02x |
| Mixed, ID first | 256 | 1.11x | 1.04x |
| Mixed, ID first | 8,192 | 1.05x | 1.03x |

All eight CPU suites passed. New component cases cover empty arrays, explicit token order, numeric conversion, and malformed entries. All 48 live `/tokenize` fixtures across TinyStories 260K F32 and 15M Q4_0 matched the baseline IDs and pieces with each combination of the special-token flags.

## Prompt shape classification

`test-server-component --bench-prompt-shapes` calls the server's prompt tokenizer on already parsed ID lists and batches of ID lists. The timed code classifies the prompt shape, converts the IDs, and constructs all output token sequences. Every fixture checks exact token order and batch boundaries before timing. Process CPU time excludes JSON parsing and model inference.

The subprompt classifier checks ID-only and mixed shapes in one pass. Batch classification and dispatch access array elements by index. CPU-only Release A/B alternated binaries for nine pairs per core. Values are median paired speedups.

| Prompt shape | CPU 10 | CPU 12 |
| --- | ---: | ---: |
| Flat, 256 IDs | 1.48x | 1.49x |
| Flat, 8,192 IDs | 1.47x | 1.48x |
| Batch, 32 x 256 IDs | 1.45x | 1.45x |
| Batch, 128 x 64 IDs | 1.46x | 1.44x |

All eight CPU suites passed. Component tests cover empty batches and subprompts, wrapped prompts, malformed shapes, and media wrappers without a media context. Twenty-eight live completion and embedding fixtures across TinyStories 260K F32 and 15M Q4_0 matched baseline status and stable response fields. Live multimodal prompts were outside this run.

## Detokenization

`test-server-component --bench-detokenize MODEL.gguf` measures the server's token-to-string path using a vocab-only CPU load. It covers a single token, the vocabulary's longest piece, special tokens, raw byte pieces when available, and 16,384 ordinary tokens. Each workload compares every output byte with per-piece concatenation before timing. Timings use process CPU time and exclude model loading and JSON serialization.

The server writes each piece directly into the result buffer and grows it when a piece does not fit. It retains leading whitespace, special tokens, and raw bytes up to JSON serialization.

CPU-only Release A/B alternated binaries for nine pairs per configuration. Values are median paired speedups. Single-piece timings stayed within a few nanoseconds of baseline. Multi-token workloads showed consistent gains.

| Workload | 260K F32, CPU 10 | 260K F32, CPU 12 | 15M Q4_0, CPU 12 |
| --- | ---: | ---: | ---: |
| Single ordinary token | 1.03x | 0.95x | 0.94x |
| Longest vocabulary piece | 1.00x | 0.91x | 1.13x |
| Special and ordinary tokens, 256 | 1.96x | 2.17x | 1.95x |
| Byte-piece workload, 4,096 | 1.73x | 1.93x | 1.70x |
| Ordinary text tokens, 16,384 | 1.89x | 1.72x | 1.87x |

All eight CPU suites passed. Both vocabularies passed the byte-exact benchmark checks, and 23 live `/detokenize` cases across the two TinyStories models matched baseline responses, including isolated byte pieces.

## Completion response field selection

`test-server-component --bench-response-fields` measures selecting four `response_fields` paths, including one missing path, from parsed completion responses with 256 B, 16 KiB, or 1 MiB of unselected text. Each workload verifies exact projected JSON before timing. Process CPU time excludes response generation and JSON serialization.

The selector walks the original JSON by reference and copies only the values that match. Tests cover path order, duplicates, empty keys, null values, object ownership, and traversal through nonobjects.

CPU-only Release A/B alternated binaries for nine pairs per core. Results are median paired speedups. With 1 MiB of unselected text, median selection time fell from 81-82 us to 0.50 us.

| Unselected text | CPU 10 | CPU 12 |
| ---: | ---: | ---: |
| 256 B | 3.98x | 3.98x |
| 16 KiB | 5.38x | 5.50x |
| 1 MiB | 162.38x | 163.50x |

All eight CPU suites passed. Twelve live `/completion` fixtures matched their full response's selected fields, exact field order, and baseline results across TinyStories 260K F32 and 15M Q4_0.

## Backend sampling with token IDs only

With backend sampling enabled, the server needs just the selected token ID for ordinary generation when `n_probs` is zero and speculative decoding is off. A fully offloaded sampler can omit its logits, probabilities and candidate IDs. If sampling finishes on the CPU, the backend still supplies the intermediate scores and IDs. Requests for probabilities retain the usual outputs.

One RTX A4000 run used Qwen3 0.6B Q8_0 with all 29 layers offloaded. Two contexts decoded 32 tokens each per pair, alternating order for 18 pairs per chain. Both started with token 42 and used seed 42 for distribution sampling. All 1,728 generated token IDs matched. The table excludes two warmup pairs per chain. Times cover decode, reading the selected token and accepting it. They exclude HTTP processing. Bytes count the sampler output payload per token from tensor sizes.

| Backend chain | Full bytes | ID only bytes | Full us/token | ID only us/token | Median paired throughput change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 607,748 | 4 | 2,956 | 2,863 | +3.3% |
| Distribution over the full vocabulary | 1,215,492 | 4 | 3,144 | 2,983 | +6.0% |
| Top-40 then distribution | 484 | 4 | 2,967 | 2,958 | +0.3% |

Top-40 already transfers a small shortlist. Its timing difference was too small to call a clear win. These measurements cover one small model and one GPU. CPU sampling is unchanged.

`test-backend-sampler --test test_backend_token_only` checks mixed output requirements in one batch. `test_backend_token_only_slot_reuse` switches probability output on and off for the same server slot.

### Sampling buffer size and row ordering

An ordinary backend sampler now reads a view of the existing logits. Empty outputs and reserve graphs with too few rows still get padding. On Qwen3 0.6B Q8_0, CPU, 151,936 vocabulary entries, context 512, this removed one graph node and reduced the reserved compute buffer from 604.60 to 307.27 MiB. This measures CPU scratch space. GPU allocation depends on the scheduler and model.

When a batch produces rows out of order, Quasar exchanges the larger of the two populated ranges for sampled logits, probabilities and candidate IDs. It still swaps the raw output rows in full. For a 151,936-entry vocabulary, a CPU microbenchmark of two rows with no sampler arrays populated went from 76.9 to 19.1 us per swap. For 248,320 entries it went from 126.9 to 31.5 us. The benchmark alternated order over 32 pairs of 20 swaps on a Ryzen 9 5950X. These savings only apply when rows move. Both rows already in order means zero swaps.

A separate CPU check matched all 216 generated IDs across greedy, full distribution and top-40 in 18 alternating pairs of four steps per chain. Run order affected timings, so these results establish output agreement only. The earlier A4000 timings predate the padding and row changes.

## Completion probability response assembly

`test-server-component --bench-completion-probabilities` measures JSON assembly in both probability and log-probability modes. Shapes are one generated token with five alternatives, 64 tokens with 20 alternatives each, and 128 tokens with no alternatives. The fixtures include complete and incomplete UTF-8 pieces. Process CPU time excludes sampling and JSON text serialization.

The formatter builds rows directly in the output arrays and reads the displayed token prefix from the original text. Tests check zero probability, alternative order, empty arrays, UTF-8 truncation, embedded NULs, and preservation of the original bytes.

CPU-only Release A/B alternated binaries for nine pairs per core, then repeated CPU 10 for 15 pairs. Values are median paired speedups. The first CPU 10 run showed a slowdown for logprobs without alternatives. The other two runs each measured 1.12x for that case.

| Workload | CPU 10 | CPU 12 | CPU 10 repeat |
| --- | ---: | ---: | ---: |
| Logprobs, 1 x 5 | 1.04x | 1.05x | 1.14x |
| Probabilities, 1 x 5 | 1.12x | 1.07x | 1.13x |
| Logprobs, 64 x 20 | 1.16x | 1.06x | 1.15x |
| Probabilities, 64 x 20 | 1.02x | 1.19x | 1.07x |
| Logprobs, 128 x 0 | 0.80x | 1.12x | 1.12x |
| Probabilities, 128 x 0 | 1.10x | 1.17x | 1.10x |

All eight CPU suites passed. Twelve live native and Chat Completions fixtures across TinyStories 260K F32 and 15M Q4_0 matched baseline probabilities, tokens, and byte arrays in streamed and non-streamed mode.

## Prometheus metrics formatting

`test-server-component --bench-prometheus-metrics` measures CPU time to render `/metrics` text with 0, 16, or 128 speculative draft positions. The fixture includes counters, throughput, fractional averages, and large per-position integers. Timing excludes collecting metrics and HTTP transport.

Fixed metric text is concatenated at compile time. Numeric values use the existing stream formatting. Tests cover HELP and TYPE lines, scientific notation, fractional gauges, exact labeled counters, and omission of empty per-position series.

CPU-only Release A/B alternated binaries for nine pairs per core. Values are median paired speedups.

| Draft positions | CPU 10 | CPU 12 |
| ---: | ---: | ---: |
| 0 | 1.90x | 1.95x |
| 16 | 1.67x | 1.69x |
| 128 | 1.23x | 1.25x |

All eight CPU suites passed. Live `/metrics` scrapes matched baseline names, HELP and TYPE lines, and deterministic values on TinyStories 260K F32 and 15M Q4_0 before generation, after ordinary generation, and after `ngram-simple` speculation. The comparison excludes timing-dependent values and includes the labeled per-position counters.

## Generation settings serialization

`test-server-component --bench-generation-settings` measures CPU time to assemble generation settings with 0, 128, or 4,096 logit bias rows, plus the compact settings response with 4,096 biases configured. Timing excludes inference and JSON text serialization.

The formatter creates logit bias and LoRA rows in place and moves completed arrays into the settings object. Tests cover ordered and duplicate token biases, non-finite bias serialization, trigger shape, LoRA order, and fields omitted by the compact form.

CPU-only Release A/B alternated binaries for nine pairs per core and repeated CPU 12 for 15 pairs. Values are median paired speedups.

| Settings workload | CPU 10 | CPU 12 | CPU 12 repeat |
| --- | ---: | ---: | ---: |
| Full, no biases | 0.95x | 0.98x | 1.00x |
| Full, 128 biases | 1.13x | 1.19x | 1.15x |
| Full, 4,096 biases | 1.13x | 1.24x | 1.15x |
| Compact, 4,096 configured biases | 1.01x | 0.98x | 1.04x |

All eight CPU suites passed. Eight live `/completion` and `/props` settings fixtures matched the baseline values and key order across TinyStories 260K F32 and 15M Q4_0.

## Request schema evaluation

`test-server-component --bench-request-schema` measures completion schema construction and evaluation for default, alias-heavy, and populated requests. The populated fixture includes nested stream options and 64 unrelated keys. The timed loop uses process CPU time and excludes parsing JSON text and running inference.

Fields store primary names inline and allocate alias storage on demand. Evaluation reuses the selected value and invokes error-wrapped handlers directly. Tests cover primary and alias precedence, null defaults, clamping, nested values, field-specific errors, and speech parameter evaluation.

CPU-only Release A/B alternated binaries for nine pairs per core. Values are median paired speedups. Every workload improved in all 18 pairs.

| Request | CPU 10 | CPU 12 |
| --- | ---: | ---: |
| Defaults | 1.33x | 1.29x |
| Alias-heavy | 1.35x | 1.40x |
| Populated | 1.26x | 1.24x |

All eight CPU suites passed. Fourteen live `/completion` cases on TinyStories 260K F32 and 15M Q4_0 matched baseline settings, generated content, HTTP status, and validation messages. Speech parameter handling was verified at the component level.

## DRY sequence breaker preparation

`test-server-component --bench-dry-breakers` measures request schema evaluation with 4 distinct short breakers, 64 distinct longer breakers, and 8,192 entries containing 64 or 65 distinct values. The fixture checks first-occurrence order for accepted requests and the distinct-limit error for rejected requests. Timing uses process CPU time and excludes JSON parsing and sampler initialization.

The deduplicator borrows parsed strings while selecting the first occurrence of each value, then moves the retained strings into the result. It stops at the 65th distinct value after validating the full input array. Tests cover the exact limit, embedded NULs, empty strings, null defaults, and validation error precedence.

CPU-only Release A/B alternated binaries for nine pairs per core and repeated CPU 12 for 15 pairs. Values are median paired speedups. The four-breaker result varied around parity.

| Breakers / distinct | CPU 10 | CPU 12 | CPU 12 repeat |
| ---: | ---: | ---: | ---: |
| 4 / 4 | 1.01x | 0.92x | 1.04x |
| 64 / 64 | 1.78x | 1.68x | 1.76x |
| 8,192 / 64 | 1.08x | 1.11x | 1.03x |
| 8,192 / 65 | 1.55x | 1.40x | 1.58x |

All eight CPU suites passed. Ten live `/completion` fixtures matched baseline settings, status codes, and validation messages on TinyStories 260K F32 and 15M Q4_0. These requests tested schema preparation with the DRY sampler disabled.

## Logit bias request parsing

`test-server-component --bench-logit-bias MODEL.gguf` measures request schema evaluation with 32 and 4,096 logit biases, using both arrays of pairs and objects keyed by token ID. Every fixture verifies the full sequence of parsed token IDs and weights before timing. The benchmark loads only the vocabulary and times process CPU cost after JSON parsing and before sampling.

Array parsing reuses each pair's token value. Object iteration indexes the backing store directly, and object keys that contain a plain integer use `from_chars`. Other keys retain the existing `strtol` and text-token handling. Tests cover insertion order, mutable JSON values, duplicate IDs, bans, ignored invalid values, and text-key expansion.

CPU-only Release A/B on TinyStories 15M Q4_0 alternated the corresponding binaries and common libraries for nine pairs per core. Values are median paired speedups.

| Bias shape | CPU 10 | CPU 12 |
| --- | ---: | ---: |
| Array, 32 | 1.06x | 1.04x |
| Object, 32 | 1.07x | 1.08x |
| Array, 4,096 | 1.20x | 1.16x |
| Object, 4,096 | 1.46x | 1.51x |

All eight CPU suites passed. Ten live `/completion` and `/props` fixtures on TinyStories 260K F32 and 15M Q4_0 matched baseline generation settings, including ordered parsed biases and banned-token serialization.

## GBNF literal escaping

`test-server-component --bench-gbnf-literals` measures quoting a 4 KiB literal without escapes, a 1 KiB literal made of escape characters, and converting a 128-value JSON Schema enum to GBNF. The formatter scans bytes directly and copies literal spans in bulk. Tests cover all 256 byte values, adjacent escapes, and unchanged punctuation and UTF-8 bytes. The timed loop uses process CPU time and excludes inference.

CPU-only Release A/B used the same executable and alternated common libraries for nine pairs per core. Every completed pair improved. The CPU 12 trial timed out and was repeated on CPU 8.

| Workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| 4 KiB plain literal | 24.99x | 46.03x |
| 1 KiB escape-heavy literal | 35.25x | 33.29x |
| JSON Schema enum, 128 values | 5.52x | 6.60x |

All eight CPU suites passed. Six live `/completion` cases across TinyStories 260K F32 and 15M Q4_0 matched baseline GBNF and decoded JSON for enums, constants, and escaped object keys.

## GBNF object schema conversion

`test-server-component --bench-gbnf-object-schema` measures GBNF conversion for objects with 24 or 128 optional fields and a 128-required-field control. The fixture checks that the final property and optional suffix rules are present as appropriate. Timing uses process CPU time and excludes inference.

Optional-property suffixes are registered once in the original deepest-first order. Tests cover generated rule-name collisions, declared versus required-first property ordering, and the repeating tail for additional properties.

CPU-only Release A/B alternated common libraries in the same executable. The initial nine-pair runs timed the required-only case last. An 11-pair repeat put it first to reduce effects from preceding workloads. Values are median paired speedups.

| Workload | CPU 10 initial / repeat | CPU 8 initial / repeat |
| --- | ---: | ---: |
| 24 optional fields | 3.56x / 3.29x | 3.92x / 3.74x |
| 128 optional fields | 26.02x / 26.06x | 25.21x / 26.63x |
| 128 required fields | 1.01x / 0.95x | 0.89x / 1.01x |

All eight CPU suites passed. Ten live `/completion` fixtures across two TinyStories models matched baseline GBNF and constrained outputs, including an interleaved object with colliding names and a 128-optional-field grammar.

## JSON Schema reference resolution

`test-server-component --bench-schema-refs` measures schema parsing with 1,024 references to one target, 512 unique array targets, and 128 unique targets reached through nested paths. Every fixture verifies all referenced values and document-owned target pointers. Timings use process CPU time and exclude JSON text parsing, grammar emission, and inference.

The builder owns targets in the final document map from the start. It links available targets immediately and defers links that close a cycle. The resolver walks each local path with one reusable selector string. Tests cover mutual recursion, shared ownership, array references, and empty path components.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| References | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| 1,024 to one target | 1.08x | 1.15x |
| 512 unique array targets | 1.90x | 2.21x |
| 128 unique nested targets | 1.86x | 2.07x |

All eight CPU suites passed. Six live `/completion` cases across two TinyStories models matched baseline grammar and decoded JSON for empty-key paths, repeated array references, and recursive references.

## JSON Schema node construction

`test-server-component --bench-schema-nodes` measures constructing parsed schema nodes for wide and nested objects, tuple items, and alternatives. Fixtures verify property order, required flags, and child kinds before timing. Process CPU timing excludes JSON text parsing, grammar emission, and inference.

The builder reserves known child counts, moves property names into their nodes, and reuses diagnostic path buffers across siblings. Tests check a short property after a long sibling and an error inside a nested tuple.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Schema workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| 512 properties | 1.29x | 1.25x |
| 64 nested properties | 1.23x | 1.20x |
| 512 tuple items | 1.47x | 1.37x |
| 512 alternatives | 1.34x | 1.32x |

All eight CPU suites passed. Six live `/completion` fixtures matched baseline grammar and decoded output for objects, tuples, and type unions across two TinyStories models.

## Additional-property grammar generation

`test-server-component --bench-gbnf-additional-properties` measures building a trie and converting an object schema for 64 or 256 property names with shared Unicode prefixes. Fixtures check trie matches and the emitted additional-property rule. Process CPU time excludes JSON text parsing and inference.

Trie insertion decodes UTF-8 directly into trie edges, and the converter appends exclusion rules into a string. Tests cover duplicate insertion through both APIs, Unicode prefixes, and incomplete codepoints.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| Trie, 64 names | 1.18x | 1.17x |
| Trie, 256 names | 1.15x | 1.13x |
| Full schema, 64 names | 1.26x | 1.15x |
| Full schema, 256 names | 1.20x | 1.16x |

All eight CPU suites passed. Six live `/completion` fixtures on two TinyStories models emitted baseline-identical GBNF for schemas with Unicode names, long shared prefixes, and empty property names. These live fixtures exercise grammar preparation with generation disabled.

## GBNF pattern conversion

`test-server-component --bench-gbnf-patterns` measures conversion of objects with 24 or 128 required string fields. Pattern fields use a repeated group, a wildcard, and a digit class. Plain string fields serve as controls. Process CPU time excludes JSON text parsing and inference.

Pattern conversion records new rules and removes them on failure. Tests check rollback after helper creation, preservation of a shared helper with a suffixed name, and the diagnostic for invalid syntax.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| Plain, 24 fields | 1.07x | 0.99x |
| Pattern, 24 fields | 1.73x | 1.74x |
| Plain, 128 fields | 1.09x | 1.02x |
| Pattern, 128 fields | 4.85x | 4.15x |

All eight CPU suites passed. Four live `/completion` fixtures per TinyStories model produced baseline-identical grammar on both models. One fixture per model also generated a matching JSON string.

## Jinja lexer newline normalization

`test-jinja --bench-lexer-newlines` measures lexing synthetic templates with one interpolation and 64 or 4,096 lines of text. It varies the source line endings between LF, CRLF, and bare CR. The lexer copies spans between CRLF pairs in place, avoiding repeated shifts of the remaining source. The timed loop uses process CPU time and excludes parsing, rendering, and inference.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Endings | Lines | CPU 10 | CPU 8 |
| --- | ---: | ---: | ---: |
| LF | 64 | 0.97x | 1.00x |
| CRLF | 64 | 1.43x | 1.52x |
| Bare CR | 64 | 0.95x | 1.05x |
| LF | 4,096 | 1.13x | 1.01x |
| CRLF | 4,096 | 23.70x | 23.35x |
| Bare CR | 4,096 | 1.01x | 1.07x |

Regression tests check trailing and adjacent mixed endings, embedded NUL bytes, and token positions. All nine CPU suites passed. Sixteen live `/apply-template` requests produced byte-identical baseline prompts using the Qwen2.5 template with four newline variants on two TinyStories models.

## Jinja JSON string encoding

`test-jinja --bench-json-string-encoding` measures Jinja JSON serialization for short and long strings, dense escapes, and a tool-like array of objects. The writer emits runs of ordinary bytes in bulk and writes object keys directly. The timed loop uses process CPU time and excludes Jinja parsing, template execution, and inference.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| Short string, 4 bytes | 1.21x | 1.17x |
| Plain string, 4,096 bytes | 8.06x | 5.17x |
| Dense escapes, 1,024 bytes | 3.77x | 3.43x |
| Tool-like objects, 64 entries | 2.72x | 2.01x |

Regression tests check exact output for every ASCII byte, UTF-8, multipart strings, and escaped keys with custom separators, sorting, and indentation. All nine CPU suites passed. Eight live `/apply-template` requests using two Qwen templates and two TinyStories models produced byte-identical baseline prompts. The embedded JSON decoded to the original tool definitions.

## TTS text normalization

`test-jinja --bench-tts-normalization` measures speech text scanning with uncaptured numbers, money and time captures, and rules that never match the input. A fourth workload substitutes money captures into text. The scanner reuses capture and rollback buffers across rule attempts. Timings use process CPU time and exclude pattern compilation, template execution, and audio generation.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| Scan without captures | 1.33x | 1.13x |
| Scan with captures | 2.29x | 2.10x |
| Scan with no matches | 2.67x | 2.62x |
| Substitute captures | 2.14x | 2.09x |

Regression tests cover UTF-8 byte offsets, failed alternatives and optional groups, discarded lookahead captures, zero-width matches, and unchanged outputs after a failed direct match. All nine CPU suites passed. The Python reference agreed with four new capture fixtures and passed all 15 TTS normalization template assertions.

## PEG delimiter scanning

`test-peg-parser --bench-until-delimiter-scan` measures scanning up to one of several delimiters. The parser skips ordinary ASCII bytes that cannot start a delimiter and checks decoded non-ASCII codepoints against the trie's first edges. Timings include trie construction and parsing, and use process CPU time.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| Short reply, 13 bytes | 1.10x | 1.09x |
| Ordinary ASCII, 8,192 bytes | 7.96x | 7.40x |
| Repeated false prefixes, 8,704 bytes | 2.99x | 2.90x |
| CJK and emoji, 5,120 bytes | 1.75x | 1.76x |

Regression tests cover NUL and Unicode delimiters, nonzero start offsets, partial delimiters, incomplete codepoints, and malformed UTF-8 spans. All nine CPU suites passed. Three constrained Qwen3 chat fixtures on each of two TinyStories models preserved reasoning and reply content in both streamed and nonstreamed responses.

## Regex literal escaping and string joins

`test-peg-parser --bench-text-helpers` measures escaping literal grammar triggers and joining grammar fragments. The escaper scans bytes and copies ordinary spans as a block. Joins append directly to the output string. Timings use process CPU time and cover the helpers themselves.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| Escape a 10-byte trigger | 19.28x | 22.98x |
| Escape 4,096 ordinary bytes | 33.34x | 22.12x |
| Escape 1,024 metacharacters | 26.37x | 26.90x |
| Join two fragments | 3.73x | 4.31x |
| Join 512 alternatives | 3.03x | 3.16x |

Regression tests compare all 256 byte values, check that a compiled trigger matches its literal and rejects a near miss, and verify empty fields, empty separators, and embedded NULs in joins. All nine CPU suites passed. Eight live `/completion` requests on two TinyStories models matched baseline grammar and output for enum and union schemas and lazy grammar initialization.

## UTF-8 sanitization

`test-peg-parser --bench-utf8-sanitization` measures scanning text and repairing malformed UTF-8. The sanitizer skips ASCII in eight-byte words and uses the existing decoder for multibyte input. Timings use process CPU time and include constructing the repaired string when the input changes.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| Short ASCII, 11 bytes | 3.91x | 4.50x |
| Long ASCII, 8,192 bytes | 52.33x | 36.01x |
| Sparse repairs, 8,320 bytes | 12.84x | 13.10x |
| CJK and emoji, 5,120 bytes | 1.11x | 1.07x |
| Dense repairs, 1,024 bytes | 1.01x | 1.06x |

Regression tests check malformed prefixes at every byte offset from 0 through 16, embedded NULs, and incomplete streaming tails. All nine CPU suites passed, including chat-level malformed text recovery and rejection of malformed tool calls.

## Chat message span scanning

`test-server-component --bench-message-spans` measures finding role boundaries in pretokenized conversations. Each fixture checks every role, start, and length. The scanner searches for a shared opening token between media skips, filters distinct delimiters by their first token, and emits spans directly. Timings use process CPU time and exclude tokenization and inference.

CPU-only Release A/B alternated common libraries in the same executable for nine pairs per core. Values are median paired speedups.

| Workload | CPU 10 | CPU 8 |
| --- | ---: | ---: |
| Shared start, 68 tokens | 7.78x | 6.89x |
| Shared start, 65,536 tokens | 21.68x | 28.30x |
| Distinct starts, 65,536 tokens | 2.37x | 2.21x |
| Shared start with media skips, 65,536 tokens | 22.09x | 27.22x |

Regression cases cover delimiter priority, overlapping starts, empty delimiters, skipped regions, and truncated tails. All nine CPU suites passed. Six live multi-turn ChatML fixtures on two TinyStories models produced baseline-identical streamed and nonstreamed replies with prompt caching enabled.

## Reproduce

```sh
ctest --test-dir build-serving-cpu -R '^(test-sha256|test-server-component|test-server-quasar-cache|test-mtmd-c-api|test-chat|test-json-schema|test-json-schema-to-grammar|test-peg-parser|test-jinja)$' --output-on-failure
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-stop-matching
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-chat-parse
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-chat-deltas
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-pcm-output
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-media-base64
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-base64-output
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-embedding-response
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-json-arrays
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-token-pieces
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-sse
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-rerank-response
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-rerank-prompt
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-mixed-tokenize /path/to/stories260K-f32.gguf
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-prompt-shapes
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-detokenize /path/to/stories260K-f32.gguf
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-response-fields
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-completion-probabilities
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-prometheus-metrics
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-generation-settings
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-request-schema
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-dry-breakers
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-logit-bias /path/to/stories15M-q4_0.gguf
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-gbnf-literals
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-gbnf-object-schema
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-schema-refs
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-schema-nodes
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-gbnf-additional-properties
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-gbnf-patterns
taskset -c 10 build-serving-cpu/bin/test-jinja --bench-lexer-newlines
taskset -c 10 build-serving-cpu/bin/test-jinja --bench-json-string-encoding
taskset -c 10 build-serving-cpu/bin/test-jinja --bench-tts-normalization
taskset -c 10 build-serving-cpu/bin/test-peg-parser --bench-until-delimiter-scan
taskset -c 10 build-serving-cpu/bin/test-peg-parser --bench-text-helpers
taskset -c 10 build-serving-cpu/bin/test-peg-parser --bench-utf8-sanitization
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-message-spans
```
