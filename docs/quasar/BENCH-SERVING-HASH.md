# Serving SHA-256 benchmarks

## SHA-256

CPU measurements on the AMD host (a 16-core AVX2 desktop CPU, GCC 16.2.0, `-O3 -DNDEBUG`), against `8b319d7f0`. Each number is the median of nine runs pinned to CPU 10. Run order rotated across the baseline, block update, and block update plus padding changes. Metrics are process CPU seconds for the full batch.

| Workload | Baseline | Block update | With block padding | CPU time saved |
| --- | ---: | ---: | ---: | ---: |
| 64-byte input, 300,000 hashes | 0.165417 | 0.135658 | 0.121976 | 26.3% |
| Prompt prefix block, 288 bytes, 160,000 hashes | 0.204984 | 0.157251 | 0.155464 | 24.2% |
| Media payload, 4 MiB, 16 hashes | 0.259075 | 0.211963 | 0.200033 | 22.8% |
| Media payload, 4 MiB in 4093-byte updates, 16 hashes | 0.257265 | 0.187504 | 0.195887 | 23.9% |

The benchmark covers hashing work. The server hashes 32 bytes of previous digest plus 64 four-byte tokens per text block. Media IDs hash a complete payload. Chunked input exercises the streaming SHA-256 API.

All benchmark digest checksums matched across variants. The known-answer suite covers padding boundaries, empty updates, every split through byte 129, and repeated 61-byte updates. It passed with ASan and UBSan. A separate fixed-seed comparison with Python `hashlib` matched all 516 unaligned one-shot and randomly chunked inputs.

## Server prefix construction

With block-wise SHA-256 held fixed, `test-server-component --bench-prefix-hashes` exercised bulk construction and per-token append on 16,384-token inputs. CPU seconds are medians of 15 interleaved runs pinned to CPU 10. Each run constructed 256 inputs per workload.

| Workload | Existing buffer growth | Early return and buffer reservation | CPU time saved |
| --- | ---: | ---: | ---: |
| Bulk | 0.067546 | 0.067567 | -0.03% |
| Incremental | 0.090689 | 0.084879 | 6.41% |

The reservation reduced incremental CPU time in 11 of 15 pairs. All digests matched. An earlier stack-buffer variant saved 7.84% on incremental construction but cost 3.66% on bulk construction.

## Raw prefix lookup

`test-server-component --bench-prefix-lookup` measures exact matches, shorter matching histories, and divergence near the beginning, middle, and end at 512, 8,192, and 131,072 tokens. Each row rotates through eight candidates. Fixture construction and exact token-prefix checks run outside the timed loop.

For 16 or more hash blocks, a byte mismatch in the first digest rules out a matching block. A full terminal digest match covers the entire comparable prefix. Other cases use binary search. The earlier midpoint-plus-endpoint variant had larger regressions on interior mismatches.

CPU-only Release on CPU 10. Each cell shows original to optimized production lookup, in median CPU nanoseconds across 15 runs with rotating build order. The comparison uses the `probe` row from both builds, which includes the full lookup call. The `binary` row in the CLI is a text-only search control.

| Workload | 512 tokens | 8,192 tokens | 131,072 tokens |
| --- | ---: | ---: | ---: |
| Exact | 8.980 to 9.434 | 15.213 to 6.729 | 22.568 to 6.786 |
| Shorter match | 7.286 to 7.988 | 13.756 to 6.706 | 20.733 to 6.855 |
| Early mismatch | 10.403 to 10.818 | 15.015 to 5.569 | 19.917 to 5.524 |
| Middle mismatch | 9.445 to 9.346 | 16.048 to 16.544 | 23.216 to 25.135 |
| Late mismatch | 9.712 to 10.014 | 15.667 to 16.739 | 22.392 to 24.380 |

The correctness suite covers hash-block boundaries, unequal input lengths in both directions, hashes with equal first bytes and different remaining bytes, and matched hash boundaries that land inside multimedia chunks.

The HTTP benchmark passed another 48 requests at shared prefixes of 1,023, 1,024, and 1,025 tokens on stories260K F32 with context 2,048 and a 64 MiB RAM cache. Cold, repeat, shared-prefix, and RAM-restore requests matched cold token IDs and exact cache counts across the 16-block cutoff.

## HTTP prompt-cache checks

CPU-only Release build, two threads, one slot, context 128, eight generated tokens per request. Each scenario ran six times per model and prefix length. All 72 measured requests matched their cold reference token-for-token and reused exactly the expected number of tokens.

| Model and shared prefix | Cold prefill | Repeat prefill | Shared-prefix prefill |
| --- | ---: | ---: | ---: |
| stories260K F32, 63 tokens | 3.069 ms | 0.362 ms | 1.349 ms |
| stories260K F32, 64 tokens | 2.227 ms | 0.372 ms | 1.085 ms |
| stories260K F32, 65 tokens | 2.766 ms | 0.412 ms | 1.385 ms |
| stories15M Q4_0, 96 tokens | 13.982 ms | 2.438 ms | 3.048 ms |

## CPU inference reference

Seven runs with two threads pinned to CPUs 10 and 11. Values are mean tokens per second. The shared host showed substantial run-to-run variation. This matrix records workload coverage and throughput for future comparisons.

| Model | Prefill 64 | Prefill 128 | Decode 16 | Decode 64 |
| --- | ---: | ---: | ---: | ---: |
| stories15M Q4_0 | 3,221 | 6,879 | 1,218 | 1,114 |
| stories15M MoE F16 | 2,605 | 2,966 | 370 | 287 |

## Reproduce

Build `test-sha256`, `test-server-component`, and `test-server-quasar-cache` in Release mode.

```sh
ctest --test-dir build -R 'test-sha256|test-server-component|test-server-quasar-cache' --output-on-failure
build/bin/test-sha256 --bench
build/bin/test-server-component --bench-prefix-hashes
build/bin/test-server-component --bench-prefix-lookup
```

The HTTP benchmark takes a dedicated single-slot server with a text model that supports full KV reuse. It reports wall, prefill, and decode medians for cold, exact-repeat, and shared-prefix prompts. Each sample checks generated token IDs against the cold reference and checks the exact number of cached and processed tokens.

```sh
python3 scripts/quasar-bench-prompt-cache.py --url http://127.0.0.1:8080 --prefix-tokens 64
```

Run the CPU inference matrix once per model.

```sh
taskset -c 10,11 build/bin/llama-bench -m model.gguf -dev none -ngl 0 -t 2 -p 64,128 -n 16,64 -r 7 -o json
```
