# Prompt-cache eviction and restore benchmarks

## Cache pressure

`test-server-quasar-cache --bench-cache-pressure` measures server cache policy with synthetic entries. Each entry has one token and 64 bytes of state. The pressure cases evict the oldest 75% of entries to satisfy a byte cap, satisfy a token cap, or admit a new state. Every sample checks the survivor count and oldest remaining prompt. Fixture construction and logging are outside the timed work.

CPU-only Release build on the AMD host, pinned to CPU 10. Each value is the median of seven interleaved benchmark runs, each reporting the median of 11 samples. Times are microseconds per update or admission.

| Entries | Workload | Recount after each eviction | Running totals |
| ---: | --- | ---: | ---: |
| 32 | No pressure | 0.330 | 0.260 |
| 32 | Byte eviction | 2.200 | 1.470 |
| 32 | Token eviction | 1.630 | 1.200 |
| 32 | Admission | 2.920 | 2.220 |
| 512 | No pressure | 10.040 | 7.720 |
| 512 | Byte eviction | 531.648 | 35.600 |
| 512 | Token eviction | 487.027 | 31.371 |
| 512 | Admission | 542.468 | 43.061 |
| 2048 | No pressure | 53.721 | 38.010 |
| 2048 | Byte eviction | 10873.855 | 150.762 |
| 2048 | Token eviction | 10065.134 | 133.012 |
| 2048 | Admission | 10796.304 | 182.413 |

The update and admission paths take the byte total after checkpoint trimming. Eviction then subtracts each removed entry's contribution. The counts stay local to the operation.

## Checkpoint pressure

`--bench-checkpoint-pressure` measures a cache at its byte cap, checkpoint-only trimming, trimming followed by whole-prompt eviction, and admission that trims existing checkpoints. The fixtures rotate the prompt-end checkpoint through list positions. Each sample checks the remaining byte total, FIFO survivors, and retention of the prompt-end checkpoint of every surviving original entry.

CPU-only Release on CPU 10. Values are median microseconds per operation from 13 runs with rotating build order. Each run reports the median of 17 samples.

| Entries x checkpoints | Workload | Original | Reuse trim total | Reuse total and erase directly |
| --- | --- | ---: | ---: | ---: |
| 32 x 8 | At cap | 2.130 | 1.170 | 1.160 |
| 32 x 8 | Trim | 11.350 | 10.660 | 9.860 |
| 32 x 8 | Trim then evict | 19.820 | 19.900 | 19.090 |
| 32 x 8 | Admit | 11.920 | 11.230 | 10.400 |
| 512 x 32 | At cap | 260.074 | 140.662 | 139.532 |
| 512 x 32 | Trim | 827.671 | 740.540 | 752.910 |
| 512 x 32 | Trim then evict | 1443.150 | 1373.828 | 1391.959 |
| 512 x 32 | Admit | 850.072 | 759.980 | 749.140 |

Trimming returns the remaining cached bytes so update and admission can reuse the total. It erases eligible checkpoints as it walks the list. Both selection paths share the prompt-end rule and preserve the first checkpoint tied for largest token count.

Live CPU checks on the synthetic Qwen3.5 recurrent fixture used context 256, batch 32, ubatch 16, eight context checkpoints, and a 16-token checkpoint interval. With a 1 MiB cache, a 48-token unrelated request displaced a 96-token prompt. Returning to that prompt trimmed two checkpoints, restored 92 tokens, and matched four cold-reference output tokens. A 96-token displacer exceeded the admission budget after trimming, evicted the prompt, and matched the same cold-reference output with zero cached tokens.

## Spilled-checkpoint lookup

`--bench-spill-lookup` writes a temporary spill index and times in-memory lookup. It covers repeated, interleaved, and distinct prefix lengths, plus a predicate that rejects every matching candidate except the last. File creation, payload reads, and restore are outside the timed section.

CPU-only Release on CPU 10. Each cell shows reference to optimized median microseconds per lookup across nine runs. Each run takes the median of nine samples of 16 lookups.

| Workload | 8 entries, 32 tokens | 8 entries, 1,024 tokens | 64 entries, 8,192 tokens |
| --- | ---: | ---: | ---: |
| Same-length miss | 0.193 to 0.193 | 7.574 to 0.963 | 488.373 to 7.746 |
| Interleaved-length miss | 0.147 to 0.152 | 6.845 to 3.463 | 481.275 to 30.337 |
| Distinct-length miss | 0.163 to 0.168 | 7.173 to 7.164 | 456.651 to 457.154 |
| Filtered hit | 0.194 to 0.194 | 7.552 to 0.976 | 488.241 to 7.918 |

Lookup keeps the four most recently computed long-prefix hashes for that query. Candidate order, equal-length ties, and the on-disk hash and validation are preserved. A regression test corrupts the first of two equal-length candidates, then verifies that the next candidate restores the expected bytes.

The synthetic Qwen3.5 fixture spilled three checkpoints with a two-checkpoint slot cap. After branching at token 70, it restored 64 tokens from disk and generated the same token IDs as a cold run. With spill disabled, the branch reused zero tokens and generated the same IDs.

## Spill writes and disk budget

`--bench-spill-writes` measures reading the tracked byte total and writing a checkpoint at a full spill cap. Writes evict either one entry or one quarter of the index. The fixture uses real temporary files and verifies the byte cap, survivor count, and oldest surviving key outside the timed section.

The spill cache tracks file bytes as entries are committed or removed. A write that needs several victims selects them from a temporary LRU heap and compacts the entry list once. Surviving entries retain insertion order for lookup.

CPU-only Release on CPU 10 with temporary files on tmpfs. Values are median microseconds per operation across nine interleaved runs of the original and optimized builds. Each run records nine samples.

| Entries | Tracked byte total | Write, evict one | Write, evict one quarter |
| ---: | ---: | ---: | ---: |
| 32 | 0.016179 to 0.001179 | 19.390 to 17.730 | 44.981 to 48.671 |
| 512 | 0.204219 to 0.001516 | 32.120 to 35.160 | 1005.504 to 769.601 |
| 2048 | 1.122302 to 0.001375 | 37.081 to 32.440 | 7655.582 to 2159.018 |

Tests check the byte total after duplicate writes, failed writes, rejected loads, reinitialization, and cleanup. The multi-eviction test touches an older entry and verifies true LRU order and survivor ordering. Under a live 1 MiB cap, the synthetic Qwen3.5 fixture evicted five spilled checkpoints, peaked at 984,292 bytes, restored 64 of 70 shared tokens, and matched cold output.

## Spill reads

`--bench-spill-reads` times restores with a valid file, a prefix mismatch at the first or last token, and a damaged checksum. It covers 1,024-token prefixes with 64 KiB target payloads and 8,192-token prefixes with 4 MiB target payloads. The benchmark checks all restored payloads and confirms rejected files leave no indexed bytes.

The reader checks section lengths against a remaining-byte budget before allocating. It then compares the stored prefix in 4 KiB chunks before reading checkpoint payloads.

CPU-only Release on CPU 10 with files on tmpfs. Before and after timings are median microseconds across 13 interleaved runs of 11 samples. Timed rejection includes removing the bad file.

| Workload | 64 KiB, original to optimized | 4 MiB, original to optimized |
| --- | ---: | ---: |
| Valid restore | 18.200 to 16.980 | 1497.060 to 1508.831 |
| First-token mismatch | 18.020 to 12.360 | 1466.060 to 297.564 |
| Last-token mismatch | 19.070 to 11.991 | 1526.570 to 347.225 |
| Damaged checksum | 28.031 to 26.960 | 2625.775 to 2210.760 |

Tests cover invalid section lengths, appended bytes, short caller prompts, and a mismatch after the first prefix chunk. A failed load preserves the caller's existing checkpoint. The live Qwen3.5 fixture under a 1 MiB spill cap again restored 64 of 70 shared tokens and matched cold output.

## Live RAM restore

The HTTP benchmark's `--ram-restore` case seeds the slot, replaces it with an unrelated prompt, then requests the original prompt. Each restore checks generated token IDs against the cold reference and requires the expected cached-token count.

CPU-only server, one slot, two threads, context 128, 64 MiB RAM cache. Each row passed six restore samples. All 96 measured requests across cold, repeat, shared-prefix and restore scenarios matched their cold-reference output and expected cache counts.

| Model | Shared prefix tokens | Restored tokens | Reprocessed tokens | Restore wall time, median |
| --- | ---: | ---: | ---: | ---: |
| stories260K F32 | 63 | 73 | 1 | 1.609 ms |
| stories260K F32 | 64 | 74 | 1 | 2.285 ms |
| stories260K F32 | 65 | 75 | 1 | 3.539 ms |
| stories15M Q4_0 | 96 | 100 | 1 | 15.703 ms |

The same 64-token case with `--cache-ram 0` failed the restore check with zero cached tokens.

## Prompt lookup

The lookup benchmark scans 1, 8, or 64 cached histories against a 512- or 8,192-token request, plus a six-token reasoning span. Raw matching diverges at the span. Reasoning-aware matching removes it and diverges at the last visible token. Each sample checks the total prefix length across all candidates.

The unprepared control constructs a fresh matcher for every candidate, which repeats the request transformation. The prepared case constructs one matcher per scan and strips the request on the first eligible text match. Multimodal comparisons still use the original token stream.

CPU-only Release on CPU 10. Values are median microseconds per scan from seven interleaved runs, each taking the median of 17 samples. Raw samples average 64 scans to reduce timer noise.

| Visible request tokens | Cached histories | Reasoning, unprepared | Reasoning, prepared | Raw, unprepared | Raw, prepared |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 1.110 | 1.080 | 0.018 | 0.018 |
| 512 | 8 | 8.370 | 5.650 | 0.138 | 0.121 |
| 512 | 64 | 67.931 | 42.610 | 1.098 | 0.958 |
| 8192 | 1 | 14.751 | 14.850 | 0.025 | 0.024 |
| 8192 | 8 | 116.652 | 81.141 | 0.201 | 0.181 |
| 8192 | 64 | 1112.296 | 688.510 | 1.607 | 1.472 |

Tests cover a text, media, text candidate sequence, a multimedia request, and an input that becomes empty after stripping. A live stories260K F32 check also exercised slot routing and RAM restoration with `--reasoning-tokens and,was`. Raw routing chose the slot with a 36-token raw prefix. Reasoning-aware routing chose the slot with a five-token raw prefix and a full visible match. After displacement, RAM restore reused those same five raw KV tokens. Both routing and restore generated the same token IDs as cold requests.

## Reasoning-span stripping

The stripping benchmark checks exact output against the token-by-token reference before timing 16,384-token histories. It covers clean text, a span every 512 tokens, a span every eight tokens, a dense opening followed by sparse spans, and an unclosed span beginning halfway through.

The implementation finds the first opening marker, copies the visible prefix as a range, and runs the existing token state machine from the marker onward. The earlier bulk-span and direct-write variants were dropped after they slowed dense histories.

CPU-only Release, pinned to CPU 10. Times are median microseconds from 17 runs. Each run reports the median of 17 samples of 64 strips.

| History | Token-by-token reference | Clean-prefix fast path |
| --- | ---: | ---: |
| Clean | 18.579 | 6.631 |
| Sparse | 18.611 | 19.375 |
| Dense | 15.996 | 16.216 |
| Mixed | 18.539 | 19.226 |
| Truncated | 13.577 | 7.976 |

Clean and truncated histories were 2.80x and 1.70x faster. The three fixtures with an early marker were 1.4% to 4.1% slower in this run.

The regression suite exhaustively compares 195,312 short histories against the reference. It covers overlapping marker and whitespace tokens, coincident markers, empty input, and open spans.

## Multimodal positions and checkpoint reuse

`test-server-component --bench-media-positions` measures token-to-position conversion, position-to-token conversion, and resident checkpoint reuse. The fixtures combine 8,192 or 65,536 text tokens with zero, four, or 32 M-RoPE image chunks. The zero-image case keeps media mode enabled. The reuse case rejects the last checkpoint and rolls back to a checkpoint halfway through the prompt.

Position conversion jumps over text runs and visits media chunks in order. The tests compare each prefix and cutoff with explicit segment boundaries, including adjacent chunks, a leading image, a trailing image, and M-RoPE images whose token counts exceed their position counts.

CPU-only Release on CPU 10. Each cell shows original to optimized median microseconds per operation from nine interleaved runs. Each run records nine samples of 64 operations.

| Text tokens | Images | Token to position | Position to token | Resident checkpoint reuse |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 0 | 0.0044 to 0.0050 | 3.925 to 0.0050 | 2.112 to 0.0233 |
| 8192 | 4 | 23.682 to 0.0611 | 33.159 to 0.0577 | 38.026 to 0.1095 |
| 8192 | 32 | 41.233 to 0.4675 | 53.280 to 0.4805 | 67.971 to 0.7270 |
| 65536 | 0 | 0.0048 to 0.0055 | 32.778 to 0.0048 | 16.502 to 0.0261 |
| 65536 | 4 | 180.138 to 0.0630 | 267.349 to 0.0603 | 313.362 to 0.1063 |
| 65536 | 32 | 250.103 to 0.4783 | 351.327 to 0.4875 | 355.067 to 0.7291 |

The standalone MTMD C API round-trip test passes with the new M-RoPE fixture. The server test also verifies that checkpoint reuse returns the expected position and token count independently.

## Slot-token persistence

`test-server-component --bench-token-persistence` measures versioned token-state save and restore in memory across 8,192 or 131,072 text tokens and zero, four, or 32 media chunks. Fixtures alternate normal and M-RoPE image chunks. Each fixture checks serialized bytes, exact prompt prefix, and prefix hashes after restore.

Restore moves the decoded token vector into its final owner, reads media blobs through bounded views, and computes prefix hashes once after the media map is complete. The compatibility test assembles the version-one byte layout independently and checks padding, missing projector handling, and invalid blob lengths.

CPU-only Release on CPU 10. Times are median microseconds across 11 interleaved runs. Each run records nine samples of eight operations. Speedup is the median of the paired restore ratios.

| Text tokens | Media chunks | Save, original to final | Restore, original to final | Restore speedup |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 0 | 1.886 to 2.035 | 227.424 to 107.695 | 2.06x |
| 8192 | 4 | 14.493 to 15.109 | 261.977 to 135.369 | 2.00x |
| 8192 | 32 | 75.276 to 74.223 | 658.251 to 231.654 | 2.42x |
| 131072 | 0 | 26.320 to 25.699 | 4688.532 to 1737.468 | 2.46x |
| 131072 | 4 | 39.012 to 32.143 | 4919.246 to 2119.929 | 2.13x |
| 131072 | 32 | 124.063 to 100.657 | 4211.286 to 2025.598 | 2.03x |

A direct-write save variant had no consistent gain and was dropped. The save rows serve as a control for the reader-only change.

Live CPU validation restored slot files written by the previous build after restarting the server. The TinyStories fixture reused 70 shared tokens. The recurrent Qwen3.5 fixture reused 64 of 70 shared tokens. Both returned the same generated token IDs as cold requests.

## Full slot-file restore

`scripts/quasar-bench-slot-restore.py` measures the server's reported restore time and HTTP wall time for an existing slot file. It checks that every sample returns the expected slot, filename, token count, and byte count. `--expect-bytes` also checks the reported number of bytes against the known file size.

The checkpoint appendix reader validates lengths and required target data for every record. It seeks past payloads outside the configured retention limit and preserves the byte offset used to locate any following draft state.

The CPU fixture uses Qwen3.5 recurrent slots saved with a retention limit of 32, a context size of 256, an ubatch of eight, and an eight-token checkpoint interval. Save a file from a populated slot, then restart the server with the desired `--ctx-checkpoints` value and the same slot-save directory.

The 96- and 220-token prompts saved four and eight checkpoints. A 64-checkpoint stress fixture repeats the eight valid checkpoint records. The benchmark ran on CPU 10 and 11 with files on tmpfs. Times are median server milliseconds from 60 interleaved restores per cell. Build order and fixture order alternate.

| Retained limit | 4 on disk | 8 on disk | 64 on disk |
| ---: | ---: | ---: | ---: |
| 0 | 0.303 to 0.202 | 0.474 to 0.279 | 1.910 to 0.405 |
| 1 | 0.400 to 0.276 | 0.603 to 0.388 | 2.200 to 0.548 |
| 4 | 0.470 to 0.490 | 0.668 to 0.552 | 2.497 to 0.758 |
| 32 | 0.790 to 0.731 | 0.724 to 0.734 | 4.686 to 3.085 |

Across limits zero, one, four, and 32, both builds reported identical restored bytes, token counts, and cache reuse for early and late branches. Each branch matched cold generation token-for-token. The malformed discarded-record and trailing draft-appendix regression cases also passed against the local Qwen3.5 server. The full-retention measurements show run-to-run variation near the original timings.

```sh
python3 scripts/quasar-bench-slot-restore.py ckpt-220.bin --repetitions 30 --expect-bytes 1498056
```

## Direct CPU slot restore

The file reader restores tensors backed by the standard CPU buffer directly from the file. Device-backed tensors still use the backend transfer path. The reader checks remaining file bytes before allocating staging or transferring tensor data.

A CPU-only two-thread TinyStories 15M Q4_0 server restored a 28,377,284-byte slot holding 4,096 prompt tokens. The fixture overrides the model's context metadata to 8,192 to exercise large cache I/O. The page cache was warm. Each process discarded three warmups and timed 19 restores using the server's reported latency.

| A/B pair | Baseline median ms | Direct restore median ms |
| --- | ---: | ---: |
| Baseline then direct | 5.419 | 3.683 |
| Direct then baseline | 5.738 | 3.573 |

Both versions saved restored state back byte-for-byte and reproduced the same greedy token while reusing 4,095 prompt tokens. The direct reader rejected a fixture truncated within tensor data, then restored the good state in the same process.

## Reproduce

```sh
ctest --test-dir build-serving-cpu -R '^(test-sha256|test-server-component|test-server-quasar-cache|test-mtmd-c-api)$' --output-on-failure
taskset -c 10 build-serving-cpu/bin/test-server-quasar-cache --bench-cache-pressure
taskset -c 10 build-serving-cpu/bin/test-server-quasar-cache --bench-checkpoint-pressure
taskset -c 10 build-serving-cpu/bin/test-server-quasar-cache --bench-spill-lookup
taskset -c 10 build-serving-cpu/bin/test-server-quasar-cache --bench-spill-writes
taskset -c 10 build-serving-cpu/bin/test-server-quasar-cache --bench-spill-reads
taskset -c 10 build-serving-cpu/bin/test-server-quasar-cache --bench-cache-lookup-unprepared
taskset -c 10 build-serving-cpu/bin/test-server-quasar-cache --bench-cache-lookup
taskset -c 10 build-serving-cpu/bin/test-server-quasar-cache --bench-reasoning-strip
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-media-positions
taskset -c 10 build-serving-cpu/bin/test-server-component --bench-token-persistence
build-serving-cpu/bin/llama-server -m model.gguf -ngl 0 -t 2 -np 1 -c 128 --cache-ram 64
```

With the server running, use another terminal.

```sh
python3 scripts/quasar-bench-prompt-cache.py --prefix-tokens 64 --repetitions 6 --ram-restore
```
