# GDN rollback by replay on Vulkan and CUDA

`GGML_OP_GATED_DELTA_NET_REPLAY` (`ggml_gated_delta_net_replay`, PrismML ARC-LAB) keeps one base state per
recurrent layer plus a small update record per later token, instead of `K = 1 + n_rs_seq` full state snapshots.
Rolling back `r` rejected tokens means re-applying `m - r` records on the next call. Until now only the CPU and
SYCL backends could run it, so Vulkan and CUDA servers kept the snapshot planes.

## What changed

| Piece | Where |
|---|---|
| Vulkan: replay mode in the GDN shader (records reuse the raw-gate binding, control reuses the rows binding, so the pipeline stays at `MAX_PARAMETER_COUNT` bindings) | `ggml-vulkan/vulkan-shaders/gated_delta_net.comp`, `ggml-vulkan.cpp` |
| CUDA: stand-alone kernel, same expressions as `gated_delta_net_cuda` so replayed states are bit-identical to snapshots | `ggml-cuda/gated_delta_net_replay.{cu,cuh}` |
| Runtime: replay is allowed when every recurrent layer is on CPU, SYCL, Vulkan or CUDA | `src/llama-memory-recurrent.cpp` |
| Graph inputs (`ctrl`, `rows`, `wrow`) work in device buffers, not only host buffers | `src/llama-graph.cpp` |
| Several sequences per launch (batched `SET_ROWS` of the records), opt-in | `src/models/delta-net-base.cpp` |
| Tests: replay chain with 1-4 sequences, per-sequence controls | `tests/test-backend-ops.cpp` |

Replay applies to qwen35-family models (Ternary Bonsai 2 9B/27B), F32 state, `S = 128`, scalar gate.

## Switches

| Variable | Effect |
|---|---|
| `LLAMA_GDN_REPLAY=0` | keep the snapshot planes |
| `LLAMA_GDN_REPLAY_MULTI=1` | allow replay with `-np > 1` (off by default, see limits) |

The server log line `llama_memory_recurrent: GDN rollback by replay: on|off` shows the decision (needs `-lv 4`).

## Measured (RX 9070 XT, Vulkan, Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0, MTP + ngram-mod, `--spec-draft-n-max 2`)

Recurrent-state buffer (`llama_memory_recurrent` RS buffer, 24 recurrent layers, 2 records per bank):

| slots | snapshot planes | replay | saved |
|---|---:|---:|---:|
| `-np 1` | 150.75 MiB | 102.75 MiB | 48 MiB (32%) |
| `-np 4` | 603.00 MiB | 411.00 MiB (`LLAMA_GDN_REPLAY_MULTI=1`) | 192 MiB (32%) |

Replay needs 2 S planes instead of `1 + n_rs_seq`; one plane is 48 MiB per slot for this model, so the saving
grows with `n_rs_seq` (3 records: 4 planes down to 2). It is small next to the 2.3 GiB of weights and the KV cache,
so this is a "more slots or more context in the same VRAM" feature, not a speed feature.

Codegen benchmark (`scripts/quasar-codegen-bench.py`, 8 distinct ~5k-token repo-context requests, 384 tokens, temp 0):

| setup | TTFT | decode tok/s per request | aggregate tok/s | draft acceptance |
|---|---:|---:|---:|---:|
| `-np 1` replay | 1596 ms | 244 | 105.4 | 0.76 |
| `-np 1` snapshot | 1612 ms | 241 | 103.9 | 0.76 |
| `-np 4`, 4 concurrent, replay (4 runs) | 3715 ms | 69 | 108.6 | 0.80 |
| `-np 4`, 4 concurrent, snapshot (4 runs) | 3398 ms | 71 | 110.7 | 0.80 |

- **One slot:** generated text is identical (8/8 requests) with replay on and off, and speed is within noise.
- **Four slots, one request at a time (`-np 4`, n_seqs = 1 per launch):** text identical, 8/8.
- **Four concurrent requests:** text cannot be compared, because batched numerics already make two snapshot runs
  differ from each other (2/8 identical between two snapshot runs, 1/8 between two replay runs). Acceptance is the
  same (0.80). TTFT is about 9% higher with replay: in replay mode the graph cannot use the rows-mode state read
  (the F7 gather removal), so each layer still gathers its state and writes through a copy and a `SET_ROWS`.
  Aggregate throughput is within noise (one replay run at 100 tok/s, the rest 111-112).
- **Rollback cost:** a rejected draft costs `m - r` rank-1 state updates inside the next launch (about 0.5 M
  multiply-adds per record per layer for this model), instead of a plane switch. No effect is visible in decode speed.

## Correctness checks

`test-backend-ops -o GATED_DELTA_NET_REPLAY` (14 cases, CPU and Vulkan0): replay chain versus the snapshot chain on
the same backend must match exactly (max |diff| = 0), and the replay chain must match the CPU backend (NMSE <= 1e-7).
Cases cover prompt-sized launches, partial and full rejection, a prompt after pending records, 1, 2, 3 and 4
sequences with different pending record counts per sequence.

## Limits

- **`llama_memory_seq_cp` does not copy pending records.** Forking a sequence that still has records to re-apply
  would lose them, which is why `-np > 1` is opt-in. `llama-server` does not fork recurrent sequences in the normal
  flow (it uses state checkpoints), and the four-slot runs above behave identically to the snapshot path.
- Whole-context state save (`seq_id = -1`) with several cells in replay mode is not supported (single-sequence
  saves are).
- CUDA is compile-verified only (sm_86); HIP builds the same kernel but is untested; MUSA reports unsupported.

## Server validation (NVIDIA)

```
build-cuda/bin/test-backend-ops -b CUDA0 -o GATED_DELTA_NET_REPLAY      # 14 cases, exact replay == snapshot
LLAMA_GDN_REPLAY_MULTI=1 scripts/quasar-serve-bonsai.sh 9b              # check "GDN rollback by replay: on" with -lv 4
scripts/quasar-codegen-bench.py --url http://127.0.0.1:8091 --scenario distinct --requests 8 --concurrency 4 --temp 0 --no-think
```

If the `exact=1` cases fail by a few ulps on CUDA, the cause is contraction differences between the two kernels
(`gated_delta_net_cuda` and `gdn_replay_f32`); the `exact=0` cases must still pass at NMSE 1e-7.
