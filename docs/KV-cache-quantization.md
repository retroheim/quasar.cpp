# KV Cache Quantization with TurboQuant

TurboQuant adds five runtime-only KV cache quantization types that compress
the K/V cache far beyond the standard `q8_0` while keeping decode quality via a
Walsh-Hadamard rotation (WHT) that Gaussianizes the cache vectors before
quantization:

| Type               | Enum                       | Size            | Compression vs f16 |
|--------------------|----------------------------|-----------------|--------------------|
| `turbo2`           | `GGML_TYPE_TURBO2_0` (132) | 2.125 bits/value | 7.5x              |
| `turbo3`           | `GGML_TYPE_TURBO3_0` (44)  | 3.125 bits/value | 5.1x              |
| `turbo4`           | `GGML_TYPE_TURBO4_0` (47)  | 4.125 bits/value | 3.9x              |
| `turbo5`           | `GGML_TYPE_TURBO5_0` (51)  | 5.125 bits/value | 3.1x              |
| `turbo6`           | `GGML_TYPE_TURBO6_0` (52)  | 6.125 bits/value | 2.6x              |

These are KV-cache-only types: they are never stored in model files. The
corresponding model-weight quantization types are `TQ3_1S` (45) and `TQ4_1S`
(46) - 3/4-bit WHT-rotated Lloyd-Max quantization, block size 32, exposed in
`llama-quantize` as `TQ3_1S` / `TQ4_1S`.

## Usage

F16 remains the default for both caches. When KV memory limits context length, Quasar recommends `--turbo-kv` for compatible CPU and CUDA models. It selects Turbo6 keys and Turbo4 values.

```bash
llama-cli -m model.gguf -c 8192 -ngl 99 --turbo-kv
llama-server -m model.gguf -c 8192 -ngl 99 --turbo-kv
```

The CLI, server, completion and perplexity tools treat the preset like `-ctk turbo6 -ctv turbo4`. A later `-ctk` or `-ctv` overrides that side. Use the explicit pair in `llama-bench`. Check [backend support](#turbo5-and-turbo6) first. Models requiring identical K and V types, including MLA models, cannot use this pair. The automatic high-GQA adjustment applies only to symmetric requests. Validate quality on your own model before deploying.

In INI files, `turbo-kv = true` sets both cache types. An explicit `cache-type-k` or `cache-type-v` in that section overrides its side. `turbo-kv = false` leaves inherited cache types unchanged.

On Qwen3 0.6B Q8_0 with CUDA on an RTX A4000, the preset used 18.02 MiB of KV buffers at 512 cells versus 56.00 MiB for F16. Across two WikiText-2 samples (2,040 predictions), top-token agreement with a CPU F16 reference was 90.4% for the preset and 94.0% for `-ctk q8_0 -ctv turbo4` (22.17 MiB). The preset trades quality for memory. It does not guarantee faster decoding.

The flag parser accepts any combination of `f32`, `f16`, `bf16`, `q8_0`,
`q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1` and `turbo2` to `turbo6` for K and V.
Which combinations have backend kernels is narrower and backend-dependent;
`turbo5` and `turbo6` support a smaller set of pairs, listed below. A
quantized V cache with a `q8_0` K cache is the common configuration.

On Metal, flash attention accepts exactly three mixed pairs: turbo K + turbo V,
`q8_0` K + turbo V, and turbo K + `q8_0` V, where turbo is `turbo2/3/4`. Any
other mixed pair aborts in `ggml_metal_op_flash_attn_ext`.

Turbo KV types require flash attention. If a turbo cache type is requested
with flash attention disabled, it is enabled automatically (a warning is
printed) before the quantized-V check runs, so a turbo V cache never reaches
that error. A quantized V cache of another type with flash attention explicitly
disabled is an error, matching upstream behavior.

The explicit `-ctk` and `-ctv` flags work in `llama-server`, `llama-bench`, and `llama-perplexity`.

## turbo5 and turbo6

`turbo5` and `turbo6` sit between `q8_0` and `turbo4`. They use the same WHT
rotation as the other turbo types plus a Lloyd-Max codebook for the rotated
N(0, 1/128) distribution and a per-block corrected L2 norm:

| Type     | Block             | Layout                                                        | Centroids |
|----------|-------------------|---------------------------------------------------------------|-----------|
| `turbo5` | 128 values / 82 B | `f16` norm + 64 B of 4-bit magnitudes + 16 B of sign bits      | 32 (antisymmetric) |
| `turbo6` | 128 values / 98 B | `f16` norm + 64 B of 4-bit low bits + 32 B of 2-bit high bits | 64        |

The `turbo5` codebook is antisymmetric, so it stores a magnitude index and a
sign bit per value instead of a 5-bit code, which keeps the decode to a single
byte-permute lookup in the CUDA kernels.

Like `turbo2`/`turbo3`/`turbo4`, a symmetric `turbo5` or `turbo6` cache has its
K rewritten to `q8_0` by the auto-asymmetric rule on models with GQA ratio 6 or
more. On Qwen2.5-0.5B (GQA 7:1) `turbo6` K gives about 22 PPL and `turbo5` K
about 32 against 8.0 for `f16`, while `turbo6` V is within noise of `f16`.

Kernels exist on the CPU and CUDA backends (HIP builds the same CUDA kernels).
Metal, Vulkan and SYCL have no `SET_ROWS` kernel for these types, so on those
backends context creation fails with an error unless the KV cache is kept in
host memory (`-nkvo`). `GET_ROWS` is not implemented for any turbo type. The
blocks hold 128 values; head dims that are not a multiple of 128 are zero-padded
up to one, as for the other turbo types.

CUDA flash attention (head dims 128 and 256 after padding, plus 512 for `turbo5`
and `turbo6` on CUDA but not HIP) covers these K/V pairs in a default build:

- `turbo5` or `turbo6` K with V of the same type, `turbo3`, `turbo4`, `q8_0` or `f16`
- `turbo6` K with `turbo5` V
- `q8_0` K with `turbo5` or `turbo6` V (the auto-asymmetric result)

`-DGGML_CUDA_FA_ALL_QUANTS=ON` adds the remaining pairs with `f16`, `q8_0`,
`turbo2`, `turbo3` and `turbo4`. The fused GQA-packed MMA kernel, the fast path
for decode at 1-4 tokens per step, covers `turbo5` or `turbo6` K with a `turbo3`
to `turbo6` V (seven pairs; `turbo5` K with `turbo6` V is not one) in a default
build, and every pair with a `turbo5` or `turbo6` side and a turbo partner (sixteen)
with `GGML_CUDA_FA_ALL_QUANTS`, at head dims 128, 256 and, on CUDA, 512.
`turbo6`/`turbo6` single-token decode at 512 uses the f16 conversion instead.

## On-demand layer calibration

For a specific GGUF and deployment, compare the Turbo6/Turbo4 preset with two ways to redistribute precision.

- Balanced K/V uses `-ctk turbo5 -ctv turbo5 --kv-auto-asym off`. The last flag keeps the requested key type on high-GQA models. Some models are very sensitive to key precision, so check the measured result before using these flags.
- Selective Q8_0 keys keep Turbo6 on the remaining layers and Turbo4 for all values. Only the selected layers use the extra Q8 key rotation by default. They share one read-only rotation matrix per cache buffer type.

Run the local calibrator explicitly or schedule the same command with your own off-hours timer. The server never starts calibration or applies a report automatically.

Treat `recommended_flags` as a cache fidelity recommendation. Agreement with F16 can improve while task accuracy falls. Compare the selected flags with the preset on your own scored tasks before deployment.

```bash
python3 scripts/quasar-calibrate-kv.py --binary build/bin/llama-perplexity -m model.gguf \
    --calibration train.txt --validation held-out.txt --ctx 512 --chunks 4 > profile.json
```

- Use disjoint, representative text files with enough tokens for the requested chunks. Keep a third sample for final evaluation. The script rejects identical token chunks across the two inputs.
- The default is full offload on CUDA0. Use `--gpu-layers 12` for partial offload or `--device none` for CPU. F16 KV must fit. Budget for one model load per trial and two temporary logit files (about 592 MiB total for Qwen3 0.6B with these settings).
- The script measures Turbo5/Turbo5 once on calibration text. It also ranks single-layer Q8_0 key upgrades by mean KL divergence against F16 and searches for the longest prefix that fits the KV budget (default 35% of the F16 KV allocation, adjustable with `--kv-budget-pct`). This budget counts KV and rotation buffers across devices. It excludes weights, compute buffers and recurrent state.
- The lowest calibration KL divergence within budget wins. The search keeps every measured single layer and every measured prefix that fits. More upgraded layers can increase the error, so the longest prefix can lose to a shorter one. The preset wins ties. The report includes `calibration_balanced` and `calibration_hybrid`. The latter is null if no individual upgrade improves KL divergence or no improving upgrade fits.
- Only the winning alternative is compared with the preset on held-out text. It must lower KL divergence, raise top-token agreement, avoid increasing perplexity and stay within the KV budget (at least 65% savings by default). Otherwise `recommended_flags` keeps plain `--turbo-kv`. If the preset itself exceeds the budget the script exits with an error.
- Copy `recommended_flags` to the CLI or server for this model. Recalibrate when changing the weights, backend, offload, context length or workload. Layer indices are zero-based model indices. Recurrent and shared-only layers cannot be selected. Positive adaptive modes, streamed KV, tiered KV and MLA are incompatible. C API clients must rebuild with the extended `llama_context_params` and initialize it with `llama_context_default_params()`.

### Optional WinoGrande answer check

Add `--winogrande questions.csv` to the calibration command above or the CUDA command below. Use a separate, labeled file in the format accepted by `llama-perplexity --winogrande`. Each line contains an index, a sentence with a blank marked by `_`, two choices and the correct choice number (1 or 2). Omit the header.

For four-choice tasks such as math, code completion or logic, use `--hellaswag choices.txt` alone or alongside WinoGrande. Use six nonempty lines per example in the format accepted by `llama-perplexity --hellaswag`. Put the context first, the correct ending index (0-3) second, then the four endings in order. The tool scores continuations without executing code. It uses a fixed shuffle seed.

If a profile passes validation, the script runs the preset and that profile on the same questions. It uses four parallel sequences and divides the context among them. Use a context large enough to fit all alternatives of every question. A skipped question, invalid score, layout mismatch or KV budget overrun stops calibration.

Each requested check reports its own JSON field (`winogrande` or `hellaswag`) with total questions, correct counts, gains and losses. A gain fixes a wrong answer. A loss breaks a correct one. If losses exceed gains on either task, `accepted` becomes false and the recommendation reverts to the preset with no tuning overrides. Ties pass. This check never promotes a failed candidate or the separate scale128 experiment.

The rule rejects even a one-answer decline. A small change can be sampling noise. Keep another independent task set for estimating final performance.

### CUDA prefill and uniform cache tuning

Use binaries from the same build on an idle device. Leave the prefill, fusion, GDN and rounding overrides unset. This mode compares uniform KV pairs and skips the individual layer search.

```bash
python3 scripts/quasar-calibrate-kv.py --binary build/bin/llama-perplexity --bench build/bin/llama-bench \
    -m model.gguf --calibration train.txt --validation held-out.txt --ctx 512 --chunks 4 \
    --test-scale128 --kv-budget-pct 67 > profile.json
```

- The default budget compares Turbo6/Turbo4 and Turbo5/Turbo5. Raising it above 35% also measures Turbo6/Turbo5, Turbo6/Turbo6 and Q8_0/Q8_0. Only pairs within budget get timed. Rotation buffers count toward the limit.
- For each pair the script tests device defaults, the full `GGML_CUDA_PREFILL_OPT=1` setting, and activation fusion alone. The last option enables `GGML_CUDA_FWHT_MMQ=1` and `GGML_CUDA_FWHT_MMQ_GLU=1` with `GGML_CUDA_PREFILL_OPT=0`. This lets a GPU reuse quantized activations without also changing the J128 and gated delta net schedules. Optional `--test-scale128` adds a separate experiment with one activation scale per 128 values. It never enables this in `recommended_env`.
- Each configuration gets four timings in each of two opposite orders. In both rounds median prefill at the requested context must improve at least 3% over the default Turbo6/Turbo4 run and median 32-token decode must retain at least 97% of baseline throughput.
- KL divergence and perplexity must stay at or below baseline and top-token agreement must stay at or above it. The script checks the lowest-KL qualifying configuration in each group once on held-out text. A null candidate means none qualified on calibration. The normal recommendation falls back to the preset if validation fails.
- Read `recommended_flags` and `recommended_env` together. Check `scale128_candidate` separately. Retest at deployment context length, on task prompts, and after changing model, GPU or build. Short-context KV bytes exclude temporary attention buffers and are not peak VRAM.

#### Decode tuning

Add `--tune-decode` to `--bench` and omit `--test-scale128`. Leave `GGML_CUDA_Q8CACHE` and `GGML_CUDA_FUSE_CHAIN` unset. This sweep compares the defaults with disabling shared activation quantization or elementwise chain fusion separately. Without the energy objective, both runs must gain at least 3% in 32-token decode and retain at least 97% of prefill throughput. Rank by mean decode speed, then KL divergence. Check the result again at production context depth.

#### Optional GPU energy objective

Add `--energy-gpu GPU-<full UUID>` to the command above. Copy the UUID from `nvidia-smi -L`. Leave `CUDA_VISIBLE_DEVICES` unset or set it to that UUID. The script pins both binaries to that board as logical `CUDA0`. Use an idle board with an NVML total energy counter. Other GPU work contributes to the readings.

Each run reports board joules per token for prefill and decode. The score `workload_joules` adds the energy for one `--ctx` prefill and one separate 32-token decode starting at depth zero. Measure full requests separately to include startup, actual context depth and CPU costs.

In both run orders the score must drop at least 3% and **each** phase must retain at least 97% of baseline throughput. This replaces the speed target for either sweep. The script ranks qualifying profiles by mean energy, breaking ties by KL divergence. The KV budget, quality checks, held-out validation and separate rounding experiment still apply. An unavailable or stalled energy counter stops calibration.

When `--energy-gpu` accompanies an answer check, each dataset also reports baseline and candidate board joules and correct answers per joule. This interval covers one whole perplexity process per profile, including model load and teardown. The candidate must retain at least the preset's correct answers per joule on each dataset. A stalled counter fails the run. Retest on an idle board before adopting a recommendation.

#### Quasar Intelligence Efficiency Score (QIES v1.0)

Add `--usd-per-hour RATE` to `--energy-gpu` with at least one answer check to measure [QIES](quasar/INTELLIGENCE-EFFICIENCY.md). Use the hourly price of the whole host. Each evaluated dataset gets its own `efficiency` object in the JSON report. The local preset scores 100. A lower score, fewer correct answers or longer cold batch time vetoes the candidate. All existing quality and energy checks still apply.

### Example of layer calibration

Example measured on Qwen3 0.6B Q8_0, RTX A4000, with `--turbo-kv --turbo-kv-q8-layers 0,1,3,4,5,6,7,8,11,14`. The first four 512-token chunks from WikiText-2 test lines 1 and 1001 were used for calibration and validation respectively. The table uses a separate 16 chunks starting at line 3001 (4,080 predictions) against CUDA F16. Decode speed is the median of three separate 16,384-token prompt runs with 192 generated tokens.

| KV | KV + rotation MiB at 512 | Same top token | Mean KL | Perplexity | Decode tokens/s |
|---|---:|---:|---:|---:|---:|
| Turbo6/Turbo4 | 18.02 | 89.31% | 0.04682 | 23.82 | 146.7 |
| Calibrated | 19.56 | 92.21% | 0.01659 | 23.21 | 135.9 |
| Q8_0/Turbo4 | 23.92 | 93.53% | 0.01227 | 23.23 | 119.0 |

The calibrated profile saved 65.07% against 56 MiB F16 KV at 512 cells. Agreement measures fidelity to this model with F16 KV. Measure downstream task accuracy separately.

## Model-specific quality

On [Qwen3 0.6B Q8_0 with CPU flash attention](quasar/QWEN3-CPU-2026-12-22.md), keep K at `q8_0` or `f16`. With V fixed at `q8_0`, changing K from `q8_0` to `turbo3` reduced top-token agreement with F16 from 97.549% to 11.275% on a short WikiText-2 sample. Its 2:1 GQA ratio falls below the general threshold of 6:1.

Quasar warns when Qwen3 0.6B uses `turbo2`, `turbo3` or `turbo4` K and keeps the requested precision. To prioritize quality, choose `-ctk q8_0` explicitly. At 512 tokens, the measured KV tensor storage was 10.94 MiB with `turbo3/turbo3` and 20.34 MiB with `q8_0/turbo3`. The existing high-GQA and layer-adaptive rules are unchanged.

Models with attention sinks can be unusually sensitive to K-cache quantization. GPT-OSS is a known case: even `q8_0` K changes the output distribution substantially, and lower-bit K types degrade it further despite normal codec and kernel accuracy. Use `f16` K for GPT-OSS and other sink-heavy models. Validate a quantized V cache separately against an `f16` K/V baseline before deploying it.

Short output samples are not a sufficient quality check for this class of model because the text can remain fluent while token probabilities move significantly. Use `llama-perplexity --kl-divergence` or an equivalent logit comparison when selecting cache types.

## Rotation

K and V vectors are rotated by a fixed 128x128 orthonormal Walsh-Hadamard
matrix before quantization and inverse-rotated after dequantization. Head
dimensions that are not multiples of 128 are zero-padded to the next multiple
of 128 for turbo types. MLA models have no separate V cache (V is a view of
K), so V rotation and padding are skipped for them, and the K and V cache types
must be identical.

## Environment knobs

This table is the source of truth for these variables. If it and the code ever
disagree, the code wins and both need fixing in the same PR.

| Variable                        | Default | Effect                                                          |
|---------------------------------|---------|-----------------------------------------------------------------|
| `TURBO_LAYER_ADAPTIVE`          | auto    | Layer-adaptive KV precision. Unset: Boundary V (mode 7) auto-enables when V is `turbo2` and the model has 8+ layers; `0` opts out |
| `TURBO_AUTO_ASYMMETRIC`         | `1`     | Auto-select asymmetric K/V types for large-GQA models (`0` disables) |
| `TURBO_SPARSE_V`                | `1`     | Metal: sparse-V dequant skip for `turbo3` V (`0` disables)     |
| `GGML_TQ_NATIVE`                | unset   | CUDA: `1` keeps `TQ4_1S` weights native and uses the fused TQ kernels instead of converting them to `q8_0` at load; decode about 30% faster and weight VRAM about 1.7x smaller, prefill about 2x slower |
| `GGML_TQ_MMQ`                   | unset   | CUDA: native int8 MMQ prefill for TQ3_1S/TQ4_1S/TQ3_4S instead of the dequant-to-f16 + cuBLAS fallback. AMD only: the TQ MMQ config exists for CDNA/RDNA2/RDNA3/RDNA4 for TQ3_1S and TQ4_1S, and for CDNA/RDNA2/RDNA3 for TQ3_4S. On by default for all three; `0` turns it off. TQ4_1S also needs `GGML_TQ_NATIVE=1`, because otherwise the weights are converted to q8_0 at load and this path is not reached; TQ3_1S and TQ3_4S are never converted, so they need only this knob |
| `GGML_CUDA_FUSE_CHAIN`          | unset   | CUDA: `0` disables elementwise chain fusion, so ADD/MUL/DIV/SCALE/CLAMP/SQR and the SILU/SIGMOID/SOFTPLUS/GELU/RELU/NEG unaries run as separate kernels |
| `GGML_CUDA_Q8CACHE`             | unset   | CUDA: `0` disables the per-graph shared `q8_1` activation cache in `mmvq`, so a repeated activation is quantized again per use |
| `GGML_CUDA_NO_MIXED_ARCH_WORKAROUND` | unset | HIP: a non-zero value turns off the mixed-arch float GEMM routing, so on a multi-GPU box whose devices differ in architecture (for example gfx1201 + gfx1200) float GEMMs go back to rocBLAS instead of ggml's own mmf/mmvf kernels. For testing a ROCm that has ROCm/rocm-libraries#4781. No effect on CUDA builds or when all devices share one architecture |
| `GGML_TQ_DP4A`                  | unset   | CUDA: TQ decode kernel override for measurements: unset = per architecture (dp4a on NVIDIA, CDNA, RDNA2, RDNA3.0), `1`/`0` force dp4a/scalar. TQ3_1S ignores it on non-HIP builds |
| `GGML_TURBO_MMA_FUSED`          | on      | CUDA: fused MMA flash-attention decode for turbo KV caches at 1-4 tokens per step (Turing and newer). `0` = generic dispatch: VEC for 1-token steps at head dim 128/256 (up to 2 tokens on Ada and newer), otherwise f16 conversion plus MMA-f16 |
| `LLAMA_ATTN_ROT_K_OVERRIDE` / `LLAMA_ATTN_ROT_V_OVERRIDE` | off | Enable upstream #21038 attention rotation for K / V; needs a quantized type and a head dim that is a multiple of 64 |
| `LLAMA_ATTN_ROT_K_NROT`         | `64`    | Rotation tile size for the optional upstream K path (`0` = upstream's largest power-of-two divisor of the head dim) |
| `LLAMA_ATTN_ROT_DISABLE`        | `0`     | Hard lock-out: force rotation off on both sides (`1` disables) |

`TURBO_LAYER_ADAPTIVE` is not simply `0`. With the variable unset, Boundary V
(mode 7) turns on automatically when the V cache type is `turbo2` and the model
has 8 or more layers: the first two and last two V layers become `q8_0` and
every other V layer becomes `turbo2`. Setting the variable explicitly selects
the mode; modes 5, 6 and 7 assign the V type per layer regardless of `-ctv`,
so mode 7 on a `-ctv turbo3` or `-ctv turbo4` run downgrades the non-edge V
layers to `turbo2`. The full mode legend is in `src/llama-kv-cache.cpp`
(`kv_adaptive_mode`).

Upstream attention rotation is off by default: TurboQuant manages rotation
itself (the WHT applied at cache write is equivalent and interacts with the
cache types). `LLAMA_ATTN_ROT_*` only affects the optional upstream rotation
path for models that benefit from it.

## Model-weight quantization (TQ3_1S / TQ4_1S)

```bash
llama-quantize model-f16.gguf model-tq4.gguf TQ4_1S
```

`TQ3_1S` and `TQ4_1S` are first-class weight types with CPU, CUDA/HIP (warp
cooperative mmvq), Metal, and Vulkan kernels. ggml-sycl has no TQ kernels, and
its generic dequantize path leaves TQ weights in the WHT-rotated domain, so TQ
models are unsupported on SYCL. For TQ MoE weights, the small-batch
`MUL_MAT_ID` path routes experts on device and stays CUDA-graph capturable;
only the large-batch fallback dequantizes to f16 and synchronizes the stream.

### Tracing native TQ4_1S on CUDA

For a model run, set `GGML_TQ_NATIVE=1` to keep the TQ4_1S weights through loading.
For dense `MUL_MAT`, start at `ggml_cuda_mul_mat` in [ggml-cuda.cu](../ggml/src/ggml-cuda/ggml-cuda.cu).
`is_tq_weight` bypasses the ordinary MMVQ selector.
`tq_fast_path_ok` requires a 2D weight, contiguous F32 activations and a contiguous output.
The batch size here is `ggml_nrows(src1)`, including higher dimensions.

| Input | CUDA path |
| --- | --- |
| Eligible, up to `MMVQ_MAX_BATCH_SIZE` (8) columns | `ggml_cuda_mul_mat_tq` in [mmvq-tq.cu](../ggml/src/ggml-cuda/mmvq-tq.cu) |
| Eligible, larger batch on NVIDIA | `ggml_cuda_mul_mat_tq4_1s_cublas` converts both inputs to FP16 scratch for cuBLAS with FP32 compute |
| Padded F32 activations | `ggml_cuda_mul_mat_cublas` honors the row strides |

In a CUDA build with tests enabled, compare the same logical matrix with packed rows (`k_v=0`) and padded rows (`k_v=1600`).
The [backend suite](../tests/test-backend-ops.cpp) creates tensors directly, so no GGUF is needed.

```sh
cmake --build build --target test-backend-ops
GGML_TQ_NATIVE=1 build/bin/test-backend-ops -b CUDA0 -o MUL_MAT -p 'type_a=tq4_1s,type_b=f32,m=256,n=(2|256),k=1536,'
```

Check that both layouts ran at each batch size. This compares results against the CPU reference. Use a profiler to confirm the kernel selected.
