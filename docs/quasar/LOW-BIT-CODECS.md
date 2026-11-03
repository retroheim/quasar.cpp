# Low-bit codec families

Several ggml types in this tree are the same codec at a different group size. Knowing which ones
lets the loader convert between them without loss, so an upstream type can run on a backend that
only ships kernels for its Prism sibling.

## The families

| Family | Type (ID) | Group | Block layout | Decode | Bits/weight |
|---|---|---:|---|---|---:|
| 2-bit `(q−1)·d` | `Q2_0` (42) | 64 | `d` fp16, `qs[16]`: 4 values/byte, low bits first | `(q−1)·d`, q ∈ 0..3 | 2.25 |
| | `PQ2_0` (142) | 128 | `d` fp16, `qs[32]`: same packing | same | 2.125 |
| | `TQ2_0` (35) | 256 | `qs[64]`: two 32-byte chunks of 128 values as four 2-bit planes, `d` fp16 last | same, q ∈ 0..2 | 2.0625 |
| Ternary base-3 | `TQ1_0` (34) | 256 | `qs[48]`: 5 trits/byte, `qh[4]`: 4 trits/byte, `d` fp16 last | `(t−1)·d`, t ∈ 0..2 | 1.6875 |
| | `PTQ1_0` (143) | 128 | `qs[24]`, `qh[2]`, `d` fp16 last: same trit packing | same | 1.75 |

Within a family the arithmetic is identical; only the group size and the order of values inside a
block differ. `dequantize_row_q2_0` and `dequantize_row_pq2_0` differ only in `qk`.

## Lossless load-time repack

| From | To | Why it is lossless |
|---|---|---|
| `TQ1_0` | `PTQ1_0` | Each 256-group splits into two 128-groups that keep the same fp16 `d` and the same trits. The PTQ1_0 quantizer takes `d = amax` of each half, which is `d` itself whenever the half has a nonzero trit; an all-zero half stores `d = 0` and still decodes to 0. |
| `TQ2_0` | `PQ2_0` | Same argument: TQ2_0 only produces q ∈ 0..2, so each half's `amax` is the original `d`. |

The loader (`src/llama-model-loader.cpp`, `llama_repack_rows`) converts through f32: `to_float` of
the source, then `ggml_quantize_chunk` of the target. `tests/test-repack-lossless.cpp` runs the same
conversion over random rows, all-zero halves, tiny scales and halves with very different scales,
and requires the dequantized values to be bit-identical. They are.

The repack only happens when it buys GPU coverage: the loader first selects a buffer type for the
file type, and only if that lands off the GPU (the backend has no kernels for it) does it retry
with the Prism sibling. Upstream TQ1_0/TQ2_0 have no CUDA kernels and TQ1_0 has none on Metal, so
on those backends the tensors now stay on the GPU. Vulkan has native kernels for both, so nothing
changes there. The cost is a few percent more memory: 1.75 vs 1.6875 bpw for ternary, 2.125 vs
2.0625 for 2-bit.

## TQ4_1S on CUDA

`TQ4_1S` (TurboQuant 4-bit weight, WHT-rotated) is not in a family above, but it has a load-time
repack too: on CUDA device buffers the loader stores it as `Q8_0`. CUDA's TQ4_1S prefill
dequantizes through f16 cuBLAS with a per-element inverse WHT and runs about 2× slower than Q8_0
MMQ, while native TQ4_1S decode is about 30% faster and uses 1.7× less VRAM. The default keeps the
faster prefill. This repack is lossy (4-bit centroids requantized to 8-bit), as the old
in-backend conversion was.

Before, the CUDA backend converted inside `set_tensor` and rewrote `tensor->type` behind the
graph's back: the scheduler, `--fit` and `get_tensor` saw a type that did not match the data. Now
the tensor is created as `Q8_0`, so every consumer sees the real type and size.

## Controls

| Variable | Effect |
|---|---|
| `LLAMA_LOAD_REPACK=0` | Disable every load-time repack |
| `GGML_TQ_NATIVE=1` | Keep TQ4_1S native on CUDA (faster decode, less VRAM, slower prefill) |

The loader logs one line when it repacks, with the counts per source type and the extra memory.

## Possible follow-up

`Q2_0` and `PQ2_0` kernels could become one template instantiated for group 64 and 128 on every
backend. That touches performance-sensitive kernels (including PrismML's Hopper paths) and the
files PrismML changes most, so it is left for a PrismML-side change rather than a fork patch.
