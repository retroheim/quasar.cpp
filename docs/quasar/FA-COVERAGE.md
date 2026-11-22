# Flash-attention coverage per backend

Which K/V cache type pairs run `GGML_OP_FLASH_ATTN_EXT` on which backend, and what "sparse-V" means
on each. Snapshot of `main` at `5fe2cd252` plus the Vulkan broadcast fix on `fix/w3-fa-coverage`.

How each cell was established:

- **tested** means `test-backend-ops -o FLASH_ATTN_EXT` ran on this machine (CPU and Vulkan on the
  RX 9070 XT) and the cell is the observed result.
- **code** means read from the backend's `supports_op` / kernel-selection code. CUDA, Metal and SYCL
  cannot run here, so those cells are unverified until the server (CUDA) or another host runs them.

Head dimension 128 unless stated. Query is always F32 and the mask F16.

CUDA cells were re-established on 2026-11-22 on an RTX A4000 (sm_86): `test-backend-ops -o FLASH_ATTN_EXT` 20950/20950
on `main` at `6b50aa37e`, so the CUDA column below says **tested** where it said "code". Observed limits on CUDA:
mixed pairs are not supported with hsk != hsv (128/96) and f16 K + q8_0 V not at head size 80; q1_0 / q2_0 KV and
iq4_nl are not supported; turbo4 K + turbo5 V, turbo5 K + turbo6 V and turbo6 K + turbo2 V (head size 256) are not.
Pairs not in the tables that run on CUDA: PrismML's `pq2_0m` with itself (1489 cases), `pq2_0m` K + f16 V and q4_0 K +
`pq2_0m` V (head sizes 128, 256); `f8_e4m3` with itself and with f16 either way.

## Symmetric K = V

| K = V | CPU | CUDA | Vulkan | Metal | SYCL |
|---|---|---|---|---|---|
| f32, f16 | tested | tested | tested | code | code |
| bf16 | tested | tested | tested | code, needs bfloat | code |
| q8_0 | tested | tested | tested | code | code |
| q4_0 | tested | tested | tested | code | code |
| q4_1, q5_0, q5_1 | tested | tested | tested | code | code, `GGML_SYCL_FA_ALL_QUANTS` builds only |
| iq4_nl | tested | **no** | tested | **no** | **no** |
| turbo2, turbo3, turbo4 | tested | tested, head dim multiple of 64 | tested | code | code, `GGML_SYCL_TURBO_QUANT` builds only |
| turbo5, turbo6 | tested | tested, head dim 128 or 256 | **no** | **no** | **no** |

## Mixed K != V

| Pair | CPU | CUDA | Vulkan | Metal | SYCL |
|---|---|---|---|---|---|
| q8_0 K + turbo2/3/4 V (the auto-asymmetric default for GQA >= 6) | tested | tested | tested | code | code, turbo builds only |
| turbo2/3/4 K + q8_0 V | tested | tested | tested | code | code, turbo builds only |
| turbo x turbo within 2-4 | tested | tested | tested | code | code, turbo builds only |
| f16 + turbo3 either way | tested | tested | tested | **no** | code, turbo builds only |
| q8_0 + f16 either way | tested | tested for f16 K + q8_0 V (head 64/128/256); q8_0 K + f16 V only appears at 128/96 in the suite (not supported there), else code | tested | **no** | code only with `GGML_SYCL_FA_ALL_QUANTS` |
| non-turbo mixed pairs among f16/bf16/q4/q5/q8 | code | partly tested (f16+q4_0, q4_0+f16, q4_0+q8_0, q8_0+q4_0 run), the rest code: all vec instances are built | code, any pair except one bf16 side | **no** | code only with `GGML_SYCL_FA_ALL_QUANTS` |
| any pair with a turbo5/turbo6 side | tested | tested, limited (below) | **no** | **no** | **no** |

CUDA turbo5/6 pairs in a default build: the other side must be the same type, turbo3, turbo4, q8_0
or f16, plus turbo6 K with turbo5 V. `GGML_CUDA_FA_ALL_QUANTS` widens it to any pair of
{turbo2-6, q8_0, f16}.

Other limits worth knowing:

- Metal needs `has_simdgroup_mm` and accepts only the head sizes it lists (32 to 576); its mixed
  pairs are limited to turbo x turbo and q8_0 x turbo.
- Vulkan needs `HSK % 8 == 0`, shuffle and vote subgroup ops without coopmat2, and F32 `src[4]`
  sinks.
- ik_llama's `IQ*_K` types are weight formats. None of them is a KV cache type, so they do not
  appear here.

## Gaps, ranked by value

1. **turbo5 / turbo6 KV on Vulkan.** Not a dispatch change: Vulkan has no `GET_ROWS`, `SET_ROWS`,
   `CPY` or flash-attention path for either type (`ggml_type_ids.glsl` defines the IDs and nothing
   else mentions them). Each needs a block definition, a quantizer in `copy_to_quant.comp`, a
   dequantizer in `flash_attn_dequant.glsl` and pipeline registration, the same set turbo2-4 has.
   Medium effort, and it is the only way the 5- and 6-bit turbo ladder works on the 9070 XT. Until
   then `-ctk turbo5` or `-ctk turbo6` on Vulkan stops at context creation with `K cache type turbo5
   is not supported on device Vulkan0 (no SET_ROWS kernel for it)` (checked on the 9B), so it fails
   loudly instead of falling back to the CPU.
2. **turbo5 / turbo6 KV on Metal and SYCL.** Same set of missing kernels. Lower value: no Apple or
   Intel host is in use here.
3. **iq4_nl on CUDA.** Upstream does not build it either; only worth doing if someone wants it.
4. **Metal mixed pairs beyond turbo x turbo and q8_0 x turbo.** Cheap host-side change if the
   vec kernels already take separate K and V types; needs a Mac to verify.
5. **CUDA: verify the whole code column on the 3090s** with
   `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT`.

## What "sparse-V" means per backend

The same name covers two different mechanisms.

| Backend | Mechanism | Exact? | Control |
|---|---|---|---|
| CUDA | In the vec kernel, skip dequantizing V for a position when every attention weight there is below 1e-6. Compiled in for quantized V (q4/q5/q8); compiled out for f16, bf16 and turbo V, where it measured as pure overhead. | Approximate (drops weights below 1e-6) | none at runtime |
| Metal | Same weight-threshold skip in the vec kernel, for turbo V | Approximate | `TURBO_SPARSE_V=0` turns it off (on by default) |
| Vulkan | Not weight-based. When the graph supplies the sparse-mask hint (`op_params[4]`, the number of finite mask positions), compact the finite positions and gather only those. | Exact | `GGML_VK_FA_SPARSE_DISABLE`; only used when it pays (about 2x fewer positions for f16 KV, 16x for quantized KV, 4x on coopmat2) |
| CPU, SYCL | none | n/a | n/a |

So on CUDA and Metal "sparse-V" changes numerics slightly (below the 1e-6 threshold per skipped
position), while on Vulkan it is a pure optimization driven by the mask. It is not part of
`llama_kv_policy` because none of these switches changes the graph; each is chosen inside its
backend. If a unified switch is ever wanted, it needs two fields (a weight threshold for the
CUDA/Metal kind, a mask-compaction enable for the Vulkan kind), not one boolean.

## Vulkan attention rotation (fixed on this branch)

Upstream's attention rotation for q8_0/q4_0 KV multiplies one `[n, n]` Hadamard matrix against
`[n, groups, heads, tokens]` activations, so `src1->ne[3]` is the token count and `src0->ne[3]` is 1.
Vulkan's `supports_op` rejected any `ne[3]` mismatch for `MUL_MAT`, so in prefill every rotation of
Q, K and V ran on the CPU. On Bonsai 2 9B with q8_0 KV and a 40-token prompt the scheduler produced
316 splits, 144 of them extra CPU splits; after the fix it produces 28 and none run on the CPU.

| Bonsai 2 9B PQ2_0, RX 9070 XT, `llama-bench -fa 1 -r 5`, 2 interleaved rounds | before | after |
|---|---:|---:|
| q8_0 KV pp512 | 2,585 | 3,460 t/s |
| q8_0 KV pp2048 | 2,527 | 3,458 t/s |
| q8_0 KV tg128 | 113.8 | 113.8 tok/s |
| turbo4 KV pp512 / tg128 | 3,397 / 113.3 | 3,393 / 113.2 |

Turbo KV was already unaffected: `build_turbo_wht` flattens to a 2D view for this reason. KL
divergence against the stock f16-KV baseline is unchanged (27B PTQ1_0: q8_0 0.000664,
turbo4 0.002088). The shaders already carried `broadcast3`; only the support check was in the way.
`MUL_MAT_ID` keeps its equal-`ne[3]` requirement.
