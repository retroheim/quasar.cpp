# ik_llama.cpp wave 2, quantization: estimated imatrix (#2862) and NVFP4 (#2858)

Date 2026-11-09. Branch `feat/ik-w2-quant`, cut from `feat/ik-ports-2026-11` @ e60830f1f. Reference: ik_llama.cpp `main` @ 308fb08df
(`/home/sierfeil/Documents/GitHub/ik-main-ref`, MIT). Parent document: `docs/quasar/IK-TRIAGE.md`.
Everything here ran on the CPU (no GPU use). Nothing was pushed.

## Verdicts

| item | verdict | one-line reason |
|---|---|---|
| ik #2862 estimated imatrix | **PORTED, opt-in** (`llama-quantize --estimate-imatrix`), plus a warning | closes 81-95% of the no-imatrix gap for IQ4_KS / IQ4_KSS / IQ3_KS, 66% for IQ2_KL; does not rescue IQ2_KS (34%) or IQ2_XXS (0%); adds nothing on top of a real imatrix |
| tied-embedding abort under `--pure` | **FIXED** (clean error instead of SIGABRT) | `tensor_requires_imatrix()` exempted token_embd, `ggml_quantize_chunk` then asserted |
| ik #2858 NVFP4 type id and GGUF compatibility | **GUARD + TEST DONE** | ik's NVFP4_KS = type id 168; ours stops at 159 so it was refused, now by name, and a `static_assert` keeps a new type off 162-168 |
| ik #2858 NVFP4_KS type itself | **NOT PORTED** | the row scale gives no KLD gain over upstream NVFP4 (0.1855 vs 0.1847, +-0.005); NVFP4 at 4.5 bpw loses to Q4_K and IQ4_XS on CPU; 34 files (+1069 lines) incl. CUDA for a type we cannot use in hardware |
| ik #2868 W4A4 NVFP4 MMQ on Blackwell | **SKIP** | needs sm_120; the fleet is Ampere (sm_86) and RDNA4 |

## 1. Estimated imatrix (ik #2862, commit ff9d603d3)

### What it is

`llama-quantize --estimate-imatrix` builds a per-column importance vector for every quantizable tensor from the weights
alone, without running calibration text. For a tensor W with `ne0` input columns and `ne1` rows per expert:

* column energy `e_j = sum over rows of W[r, j]^2`, importance `2 + e_j / mean(e)` (per expert slice);
* row energy `r_i = sum over j of W[i, j]^2`, normalised to mean 1;
* the FFN tensors of one layer are coupled because they see or produce the same activations:
  dense `ffn_up` and `ffn_gate`: importance multiplied by the other's; dense `ffn_down`: times `8 * row(up) * row(gate) + 1`;
  MoE `ffn_up/gate_exps`: times the other's and `(2 + row(down_exps))`; MoE `ffn_down_exps`: times `8 * row(up_exps) * row(gate_exps) + 1`;
* if a real imatrix is also given, the estimate is scaled to 1/8 of the real one's total mass and added to it.

The result is used exactly like an imatrix entry. It needs one extra pass over the model (4.0-6.4 s for Qwen3-1.7B BF16 on a loaded box),
and no extra memory beyond two small vectors per tensor.

### What was ported and how

| piece | where |
|---|---|
| the maths (energy, normalisation, FFN coupling, combine) | new `src/llama-quant-estimate.{h,cpp}` (own code, credit to ik #2862 in the header) |
| extra pass on its own model loader (its mappings are released as it goes, the main pass maps again), results keyed by the input file's tensor names, so `--prune-layers` works | `llama_quant_estimate_from_weights()` in `src/llama-quant.cpp` |
| per-tensor combine with the real imatrix entry | main loop of `llama_model_quantize_impl()` |
| API | trailing `bool estimate_imatrix` in `llama_model_quantize_params` (default `false`) |
| CLI | `--estimate-imatrix` in `tools/quantize/quantize.cpp` |
| test | `tests/test-quant-estimate.cpp` (energies and normalisation by hand, slab invariance, experts, dense and MoE coupling, combine, all-zero tensor) |

Not ported, with reasons:

* `--analytical-imatrix FILE` (write the estimate to a file): no use here, the estimate costs seconds.
* ik lets the estimate satisfy the "this type requires an imatrix" refusal (IQ2_XXS, IQ2_XS, IQ1_S, ...). We keep the refusal, because the
  estimate does not rescue them (table below); the error says so.
* ik sets `qs.has_imatrix` when it estimates, which makes the non-`--pure` type mixes more aggressive. We leave it unset for an estimate: the
  evidence is `--pure` only, and the estimate is not a substitute for a real imatrix at low bpw.

### Parity with ik

The same Qwen3-1.7B, `--pure IQ4_KS --estimate-imatrix`, ours against ik main (ik `llama-quantize` rebuilt from 308fb08df). Share of bytes that differ in
the six quantized tensors compared (token_embd and one of each kind): token_embd 0.035%, `blk.0.ffn_down` 0.018%, `blk.0.ffn_up` 0.036%,
`blk.0.ffn_gate` 0.036%, `blk.27.ffn_down` 0.033%, `blk.5.attn_q` 0.036%. Without any imatrix the two builds differ by the same amount (0.040-0.047%
on the same tensors), and with the real imatrix (converted to ik's `.dat`) 0.025-0.036%. So the residual is not the estimate: it is a few flipped
quantization decisions (cause not isolated, most likely last-bit float differences in the quantizer search) that exist without any imatrix too. A
byte-identical comparison is therefore not possible for IQ3_KS or IQ4_KS (it was for the KT types of IK-TRIAGE B7). The estimate itself was not dumped
and compared value by value.

Default off, bit-identical when off: `--pure Q4_0` and `--pure IQ4_KS` written by the build before and after the change are 310/310 tensors identical.

### Evidence

Setup (same as IK-TRIAGE B7): Qwen3-1.7B BF16 (PPL 15.82), `llama-quantize --pure`, real imatrix = 48 chunks of wiki.train (`imat.gguf`),
KLD against the BF16 logits (`ref.kld`) over 24 x 512 wiki.test tokens, `llama-perplexity --kl-divergence`, CPU, 8 threads. The standard error
of the mean KLD is 0.5-3.5% of the value (absolute 0.002-0.062); of the top-1 rate 0.10-0.64 points; of ln(PPL ratio) 0.009-0.075. "gap closed" = (none - est) / (none - real).
The no-imatrix numbers reproduce the earlier ones (IK-TRIAGE A1b: IQ4_KSS 2.98 / PPL 288, IQ4_KS 0.36, IQ4_XS 0.15).

| type | bpw | no imatrix | estimated | real imatrix | real + estimated | gap closed by the estimate |
|---|---|---|---|---|---|---|
| IQ4_KSS | 4.02 | 2.976 (PPL 287.8, top-1 47.3%) | **0.260** (18.98, 78.7%) | 0.116 (17.12, 85.3%) | 0.119 (17.25, 85.6%) | 95% |
| IQ4_KS | 4.27 | 0.362 (22.73, 76.3%) | **0.134** (17.65, 84.3%) | 0.079 (16.62, 88.4%) | not run | 81% |
| IQ3_KS | 3.20 | 1.838 (84.14, 52.9%) | **0.564** (22.69, 68.4%) | 0.323 (18.82, 75.6%) | 0.321 (19.31, 75.9%) | 84% |
| IQ4_XS | 4.25 | 0.150 (17.36, 83.2%) | 0.137 (17.62, 84.1%) | 0.096 (16.56, 86.6%) | 0.096 (16.59, 86.8%) | 23% |
| IQ2_KL | 2.70 | 4.973 (PPL 1842, 30.4%) | 2.179 (104.4, 45.7%) | 0.750 (25.33, 62.5%) | not run | 66% |
| IQ2_KS | 2.20 | 9.817 (PPL 146745, 0.6%) | 7.157 (PPL 9592, 5.1%) | 1.954 (59.49, 40.7%) | 1.907 (58.25, 42.2%) | 34% |
| IQ2_XXS | 2.06-2.09 | refused: requires an imatrix | 11.06 (PPL 495531, 1.0%); 10.49 with the embedding in IQ2_KS | 2.932 (140.9, 32.3%), embedding IQ2_KS | not run | none |

Mean KLD against BF16 (PPL(Q) and top-1 same in brackets). Every "estimated" and "no imatrix" cell is a `--pure` file of the stated type. The
IQ2_XXS real-imatrix row needs `--token-embedding-type iq2_ks` (see the next section); the estimate row is shown with and without that override.

Reading it:

* Where a type collapses without an imatrix (IQ4_KSS, IQ3_KS, IQ4_KS), the estimate recovers 81-95% of the gap: IQ4_KSS goes from an unusable
  file (PPL 288) to a usable one (PPL 19.0, 1.20 x BF16). It is still 2.2 x the real imatrix's KLD (IQ4_KSS), 1.7 x (IQ3_KS), 1.7 x (IQ4_KS).
* Where the type is already fine without one (IQ4_XS) it helps little (23%).
* At 2-2.7 bpw it is not enough: IQ2_KL improves 2.3 x but stays 2.9 x the real KLD; IQ2_KS and IQ2_XXS remain broken (PPL 9592 and 495531).
* On top of a real imatrix it adds nothing: real + estimated is within one standard error of real alone for IQ4_KSS (0.119 vs 0.116),
  IQ3_KS (0.321 vs 0.323), IQ4_XS (0.096 vs 0.096) and IQ2_KS (1.907 vs 1.954), with ln(PPL ratio) changing by +0.002 to +0.026 (IQ4_XS, IQ4_KSS, IQ3_KS) and -0.021 (IQ2_KS), against standard errors of 0.01-0.03.
  Use the estimate when there is no imatrix, not as a supplement.

### Decision and defaults

* **Opt-in flag, default off.** The rule for this fork is that anything that changes quantized output defaults off unless it is a pure bug fix, and
  `--estimate-imatrix` changes the output of every type. The evidence would justify an automatic mode for "no imatrix given and the type is
  IQ4_KSS / IQ3_KS / IQ4_KS" (the files are unusable or poor without one), but that is a one-line decision for the owner, not taken here.
* **Warning, no behaviour change.** Quantizing to IQ2_KS, IQ2_KL, IQ3_KS or IQ4_KSS with neither `--imatrix` nor `--estimate-imatrix` now prints one
  warning naming the flags (these four have mean KLD above 1 without an imatrix; IQ4_KS at 0.36 and IQ4_XS at 0.15 are left out).
* **The estimate does not lift the "requires an imatrix" refusal** for IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M, IQ2_S, IQ3_XXS (and Q2_K_S): the only measured
  case (IQ2_XXS) is broken, and the error message says `--estimate-imatrix` does not make up for it.
* Recommendation for anyone without calibration data: IQ4_KS, IQ4_KSS and IQ3_KS with `--estimate-imatrix` are acceptable stop-gaps; at 2.7 bpw and below use a real imatrix.

### Tied token embedding aborts under `--pure` (the finding other agents noticed)

Cause: `tensor_requires_imatrix()` returned false for `token_embd` and `output.weight` unconditionally, on the assumption that the default type mixes
never put an imatrix-only type there. `--pure`, `--token-embedding-type` and `--output-tensor-type` can. A model with tied embeddings has no
imatrix entry for the embedding (the lm_head matmul is not collected under that name; Qwen3-1.7B's `imat.gguf` has 196 entries = 28 layers x 7), so
IQ2_XXS / IQ2_XS / IQ1_S reached `GGML_ASSERT(imatrix != NULL)` in `ggml_quantize_chunk` (`ggml/src/ggml.c:8611`) and the process died with SIGABRT and
a stack trace, after the output file was half written.

Fix (commit `quantize : clean error instead of SIGABRT ...`): the exemption now applies only when `ggml_quantize_requires_imatrix(type)` is false, so the
existing "Missing importance matrix for tensor token_embd.weight" error fires (exit 1) with a hint to give the embedding another type.
Checked: `--pure --imatrix imat.gguf IQ2_XXS` on Qwen3-1.7B now exits 1 with the message instead of aborting. Types that do not assert (IQ3_XXS, IQ2_S, IQ1_M)
keep the exemption, so no run that worked before changes. `--estimate-imatrix` also covers the embedding (the estimate has an entry for it), which
is why IQ2_XXS `--pure` runs with it at all; B7's table used `--token-embedding-type iq2_ks` for the same reason.

### Not verified

* Only one small dense model (Qwen3-1.7B), one imatrix, one seed. The ranking is the result, not the absolute values.
* The MoE coupling (`ffn_*_exps`) is covered by the unit test against hand-computed values, not by a KLD run on a real MoE model.
* No GPU runs, and no model with `ffn_gate_up_exps` / MLA tensors (they take the plain `2 + energy` path unless their siblings exist).
* The estimate pass is single-threaded in the accumulation (dequantization is threaded): 4-6 s for 1.7B, so minutes, not hours, for a 70B model; not measured there.

## 2. NVFP4 (ik #2858, commit 30903876b)

### What ik did

* Adds `GGML_TYPE_NVFP4_KS = 168` (ftype 169): the 36-byte NVFP4 block (64 values, four UE4M3 sub-scales of 16, 4-bit E2M1 values) behind a
  float32 **row scale** (`row_meta_size 4`), quantizer with imatrix-aware scale search (`quantize_nvfp4_ks`, +-2 UE4M3 steps around round-to-nearest),
  iqk AVX2 kernels (332 lines), CUDA convert/dequant/mmvq/mmq (+ a requant-to-Q8_0 MMQ loader).
* Keeps `GGML_TYPE_NVFP4 = 40` (the mainline id) as a read-only import type: `llama_model_loader::import_nvfp4()` converts every type-40 tensor to
  NVFP4_KS at load, folds the mainline per-tensor `<name>.scale` into the row scale, drops `.input_scale`, and turns **mmap off** for the whole model.
* #2868 (not in scope) adds native W4A4 NVFP4 MMQ on Blackwell.

### What we have

Upstream's `GGML_TYPE_NVFP4 = 40` (`ggml-common.h:252`, same block layout, same id as mainline and as ik's import type). The per-tensor scale stays a
separate `.scale` tensor that the graph multiplies in (`llama-model.cpp:1767` generic `.scale` pass, `llama-graph.cpp:1777`), so mainline NVFP4 GGUFs
load natively with mmap and no remap. Our quantizer (`quantize_row_nvfp4_ref`, `ggml-quants.c:419`) is plain round-to-nearest, ignores the imatrix
(`quantize_nvfp4`, `:2621`), and `llama-quantize` has no NVFP4 target (no ftype entry; the files below were made with
`--pure --tensor-type weight=nvfp4 --token-embedding-type nvfp4 Q8_0`).

### Type-id collision check

| id | ik_llama.cpp | this tree | outcome |
|---|---|---|---|
| 40 | `NVFP4` (mainline import, read-only) | `NVFP4` (upstream) | same type, same layout: loads natively; ik also reads our file (below) |
| 133, 137-141, 144-146, 152-158 | the ik types we ported | same types, same ids | compatible |
| 142, 143 | `PQ2_0`, `PTQ1_0` | same (Prism) | compatible |
| 44-53 | not used | TurboQuant / ConvRot | no overlap |
| 159-161 | `*_R8` repacks | not defined | refused, already named |
| 162-167 | `TQK6 TQK7 TQ2_T TQP5-7` (Agention; on disk 144-149, remapped at load) | not defined | refused, now named |
| **168** | **`NVFP4_KS`** | not defined (`GGML_TYPE_COUNT = 159`) | **refused, now named** |
| ftype 169 | `MOSTLY_NVFP4_KS` | unused (`general.file_type` is display only) | harmless |

There is no collision today: every id ik assigns for this work is above our `GGML_TYPE_COUNT`, so such a tensor is rejected by
`gguf_type_is_implemented()`. The hazard is the future: if we ever define a type up to id 168, an ik NVFP4_KS file would load as that type and decode
to garbage without any error (the row scale sits in front of each row). Guard, in commit `gguf : name ik_llama.cpp NVFP4_KS ...`:

* `gguf_foreign_type_name()` names 162-168, so the load error reads "tensor 'x' has ggml type 168 = NVFP4_KS (ik_llama.cpp NVFP4 with a row scale;
  mainline NVFP4 is type 40 and is supported)";
* `static_assert(GGML_TYPE_COUNT <= 162)` in `ggml/src/gguf.cpp`: adding a type at 162 or above fails the build with a message pointing at the dialect remap;
* `tests/test-gguf-ik-compat.cpp`, `test_nvfp4_ids`: ids 159-168 are refused with a message that names ik_llama.cpp (and NVFP4_KS for 168), and type 40
  loads as `GGML_TYPE_NVFP4`, also with the Agention tag present. The two name checks fail (2 of 2) with the `case 168` line removed; the static_assert
  is compile-time only.

### Evidence: is the ik type worth porting?

Same method as above (Qwen3-1.7B BF16, `--pure`, KLD over 24 x 512 CPU chunks, 8 threads). ik rows were quantized and evaluated by ik main's
`llama-quantize` / `llama-perplexity` (it accepts our `ref.kld`; the imatrix had to be converted to its `.dat` format, checked to give the same
quantized bytes as our `.gguf` path up to the 0.03% float noise above).

| quantization | engine | bpw | mean KLD | PPL(Q) | top-1 same |
|---|---|---|---|---|---|
| upstream NVFP4 (ours; RTN, no row scale, imatrix ignored) | ours | 4.50 | 0.1847 +- 0.0044 | 18.07 | 80.16% |
| **the same file** | **ik** (converted to NVFP4_KS at load) | 4.50 | 0.1847 +- 0.0043 | 18.04 | 80.26% |
| ik NVFP4_KS, no imatrix | ik | 4.50 (+4 B/row) | 0.1855 +- 0.0055 | 17.91 | 81.52% |
| ik NVFP4_KS, real imatrix | ik | 4.50 (+4 B/row) | 0.1239 +- 0.0032 | 17.09 | 84.30% |
| reference, ours: MXFP4, no imatrix | ours | 4.25 | 0.3228 +- 0.0079 | 20.40 | 75.59% |
| reference, ours: Q4_K, no imatrix | ours | 4.50 | 0.3444 +- 0.0084 | 22.05 | 76.67% |
| reference, ours: Q4_K, real imatrix | ours | 4.50 | 0.0798 +- 0.0028 | 16.70 | 87.30% |
| reference, ours: IQ4_XS, no imatrix / real imatrix | ours | 4.25 | 0.1495 / 0.0956 | 17.36 / 16.56 | 83.2 / 86.6% |
| reference, ours: IQ4_KS, no imatrix / real imatrix | ours | 4.27 | 0.3625 / 0.0791 | 22.73 / 16.62 | 76.3 / 88.4% |

File sizes: upstream NVFP4 923.39 MiB, ik NVFP4_KS 926.16 (+0.3%, the row scales).

What it shows:

1. **The row scale buys nothing.** Same bits, same KLD in both engines (0.1847 vs 0.1847), and ik's NVFP4_KS without an imatrix is within noise of upstream's
   NVFP4 (0.1855 vs 0.1847, standard error 0.005). It also confirms that ik loads our (mainline-layout) NVFP4 files and that the two engines agree on them.
2. The only gain is the imatrix-aware scale search (-33% KLD, 0.1855 -> 0.1239), a property of ik's quantizer, which could be added to `quantize_nvfp4`
   without a new type.
3. Even with it, NVFP4 is dominated on CPU by types we already have: Q4_K with a real imatrix is 0.0798 at the same 4.50 bpw, IQ4_XS 0.0956 and IQ4_KS
   0.0791 at 4.25-4.27 bpw. Without an imatrix IQ4_XS (0.1495, 4.25 bpw) beats NVFP4 (0.1847, 4.50 bpw). NVFP4 only wins against Q4_K / MXFP4 / IQ4_KS
   without an imatrix.
4. Size: +0.3% for the row scale.

### Verdict

**Do not port NVFP4_KS.** No quality or size win over upstream NVFP4, the cost is 34 files, +1069 lines (type table, quantizer, a 332-line iqk kernel,
CUDA convert/mmvq/mmq and MMQ instances), and the only reason to run NVFP4 is hardware FP4, which we do not have. A new id for it would also have to sit outside
ik's range (the guard above), so the files could not be shared with ik anyway. Our `GGML_TYPE_NVFP4` already reads mainline NVFP4 GGUFs without ik's
load-time conversion (and without turning mmap off). No dialect remap is needed: ik writes no NVFP4 under another id, and mainline's id 40 is ours.

Worth a follow-up only if we start shipping NVFP4 for Blackwell users: make `quantize_nvfp4` use the imatrix (ik's +-2 step search around RTN, weight
`imatrix * sqrt(sigma2 + x^2)`) and add an NVFP4 entry to `llama-quantize` (there is none). Expected effect from the table: about -33% KLD. Not done here.

**ik #2868 (native W4A4 NVFP4 MMQ and MMQ-ID on Blackwell): SKIP.** It needs sm_120 FP4 tensor cores. The fleet is Ampere (3090s, A4000) and RDNA4; it
cannot be built into anything runnable or tested here, and it depends on the NVFP4_KS type above.

## Commits (branch `feat/ik-w2-quant`)

| commit | what |
|---|---|
| `gguf : name ik_llama.cpp NVFP4_KS (id 168) and ids 162-167, reserve the range, test` | guard and test |
| `quantize : clean error instead of SIGABRT for imatrix-only types on a tied embedding` | bug fix |
| `quantize : --estimate-imatrix, an importance estimate from the weights alone (default off)` | #2862 port, unit test, warning |
| this document, `PATCH-SURFACE.md` (ABI rows 40, 159-168; the hook list), `IK-TRIAGE.md` | docs |

Tests run: `test-gguf-ik-compat` (all checks), `test-quant-estimate` (all checks); the bit-identity of the flag-off output and the parity runs above.
Not run: `test-quantize-fns`, `test-backend-ops`, any GPU build (instruction).
