# GLM-OCR MTP draft head (dense `glm4`), ported from ik_llama.cpp

Triage item 3b in `docs/quasar/IK-TRIAGE-W2-MODELS.md`. Branch `feat/ik-glm-ocr-mtp`, base `main` 31b1bebe2. The idea and the
graph come from ik_llama.cpp PR #2814 "glm4: add GLM-OCR support (text, MTP, vision)" (`c8873ad5b`, Iwan Kawrakow and
contributors, MIT); the code is re-expressed on this tree's per-arch graph structure, modelled on `glm4-moe.cpp`'s `graph_mtp`.
No ik history was merged.

**Status: the draft head is verified for mechanics and for equivalence to ik on synthetic random-weight GGUFs (CPU, ik
cross-check, RTX A4000). The accept rate and the real speedup are UNVERIFIED: no GLM-OCR checkpoint with the MTP layer was
available.** On random weights every draft is rejected (`n_accept = 0` of 144), so a green run says the plumbing works and the
math matches ik, nothing about how often the head guesses right on real text. A 0.9B model also gains little from drafting
(triage note), so measure before turning it on.

## What it does

GLM-OCR is dense `glm4` with `nextn_predict_layers = 1`: `block_count` counts one trailing NextN layer, which the converter
(`conversion/glm.py`, `GlmOCRModel`) already wrote as `blk.N.nextn.{eh_proj,enorm,hnorm}` plus the layer's ordinary
`attn_*`/`ffn_*` tensors, and optionally `nextn.embed_tokens`, `nextn.shared_head_head`, `nextn.shared_head_norm`.

* Loading (`src/models/glm4.cpp`, `load_arch_tensors`): the NextN layer takes `nextn_flags(ml)` as `glm4-moe` does. Without MTP
  (`load_mtp` false, the default, no `--spec-type draft-mtp`) it is skipped exactly as before. With it the layer loads.
* Trunk graph: with a NextN layer in the file the trunk exports the final-normed hidden state as `t_h_nextn` and honours
  `crop_before_nextn` / `crop_after_nextn`, so the target can hand the hidden state of every row to the draft head. With
  `n_layer_nextn == 0` the graph is the plain one (`has_nextn` guards both changes).
* `graph_mtp` (`LLM_GRAPH_TYPE_DECODER_MTP`): `eh_proj` over `[enorm(embd(token)), hnorm(h)]`, one post-norm GLM4 block (pre
  attention norm, QKV, partial RoPE or M-RoPE when the file has rope sections, attention with the head_dim-sized `wo`,
  post-attention norm, residual, FFN norm, fused gate-up SwiGLU, post-FFN norm, residual), the head norm
  (`nextn.shared_head_norm`, else `output_norm`) and the head (`nextn.shared_head_head`, else `output`). The token embedding is
  `nextn.embed_tokens`, else `tok_embd`. Rows that arrive as embeddings (image rows) take the same path. The MTP context has a
  KV cache of the one NextN layer only (generic `il >= n_layer()` filter in `llama-model.cpp`), the main context one of the trunk.
* Nothing in `common/` or the server changed: the generic `draft-mtp` driver already pairs token k with the hidden state of
  token k-1 and works for any arch with `n_layer_nextn > 0`.

## Ported, left out

| ik (PR #2814, `c8873ad5b`) | here |
|---|---|
| `build_glm4_with_mtp` (MTP branch: `build_mtp_input`, post-norm layer, `build_output` with the shared head) | `734d3307d` `llama_model_glm4::graph_mtp` |
| trunk side of `build_glm4_with_mtp` (hidden state out, no output cropping while MTP is on) | `734d3307d` `graph`: `t_h_nextn`, `crop_before_nextn`, `crop_after_nextn` |
| `create_glm4_tensors`: NextN tensors, skipped unless MTP is loaded | `734d3307d` `load_arch_tensors` through `nextn_flags` |
| `llama_load_hparams`: `nextn_predict_layers`, `n_layer_kv_from_start` | already generic: `n_layer_nextn` is read for every arch (`llama-model.cpp:1429`), KV cache layer filters replace `n_layer_kv_from_start`. The `nextn < block_count` check is added to `load_arch_hparams`, `bb1da9904` |
| tests | `3210d2d3a` new `tests/test-glm-ocr-mtp.cpp` (below), `scripts/ik-compat/ik-mtp-dump.cpp` |

Left out, and why:

| ik piece | why |
|---|---|
| head_dim-sized q/qkv/wo, M-RoPE in the glm4 graph, `LLM_TYPE_1B` | already in the tree (upstream `eeef3cfce`, triage row 3a) |
| mtmd GLM4V / GLM-OCR vision encoder, text position expansion | already in the tree (row 3a); untouched |
| ggml fix "in-place vision RoPE skipped the second half" | does not apply: `rope_flt` rotates both halves in one `rotate_pairs` call (row 3a) |
| `ggml_rope_cache` / `ggml_rope_fast` branch of the MTP layer | ik-only fast path, no equivalent op here |
| `GLM4` in `is_qwen_mtp` of `build_output` (no copy of the reduced output to the main GPU under split mode graph) | ik's `-sm graph` specific |
| arch allow-list for `cparams.mtp` in `llama_init_from_model` | our guard is generic (`n_layer_nextn == 0` refuses an MTP context) |
| MTP carry buffers, `n_mtp_heads`, step index | belong to ik's multi-head MTP driver; GLM-OCR has one head |
| ik's `mtp_op_type` plumbing (WARMUP / UPDATE_ACCEPTED / DRAFT_GEN) | replaced by this tree's `LLAMA_CONTEXT_TYPE_MTP` context and `common/speculative.cpp` |

## Deliberate differences from ik

| | ik | here | why |
|---|---|---|---|
| `nextn.shared_head_norm` absent | no norm before the head | `output_norm` | what `glm4-moe.cpp` does here; the same final norm the trunk applies. Equal when the tensor is present (real GLM-style files have it) |
| `nextn.embed_tokens`, `nextn.shared_head_head` present | never loaded (`TENSOR_SKIP`), trunk `tok_embd` / `output` used | loaded and used, optional | the file is the truth. If a real file ships them equal to the trunk's, this costs `n_embd * n_vocab` per tensor and changes nothing; if it ships different ones, ik would be wrong. Check on the real file (run-book) |
| file with `block_count` counting a NextN layer whose tensors are absent | load error | loads (`nextn_flags` marks the layer NOT_REQUIRED); an MTP context on it asserts | same as `glm4-moe`; a trunk-only export of a GLM-OCR GGUF keeps working |
| more than one NextN layer | `nextn_predict_layers < block_count` only | trunk loads, `graph_mtp` asserts `n_layer_nextn == 1` | as `glm4-moe`; GLM-OCR has one |

## Tests

`tests/test-glm-ocr-mtp.cpp` (ctest `test-glm-ocr-mtp` with F32 weights and `test-glm-ocr-mtp-q8` with Q8_0 matrices, label
`behavior`, under a second, 62 checks, CPU, no Python): it writes GLM-OCR-shaped GGUF files with the gguf C API and random weights (n_embd 128, 4 heads, 2 KV heads, head_dim 64 against n_embd / n_head 32,
n_rot 32, fused gate-up, 2 trunk layers plus one NextN layer, llama SPM vocab so other engines accept the file), keyed on the
tensor name so the trunk tensors are the same in every file. Three variants: plain RoPE, M-RoPE (`rope.dimension_sections`
8,4,4,0), tied head. Per variant it builds a trunk-only file, a file with the NextN layer, one with the optional `nextn.*`
tensors as copies of the trunk ones, and one that counts the layer but does not carry its tensors.

| requirement | check | result |
|---|---|---|
| (a) loads with and without the head | trunk-only, with NextN not loaded (`load_mtp` false: layer skipped, "unused tensor" warnings), with NextN loaded, stub file (layer counted, tensors absent); `n_layer_nextn` is 0 / 1; an MTP context on the trunk-only file is refused | pass |
| (b) the MTP graph builds and runs | draft logits and head hidden state finite, not flat, depend on the hidden state, deterministic; one batch of 24 rows == 24 single-token decodes (own MTP KV cache, positions, mask; nmse 3e-10..4e-10 against a trunk noise floor of 1e-9..1e-8); embedding rows (image path, M-RoPE file) give bit-identical logits to the token ids; `nextn.*` copies == the fallback to the trunk tensors, bit-identical | pass |
| (c) main model unchanged by the head | trunk logits bit-identical between trunk-only file, NextN present but not loaded, NextN loaded, NextN loaded with the hidden state exported; last-row logits with and without the export agree (nmse 2e-14); with a tied head the exported hidden state is exactly what the head reads (`logits == tok_embd . h`, nmse 8e-15) | pass |
| (d) CPU vs RTX A4000 | `CUDA_VISIBLE_DEVICES=0 test-glm-ocr-mtp -b CUDA0` (CUDA build, sm_86, only the A4000): trunk-only run deterministic, logits bit-identical with the NextN tensors loaded, trunk logits and draft head logits and draft hidden state against the CPU on the same inputs, trunk -> draft chain on the GPU | pass, 86/86 checks (62 on the CPU alone), also with `--no-fa` and with `--q8`; table below |

GPU numbers (nmse against the CPU, F16 KV, F32 weights, plain / M-RoPE / tied):

| | plain | M-RoPE | tied |
|---|---|---|---|
| trunk logits | 1.2e-6 | 9.9e-7 | 1.2e-6 |
| draft head logits, same inputs | 1.2e-7 | 1.1e-7 | 1.2e-7 |
| draft head hidden state | 1.2e-7 | 1.1e-7 | 1.2e-7 |
| trunk -> draft chain on the GPU | 9.0e-7 | 6.7e-7 | 8.8e-7 |

Without flash attention the same rows are 2e-8 (draft head) and 3e-7 (trunk); with Q8_0 matrices 9.6e-5 (draft head) and 3.8e-4 (trunk),
which is the activation quantization of the GPU MMQ against the CPU. One finding: on the GPU the trunk logits are bit-identical
with the NextN tensors loaded, but not bit-identical once the hidden state is exported for the draft head (nmse 3e-14, the extra graph
output changes what the backend fuses). On the CPU both are bit-identical. This only concerns runs with MTP active.

A file with `nextn_predict_layers == block_count` is refused at load (`GLM4: nextn_predict_layers must be < block_count`), also checked.

Other runs on the branch (CPU build, `-DGGML_CUDA=OFF`, `nice -n 5`, `-j8`; `test-llama-archs` passes on the unchanged glm4 and
glm4moe fixtures):

| run | result |
|---|---|
| `llama-perplexity -c 64 --chunks 6 -ngl 0 --save-all-logits` of this branch against a build from before this change (the main checkout's `build-ikport`, 2026-11-09; `glm4.cpp` is unchanged on `main` since 2026-10-13), on `plain-trunk`, `plain-nextn`, `mrope-nextn`, `tied-nextn` (the last three are the existing GLM-OCR layout: trailing NextN layer in the file, not loaded) | the logits files are byte-identical (`cmp`), 4 of 4 |
| `test-llama-archs` (all archs, CPU) | 143/143 pass, glm4 and glm4moe included |
| ctest `test-speculative-draft-params`, `test-speculative-adaptive`, `test-speculative-rejection-sampling`, `test-mtp-catchup-batch`, `test-generate-speculative-target`, `test-generate-models`, `test-gguf-ik-compat`, `test-gemma4-shared-kv-prune`, `test-glm-ocr-mtp`, `test-glm-ocr-mtp-q8` | all pass |
| ctest `test-gguf` | 80/105, the known failure on main (93/105 on one run, it varies); not touched by this change |
| `llama-speculative-simple --spec-type draft-mtp --spec-draft-n-max 3` on the three synthetic files, CPU | runs to the end, MTP context created against the target model, n_drafted 144, n_accept 0 (random weights) |

### Equivalence to ik

The graph is the part that cannot be tested without real weights, so it was compared with ik itself.
`scripts/ik-compat/ik-mtp-dump.cpp` links ik's `libllama.so` (308fb08df, CPU build, `ik-main-ref/build-cpu`), loads the same
file, feeds the same (token, hidden state) pairs the test dumped (`test-glm-ocr-mtp --dump`) through ik's MTP head
(`MTP_OP_UPDATE_ACCEPTED` for one batch, `MTP_OP_DRAFT_GEN` one token per decode) and compares logits. Files with
`nextn.shared_head_norm` present, because ik applies no head norm without it (above). F16 KV cache on both sides:

| variant | flash attention | main model nmse | draft head nmse | top-1 agree | ik batch vs ik one-token |
|---|---|---|---|---|---|
| plain | off both | 2.2e-7 | 1.6e-8 | 24/24 | identical |
| M-RoPE | off both | 2.4e-7 | 1.3e-8 | 24/24 | identical |
| tied | off both | 2.3e-7 | 1.6e-8 | 24/24 | identical |
| plain | on both | 1.1e-6 | 1.0e-7 | 24/24 | identical |
| M-RoPE | on both | 9.3e-7 | 9.4e-8 | 24/24 | identical |
| tied | on both | 1.1e-6 | 1.0e-7 | 24/24 | identical |

The noise is the F16 K/V rounding (the main model, which is plain upstream glm4 code, sits at the same level).

With Q8_0 matrices (`--q8 --no-fa`, F16 KV) the two engines quantize the activations in front of every matmul differently, so
the noise is larger, in the trunk as much as in the head:

| variant | main model nmse | draft head nmse | draft top-1 agree |
|---|---|---|---|
| plain | 6.7e-4 | 2.0e-4 | 24/24 |
| M-RoPE | 7.2e-4 | 1.8e-4 | 24/24 |
| tied | 6.9e-4 | 2.0e-4 | 23/24 |

The head sits below the trunk, whose code is upstream's, and two orders of magnitude below the smallest mutation below.

Mutations of `graph_mtp` (one at a time, rebuild, compare with ik; the internal checks of `test-glm-ocr-mtp` pass for the first
two, which is why the ik comparison exists):

| mutation | draft head nmse vs ik | caught by |
|---|---|---|
| unmutated | 1.6e-8 | |
| `concat(h_norm, e_norm)` instead of `concat(e_norm, h_norm)` | 1.95 (top-1 agree 0/24) | ik comparison only |
| no post-attention norm | 2.2e-2 (top-1 75..88%) | ik comparison only |
| plain `ggml_rope_ext` instead of `ggml_rope_multi` on the M-RoPE file | | `test-glm-ocr-mtp` aborts in `ggml_rope_multi` sections assert |
| no `shared_head_norm` in the file (ours falls back to `output_norm`, ik applies none) | 1.26 | expected, the deliberate difference above |

## UNVERIFIED

* Accept rate, tokens per second with and without drafting, and the depth that pays for GLM-OCR, on real weights and real
  text or images. Everything above is on random weights, where the head is never right.
* That the real file carries what the code assumes: `nextn.shared_head_norm` present, `nextn.embed_tokens` and
  `nextn.shared_head_head` equal to the trunk's (or absent). If `embed_tokens` / `shared_head_head` differ from the trunk's,
  ik (which ignores them) and this port (which uses them) behave differently, and the real-file accept rates will show which
  is right.
* MTP with the vision path on a real mmproj: the embedding-row path is tested (bit-identical to the token ids on the M-RoPE
  file), the position layout of real image rows is not. The batch layer never mixes token rows and embedding rows in one
  ubatch, which `graph_mtp` (like `glm4-moe`'s) relies on.
* Quantization other than Q8_0: the tests use F32 and Q8_0 matrices. The draft graph uses the same `build_lora_mm` / `build_attn` /
  `build_ffn` calls as the trunk, F32 accumulation for `wo` / FFN-down comes from the existing `arch == LLM_ARCH_GLM4` branches,
  nothing is quant-specific. Real GLM-OCR quants (IQ4_NL ...) were not run.
* GPU other than the A4000 (Vulkan, ROCm, Metal): not run.

## Run-book for a real checkpoint

1. Convert: `python3 convert_hf_to_gguf.py zai-org/GLM-OCR --outtype f16 --outfile glm-ocr.gguf`, and `--mmproj` for the vision
   file. The text GGUF must carry `glm4.nextn_predict_layers = 1` and `blk.<n_layer>.nextn.eh_proj/enorm/hnorm.weight` (check
   with `python3 gguf-py/gguf/scripts/gguf_dump.py glm-ocr.gguf | grep nextn`), and `block_count` = `num_hidden_layers + 1`. Note
   which of `nextn.embed_tokens`, `nextn.shared_head_head`, `nextn.shared_head_norm` exist. If `shared_head_norm` is missing,
   the head norm falls back to `output_norm` here and is skipped in ik: expect a different draft than ik's.
2. Sanity of the path that must be unchanged: `llama-perplexity` on the real file, this branch against a build of `main`, the
   per-chunk perplexities equal to every printed digit (the head is not loaded without `--spec-type draft-mtp`, and the trunk
   graph is the old one); an OCR smoke test of an image through `llama-server --mmproj ...` with `--spec-type none`.
3. Text accept rate: `llama-speculative-simple -m glm-ocr.gguf -f <text> -n 256 --temp 0 --spec-type draft-mtp
   --spec-draft-n-max 1` (then 2, 3), read `n_accept / n_drafted` from the summary. Greedy output with and without drafting
   must be identical text.
4. Image OCR: `llama-server -m glm-ocr.gguf --mmproj mmproj.gguf --spec-type draft-mtp --spec-draft-n-max 2`, send a page image,
   compare tokens/s and output with `--spec-type none`. This is where the vision rows meet the MTP context for the first
   time.
5. Compare with ik on the same file and prompts (ik `--mtp`, `llama-server`, same draft depth): accept rates should be of the
   same size. A large gap with `shared_head_norm` present points at `embed_tokens` / `shared_head_head` (step 1) or at the draft
   positions of image rows.
6. Decide on the numbers: if the 0.9B trunk is memory-bound a cheap head can still pay at depth 1-2; if the accept rate is
   below about 50% at depth 1, leave `draft-mtp` off for GLM-OCR.
7. Only then CUDA/ROCm: `test-glm-ocr-mtp -b <device>` first (it is the cheap parity check of the draft graph on that backend),
   then the same speed runs with `CUDA_VISIBLE_DEVICES` set to the device you mean to use.

To reproduce the synthetic checks: `test-glm-ocr-mtp -d <dir> --dump [--no-fa]` keeps the GGUF files and the dumps; build
`scripts/ik-compat/ik-mtp-dump.cpp` as its header says and run `ik-mtp-dump <dir>/glm-ocr-mtp-plain-nextn-shared.gguf
<dir>/glm-ocr-mtp-plain` (`NO_FA=1` in the environment selects no flash attention for ik, `ROWS=1` prints per-row numbers).
