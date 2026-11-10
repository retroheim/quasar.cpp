# ik_llama.cpp triage, wave 2: model architectures and model-specific fixes (2026-11-09)

Compared: ik_llama.cpp `main` 35e0be560 .. 308fb08df (read-only checkout `ik-main-ref`) against
`feat/ik-ports-2026-11` e60830f1f. Companion to `IK-TRIAGE.md` (A3: arch-name aliases).
Everything ran on CPU, no GPU. Branch `feat/ik-w2-models`.

Verdicts: **PORTED**, **ALREADY-HAVE** (upstream-derived code has it or never had the bug),
**SKIP-UNTESTED** (a port plan is given, nothing was changed).

| item | verdict | evidence | port plan if skipped |
|---|---|---|---|
| 1. Xing4.0: #2832 (6d3ef3124), #2847 (656036d98), #2866 (abe0ce240) | **PORTED** on `feat/ik-xing4` (unverified against real weights, see `IK-PORT-XING4.md`; the evidence and the plan below are as written at triage time) | No arch in our tree (`grep -i xing src/ conversion/ gguf-py/` is empty). The ik diff is 19 files, +570 lines: MLA attention from `build_deepseek2.cpp` + DSv4 hyper-connections + MoE with shared experts + optional MTP layers + SentencePiece vocab. Not small, and no weights. #2847 only fuses the last scale into the RMS norm (`eps * hc^2`, same result), #2866 defaults the gating function to softmax when the key is missing | see "Xing4 port plan" |
| 2. Ripple (ricursive): #2852 (0d5aaa826) | **PORTED** `d3284882c` | `test-llama-archs -a ricursive` passes on CPU (roundtrip, mixed batch). Against ik 308fb08df on random-weight GGUFs (`scripts/ik-compat/gen-ricursive-gguf.py`), per-chunk perplexity agrees to 1e-5, and to 4e-5 with tied output + embedding scale. Mutations of our graph move it by 1-20%: no value residual 3%, SWA rope base 10000 13%, no clamp 8%, RoPE on global layers 0.7-2%, no gate 20%. Details below | - |
| 3a. GLM-OCR text + vision: #2814 (c8873ad5b) | **ALREADY-HAVE** | Upstream `eeef3cfce` "model: support GLM-OCR (#19677)" is in our tree: head_dim-sized q/qkv/wo (`src/models/glm4.cpp:38-40`), M-RoPE in the glm4 graph, `LLM_TYPE_1B`, `tools/mtmd/models/glm4v.cpp`. `mtmd_image_tokens_get_n_pos` already returns `max(nx, ny)` (`tools/mtmd/mtmd.cpp:2861`). The ik ggml fix (in-place vision RoPE skipped the second half) does not apply: our `rope_flt` rotates both halves in one `rotate_pairs` call (`ggml-cpu/ops.cpp:6722`). Text path checked against ik on a GLM-OCR-shaped random GGUF (head_dim 16 vs n_embd/n_head 12, n_rot 8, trailing nextn layer, plain and M-RoPE variants): perplexity per chunk equal to 2e-6. Vision encoder untested (no mmproj) | - |
| 3b. GLM-OCR MTP head | **PORTED** `734d3307d` (branch `feat/ik-glm-ocr-mtp`), synthetic weights only | Was: `glm4.cpp` loaded the nextn tensors with `TENSOR_SKIP`, no draft graph for dense glm4. Now `graph_mtp` for dense glm4. Draft head logits agree with ik 308fb08df on random-weight GLM-OCR-shaped GGUFs (nmse 1e-8..1e-7); accept rate and speedup **UNVERIFIED** (no checkpoint with the MTP layer). See `IK-PORT-GLM-OCR-MTP.md` | - |
| 4a. orion NEOX rope: #2874 (83950a3dd) | **ALREADY-HAVE** | `LLM_ARCH_ORION` is in the NEOX group of `llama_model_rope_type` (`src/llama-model.cpp:3700`), the mainline fix #13261 is in our base | - |
| 4b. FFN LayerNorm for starcoder, starcoder2, gpt2, bloom, mpt, codeshell, orion, jais: #2860 (69b556888) | **ALREADY-HAVE** (bug does not exist here) | ik broke these in its own refactor #1022 (FFN norm passed into `llm_build_ffn`, RMS with eps 0). All 8 of our graphs call `build_norm(ffn_inp, ffn_norm, ffn_norm_b, LLM_NORM)` before `build_ffn` (`src/models/<arch>.cpp`, the `ffn_norm` callback). `test-llama-archs -a <arch>` passes on CPU for all 8, which would assert on `eps > 0` otherwise. Untested end-to-end with real weights | - |
| 5. gemma4 prune non-output rows before KV-shared layers: #2837 (c2882e1f5) | **PORTED**, graph part only, `20e6dc5a0` | Our graph had the TODO ("strip unused token right after the last KV layer"). `test-llama-archs --shared-kv-prune` (CPU, new gemma4 fixture with 5 of 10 layers KV-shared): logits of every output row equal the all-outputs run (12 seeds, worst nmse 4.6e-8 with F16 KV, 1.1e-9 with F32 KV and no flash attention; tolerances 1e-6 and 1e-8), and the last layer sees 0/1/3 rows per ubatch instead of 16. Fails with the pruning off (row counts) and with the sliding-window mask swapped for the full one (nmse 4e-3). Not output-identical bit for bit, see below | MTP/server part: see "Not ported from #2837" |

## Port plans

### Xing4 port plan (SKIP-UNTESTED)

Closest siblings in our tree: `deepseek2.cpp` (MLA), `hy-v4.cpp` (`build_hc_pre/post` with `hc_magnitude`),
`deepseek4.cpp` (HC ops), `kimi-k3.cpp` / `glm5-next.cpp` (MLA + HC). ik arch string is `xing4_0`, keep it.

| piece | files | estimate |
|---|---|---|
| arch enum (end of `llm_arch`) + name `xing4_0`; HC keys and tensors already exist (`LLM_KV_HYPER_CONNECTION_*`, `LLM_TENSOR_HC_*`) | `src/llama-arch.{h,cpp}`, `src/llama-model.cpp` (mapping, `type`) | 15 lines |
| loader: MLA keys (`key_length_mla`, `value_length_mla`, q/kv lora rank, latent norm eps), expert keys, HC keys with ik defaults (20 sinkhorn iters, 1e-6, magnitude 2.0), gating function default softmax (#2866), nextn; tensors as `create_xing4_tensors` (MLA, dense lead, routed + shared experts, optional MTP layer with `eh_proj` etc.) | `src/models/xing4.cpp` | 150 lines |
| graph: per layer HC pre block -> MLA attention -> HC post block -> HC pre block -> norm -> dense FFN or MoE + shared expert -> HC post block; final sum over the HC streams, RMS norm, lm_head (#2847: sum then norm with `eps * hc^2`). Needs the MLA layer of `deepseek2.cpp` as a callable (it is inline in the graph constructor: extract or copy ~100 lines) and ik's fused `ggml_hc_pre` semantics mapped onto our `ggml_dsv4_hc_*` ops (post scaled by `0.5 * hc_magnitude`, comb transposed before hc_post, ik #2848) | `src/models/xing4.cpp`, `src/models/deepseek2.cpp`, `src/models/models.h` | 250 lines + 100 refactor |
| converter: `Xing4_0ForCausalLM` / `XingChen4ForCausalLM`, SentencePiece vocab from `tokenizer.model`, `attn_hc`/`ffn_hc` tensor regex, `hc_base`/`hc_scale` kept F32, HC GGUF keys | `conversion/xing4.py`, `conversion/__init__.py`, `gguf-py/gguf/constants.py` (`MODEL_ARCH.XING4_0`, tensor list), `tensor_mapping.py` | 90 lines |
| chat template | `models/templates/Xing4.0.jinja`, `models/templates/README.md` | copy, 113 lines |
| quantize: HC `base`/`scale` stay F32 (ik changed `llama-quantize.cpp`, 10 lines) | `tools/quantize` or `src/llama-quant.cpp` | 10 lines |
| tests: `test-llama-archs` fixture (MLA dims as the deepseek2 branch, `hc_mult` 4) and a `scripts/ik-compat` generator for MLA + HC | `tests/test-llama-archs.cpp`, `scripts/ik-compat/` | 150 lines |

Validation as for Ripple (random-weight GGUF, perplexity per chunk against ik, mutations). Total about
800 lines. The MTP layer can be left out of a first cut (load with `TENSOR_SKIP` as glm4 does).

### GLM-OCR MTP plan (done, `IK-PORT-GLM-OCR-MTP.md`)

| piece | files | estimate |
|---|---|---|
| read `nextn_predict_layers` into `n_layer_nextn`, load the nextn tensors through `nextn_flags(ml)` (as `glm4-moe.cpp:32`) instead of `TENSOR_SKIP` | `src/models/glm4.cpp` | 20 lines |
| `graph_mtp` for dense glm4: `eh_proj` over `[enorm(embd), hnorm(h)]`, one post-norm GLM4 block (attention with the head_dim-sized wo, fused gate-up FFN), shared head. Model it on `glm4-moe.cpp:126-283` without the MoE | `src/models/glm4.cpp`, `src/models/models.h` | 120 lines |
| `build_arch_graph` switch on `LLM_GRAPH_TYPE_DECODER_MTP`; `test-llama-archs` fixture with `nextn_predict_layers=1` for glm4 | `src/models/glm4.cpp`, `tests/test-llama-archs.cpp` | 20 lines |

Needs GLM-OCR weights with the MTP layer to measure the accept rate; a 0.9B model gains little from drafting.

### Not ported from #2837

The ik server and `common/speculative.cpp` changes (the gemma4 assistant needs only the last target
hidden row, so ik stops forcing every prompt token to be an output and skips the all-token MTP
warmup). In our tree the shared-memory gemma4 assistant sets `llama_set_embeddings_nextn(ctx_tgt, true,
masked=false)` (`common/speculative.cpp:2659`), which keeps `crop_before_nextn()` false, so with MTP the
gemma4 graph is unchanged (no gain, no regression). Switching it to masked needs the speculative driver
to index the hidden states by output row, not by token, and a gemma4 + assistant model to check it.

## What the gemma4 change does and does not guarantee

From the first layer without KV (`hparams.n_layer_kv_from_start`) on, the residual, the positions, both
attention masks and the per-layer inputs are cropped to the output rows (`ggml_get_rows` with the
`out_ids`; the mask is F16 again after the gather, flash attention needs that). It is skipped when

- `crop_before_nextn()` is false (the target feeds an MTP/EAGLE head that needs every row),
- a layer tap (`embeddings_layer_inp`) sits in the shared tail,
- the mask has more than one stream (`n_seq_max > 1` without a unified KV cache), or
- `n_outputs == n_tokens`.

The values are the same by construction, but not bit for bit: the CPU mul_mat and flash attention pick
different kernels for 1-3 rows than for 16, and a random-weight model amplifies that (the FFN outputs
are tiny sums of terms that nearly cancel, and the post-norm scales them up). Observed over seeds 1-12:
nmse <= 3e-14 for most, 5e-8 at worst (F16 rounding of the attention scores flipping), against 4e-3 for a
real mask error. Real models have no such cancellation. The graph topology now depends on
`n_outputs < n_tokens` for models with shared KV layers (the reserve graph has all rows as outputs, so
the scheduler may re-plan its allocation when a pruned ubatch follows a full one). **Untested on CUDA, Vulkan and with a
real E2B/E4B model**: `GET_ROWS` for F16 and I32 sources is supported by both backends in the source
(`ggml-cuda.cu`, `ggml-vulkan.cpp`), but nothing ran. Expect the 2.5-3x prompt-processing gain ik reports
on E2B/E4B only after a run on the real model.

## Ripple: how it was checked

ik's perplexity tool is the reference (`ik-main-ref/build-cpu/bin/llama-perplexity`, built from 308fb08df;
it knows `ricursive`, `xing4_0` and `glm4` GLM-OCR). `scripts/ik-compat/gen-ricursive-gguf.py` writes a
4-layer random-weight GGUF with ik's key and tensor names (sliding window 12 on layers 0, 1, 3, a global
NoPE layer 2, 4 heads / 2 KV heads of 16, RoPE base 1e6, SwiGLU clamp 0.5, byte-fallback vocab of 322).
Same text, `-c 64 --chunks 6 -t 4 -ngl 0`, ik `-fa 0` against ours `-fa on`:

| model | ik chunk 1..6 | ours chunk 1..6 | worst relative gap |
|---|---|---|---|
| `STDEV=0.15 CLAMP=0.5` | 837.1858 875.2696 785.3977 677.2764 619.4940 651.7668 | 837.1841 875.2704 785.3908 677.2705 619.4897 651.7654 | 1e-5 |
| same + `TIED=1`, embedding scale 2.5 | 652.4217 569.2599 670.3279 648.6028 617.1187 672.6018 | 652.4462 569.2802 670.3401 648.6085 617.1202 672.6015 | 4e-5 |

With larger weights (logits of +-10, `STDEV=0.4`) the noise between attention kernels grows to 1e-3, inside
either engine too (ik `-fa 0` against `-fa 1`, ours `-fa on` against `-fa off`), so use the milder model.
Mutations of the graph (one at a time, perplexity of the first chunk, 837.18 unmutated): no value residual
810.05, SWA rope base 10000 731.04, no SwiGLU clamp 772.19, RoPE on the global layer too 831.31, no output
gate 1006.86.

Not exercised: a real Ripple file (none was available), `n_embd_head_v != n_embd_head_k`, a KV shift,
more than one sequence, quantized weights, and any GPU backend. There is no HF converter, as in ik, so the
tokenizer and chat template of a real file are whatever its maker wrote. The GGUF layout is ik's: arch
`ricursive`, `ricursive.swiglu_clamp` (float array), `ricursive.attention.sliding_window_pattern` (must be an
**array**, a scalar is rejected), tensors `attn_gate`, `attn_vres_lambda` `{1}`, `post_attention_norm`,
`post_ffw_norm`.

## Commands

```sh
cmake -S . -B build-cpu -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DLLAMA_CURL=OFF
cmake --build build-cpu -j 8 --target test-llama-archs llama-perplexity
build-cpu/bin/test-llama-archs --shared-kv-prune -s 1      # ctest name test-gemma4-shared-kv-prune
build-cpu/bin/test-llama-archs -a ricursive
STDEV=0.15 CLAMP=0.5 python3 scripts/ik-compat/gen-ricursive-gguf.py gguf-py ric.gguf 2   # needs numpy, tqdm, pyyaml
build-cpu/bin/llama-perplexity -m ric.gguf -f text.txt -c 64 --chunks 6 -t 4 -ngl 0 -b 64 -fa on
```

## Also changed

`tests/test-llama-archs.cpp`: the gemma4 fixture now writes the sliding window pattern as an array (the
loader requires one; gemma4 is still skipped by the backend sweep), and takes a KV-shared layer count.
`docs/quasar/PATCH-SURFACE.md`: both ports are listed under "Decisions that a sync must not undo".
