# Xing4.0 (`xing4_0`): port from ik_llama.cpp (2026-11-10)

Branch `feat/ik-xing4`. ik is MIT, the code is ported commit by commit and credited, never merged.

**Status: UNVERIFIED against real weights.** No Xing4.0 checkpoint was available, here or in ik's tests. What was
checked is the graph structure (against ik_llama.cpp itself, on random-weight GGUFs) and CPU against CUDA. A model
that passes all of this can still be wrong if ik's graph is wrong, if a real file carries something the synthetic
files do not, or if a numerical effect needs real activations (see "Not verified").

## What it is

DeepSeek-style MLA attention (low-rank Q, compressed KV latent, absorbed K up-projection, K-only cache) and MoE with
routed experts plus one shared expert (the first layers dense), wrapped in four mHC (hyper-connection) streams:

```
x [n_embd, 4, n_tokens] = 4 copies of the embedding
per layer:  hc_pre(attn) -> attn_norm -> MLA -> hc_post;  hc_pre(ffn) -> ffn_norm -> dense FFN | MoE + shared expert -> hc_post
head:       mean over the 4 streams -> output_norm -> lm_head
```

## What was ported

| ik_llama.cpp | what | here |
|---|---|---|
| #2832 `6d3ef3124` (bl4cky, co-author yoirtbryggffdcfgcbcbcffdbfxx) | arch, hparams, tensors, graph, rope type, graph size, gguf-py constants | `c96cc2b13` |
| #2847 `656036d98` (Iwan Kawrakow) | sum of the streams, then norm with `eps * hc^2` | same result as the mean + plain norm used here, in `c96cc2b13` |
| #2866 `abe0ce240` (Iwan Kawrakow) | expert gating function defaults to softmax when the key is missing | `c96cc2b13` |
| #2863 `cc616943c` (bl4cky) | clamp of the comb logits to +-30 in `ggml_hc_pre`; `build_xing4.cpp` passes 30 | `c96cc2b13` (see below) |
| #2832 `llama-quantize.cpp` | keep `hc_*_fn` unquantized, keep the MLA latents at source type for Q6_K / Q8_0 | `9ce60df2b` |
| (ours) | `test-llama-archs` fixture, `scripts/ik-compat/gen-xing4-gguf.py` | `0285aabe7`, `a78932ce8` |

#2848 (transposed comb output of `ggml_hc_pre`) is an ik-internal optimisation; the transposition is done with a
`permute` + `cont` before `ggml_dsv4_hc_post`, which is what `build_xing4.cpp` did at #2832.

Files: `src/models/xing4.cpp` (new), `src/models/models.h`, `src/llama-arch.{h,cpp}`, `src/llama-model.cpp`,
`src/llama-context.cpp`, `src/llama-quant.cpp`, `gguf-py/gguf/constants.py`, `tests/test-llama-archs.cpp`.

Additive only: `LLM_ARCH_XING4_0` and `MODEL_ARCH.XING4_0` are appended at the end of their lists, the arch string is
`xing4_0` (ik's), no existing enum value, tensor id or arch behaviour changed. The edits in shared files are one
`case` / one name entry each (`llama_model_mapping`, NORM rope group, `llm_arch_supports_sm_tensor` = false,
`graph_max_nodes` budget of kimi-k3 / glm5-next, the hparams log list).

### How ik's ops map onto this tree

| ik | here |
|---|---|
| `build_mhc_pre_projection` | `ggml_rms_norm(f_norm_rms_eps)` + `mul_mat(hc_fn)` |
| `ggml_hc_pre(.., S, iters, eps = 0, clamp = 30)` | `pre = sigmoid(mix*s0 + b)`, `post = hc_magnitude * sigmoid(mix*s1 + b)` as plain ops; comb: `clamp(mix*s2 + b, +-30)`, then `ggml_dsv4_hc_comb(.., unit scale, zero base, eps 0, iters)` |
| `build_mhc_weighted_sum` | `ggml_dsv4_hc_pre` |
| `ggml_hc_post(x, post, res, comb^T)` | `ggml_dsv4_hc_post` with `comb` transposed (ik's softmax runs over the source stream, the dsv4 op's over the destination) |
| `ggml_multi_add` + `llm_build_norm(.., hc*hc)` | add of the 4 stream views, `scale(1/hc)`, plain norm |
| `build_deepseek2_layer_attention` | the absorbed-MLA branch of `deepseek2.cpp`, copied into `xing4.cpp` (not factored out: `deepseek2.cpp` is untouched) |

The clamp is why the fused comb op gets a unit scale: the op applies `mix*scale + base` itself and has no clamp
parameter, so the affine part and the clamp run as graph ops and the op sees `scale[2] = 1`, `base = 0` (two
`ggml_fill` of the weights' shape, so they land on the layer's device). Without the clamp and with eps 0 a saturated
softmax gives exact zeros, the column sums are 0 and the model returns NaN (reproduced: the clamp-sensitive fixture
below gives `nan` in every chunk with the clamp off, finite numbers with it).

Honouring `cparams.fused_dsv4_hc_{pre,comb,post}`: the fused ops are used and registered with `add_fused_node` so the
context probe can turn them off; the unfused fallbacks (plain ops, a graph sinkhorn) were checked on CPU by forcing
the flags off (below).

### Deliberate differences from ik

| item | ik | here | why |
|---|---|---|---|
| `hyper_connection.count` | 1..8 | 4 only (load error otherwise) | the fused dsv4 kernels are written for 4 |
| `hyper_connection.epsilon` | read, unused (graph passes eps 0) | read, unused | same as ik |
| `rope.scaling.yarn_log_multiplier` | not read for xing4 | not read | same as ik; with YaRN the rope gets `1 / (1 + 0.1 ln(1/freq_scale))` and `kq_scale` carries the mscale, as ik |
| expert shared count | optional | required | the shared expert tensors have `n_ff_exp * count` rows, a missing count cannot load in either |
| NextN layer | loaded when `model.mtp` | tensors skipped (`TENSOR_SKIP`), MTP graph request throws | no MTP graph yet; first cut |
| NextN layer count | from the tensors (last layer without `hc_attn_fn`), key optional | same, only for file-backed models | virtual models (tests) use the key |
| `key_length` / `value_length` / `head_count_kv` | ignored (ik sizes the MLA cache itself) | replaced by `kv_lora_rank + n_rot`, `kv_lora_rank`, 1 | this tree sizes the cache from them; the HF converter of ik writes other values |
| control vectors, tensor split mode | not supported | not supported (`build_cvec` not called, `llm_arch_supports_sm_tensor` false) | |

## Left out

| item | reason |
|---|---|
| HF converter (`Xing4_0ForCausalLM`, `XingChen4ForCausalLM`; `convert_hf_to_gguf.py` / `conversion/`) | Not a faithful port: ik's `Xing4Model.set_vocab` calls `SentencePieceProcessor.get_type`, which does not exist (checked with sentencepiece 0.2.3), so it fails with `AttributeError` before it writes anything; it derives from ik's `DeepseekV2Model`, which writes a different metadata layout than this tree's (no `key_length_mla` / `value_length_mla`, which the xing4 loader requires, so even ik's own converter output would not load without them); and the HF tensor names of the checkpoint cannot be checked. Files made by ik (or another tool) load as they are. A port would be: `@ModelBase.register("Xing4_0ForCausalLM", "XingChen4ForCausalLM")` on a subclass of `DeepseekV2Model` with `model_arch = MODEL_ARCH.XING4_0`, the HC keys (`add_hyper_connection_count(hc_mult)`, `..sinkhorn_iterations(hc_sinkhorn_iters, 20)`, `..epsilon(hc_eps, 1e-6)`, `..magnitude(hc_magnitude, 2.0)`), the expert gating function from `scoring_func`, tensor regex `model.layers.N.(attn_hc|ffn_hc).(hc_fn|hc_base|hc_scale)` -> `HC_{ATTN,FFN}_{FN,BASE,SCALE}` (drop layers >= `num_hidden_layers`), `hc_base` / `hc_scale` forced F32, and a working SentencePiece vocab (`_set_vocab_sentencepiece()`). `gguf-py` already has the arch, the tensor list and the writer methods |
| chat template `models/templates/Xing4.0.jinja` | no code or test here reads it (the template comes from the GGUF); the file is data copied from the checkpoint, which cannot be checked |
| MTP (NextN) layer | no graph; the layer is skipped when loading, see above |
| ik `llama-quantize` mixture rules for the MLA tensors at Q4_K_M and below (`attn_kv_a_mqa`, `attn_k_b` come out Q8_0 in ik, Q5_0 here) | ik fork rules, not Xing4 specific: this tree's mixture is used |
| ik "estimated imatrix" hunk for xing4 (`ff9d603d3`) | the feature is not in this tree |
| `n_layer`-based model size name, `is_mla_model()`, ik's `mla_attn` modes | no use here (`type` is unknown; this tree has one absorbed-MLA path) |

## How it was tested

Reference binary: ik_llama.cpp `308fb08df`, `build-cpu/bin/llama-perplexity` (it knows `xing4_0`). Fixture:
`scripts/ik-compat/gen-xing4-gguf.py`, 4 layers (1 dense, 3 MoE with 8 experts / 2 used / 1 shared), `n_embd` 128, 2
heads, `q_lora` 96, `kv_lora` 512, rope 64, nope 128, v 128, 4 streams, 8 sinkhorn iterations, byte-fallback vocab of
322, random weights with ik's key and tensor names. Same text, `-c 64 --chunks 6 -t 4 -ngl 0 -b 64`, CPU only.
`ours fa on` is the default path; the table gives the largest relative gap of the 6 chunk perplexities.

| model | ours fa on vs ik fa 0 | ik fa 0 vs ik fa 1 | ours fa on vs ours fa off |
|---|---|---|---|
| base (gating key missing -> softmax) | 5.8e-05 | 4.8e-06 | 2.1e-04 |
| `MAGNITUDE=1.5` | 2.0e-05 | 2.1e-05 | 7.2e-05 |
| `GATING=sigmoid` | 2.2e-05 | 8.6e-06 | 5.0e-05 |
| `GATING=softmax` | 3.4e-05 | 1.3e-05 | 4.3e-05 |
| NextN layer, no key | 3.2e-05 | 2.2e-05 | 1.1e-04 |
| NextN layer + `nextn_predict_layers` | 8.3e-05 | 6.5e-06 | 1.0e-04 |
| `key_length` 576 / `value_length` 512 / `head_count_kv` 1 | 3.2e-05 | 1.8e-05 | 1.6e-04 |
| tied output | 2.9e-05 | 1.4e-05 | 6.3e-05 |
| 2 sinkhorn iterations | 1.5e-05 | 1.7e-05 | 1.5e-04 |
| clamp-sensitive (`HCSCALE=30 HCBASE=15 FNSTD=0.15`) | 1.7e-04 | 4.7e-05 | 1.7e-03 |
| small weights (`STDEV=0.02`) | 3.2e-06 | 1.9e-06 | 3.8e-05 |
| 6 layers | 4.7e-05 | 5.0e-05 | 4.5e-04 |
| YaRN (factor 4, original context 64) | 4.6e-05 | 1.8e-05 | 1.5e-04 |
| YaRN + `yarn_log_multiplier` key | 2.1e-05 | 1.2e-05 | 1.1e-04 |

The gap to ik is at or below the gap between two attention kernels of ik itself (middle column), except on the
clamp-sensitive model (1.7e-4 against 4.7e-5, logits far past +-30 make the sinkhorn nearly one-hot). The perplexities
are 2e4 to 5e5 (random weights); only the agreement counts.

### Switching ops, quantization, test suites (CPU)

* Unfused fallbacks: with `fused_dsv4_hc_{pre,comb,post}` forced off in a throwaway build, `base` gave chunk 1 =
  28124.6250 (fused 28124.2936, ik 28125.9348) and the clamp-sensitive model 19538.89 (fused 19536.13, ik 19537.29).
* No clamp (throwaway build): the base model is unchanged, the clamp-sensitive model returns `nan` in all 6 chunks
  (eps 0 and a saturated softmax give 0/0 in the column sum). With the clamp the numbers are finite and equal ik's.
* `llama-quantize` of the base model to Q8_0 and Q6_K: the tensor types are identical to ik's (94 tensors, 0 differences;
  `hc_*_fn` and, at Q6_K / Q8_0, `attn_kv_a_mqa` / `attn_k_b` / `attn_v_b` stay at the F32 source type). Q4_K_M: 8
  differences, all `attn_kv_a_mqa` / `attn_k_b` (ik Q8_0, here Q5_0), see "Left out".
* Quantized files run: a Q8_0 and a Q4_K_M file give the same shift against F32 as in ik (Q8_0, chunk 1: -1.4% here, -1.5% in
  ik) but the per-chunk agreement with ik is only 5e-4 to 8e-3 (ik's own fa 0 vs fa 1 spread on the same file is 6e-4
  to 3e-3): activation quantization turns the 5e-5 rounding differences into step flips in a random model. Do not read
  more into the quantized rows than "loads and runs, same size of effect".
* `test-llama-archs` (all architectures, CPU): 144 / 144 passed, `xing4_0` MoE: NMSE vs CPU 0, roundtrip OK, mixed
  batch OK (7e-10). The Meta (tensor split) rows are skipped for it, as for the other MLA archs.
* ctest (CPU build, only the tests that touch archs / gguf / ser / moe cache): `test-generate-models` (saves every
  arch, including `xing4_0-moe.gguf`), `test-gemma4-shared-kv-prune`, `test-gguf-ik-compat`, `test-quantize-fns`,
  `test-expert-residency`, `test-ser`, `test-moe-cache-policy`, `test-llama-context-model`, `test-server-component`,
  `test-server-quasar-cache` pass; `test-gguf` 80 / 105 and `test-llama-context` (segfault) are the known failures of
  `main`, unchanged.
* `gguf-py`: `pytest gguf-py/tests` 7 / 7; `import gguf` resolves all 36 `XING4_0` tensors.

### Fixtures with logits of order 1, mutations (CPU), and the A4000

The first fixtures have output logits far apart (perplexity 2e4 and up), which amplifies every rounding difference.
`OUTSTD=0.08` gives perplexities of 400 to 650. Max relative gap of the 6 chunks:

| model | ours fa on vs ik fa 0 | ik fa 0 vs fa 1 | A4000 fa on vs CPU fa on | A4000 fa off vs CPU fa on | CPU fa on vs fa off |
|---|---|---|---|---|---|
| `m_base` | 2.9e-06 | 2.3e-06 | 4.2e-04 | 2.8e-04 | 1.9e-05 |
| `m_mtp` (NextN layer + key, YaRN, sigmoid gating) | 2.8e-06 | 2.2e-06 | 1.5e-04 | 1.6e-04 | 2.8e-05 |
| `m_comb` (comb logits +-40, clamp active, gates normal) | 3.3e-05 | 4.5e-06 | 1.2e-04 | 2.2e-04 | 8.8e-05 |
| `m_comb2` (comb logits +-12) | 8.5e-06 | 2.6e-06 | 3.4e-04 | 4.4e-04 | 5.6e-05 |
| `m_mag` (`magnitude` 1.5) | 2.0e-06 | 1.3e-06 | not run | not run | 6.3e-05 |
| `m_clamp` (all gates saturated, scale 30) | 1.0e-05 | 1.7e-05 | 3.1e-02 | 1.2e-02 | 4.6e-03 |

* The `m_clamp` model is pathological (every pre / post gate is 0 or 1): even on the CPU the non-flash path moves it by
  4.6e-3, ik's two paths by 1.7e-5. The GPU gap of 3% in chunk 1 (0.1 to 0.5% in the others) is that sensitivity, not
  a kernel bug as far as I can tell: with only the comb logits saturated (`m_comb`) the GPU gap is 1.2e-4. It was not
  chased further.
* Control for the usual GPU gap: the ricursive random model (perplexity ~800) gives 1e-5 between CPU and the A4000. The
  MLA fixtures give 1e-4 to 4e-4 (K/V latent in F16 in the cache, flash attention in F16 on the GPU).
* Mutations of the graph (throwaway builds, one at a time), what the comparison with ik can see: comb not transposed
  before `hc_post`: `m_comb` 463.19 against 465.72 (5.4e-3), `m_comb2` 623.69 against 624.55 (1.4e-3), `m_base`
  512.45 against 511.68 (1.5e-3); `hyper_connection.magnitude` ignored (post gate always 2): `m_mag` 412.76 against
  419.21 (1.5e-2); no clamp: NaN on the clamp-sensitive model. Fixtures with a near-uniform comb matrix (`m_base`)
  barely see the transposition, so the comb-saturated ones are the ones that count. What it cannot see: eps 1e-6
  against 0 (below the noise), and anything ik also does.

**A4000 (CUDA, sm_86, `CUDA_VISIBLE_DEVICES=0`; the AMD card was never touched).** `test-llama-archs -a xing4_0`:
CUDA0 against CPU NMSE 1.67e-08, roundtrip OK, mixed batch OK (control `-a llama`: 8.5e-08). `llama-perplexity -ngl 99`
on `x1`, `m_base`, `m_mtp`, `m_clamp`, `m_comb`, `m_comb2` (table above, `x1`: 9.6e-4 with flash attention, 1.4e-3
without); 17 GPU processes in total, each a few seconds. The binaries were the CPU build of this branch (`libllama`,
the tools) run against `libggml*.so` and `libggml-cuda.so` of the main checkout's CUDA build (`build-cuda-int`, built
before `cef9e272b`); `ggml/` of this branch is byte-identical to that checkout and `cef9e272b` is the only ggml change
after that build (the MMQ requant default for Q3_K, IQ2_K, IQ3_K, no use here). A CUDA build of this branch was
started and stopped (the nvcc farm needed more than an hour on the loaded machine), so a full `build-cuda` run of
`test-llama-archs -a xing4_0` is still open. Kernel log: no Xid, hang or reset. At 00:57:08, as a CUDA process
started, the driver logged `NVRM ... Out of memory [NV_ERR_NO_MEMORY] ... pRmApi->Alloc ... isSystemMemory`
(a failed host-memory allocation with the machine at load 60+, the same lines `IK-GPU-GATE-A4000.md` saw and
classed as a retried allocation); no command failed, and I made no further GPU run after it.

`llama-perplexity` of this branch lost the last log lines (chunk 6 and `Final estimate`) with exit code 0 in 4 of the
45 CPU runs of ours (1 of 40 when repeated on `m_clamp`, 0 of 40 on the ricursive fixture, 0 of 3 on the run that had
failed); no error text, machine at load 60+. It looks like the log writer thread not flushing at exit, but that was not
traced. Those runs were repeated and the tables use complete logs only.


## Not verified

* **Quality and correctness against the real model.** Nothing here says a real Xing4.0 file produces sensible text.
  The reference was ik_llama.cpp's own graph: a mistake shared with ik (a wrong constant in the mHC block, say) is not
  seen. The two values most likely to matter on real weights are ik's: eps 0 in the hc block (the GGUF key
  `hyper_connection.epsilon`, default 1e-6, is read and ignored, as in ik) and the +-30 clamp of the comb logits.
* Tokenizer, chat template and the HF converter (not ported).
* Anything that needs real activations: massive-activation tokens, long context, the dense FFN and expert sizes of
  the 29B-A4B model (the fixture has `n_embd` 128 and 8 experts), `hc_fn` stored as F16 or BF16 (the fixture is F32),
  the sinkhorn iteration count of the real file (default 20 here, 2 to 8 in the fixtures).
* YaRN / rope scaling with the values of the real file (only a synthetic factor 4 was run).
* Quantized files beyond "loads and runs" (see above), KV cache types other than F16 (TurboQuant KV on this arch),
  several sequences, context shift, speculative decoding (no MTP graph).
* Backends other than CPU and the CUDA card below: Vulkan, Metal, SYCL and HIP were not run. The dsv4 hc ops exist
  in them, and the context probe switches to the unfused graph where a backend lacks one, but nothing ran.
* `hyper_connection.count` other than 4 (load error), tensor split / multi-GPU, partial offload with the experts on
  the CPU.

## Run-book for a real checkpoint

1. **File.** A GGUF made by ik_llama.cpp (or any converter that writes ik's keys and tensor names). Check with
   `gguf-py/gguf/scripts/gguf_dump.py`: arch `xing4_0`, `attention.key_length_mla`, `value_length_mla`,
   `q_lora_rank`, `kv_lora_rank`, `rope.dimension_count`, `expert_*`, `leading_dense_block_count`,
   `hyper_connection.{count,sinkhorn_iterations,magnitude}`; `blk.N.hc_{attn,ffn}_{fn,base,scale}.weight` with
   `base` and `scale` in F32 (load error otherwise). A trailing layer without `hc_attn_fn` is the NextN layer; it is
   skipped (the log prints `model has unused tensor ...`, that is expected).
2. **Smoke test, CPU:** `llama-cli -m x.gguf -ngl 0 -c 512 -n 32 --temp 0 -p "..."`. NaN logits or an all-same
   token point at the hc block (eps, clamp) or the metadata.
3. **Against ik on the same file**, CPU, F16 or BF16 weights, same text: `llama-perplexity -f wiki.test.raw -c 512
   --chunks 20 -t 16 -ngl 0` on both builds. Expect agreement to about 1e-4 per chunk and a sane perplexity. A
   different perplexity with the same agreement between the two engines means ik's graph is the problem, not the port.
4. **Against the HF reference:** logits of a few prompts from `transformers` (`trust_remote_code`) against
   `llama-perplexity --kl-divergence`; top-1 agreement and KLD in the noise of the weight type.
5. **GPU:** `CUDA_VISIBLE_DEVICES=0` (A4000 only), `-ngl 99`, same text; compare with step 3 on the CPU. Then
   `test-llama-archs -a xing4_0` on the CUDA build.
6. **If something is off**, the knobs are at the top of `src/models/xing4.cpp` (`XING4_HC_EPS`, `XING4_HC_CLAMP`);
   `build_hc_pre` / `build_hc_post` honour `cparams.fused_dsv4_hc_{pre,comb,post}`, so the unfused graph can be
   compared by forcing them off in `llama-context.cpp` (there is no command line switch). A fixture for each case is
   in `scripts/ik-compat/gen-xing4-gguf.py`.
7. **Quantize:** `llama-quantize` keeps `hc_*_fn` unquantized and the MLA latents at the source type for Q6_K / Q8_0;
   check Q4_K_M / Q5_K_M perplexity before trusting the MLA tensors' default types.
8. **Then** port the converter (see "Left out") and the MTP head.

## Commands

```sh
cmake -S . -B build-cpu -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DLLAMA_CURL=OFF
cmake --build build-cpu -j 8 --target test-llama-archs llama-perplexity llama-quantize
build-cpu/bin/test-llama-archs -a xing4_0
# fixtures: needs numpy, tqdm, pyyaml
STDEV=0.05 python3 scripts/ik-compat/gen-xing4-gguf.py gguf-py x1.gguf 1                       # base, gating key missing
HCSCALE=30 HCBASE=15 FNSTD=0.15 python3 scripts/ik-compat/gen-xing4-gguf.py gguf-py clamp.gguf 10   # clamp matters
MTP=1 NEXTN_KEY=1 python3 scripts/ik-compat/gen-xing4-gguf.py gguf-py mtp.gguf 6              # NextN layer
build-cpu/bin/llama-perplexity -m x1.gguf -f text.txt -c 64 --chunks 6 -t 4 -ngl 0 -b 64 -fa on
ik-main-ref/build-cpu/bin/llama-perplexity -m x1.gguf -f text.txt -c 64 --chunks 6 -t 4 -ngl 0 -b 64 -fa 0
```
