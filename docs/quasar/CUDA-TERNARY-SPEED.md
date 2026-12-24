# Fast ternary models on one CUDA card

What the CUDA kernels and server options for PTQ1_0 models do, and how to turn them on. All numbers: Bonsai 2 27B
PTQ1_0 with its MTP head on an RTX A4000 (sm_86, 16 GB), `--turbo-kv`, flash attention. Other cards were not measured.

## Reading prompts

`GGML_CUDA_PREFILL_OPT=1` turns on the prefill kernels that give the same bits as the default ones. On sm_86 this now
includes the J=128 mat-mul kernel, which was compiled for sm_90+ only.

`GGML_CUDA_MMQ_SCALE128=1` gives activations one scale per 128 values instead of one per 32. A PTQ1_0 block is then
summed in integers and scaled once. This changes the rounding, so it is off by default.

| 4096 tokens, micro-batch 512 | first run | second run (hot card) |
|---|---:|---:|
| before | 687 t/s | 601 t/s |
| `GGML_CUDA_PREFILL_OPT=1` | 776 t/s | 719 t/s |
| and `GGML_CUDA_MMQ_SCALE128=1` | 914 t/s | 892 t/s |

Perplexity with SCALE128 against without, chunks of 512 tokens (difference +- standard error, mean KLD):

| Text | Chunks | Perplexity | KLD |
|---|---:|---:|---:|
| code 1 | 24 | +0.007% +- 0.049% | 0.00064 |
| code 2 | 60 | +0.018% +- 0.032% | 0.00063 |
| prose 1 | 24 | +0.127% +- 0.070% | 0.00109 |
| prose 2 | 60 | -0.010% +- 0.031% | 0.00066 |

## Writing

- Tensor core mat-vecs for 4 to 16 columns, so a pass over 8 tokens costs about 27 ms and one over 16 about 40 ms.
- Fused gated-delta-net, norm, rotation and gate kernels, and turbo attention for 5 to 16 tokens per pass.
- Rollback of the recurrent state by replay instead of snapshots. `LLAMA_GDN_REPLAY=0` turns it off.
- MTP drafts of varying length (`--spec-draft-p-stop`), limited per pass (`--spec-draft-max-batch`).
- Longer drafts copied from the context (`--spec-ngram-max-batch`), useful when code is repeated or edited.

Edits of existing code went from 159 and 127 t/s (two tasks, MTP only) to 332 and 308 t/s with copied drafts. Normal
answers need as many passes as before.

## Example

```sh
GGML_CUDA_PREFILL_OPT=1 GGML_CUDA_MMQ_SCALE128=1 LLAMA_MTP_PREFILL_LEAN=1 \
llama-server -m model-PTQ1_0-MTP.gguf -ngl 99 -fa on --turbo-kv -np 2 --kv-unified \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 7 --spec-draft-p-stop 0.45 \
  --spec-draft-sampling probabilistic --spec-draft-max-slots 2 --spec-draft-max-batch 8 \
  --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 3 --spec-ngram-mod-n-max 15 --spec-ngram-max-batch 16
```

With `-c 262144` this uses up to 15.8 of 16.4 GB. Keep `-ngl 99`: with `-ngl -1` the fit step may move layers to the CPU.

See [speculative.md](../speculative.md) for the draft options.
