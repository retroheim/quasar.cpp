# MMQ requant loaders (`GGML_CUDA_MMQ_REQUANT`)

Port of ik_llama.cpp PR #2574 (Iwan Kawrakow's tree, MIT). For Q3_K, IQ2_XS, IQ2_S, IQ2_K, IQ3_K, IQ4_K and IQ5_K
the CUDA MMQ tile loader turns each pair of 16-value blocks into one int8 block of 32, scaled by the larger of the
two block scales, and the tile goes through the q8_0 MMA vec_dot instead of the q8_0_16 one.

- Gate: on by default since the A4000 run (2026-11-09, `IK-GPU-GATE-A4000.md`); `GGML_CUDA_MMQ_REQUANT=0` turns it off. Only Q3_K, IQ2_K and IQ3_K
  take it (`min_J` 64, 48, 40; pp512 +3.9%, +8.5%, +7.2%; KLD change vs requant off on the A4000, Qwen3-1.7B imatrix quants,
  24 chunks: -0.05%, +0.28%, -0.51%). Excluded (`min_J` 0): IQ2_XS and IQ2_S (KLD against the `-ub 256` noise floor 2.93x and 2.75x,
  bar 2.5x) and IQ4_K / IQ5_K (KLD change vs requant off +1.33% in the gate run, +1.53% / +2.78% in the recheck, bar 1.5%; the
  speed gain was +4.9% / +2.0%, within noise for IQ5_K). The relative-KLD metric moves by about 1.5 points between runs at 24
  chunks, so the exclusions stay until a longer run (>= 100 chunks) says otherwise.
- Scope: NVIDIA int8 MMA (Turing and newer) only. HIP, MUSA, Volta and the dp4a path never take it.
- Applies to MUL_MAT and MUL_MAT_ID (same `mul_mat_q` kernel), only for tile widths `J >= min_J`:
  Q3_K 64, IQ2_K 48, IQ3_K 40 (ik's sm_86 thresholds, also IQ2_XS 24, IQ2_S 40, IQ4_K 32, IQ5_K 48 there, off here;
  `ggml_cuda_mmq_requant_min_J`). Smaller tiles keep the old loader.
- Error: the block with the larger scale is exact; the other is rounded with at most 0.52 LSB of the new int8
  block (exhaustive check over all value/scale pairs: IQ2_XS/IQ2_S 0.484, IQ2_K 0.500, IQ3_K 0.520,
  IQ4_K 0.520, IQ5_K 0.522). Q3_K is exact (value * -scale fits int8, block scale -d).
- ik's numbers (RTX A2000, sm_86, Llama-3.1-8B): `mul_mat_q` time -7% (Q3_K) to -21% (IQ4_K), KLD vs BF16
  +0.0% to +1.4%. TG unchanged.

Status: run on an RTX A4000 (sm_86) on 2026-11-09, see `IK-GPU-GATE-A4000.md` (MUL_MAT 386/386, MUL_MAT_ID 150/150 with it on and off).

## Run-book (the multi-GPU host, sm_86)

Build `build-cuda` with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release`, targets
`test-backend-ops llama-bench llama-perplexity`. Pin one card so the numbers are clean:

```sh
export CUDA_VISIBLE_DEVICES=0
T='type_a=(q3_K|iq2_xs|iq2_s|iq2_k|iq3_k|iq4_k|iq5_k)'
```

1. Correctness (both settings must pass; with `=1` the n >= 40 cases run the requant loaders):

```sh
for R in 0 1; do
  GGML_CUDA_MMQ_REQUANT=$R ./build-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT    -p "$T"
  GGML_CUDA_MMQ_REQUANT=$R ./build-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID -p "$T"
done
```

2. Kernel speed (4096 x 512 x 14336 per type):

```sh
for R in 0 1; do
  GGML_CUDA_MMQ_REQUANT=$R ./build-cuda/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT -p "$T,type_b=f32,m=4096,n=512,"
done
```

3. End to end, per model (`$M` = a Q3_K / IQ2_XS / IQ2_S / IQ*_K GGUF, ideally `--pure` quants):

```sh
for R in 0 1; do
  GGML_CUDA_MMQ_REQUANT=$R ./build-cuda/bin/llama-bench -m $M -ngl 99 -fa 1 -p 512,2048 -n 128 -ub 512,1024 -r 5
done
```

Expect pp gains, tg unchanged. A gain under ~2% is noise; record clocks (`nvidia-smi -q -d CLOCK`).

4. Quality: KLD of the requant run against the same model with requant off, and against BF16 if it fits.

```sh
W=wiki.test.raw
GGML_CUDA_MMQ_REQUANT=0 ./build-cuda/bin/llama-perplexity -m $M -ngl 99 -f $W -c 512 --chunks 100 -ub 512 \
    --kl-divergence-base base-off.kld
GGML_CUDA_MMQ_REQUANT=1 ./build-cuda/bin/llama-perplexity -m $M -ngl 99 -f $W -c 512 --chunks 100 -ub 512 \
    --kl-divergence-base base-off.kld --kl-divergence
# noise floor: the same model with requant off and a different ubatch
GGML_CUDA_MMQ_REQUANT=0 ./build-cuda/bin/llama-perplexity -m $M -ngl 99 -f $W -c 512 --chunks 100 -ub 256 \
    --kl-divergence-base base-off.kld --kl-divergence
```

Pass bar (quasar design rule: KLD-gate every speedup): requant-vs-off KLD within ~2.5x of the `-ub 256`
noise floor (ik saw 0.95x to 2.43x), and KLD vs BF16 not worse by more than ~1.5%. If a type fails, set its
`min_J` to 0 (never) in `ggml_cuda_mmq_requant_min_J` rather than dropping the whole gate. Flip the default to
on only after all seven types pass on the multi-GPU host.
