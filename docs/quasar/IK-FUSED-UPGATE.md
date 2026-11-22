# Fused up/gate/GLU for the ik_llama.cpp quant types (`GGML_CUDA_IQK_FUSION`)

Covers Q6_0, IQ2_K..IQ6_K, IQ4_KS, IQ2_KS, IQ4_KSS, IQ5_KS, IQ3_KS and IQ2_KL (the 12 iqk types). Triage item B6 in
`docs/quasar/IK-TRIAGE.md`. Branch `feat/ik-fused-upgate`. The idea and the mat-vec design come from ik_llama.cpp's
fused up/gate op (`-fmoe`, PR 229; `ggml_cuda_up_gate_unary`, MIT, Iwan Kawrakow); the MMQ part extends the fork's own
fused gate/up MMQ (upstream #29948).

**Status: gated on the A4000 (sm_86), see `IK-GPU-GATE-A4000.md` G1a/G4: 84/84 fused cases, KLD bit-identical,
pp512 +4.5..+12.5%; `GGML_CUDA_IQK_MMQ_FUSION` is on by default since that gate.** (This line said "compile-verified
only, gate PENDING" until 2026-11-22; the run-book below is what the gate ran.)

## Why the iqk types were rejected (root cause)

Deliberate exclusions plus missing loader plumbing, not a missing template instantiation. Baseline `5a700694a`:

| where | what |
|---|---|
| `ggml-cuda.cu:2699` (`ggml_cuda_should_fuse_mul_mat`) | explicit `ggml_cuda_is_iqk_type()` reject; added by `dca71bca5` ("kept out of every fused mat-vec / MMQ / MoE fusion path"), because the iqk types had no fused mat-vec and no MMQ at that point |
| `ggml-cuda.cu:3050` (`ggml_cuda_should_fuse_mul_mat_q`) | same reject, kept when `32643394c` added the iqk MMQ kernels |
| `mmq.cuh:484` (`ggml_cuda_mmq_fusion_supported`) | whitelist of Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS only; `ggml_cuda_mmq_get_util_funcs` static_asserts "no fused loader for this type" |
| `iqk/iqk-mmq.cuh:21, 92, ...` | the 12 iqk tile loaders do `GGML_UNUSED(x_gate)` and address rows as `x + i*stride`, so they could not read the interleaved up/gate rows |
| `mmq.cuh:2040` (`mul_mat_q_switch_fusion`) | already instantiates the `has_fusion = true` kernels for every whitelisted type from the existing `mmq-instance-*.cu`, so enabling a type needs no new instantiation file |

## What changed

1. MMQ (NVIDIA Turing+, the only place the iqk MMQ kernels are compiled): the 12 loaders take `has_fusion` and read
   up/gate rows through `ggml_cuda_mmq_x_row_bytes` (byte-stride twin of `ggml_cuda_mmq_x_row`); the gate pointer is
   pre-offset like `x`; the MMA `util_funcs` pass `has_fusion` to loader and write-back; the type whitelist includes
   the iqk types on non-HIP/MUSA builds.
2. Mat-vec (every build that compiles `iqk/`, 1-8 columns, `MUL_MAT` and `MUL_MAT_ID`, per-expert pointer tables
   included): the iqk mat-vec kernel takes an optional gate weight and writes `glu(gate, up)` directly (ik's fused
   up/gate mat-vec). It is taken exactly where the unfused up and gate would both have used the iqk mat-vec.
3. `ggml_cuda_should_fuse_mul_mat` is split into a type-agnostic shape check (`..._any_type`) and a wrapper that still
   rejects the iqk types for the generic mat-vec / bias / scale fusions.
4. Knob `GGML_CUDA_IQK_FUSION=0` turns off only the iqk fused paths (A/B). `GGML_CUDA_IQK_MMQ_FUSION=0` turns off the fused
   MMQ kernels. They were opt-in until the A4000 gate (2026-11-09, `IK-GPU-GATE-A4000.md`: 84/84, KLD bit-identical, pp512
   +4.5..+12.5%) and are on by default now. The mat-vec fusion (verified on ROCm) is on as well. `GGML_CUDA_IQK_MMQ=0` also turns off the fused
   MMQ. `GGML_CUDA_DISABLE_FUSION=1` turns off every fusion.
5. The fused MMQ branch now bumps the `mul_mat_glu` fusion counter like the mat-vec branches do. Without it the
   `required_fusion()` guard in test-backend-ops reported "did not fire" for every MMQ-sized fused case, existing ones
   (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS) included.

Not covered (unchanged limits): MoE prefill (`MUL_MAT_ID` through MMQ) is still unfused for every type (`mmq.cu:266`
"TODO MoE support"); MoE only fuses on the mat-vec path (decode, or when MMQ is not chosen). No bias or scale fusion for
the iqk types. HIP and MUSA have no iqk MMQ kernels, so only the mat-vec fusion exists there. The fused MMQ kernel only
runs when `ggml_cuda_mmq_fusion_is_efficient` says the tiling is at least 90% efficient.

## What has and has not been verified

| check | result |
|---|---|
| nvcc 12.4 sm_86 compile of the whole `ggml-cuda` target at `1472628e8` (every TU that includes `mmq.cuh` / `iqk*.cuh`, `ggml-cuda.cu`, the rest of the target, and the link; no GPU, no driver) | OK, 0 errors, 0 warnings. `nm` on the objects: all 12 iqk types have `launch_mul_mat_q<type, J, false, prec, has_fusion = true, false>` for every J = 8..128, the same set as the IQ4_XS control, so the fused kernels are instantiated |
| HIP gfx1201 compile (`-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201`, targets `test-backend-ops llama-bench llama-perplexity`) | OK, 0 errors |
| fused iqk **mat-vec**, ROCm on the RX 9070 XT, test-backend-ops `MUL_MAT_VEC_FUSION`, 12 iqk types, run on `baa13daec` before GPU use was suspended | 72 of 84 cases pass: dense 1/3/8 columns, channels x samples, `MUL_MAT_ID` with and without broadcast, for all 12 types, fusion counter fired, output matches CPU. The other 12 are the MMQ-sized cases, which cannot fire on HIP (no iqk MMQ there), so the "did not fire" guard trips as expected. With `GGML_CUDA_DISABLE_FUSION=1` (guard skipped) 84/84 pass |
| same build, `MUL_MAT` / `MUL_MAT_ID` with the iqk types (unfused regression) | 209/209 and 140/140 |
| fused iqk **MMQ** kernels (all 12 types) | **never run**: they exist only on NVIDIA Turing+. Compile-only |
| speed, KLD (fused vs unfused) | **not measured** |

The sweep of the whole `MUL_MAT_VEC_FUSION` op on ROCm also showed ~590 "fusion did not fire" guard failures for non-iqk
types (f32, f16, q8_0, q4_K, ...), none of them numeric. None of the changes touch those types' fusion decisions (every
new branch is gated on `ggml_cuda_is_iqk_type`); confirm that on the A4000 by comparing the non-iqk pass count against the
base commit with the same command.

## Hazard on the RX 9070 XT (gfx1201): `llama-bench -p 512` hangs the GPU

Two GPU resets happened while measuring this change, both on `llama-bench -p 512 -n 128` of the IQ4_KS Qwen3-1.7B file
(`-ngl 99`, ROCm build, shared card):

- 2026-11-09 09:22, fusion enabled;
- 2026-11-09 16:28, `GGML_CUDA_IQK_FUSION=0` (the pre-change gate/up path).

`pp32`/`tg4` of the same file ran fine (1305 and 179 t/s). The kernel journal shows `ring gfx_0.0.0 timeout` blamed on
the compositor (`Hyprland`), then `Failed to evict queue`, `MODE1 reset`, `VRAM is lost due to GPU reset`; the bench
process is only collateral. Since the second hang had the new paths switched off and a 512-token prefill never takes the
fused kernel (it needs 1-8 columns), this is not caused by the fused up/gate. It was not root-caused (no further GPU runs
were allowed). Do not repeat that command on that card without a reason: a MODE1 reset loses the VRAM of every process
on the card, and the card is shared with the desktop and other agents' jobs.

## Run-book for the pending gate (A4000, sm_86)

Build `build-cuda` and pin the card. Check `nvidia-smi` first: if another job uses the card the timings are not usable.
Keep every run short.

```sh
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j 8 --target test-backend-ops llama-bench llama-perplexity llama-quantize
export CUDA_VISIBLE_DEVICES=0
# the fused MMQ kernels and the mat-vec fusion are both on by default (GGML_CUDA_IQK_MMQ_FUSION=0 turns the MMQ ones off)
export GGML_CUDA_IQK_MMQ_FUSION=1
T='type=(q6_0|iq[2-6]_k|iq[2-5]_ks|iq4_kss|iq2_kl),'
```

### 1. Correctness (test-backend-ops)

```sh
# fused cases: 12 types x 7 cases = 84, each must pass AND report that mul_mat_glu fired
./build-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT_VEC_FUSION -p "$T"

# numerics only (the fired-guard is skipped under the global kill switch); also 84/84
GGML_CUDA_DISABLE_FUSION=1 ./build-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT_VEC_FUSION -p "$T"

# unfused regression of the same types
./build-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT    -p "type_a=(q6_0|iq[2-6]_k|iq[2-5]_ks|iq4_kss|iq2_kl),"
./build-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID -p "type_a=(q6_0|iq[2-6]_k|iq[2-5]_ks|iq4_kss|iq2_kl),"

# no regression for the other types: record the pass count here and on the base commit, they must match
./build-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT_VEC_FUSION
```

Notes:

- `GGML_CUDA_IQK_FUSION=0` makes the iqk fused cases fail the fired-guard by design (nothing fuses); use
  `GGML_CUDA_DISABLE_FUSION=1` for a numerics-only run.
- The seventh case per type (`m=150, n=40960, k=256`) is the MMQ one. With the Ampere config (`mmq-config-ampere.cuh`:
  256 threads, `I = 128`; `ggml_cuda_mmq_pick_tiling` takes `J = 80` for 150 columns, i.e. 2 column tiles) the fused
  kernel writes `I/2 = 64` rows per tile: 2 x 640 = 1280 tiles. That is 98.8% tile efficiency on the A4000's 48 SMs
  (27 waves; 98.5% at 26 SMs, 97.6% at 82), above the 90% bar of `ggml_cuda_mmq_fusion_is_efficient`, so it must fire
  the fused MMQ kernel (checked for IQ4_KS; the other types share the geometry, see `32643394c`). If "did not fire"
  appears for exactly these 12 cases and nothing else, look at `ggml_cuda_should_use_mmq` for that type and
  `ggml_cuda_mmq_fusion_is_efficient` before suspecting the kernel.
- Tolerance is the test's `max_nmse_err` (5e-3). Report pass counts, not just OK.

### 2. Speed (pp512 and tg128, fused vs unfused)

Make the models from the BF16 file with the importance matrix (any iqk type works; two cover the per-32 and the per-16
scale loaders). Directory `$EVAL` holds `Qwen3-1.7B-BF16.gguf`, `imat.gguf` and `ref.kld`
(`/home/sierfeil/.claude-profiles/profile-4/home/models/eval`).

```sh
EVAL=/home/sierfeil/.claude-profiles/profile-4/home/models/eval
for Q in IQ4_KS IQ3_K; do
  ./build-cuda/bin/llama-quantize --imatrix $EVAL/imat.gguf $EVAL/Qwen3-1.7B-BF16.gguf /tmp/q17-$Q.gguf $Q 8
done

# A/B, interleaved so clock drift hits both sides; GGML_CUDA_IQK_FUSION touches only the iqk fused paths
for Q in IQ4_KS IQ3_K; do
  for rep in 1 2 3; do
    for F in 0 1; do
      echo "== $Q fusion=$F"
      GGML_CUDA_IQK_FUSION=$F ./build-cuda/bin/llama-bench -m /tmp/q17-$Q.gguf -ngl 99 -fa 1 -p 512 -n 128 -r 3
    done
  done
done

# small-batch prefill: 8 columns, the widest the fused mat-vec takes
for F in 0 1; do
  GGML_CUDA_IQK_FUSION=$F ./build-cuda/bin/llama-bench -m /tmp/q17-IQ4_KS.gguf -ngl 99 -fa 1 -p 128 -n 0 -b 8 -ub 8 -r 3
done
```

Which path each number exercises on sm_86: `tg128` is the fused mat-vec (1 column); the `-b 8 -ub 8` run is the fused
mat-vec at 8 columns; `pp512` is the fused MMQ kernel when the tiling is efficient for that model's FFN shape
(2048 x 6144), otherwise unchanged. A difference under ~2% is noise. For an MoE file quantised to an iqk type (decode is
`MUL_MAT_ID`, fused mat-vec) run the same loop with `-n 128`. Record the clocks (`nvidia-smi -q -d CLOCK`).

### 3. Quality (KLD, fused vs unfused)

`ref.kld` is the BF16 reference for `-c 512` on wiki.test; the brief was `--chunks 8`.

```sh
for Q in IQ4_KS IQ3_K; do
  for F in 0 1; do
    echo "== $Q fusion=$F  (default batch: fused MMQ path)"
    GGML_CUDA_IQK_FUSION=$F ./build-cuda/bin/llama-perplexity -m /tmp/q17-$Q.gguf -ngl 99 \
        --kl-divergence-base $EVAL/ref.kld --kl-divergence -c 512 --chunks 8
    echo "== $Q fusion=$F  (-b 8 -ub 8: fused mat-vec path)"
    GGML_CUDA_IQK_FUSION=$F ./build-cuda/bin/llama-perplexity -m /tmp/q17-$Q.gguf -ngl 99 \
        --kl-divergence-base $EVAL/ref.kld --kl-divergence -c 512 --chunks 8 -b 8 -ub 8
  done
done
```

Direct comparison of the fused run against the unfused one (a KLD near zero means the paths agree, independent of how
far the quant is from BF16):

```sh
W=wiki.test.raw   # wikitext-2-raw/wiki.test.raw from $EVAL
GGML_CUDA_IQK_FUSION=0 ./build-cuda/bin/llama-perplexity -m /tmp/q17-IQ4_KS.gguf -ngl 99 -f $EVAL/wikitext-2-raw/$W \
    -c 512 --chunks 8 --kl-divergence-base /tmp/unfused.kld
GGML_CUDA_IQK_FUSION=1 ./build-cuda/bin/llama-perplexity -m /tmp/q17-IQ4_KS.gguf -ngl 99 -f $EVAL/wikitext-2-raw/$W \
    -c 512 --chunks 8 --kl-divergence-base /tmp/unfused.kld --kl-divergence
```

Pass bar (design rule: KLD-gate every speedup): fused vs unfused mean KLD at the float noise level (order 1e-5 or below)
and identical top-token agreement to within 0.05%; the mean KLD vs BF16 for fusion 0 and 1 equal to 4 significant
digits. If the MMQ run differs but the `-b 8 -ub 8` run does not, the bug is in the fused tile loaders (mmq.cuh /
iqk-mmq.cuh), not in the mat-vec.

Delete `/tmp/q17-*.gguf` and the `.kld` files afterwards.
