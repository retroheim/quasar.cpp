# Quasar optimization worklist

Lead graded comparisons with the [Quasar Intelligence Efficiency Score (QIES v1.0)](INTELLIGENCE-EFFICIENCY.md). Report missing inputs explicitly. Timing and token agreement remain useful diagnostics for unscored runs.

Use a fixed build pair, model, prompt, sampler and device for each comparison. Keep token IDs with timings. Report changed completions separately. Recheck defaults on a second model family before rollout.

## Next milestones

1. Close the release blockers. Rerun the Windows calibration and MTP tests. On an idle CUDA board, compare streamed and resident attention after cell removal and rollback. Cover F16 and Q8_0, one and multiple pages, and both full and restricted flash attention builds.
2. Publish a reproducible baseline. Run upstream llama.cpp, Quasar and Prism where the same weights and task grader work. Start with the two regression models below. Alternate engine order, retain failed answers, and report variation, host price, board energy and process VRAM time. Mark unsupported combinations explicitly.
3. Measure serving workloads. Use a graded code edit, a long-context retrieval task and a repeated-prefix conversation. Separate cold and warm runs. Measure time to first token and p95 request latency alongside the score.
4. Optimize the largest measured loss. For long contexts, trace page transfers, reloads and waits. For speculative decoding, measure time per accepted token including rejected work. Test one change at a time and replay the earlier models before changing defaults.

## CPU regression replay, 2026-12-30

Quasar build 15263 (`b3c9685e60`), four CPU threads, flash attention. Both replays matched the archived outputs. Neither has a QIES score. The runs lacked board energy, GPU memory samples and a host price. The live 27B model was excluded.

| Weights | SHA-256 | Replay |
|---|---|---|
| Qwen3 0.6B Q8_0 | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` | All 256 WinoGrande decisions matched. The preset scored 81/128 on the first split and 80/128 on the last. |
| Ternary Bonsai 2 9B PQ2_0, MTP Q8_0 | `c79fcdfaf6b7bf47089b50dadcfd11f9ce7d3e96adf3bbefde7912e5ef69e22b` | All 256 generated token IDs and eight draft logs matched across four modes and both prompt orders. |

Use the [WinoGrande splits](#answer-accuracy-vs-f16-agreement) with `--turbo-kv`. For the [MTP replay](#mtp-verification-rows-and-slot-reuse), use one slot, context 2048, batch and microbatch 16, greedy depth 3 and no prompt cache. Warm up with eight tokens on `Name two cities in Canada.` and generate 16 tokens for each prompt below. Interpret `\n` as a newline.

- `Question: Why do high-altitude hikers need to drink more water? Give three concrete reasons and an example.\nAnswer:`
- `Design a job queue that supports retry, cancellation, and strict per-customer ordering. Discuss failure recovery and walk through a worked example in detail.\nDesign:\n`

## Seven follow-up experiments

| # | Work | Implementation and evidence | Remaining check |
|---|---|---|---|
| 1 | Layer sensitivity | The KV tuner retains the best feasible measured single layer or prefix. A larger allocation can increase KL. | Repeat across architectures. The prefix search does not test every subset. |
| 2 | Confidence-based retries | Substituting F16 on close choices lost answers on both validation sets below. Kept offline. | Test calibrated margins on independent generation tasks before any runtime retry. |
| 3 | Task-aware calibration | Use `--winogrande` and `--hellaswag` separately or together. A decline on either check vetoes the recommendation. | Evaluate real downstream tasks. Four-choice code questions do not test generated programs. |
| 4 | Speculative decoding | [Opt-in timing](../speculative.md#adaptive-mtp-draft-mtp-adaptive) measures draft plus verification time. Fewer proposals did not reduce elapsed time on this host. | Keep off pending idle-host and CUDA measurements. |
| 5 | Adaptive KV residency | Growth can borrow spare transfer slots. Phase entry now uses the same 32-query cutoff as feedback to avoid an immediate layout reversal. | Trace continued prompts and verify output IDs on CUDA. All active pages are needed for dense attention. |
| 6 | Kernel autotuning | [Decode tuning](../KV-cache-quantization.md#decode-tuning) compares activation reuse and fusion with defaults in both orders. | Test on an idle CUDA board before deploying any recommendation. |
| 7 | Accuracy per joule | [Task energy checks](../KV-cache-quantization.md#optional-gpu-energy-objective) can veto a less efficient winner even if speed and answer counts pass. | Counter and decision tests use simulated energy. Collect physical measurements on an idle GPU. |

## Earlier measurements and outstanding checks

| # | Work | Current evidence | Next check before changing defaults |
|---|---|---|---|
| 1 | CPU regression | Both pinned runs below showed slower median completion on Qwen3.8 9B Q4_K_M, with large variation. | Repeat on an idle host with matching CPU-only builds. Profile prompt evaluation and decode separately. |
| 2 | Automatic kernel selection | The [CUDA tuner](../KV-cache-quantization.md#cuda-prefill-and-uniform-cache-tuning) already compares default, prefill and activation fusion settings. | Test its recommendations on held-out requests. Reuse settings only for the measured build, GPU, model, offload and workload. |
| 3 | Adaptive speculative decoding | Fixed server initialization and reset depth on slot reuse. The [adaptive mode](../speculative.md#adaptive-mtp-draft-mtp-adaptive) now defaults to 1-3 drafts. | Repeat the CPU depth sweep below on CUDA. Compare verified tokens/s, time to first token and board energy on identical outputs. |
| 4 | KV transfers | The [streaming cache](../kv-stream.md) now checks for spare slots during decode growth. See offline replay below. | Compare transferred bytes and waits just below and above the resident boundary for F16 and Q8_0. Verify token equality after growth and prompt reuse. |
| 5 | Numerical divergence | CPU replay found close top-two scores at both CUDA splits. F16 KV changed the edit decision. | Replay the same prefixes on CUDA with and without MTP. Compare target logits and top-two margins to CPU before changing precision. |
| 6 | GPU allocation | Tuned MTP left 186 MiB less free than the branch default in both runs. | Measure peak per-process VRAM. Toggle the GPU embedding copy alone and check buffer reuse across context growth. |
| 7 | Energy-aware calibration | The tuner now supports an [optional energy objective](../KV-cache-quantization.md#optional-gpu-energy-objective) using the VRAM benchmark counter. | Compare energy and speed recommendations on an idle GPU. Confirm savings using complete requests, including prompt evaluation and decode. |

## Saved A4000 request measurements

Main 10d2e5a670 vs branch 766dc5d80a before the growth change. Bonsai 2 9B PQ2_0, Q8_0 KV, greedy, depth-3 MTP, six warm requests per task and profile. The tuned profile changes several MTP and prefill settings together. All 24 default/tuned pairs have identical generated IDs. Acceptance is total accepted drafts divided by total drafts. Latency and GPU board joules are arithmetic means per request.

| Task | Draft acceptance, default / tuned | Wall ms, default / tuned | Board J, default / tuned | First differing output token, main vs default (1-based) |
|---|---:|---:|---:|---|
| Short | 32.6% / 39.5% | 646.7 / 605.9 | 80.5 / 76.5 | None |
| Summary | 75.4% / 75.4% | 1209.8 / 1139.0 | 160.9 / 153.2 | None |
| Edit | 81.8% / 81.8% | 1090.0 / 1059.6 | 141.3 / 142.7 | 112 |
| Queue design | 41.2% / 48.4% | 930.2 / 942.6 | 128.1 / 128.5 | 1 |

On queue design, main picked ID 12 and the branch picked 19846 in every CUDA pair. Both CPU builds picked 12 with speculation off. Backend, batch size and speculation differ between CPU and CUDA, so the cause remains open. The CPU controls below use the same prompt and batch sizes as the saved runs.

## CPU check before the growth change

Qwen3.8 9B Q4_K_M, Q8_0 KV, speculation off, four threads pinned to cores 11-14, context 512, batch 128. Each process ran a warmup and two rounds of the short and queue design prompts with 16 forced greedy tokens. All 256 output IDs matched across the 16 pairs. Positive values mean more time. Each column is the median of paired percentage changes.

| Run order (A main, B branch) | Wall | Process CPU | Prompt | Decode |
|---|---:|---:|---:|---:|
| ABBA | +26.1% | +24.0% | +30.8% | +22.1% |
| BAAB | +4.7% | +4.6% | +16.7% | +4.1% |

The host was busy. One BAAB pair took 37.6 s on the branch and 4.8 s on main. Main had a CUDA-enabled build with offload disabled and the branch had a CPU-only build. The timings warrant follow-up before attributing the difference to code.

## KV growth replay

The saved 34 MiB Q8_0 trace crossed from 1,024 to 1,280 padded tokens twice during generation. The earlier policy kept 15 transfer slots and four resident pages per layer. The new policy lends eight slots for one more page in each of eight layers. Seven slots remain, enough to stage a five-page layer. At 1,536 tokens the full 15 slots return. A new prompt resets the high-water mark.

Replaying the recorded page counts through the host policy changed 16 of 114 Q8_0 decisions, all at 1,280 tokens. All 114 F16 decisions in the 44 MiB trace stayed the same. Resizing invalidates existing resident copies. Measure the reload cost, transferred bytes and generated IDs on CUDA before claiming a gain.

## Adaptive MTP checks on CPU

The server accepted `draft-mtp-adaptive` but skipped creating its draft context. The controller also defaulted to a floor and ceiling of three. The server now initializes either MTP mode from the target model. Fixed MTP retains its previous defaults.

With the server initialization and floor fixed, three identical uncached requests to one slot carried the previous request's depth forward. Resetting at prompt start changed the attempted drafts from 7, 10, 10 to 7, 7, 7. Each request accepted six drafts and all 36 greedy output IDs matched. This measures draft counts only.

Bonsai 2 9B PQ2_0, Q8_0 KV, four CPU threads, one slot, context 2,048, batch and microbatch 512. The short and queue design prompts each ran twice with 16 forced greedy tokens per request. All four speculative profiles matched all 64 control IDs per profile.

| Draft mode | Proposed | Accepted | Total request wall time (s) |
|---|---:|---:|---:|
| Off | 0 | 0 | 12.06 |
| Fixed 1 | 38 | 22 | 12.17 |
| Fixed 2 | 62 | 28 | 11.10 |
| Fixed 3 | 88 | 28 | 16.65 |
| Adaptive 1-3 | 44 | 24 | 17.61 |

The fixed-depth and control runs bracketed the server initialization fix. The adaptive runs followed the slot reset fix under different host load. Use these times for triage only. Fixed depth three spent 26 more proposals than depth two for the same accepted count.

## First differing tokens on CPU

Replayed the CUDA prompts on CPU with the same context, batch sizes and greedy decoding. Margins are the differences between the two largest pre-sampling log probabilities in natural log units.

| Decision | Q8_0 KV winner / margin | F16 KV winner / margin |
|---|---|---|
| Queue design, first output | `-` / 0.0454 | `-` / 0.0442 |
| Edit, output 112 | `1` / 0.0419 | `2` / 0.0332 |

For queue design, Q8_0 gave identical top-two scores on main with fixed MTP and on the branch with and without fixed MTP. The runner-up was `Design`. For the edit, both CPU builds gave identical Q8_0 top-two scores after appending the common 111 output IDs directly to the 726-token prompt. This single 837-token input without speculation uses a different schedule from incremental decoding.

Renaming `price_5` to `cost_5` should preserve the multiplier 17.5. The saved CUDA branch chose 17.5 then produced malformed syntax. Main chose 20.5. Agreement with F16 on one digit does not establish task correctness.

## Answer accuracy vs F16 agreement

The [optional WinoGrande check](../KV-cache-quantization.md#optional-winogrande-answer-check) scores the validation winner against the preset. It vetoes a net loss of correct answers on that sample. The final evaluation must use other questions.

CPU replay with Qwen3 0.6B Q8_0 weights, flash attention, four parallel sequences, 128 context tokens per sequence and batch and microbatch 512. The check used the first 128 nonempty rows of winogrande-debiased-eval.csv. The independent comparison used the last 128. The source file SHA-256 is `6726173ef65ffdc4abb0d28b755375d288ffb3eb41633bd833288c411c8ebf7c`. Each table entry is a count out of 128.

| KV profile | Correct, first | Correct, last | Same answer as F16, first | Same answer as F16, last |
|---|---:|---:|---:|---:|
| Turbo6/Turbo4 preset | 81 | 80 | 105 | 105 |
| Turbo5/Turbo5 | 73 | 68 | 99 | 91 |
| Preset with selected Q8_0 keys | 78 | 70 | 112 | 113 |
| Q8_0/Q8_0 | 82 | 75 | 122 | 122 |
| F16/F16 | 78 | 75 | 128 | 128 |

Q8_0 agreed with F16 more often than the preset in both samples. Its one extra correct answer in the first sample became five fewer in the second. F16 is a numerical reference. The answer key determines correctness. These small slices of one task cannot establish a general improvement in reasoning.

The CPU calibrator used two 512-token WikiText chunks per split and a 35% KV budget. It upgraded keys in layers 0-8 and 19 to Q8_0. Validation KL divergence fell from 0.086397 to 0.019200, top-token agreement rose from 89.804% to 95.686% and perplexity fell from 6.938579 to 6.470372. This profile used 34.93% of F16 KV bytes.

The answer check vetoed that profile after 13 gains and 16 losses. Replaying the rejected settings on the separate last 128 questions produced six gains and 16 losses (two-sided exact McNemar p = 0.0525). The preset was the better choice on these samples. The size and direction of the effect on other workloads remain open.

## Follow-up CPU checks

### Confidence and answer order

Using the same Qwen3 0.6B setup as above, rows 501-756 of the nonempty CSV rows provided 256 new questions. The preset scored 147 and F16 scored 146. The preset won 26 disagreements and lost 25. Reversing the choices and remapping labels changed zero decisions in either configuration. Reversed choices are repeated measurements of the same questions.

For a confidence experiment, use the absolute difference between the two printed mean log probabilities. Choose the smallest threshold maximizing correct answers on the first 128 questions, including a no-retry option. At a threshold of about 0.037389, replace the preset's answer with F16 when the gap is at or below the threshold. The two complete runs make this an offline comparison. No runtime latency saving is implied.

| Questions | F16 substitutions | Preset correct | With retries |
|---|---:|---:|---:|
| First 128, threshold selection | 10 | 81 | 83 |
| Last 128 | 7 | 80 | 78 |
| Middle 256 | 22 | 147 | 145 |
| Middle 256, choices reversed | 22 | 147 | 144 |

### Single-slot MTP timing

Bonsai 2 9B PQ2_0, Q8_0 KV, four CPU threads, 48 forced greedy tokens per request. Tested the short and queue design prompts twice per mode in opposite orders. Both modes matched all 192 output IDs against the control. The host was busy. Treat elapsed times as diagnostic only.

| Mode | Proposed | Accepted | Total wall seconds |
|---|---:|---:|---:|
| Adaptive | 160 | 92 | 29.46 |
| Adaptive with timing | 156 | 92 | 32.34 |

### Combined answer checks

A separate smoke run used one 512-token WikiText chunk per split, the same 35% budget and Q8_0 keys on layers 0-8 and 14. Top-token agreement rose from 91.765% to 96.078%. The candidate scored 80/128 vs 81/128 for the preset. Both scored 3/3 on the four-choice format check with one Python, one arithmetic and one logic example. The WinoGrande veto kept the preset.

The rejected candidate then scored 151/256 on the fresh middle slice vs 147/256 for the preset. It fixed 27 answers and broke 23 (two-sided exact McNemar p = 0.672). Agreement with F16 increased from 205 to 219 answers. The small accuracy change reversed direction between samples. A one-answer veto is a conservative deployment rule and can also discard a profile that does better on other questions.

### MTP verification rows and slot reuse

The target exports contiguous unmasked nextn rows. MTP now waits for that buffer once per batch, copies each sequence's rows together and uses them for deferred catch-up. Only the row preceding the batch needs a separate copy. With 4096 floats per row and four verification tokens, this removes 48 KiB of duplicate host copies and reduces calls to the synchronizing getter from five to one. These counts do not measure device transfers or elapsed time.

On a reused slot the first token of a fresh prompt inherited the previous request's last hidden state. The draft scores changed with prompt order even with prompt caching disabled. Clear the preceding row only when the sequence starts at position zero. Preserve it when a prompt continues across batches. The server regression compares the draft log for two identical requests and checks eager, deferred and chained draft IDs.

On Bonsai 2 9B PQ2_0 with Q8_0 KV, ran two uncached prompts in both orders with 16 generated tokens per prompt. Tested deferred, eager, chained and chained with lean prefill on four CPU threads. All four modes showed order-dependent draft traces before the reset. After the reset, both orders matched the pre-change fresh-server traces in every mode. All 256 generated IDs matched target-only decoding. Draft acceptance stayed at 14/44 per prompt pair. CUDA overlap and throughput remain unmeasured.

### Selective answer rechecks

Qwen3 0.6B Q8_0 on CPU, F16 KV, one slot, four threads, flash attention, prompt caching. Used the native completion endpoint with the prompt `Fill in the blank.\n{sentence}\nA. {first}\nB. {second}\nAnswer:` and a one-token A/B grammar. Score by the sign of log(P(A)/P(B)) from both post-sampling probabilities at temperature 1, with top-k, top-p and min-p filtering disabled.

Use the 32nd smallest absolute score on WinoGrande rows 0-127 (0.582084) as the retry threshold. For scores at or below that magnitude, swap the options and subtract the second score from the first before choosing. Run the same threshold on rows 1139-1266 across all builds. Labels are used only to grade the final choices.

| CPU build | First correct / 128 | Rechecked | Fixed | Lost | Final correct / 128 | Extra prompt tokens |
|---|---:|---:|---:|---:|---:|---:|
| Quasar local | 72 | 26 | 8 | 7 | 73 | 213 |
| Local llama.cpp | 72 | 26 | 8 | 7 | 73 | 213 |
| Prism 30256a29ac | 72 | 23 | 6 | 6 | 72 | 188 |

Quasar and the local llama.cpp build returned identical recorded scores and prompt counts. The upstream binary did not report a revision. Each run processed 3648 first-pass prompt tokens. Each retry also generated one answer token. Rechecking every question on Quasar scored 65/128, fixing 16 and breaking 23. Keep retries experimental. The selective result costs extra work and provides no reliable evidence of an accuracy gain.
