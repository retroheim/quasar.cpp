# Quasar Intelligence Efficiency Score (QIES v1.0)

QIES is Quasar's primary metric for comparing engines on a graded workload. It measures how much correct work the engine delivers for the resources it consumes. It cannot establish that a model has become more capable.

Use upstream llama.cpp at **100** for published engine comparisons. For a local tuning decision, name the current preset as the baseline. Always report the reference, model, workload, hardware, accuracy, latency, three component scores and verdict. Compare scores only within the same benchmark conditions.

## Versions and retests

Run `python3 scripts/quasar-efficiency.py --version` to check the scoring protocol. The metric version is independent of the engine build and model revision. The scorer writes `metric_version` into the report. Local calibration also records the evaluator's `binary_version`, model path, dataset digest, flags and hardware identifier. Keep the exact weights revision or digest with published results.

The first release uses equal weights and the accuracy and latency checks below. Bump the major version when the formula, measurement rules or pass criteria change. Use a minor version for compatible reporting additions. Keep historical scores under their original version. The gate rejects differently versioned reports and unversioned scores. A raw pair without scores can still be evaluated under the current rules if both runs followed them.

For each release, rerun the reference and candidate on the previously published models and workloads alongside new ones. Pin the weights, evaluation data, hardware and settings. List any skipped models and missing measurements. When the protocol changes, repeat both sides before comparing under the new version.

## Calculation and decision

Count correct tasks over a fixed suite. Include the resources spent on wrong answers, retries, errors and timeouts. Grade failures as incorrect. For each resource R, compute the ratio of candidate correct tasks per unit to baseline correct tasks per unit.

| Resource | Measurement over the entire run |
| --- | --- |
| Energy | Joules consumed over the same interval and device scope for both runs |
| Cost | USD charged for that interval, or elapsed seconds times a declared host rate divided by 3600 |
| VRAM time | Integral of process VRAM in decimal GB over seconds, summed across devices |

```text
ratio(R)  = (correct_candidate / correct_baseline) * (R_baseline / R_candidate)
component = 100 * ratio(R)
QIES      = 100 * geometric_mean(ratio(joules), ratio(usd), ratio(vram_gb_seconds))
```

The three components have equal weight. A QIES of 120 means 20% higher combined efficiency on this workload. It does not imply 20% more correct answers or 20% lower costs. Energy, time and price can be correlated. Use the same accounting method on both runs and count each charge once.

The gate requires **score >= 100, at least as many correct answers and no increase in latency**. Parity passes. Only a score above 100 with all checks passing is a gain. A zero-correct candidate scores zero. Missing measurements, a zero-correct baseline or nonpositive resource totals leave the comparison unscored. Existing quality, speed and energy checks still apply.

## Run a comparison

Pair the same model weights, hardware, tasks, answer key, sampler, context, concurrency, warmup and timing boundaries. Use a fixed workload identifier that captures the dataset version and settings. Record both builds and any flags under test. For serving, use p95 end-to-end request latency. For offline calibration, use elapsed time for the entire cold batch. Keep the latency definition fixed.

Save both runs as `pair.json`. This synthetic example holds accuracy constant and halves all three resource totals, giving 200.

```json
{
  "metric": "QIES",
  "metric_version": "1.0",
  "baseline": {
    "name": "llama.cpp example", "model": "model-v1", "hardware": "host-1",
    "workload": "suite-v1", "tasks": 100, "correct": 80,
    "joules": 2000, "usd": 0.02, "vram_gb_seconds": 800,
    "latency_metric": "p95", "latency_ms": 500
  },
  "candidate": {
    "name": "Quasar example", "model": "model-v1", "hardware": "host-1",
    "workload": "suite-v1", "tasks": 100, "correct": 80,
    "joules": 1000, "usd": 0.01, "vram_gb_seconds": 400,
    "latency_metric": "p95", "latency_ms": 300
  }
}
```

```sh
python3 scripts/quasar-efficiency.py pair.json
scripts/quasar-gate.sh --no-correctness --no-speed --efficiency pair.json
```

The JSON report identifies the metric with `"metric": "QIES"`. Read `score` for the numeric result and `passed` for the verdict. The scorer exits 0 on pass, 1 on regression or 2 on invalid inputs. The gate recomputes the score from the supplied measurements. Omit the two skip flags to run it alongside the normal suite. The scorer checks matching identifiers and task counts. The benchmark producer must verify task identity and measurement provenance. Alternate run order and repeat pairs before claiming a gain. Report variation and any failed checks.

## Capture a local pair

Use the [CUDA KV calibration command](../KV-cache-quantization.md#cuda-prefill-and-uniform-cache-tuning) with `--energy-gpu GPU-<uuid>`, `--usd-per-hour RATE` and `--winogrande questions.csv` or `--hellaswag choices.txt`. Use an idle NVIDIA board. The calibrator scores only candidates that reach the answer checks. Save stdout as `report.json` and extract one dataset at a time.

```sh
jq -e '.winogrande.efficiency' report.json > pair.json
python3 scripts/quasar-efficiency.py pair.json
```

The local comparison covers one whole perplexity process per profile, including load and shutdown. It measures board energy with NVML and samples the process's allocated MiB with `nvidia-smi` roughly every 100 ms plus query time. Integration uses trapezoids with zero allocation at launch and exit. At least two nonzero samples are required. Use long workloads because polling can miss short allocations. The calculated USD is an estimate at the supplied host rate. Local scores use the preset as reference and do not establish a lead over another engine.
