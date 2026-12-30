#!/usr/bin/env python3
"""Calculate the Quasar Intelligence Efficiency Score (QIES) on matched, graded workloads. The baseline scores 100."""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys


METRIC_VERSION = "1.0"


def check_version(record):
    if record.get("metric", "QIES") != "QIES":
        raise ValueError("expected QIES measurements")
    if "metric_version" in record or "score" in record:
        if record.get("metric_version") != METRIC_VERSION:
            raise ValueError(f"expected QIES v{METRIC_VERSION}, rerun both profiles")


def compare(baseline, candidate):
    resources = ("joules", "usd", "vram_gb_seconds")
    identity = ("model", "hardware", "workload", "latency_metric")
    for run in (baseline, candidate):
        if not isinstance(run, dict):
            raise ValueError("expected a benchmark record")
        check_version(run)
        for key in ("name", *identity):
            if not isinstance(run.get(key), str) or not run[key].strip() or not run[key].isprintable():
                raise ValueError(f"missing {key}")
        if (type(run.get("tasks")) is not int or type(run.get("correct")) is not int
                or not 0 <= run["correct"] <= run["tasks"] or not run["tasks"]):
            raise ValueError("expected a positive task count and a valid correct count")
        for key in (*resources, "latency_ms"):
            if type(run.get(key)) not in (int, float) or not 0 < run[key] < math.inf:
                raise ValueError(f"expected positive finite {key}")
    for key in (*identity, "tasks", "metric_version"):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(f"mismatched {key}")
    if not baseline["correct"]:
        raise ValueError("cannot normalize against zero correct answers")

    quality = candidate["correct"] / baseline["correct"]
    ratios = {key: quality * (baseline[key] / candidate[key]) for key in resources}
    if quality and not all(0 < value < math.inf for value in ratios.values()):
        raise ValueError("invalid efficiency ratio")
    score = 100 * statistics.geometric_mean(ratios.values()) if quality else 0.0
    components = {key: 100 * value for key, value in ratios.items()}
    if not all(math.isfinite(value) for value in (score, *components.values())):
        raise ValueError("invalid efficiency score")
    checks = dict(accuracy=candidate["correct"] >= baseline["correct"],
                  latency=candidate["latency_ms"] <= baseline["latency_ms"],
                  efficiency=score >= 100 or math.isclose(score, 100, rel_tol=1e-12))
    return dict(metric="QIES", metric_version=METRIC_VERSION, baseline=baseline, candidate=candidate, score=score, components=components,
                checks=checks, passed=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"QIES v{METRIC_VERSION}")
    parser.add_argument("pair", type=Path, help="JSON object containing baseline and candidate measurements")
    parser.add_argument("--summary", action="store_true", help="print one line for quasar-gate.sh")
    args = parser.parse_args()
    try:
        pair = json.loads(args.pair.read_text(encoding="utf-8"))
        if not isinstance(pair, dict):
            raise ValueError("expected a JSON object")
        check_version(pair)
        result = compare(pair.get("baseline"), pair.get("candidate"))
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    if args.summary:
        base, trial = result["baseline"], result["candidate"]
        scores = result["components"]
        failed = [key for key, ok in result["checks"].items() if not ok]
        sys.stdout.write(
            f'{result["metric"]} v{result["metric_version"]} {result["score"]:.2f} vs 100 ({trial["name"]} vs {base["name"]}), '
            f'per joule {scores["joules"]:.2f}, per dollar {scores["usd"]:.2f}, per GB-second {scores["vram_gb_seconds"]:.2f}, '
            f'correct {trial["correct"]}/{trial["tasks"]} vs {base["correct"]}/{base["tasks"]}, '
            f'{trial["latency_metric"]} {trial["latency_ms"]:.2f} vs {base["latency_ms"]:.2f} ms'
            + (f' failed {", ".join(failed)}' if failed else "") + "\n")
    else:
        json.dump(result, sys.stdout, indent=2, allow_nan=False)
        sys.stdout.write("\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
