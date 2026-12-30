#!/usr/bin/env python3
"""Calibrate KV precision or CUDA prefill against --turbo-kv. Write a JSON report to stdout."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile


def layout(log):
    layers = {}
    for index, types in re.findall(r"layer (\d+) KV: (\S+)", log):
        if int(index) in layers:
            raise ValueError("multiple KV allocations for the same layer")
        layers[int(index)] = types
    sizes = re.findall(r"(?:KV|rotation) buffer size = +[\d.]+ MiB \((\d+) bytes\)", log)
    total = sum(map(int, sizes))
    if not layers or not total:
        raise ValueError("missing KV layout or byte counts, check llama-perplexity version")
    return layers, total


def scores(log):
    def read(pattern):
        match = re.search(pattern, log)
        if not match or not math.isfinite(float(match[1])):
            raise ValueError(f"missing or invalid metric for {pattern}")
        return float(match[1])

    agreement = read(r"Same top p: +(\S+)")
    ppl = read(r"Mean PPL\(Q\) +: +(\S+)")
    if not 0 <= agreement <= 100 or ppl <= 0:
        raise ValueError("invalid top-token agreement or perplexity")
    return {"kld": read(r"Mean +KLD: +(\S+)"), "agreement_pct": agreement, "ppl": ppl}


def qualifies(base, candidate, budget):
    return (candidate["bytes"] <= budget and candidate["kld"] < base["kld"]
            and candidate["agreement_pct"] > base["agreement_pct"] and candidate["ppl"] <= base["ppl"])


PRESET = ("turbo6", "turbo4")
BALANCED = ("turbo5", "turbo5")


def speed(args, pair, env):
    k, v = pair
    ctx = str(args.ctx)
    ngl = "-1" if args.gpu_layers == "all" else str(args.gpu_layers)
    cmd = [args.bench, "-m", args.model, "-dev", args.device, "-ngl", ngl, "-fa", "on",
           "-b", ctx, "-ub", ctx, "-p", ctx, "-n", "32", "-ctk", k, "-ctv", v, "-r", "4", "-o", "json"]
    result = subprocess.run(cmd, env=dict(os.environ, TURBO_LAYER_ADAPTIVE="0", TURBO_AUTO_ASYMMETRIC="0", **env),
                            capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise ValueError(f"llama-bench failed ({result.returncode})\n{result.stderr[-1500:]}")
    rows = json.loads(result.stdout)
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("expected prompt and decode results")
    times = {}
    identity = None
    for row in rows:
        if not isinstance(row, dict) or (row.get("devices"), row.get("n_batch"), row.get("n_ubatch"),
                                        row.get("flash_attn")) != (args.device, args.ctx, args.ctx, 1):
            raise ValueError("unexpected device, batch size or flash attention setting")
        if (row.get("type_k"), row.get("type_v")) != (k, v):
            raise ValueError("unexpected effective benchmark cache types")
        current = (row.get("gpu_info"), row.get("build_commit"))
        if not all(isinstance(value, str) and value for value in current) or (identity and current != identity):
            raise ValueError("missing or inconsistent GPU or build identity")
        identity = current
        samples = row.get("samples_ts")
        if not isinstance(samples, list) or len(samples) != 4 or not all(
                type(x) in (int, float) and 0 < x < math.inf for x in samples):
            raise ValueError("invalid benchmark samples")
        key = (row.get("n_prompt"), row.get("n_gen"))
        times[key] = statistics.median(samples)
    if times.keys() != {(args.ctx, 0), (0, 32)}:
        raise ValueError("unexpected benchmark workload")
    return {"pp": times[args.ctx, 0], "tg": times[0, 32], "gpu": identity[0], "build": identity[1]}


def tune(args, measure, train, valid, budget):
    # Keep the rounding experiment independent of the default-precision recommendation.
    modes = {
        "default": {},
        "prefill": {"GGML_CUDA_PREFILL_OPT": "1"},
        # Test activation reuse independently of the J128 and gated delta net schedules.
        "activation": {"GGML_CUDA_PREFILL_OPT": "0", "GGML_CUDA_FWHT_MMQ": "1", "GGML_CUDA_FWHT_MMQ_GLU": "1"},
    }
    if args.test_scale128:
        modes["scale128"] = dict(modes["prefill"], GGML_CUDA_MMQ_SCALE128="1")
    pairs = [PRESET, BALANCED]
    if args.kv_budget_pct > 35:
        pairs.extend([("turbo6", "turbo5"), ("turbo6", "turbo6"), ("q8_0", "q8_0")])
    trials = []
    for mode, env in modes.items():
        for pair in pairs:
            trial = measure(train, pair=pair, env=env)
            trials.append(dict(trial, mode=mode, pair=pair, env=env, runs=[]))
    base = trials[0]
    reference = measure(valid)
    if max(reference["bytes"], base["bytes"]) > budget:
        raise ValueError("Turbo6/Turbo4 exceeds the KV budget")

    for order in (trials, reversed(trials)):
        for trial in order:
            if trial["bytes"] <= budget:
                trial["runs"].append(speed(args, trial["pair"], trial["env"]))

    if len({(r["gpu"], r["build"]) for t in trials for r in t["runs"]}) != 1:
        raise ValueError("benchmark hardware or build changed between runs")

    def faithful(original, trial):
        return (trial["bytes"] <= budget and trial["kld"] <= original["kld"]
                and trial["agreement_pct"] >= original["agreement_pct"] and trial["ppl"] <= original["ppl"])

    def assess(experimental):
        candidates = []
        for trial in trials:
            if (trial["mode"] == "scale128") != experimental:
                continue
            if faithful(base, trial) and all(
                    run["pp"] >= ref["pp"] * 1.03 and run["tg"] >= ref["tg"] * .97
                    for run, ref in zip(trial["runs"], base["runs"])):
                candidates.append(trial)
        if not candidates:
            return None
        winner = min(candidates, key=lambda t: (t["kld"], -sum(r["pp"] for r in t["runs"])))
        checked = measure(valid, pair=winner["pair"], env=winner["env"])
        return dict(checked, env=winner["env"], passed=faithful(reference, checked))

    candidate = assess(False)
    accepted = bool(candidate and candidate["passed"])
    return {"trials": trials, "validation_baseline": reference, "validation_candidate": candidate,
            "scale128_candidate": assess(True) if args.test_scale128 else None, "accepted": accepted,
            "recommended_flags": (candidate if accepted else reference)["flags"],
            "recommended_env": candidate["env"] if accepted else {}}


def calibrate(args, work):
    ctx = str(args.ctx)
    cmd = [args.binary, "-m", args.model, "--fit", "off", "-fa", "on", "-lv", "5",
           "-c", ctx, "-b", ctx, "-ub", ctx, "--chunks", str(args.chunks), "--kv-layer-adaptive", "0",
           "-dev", args.device, "-ngl", str(args.gpu_layers)]

    def run(*options, env=None):
        result = subprocess.run([*cmd, *options], env=dict(os.environ, **(env or {})), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace")
        if result.returncode:
            raise ValueError(f"llama-perplexity failed ({result.returncode})\n{result.stdout[-1500:]}")
        return result.stdout

    def reference(text, name):
        path = work / name
        log = run("-ctk", "f16", "-ctv", "f16", "-f", text, "--save-all-logits", path)
        layers, size = layout(log)
        if set(layers.values()) != {"f16/f16"}:
            raise ValueError("expected F16 keys and values")
        # Compare the actual scored inputs, including when two files share a prefix.
        with path.open("rb") as f:
            magic, context, _, chunks = struct.unpack("=8siii", f.read(20))
            if (magic, context, chunks) != (b"_qkld02_", args.ctx, args.chunks):
                raise ValueError("incompatible reference or insufficient input for requested chunks")
            f.seek(56)
            tokens = {f.read(4 * context) for _ in range(chunks)}
        return path, layers.keys(), size, tokens

    train, layers, f16, tokens = reference(args.calibration, "train.bin")
    valid, other, size, held_out = reference(args.validation, "valid.bin")
    if layers != other or f16 != size or not tokens.isdisjoint(held_out):
        raise ValueError("need distinct calibration and validation samples with matching F16 layouts")
    budget = f16 * args.kv_budget_pct // 100

    def measure(ref, selected=(), *, pair=PRESET, env=None):
        options = ["--turbo-kv"] if pair == PRESET else ["-ctk", pair[0], "-ctv", pair[1], "--kv-auto-asym", "off"]
        if selected:
            options += ["--turbo-kv-q8-layers", ",".join(map(str, sorted(selected)))]
        log = run(*options, "--kl-divergence", "--kl-require-identity", "--kl-divergence-base", ref, env=env)
        actual, total = layout(log)
        default = "/".join(pair)
        if actual != {i: "q8_0/turbo4" if i in selected else default for i in layers}:
            raise ValueError("effective KV layout differs from requested profile")
        return dict(scores(log), bytes=total, flags=options)

    report = {"model": str(Path(args.model).resolve()), "device": args.device,
              "gpu_layers": args.gpu_layers, "ctx": args.ctx, "chunks": args.chunks,
              "f16_bytes": f16, "budget_bytes": budget}
    if args.bench:
        return dict(report, **tune(args, measure, train, valid, budget))

    baseline = measure(train)
    if baseline["bytes"] > budget:
        raise ValueError("Turbo6/Turbo4 exceeds the KV budget")
    balanced = measure(train, pair=BALANCED)

    trials = {}
    for i in layers:
        trial = measure(train, [i])
        trials[i] = trial["kld"]
        print(f"layer {i}: KLD {trial['kld']:.6f}", file=sys.stderr, flush=True)

    # Rank on calibration only. Measure combined allocations because layers share rotation buffers.
    ranked = sorted((i for i in trials if trials[i] < baseline["kld"]), key=trials.__getitem__)
    lo, hi = 0, len(ranked)
    hybrid = None
    while lo < hi:
        mid = (lo + hi + 1) // 2
        trial = measure(train, ranked[:mid])
        if trial["bytes"] <= budget:
            lo = mid
            hybrid = trial
        else:
            hi = mid - 1

    # Choose once on calibration data. Never try the runner-up on the held-out sample.
    winner = min((p for p in (baseline, balanced, hybrid) if p and p["bytes"] <= budget),
                 key=lambda p: p["kld"])
    base = measure(valid)
    candidate = None
    if winner is balanced:
        candidate = measure(valid, pair=BALANCED)
    elif winner is hybrid:
        candidate = measure(valid, ranked[:lo])
    accepted = bool(candidate and qualifies(base, candidate, budget))
    return {**report, "calibration_baseline": baseline, "layer_kld": trials,
            "calibration_balanced": balanced, "calibration_hybrid": hybrid,
            "validation_baseline": base, "validation_candidate": candidate, "accepted": accepted,
            "recommended_flags": candidate["flags"] if accepted else base["flags"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--binary", default="llama-perplexity")
    parser.add_argument("--device", default="CUDA0", help="CUDA device or none for CPU")
    parser.add_argument("-ngl", "--gpu-layers", type=int, help="GPU layers for partial offload (default: all)")
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--kv-budget-pct", type=int, default=35, help="max KV bytes as a percentage of F16 (35-100)")
    parser.add_argument("--bench", help="llama-bench path for CUDA prefill and uniform KV tuning instead of layer search")
    parser.add_argument("--test-scale128", action="store_true", help="also evaluate experimental activation rounding")
    args = parser.parse_args()
    if not 35 <= args.kv_budget_pct <= 100:
        parser.error("--kv-budget-pct must be between 35 and 100")
    if args.test_scale128 and not args.bench:
        parser.error("--test-scale128 requires --bench")
    if args.bench:
        if not re.fullmatch(r"CUDA[0-9]+", args.device) or args.gpu_layers == 0:
            parser.error("--bench requires CUDA offload")
        for knob in ("PREFILL_OPT", "MMQ_SCALE128", "FWHT_MMQ", "FWHT_MMQ_GLU", "GDN_L8P", "PTQ1_J128"):
            if "GGML_CUDA_" + knob in os.environ:
                parser.error(f"unset GGML_CUDA_{knob} for tuning")
    if args.gpu_layers is None:
        args.gpu_layers = 0 if args.device == "none" else "all"
    elif args.gpu_layers < 0 or (args.device == "none" and args.gpu_layers):
        parser.error("invalid GPU layer count for selected device")
    if args.ctx < 2 or args.chunks < 1:
        parser.error("need --ctx >= 2 and --chunks >= 1")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(calibrate(args, Path(tmp)), indent=2, allow_nan=False))
    except (OSError, ValueError, struct.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
