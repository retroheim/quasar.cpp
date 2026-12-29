#!/usr/bin/env python3
"""Compare Turbo5 K/V and selective Q8 keys against --turbo-kv. Write a JSON report to stdout."""

import argparse
import json
import math
from pathlib import Path
import re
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

    return {"kld": read(r"Mean +KLD: +(\S+)"), "agreement_pct": read(r"Same top p: +(\S+)"),
            "ppl": read(r"Mean PPL\(Q\) +: +(\S+)")}


def qualifies(base, candidate, budget):
    return (candidate["bytes"] <= budget and candidate["kld"] < base["kld"]
            and candidate["agreement_pct"] > base["agreement_pct"] and candidate["ppl"] <= base["ppl"])


def calibrate(args, work):
    ctx = str(args.ctx)
    cmd = [args.binary, "-m", args.model, "--fit", "off", "-fa", "on", "-lv", "5",
           "-c", ctx, "-b", ctx, "-ub", ctx, "--chunks", str(args.chunks), "--kv-layer-adaptive", "0",
           "-dev", args.device, "-ngl", str(args.gpu_layers)]

    def run(*options):
        result = subprocess.run([*cmd, *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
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
    budget = f16 * 35 // 100

    def measure(ref, selected=(), *, balanced=False):
        options = ["-ctk", "turbo5", "-ctv", "turbo5", "--kv-auto-asym", "off"] if balanced else ["--turbo-kv"]
        if selected:
            options += ["--turbo-kv-q8-layers", ",".join(map(str, sorted(selected)))]
        log = run(*options, "--kl-divergence", "--kl-require-identity", "--kl-divergence-base", ref)
        actual, total = layout(log)
        default = "turbo5/turbo5" if balanced else "turbo6/turbo4"
        if actual != {i: "q8_0/turbo4" if i in selected else default for i in layers}:
            raise ValueError("effective KV layout differs from requested profile")
        return dict(scores(log), bytes=total, flags=options)

    baseline = measure(train)
    if baseline["bytes"] > budget:
        raise ValueError("Turbo6/Turbo4 exceeds the budget for 65% savings")
    balanced = measure(train, balanced=True)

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
        candidate = measure(valid, balanced=True)
    elif winner is hybrid:
        candidate = measure(valid, ranked[:lo])
    accepted = bool(candidate and qualifies(base, candidate, budget))
    return {"model": str(Path(args.model).resolve()), "device": args.device,
            "gpu_layers": args.gpu_layers, "ctx": args.ctx, "chunks": args.chunks,
            "f16_bytes": f16, "budget_bytes": budget, "calibration_baseline": baseline, "layer_kld": trials,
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
    args = parser.parse_args()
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
