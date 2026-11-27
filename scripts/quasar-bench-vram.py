#!/usr/bin/env python3
"""Measure per-process GPU memory alongside llama-bench prefill and decode."""

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def gpu_query(gpu, fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpu, fields, "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )


def process_memory(text, pid):
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        if len(row) == 2 and row[0].strip() == str(pid):
            return int(row[1])
    return None


def summarize(stdout, stderr, workload, profile):
    prompt, generation, depth, batch = workload
    _, key, value, ubatch = profile
    rows = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    by_shape = {(row["n_prompt"], row["n_gen"]): row for row in rows}
    if len(rows) != 2 or by_shape.keys() != {(prompt, 0), (0, generation)}:
        raise ValueError("expected one prompt row and one decode row")
    for row in rows:
        if (row["n_depth"], row["n_batch"], row["n_ubatch"], row["type_k"], row["type_v"]) != (depth, batch, ubatch, key, value):
            raise ValueError("llama-bench reported settings that differ from the requested profile")
        if "CUDA" not in row["backends"] or row["no_kv_offload"] or row["flash_attn"] != 1:
            raise ValueError("expected CUDA, GPU KV cache, and flash attention")
        if not row["samples_ts"] or any(not math.isfinite(x) or x <= 0 for x in row["samples_ts"]):
            raise ValueError("invalid throughput samples")
    layers = re.findall(r"\boffloaded (\d+)/(\d+) layers to GPU", stderr)
    if not layers or any(actual != total or int(total) == 0 for actual, total in layers):
        raise ValueError("expected all model layers to be offloaded")
    memory = {}
    for buffer in ("model", "KV", "compute"):
        sizes = re.findall(r"\bCUDA0\s+" + buffer + r" buffer size =\s*([0-9.]+) MiB", stderr)
        if not sizes:
            raise ValueError(f"missing CUDA0 {buffer} buffer size")
        memory[buffer.lower() + "_mib"] = max(map(float, sizes))
    return {
        **memory,
        "build_commit": rows[0]["build_commit"],
        "gpu": rows[0]["gpu_info"],
        "prefill_tokens_per_s": statistics.median(by_shape[prompt, 0]["samples_ts"]),
        "decode_tokens_per_s": statistics.median(by_shape[0, generation]["samples_ts"]),
    }


def run(args, workload, profile, gpu):
    prompt, generation, depth, batch = workload
    _, key, value, ubatch = profile
    cmd = [
        str(args.bench.resolve()), "-m", str(args.model), "-dev", "CUDA0", "-ngl", "99",
        "-fa", "on", "-ctk", key, "-ctv", value, "-b", str(batch), "-ub", str(ubatch),
        "-p", str(prompt), "-n", str(generation), "-d", str(depth), "-t", str(args.threads),
        "-r", str(args.repetitions), "-o", "jsonl", "-v",
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    peak = 0
    samples = 0
    with tempfile.TemporaryFile(mode="w+t") as out, tempfile.TemporaryFile(mode="w+t") as err:
        with subprocess.Popen(cmd, stdout=out, stderr=err, env=env) as proc:
            deadline = time.monotonic() + args.timeout
            try:
                while proc.poll() is None:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("llama-bench timed out")
                    used = process_memory(gpu_query(gpu, "--query-compute-apps=pid,used_gpu_memory"), proc.pid)
                    if used is not None:
                        peak = max(peak, used)
                        samples += 1
                    time.sleep(args.interval)
            finally:
                if proc.poll() is None:
                    proc.kill()
            out.seek(0)
            err.seek(0)
            stderr = err.read()
            if proc.returncode:
                raise RuntimeError(f"llama-bench exited {proc.returncode}:\n" + "\n".join(stderr.splitlines()[-20:]))
            if peak <= 0:
                raise RuntimeError("no GPU memory samples for llama-bench")
            return {**summarize(out.read(), stderr, workload, profile), "peak_process_mib": peak, "gpu_samples": samples}


def parse_profile(value):
    try:
        label, key, val, ubatch = value.split(":")
        ubatch = int(ubatch)
        if not all((label, key, val)) or ubatch < 1:
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected LABEL:K:V:UBATCH with a positive UBATCH") from error
    return label, key, val, ubatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--gpu", default="0", help="nvidia-smi device index or UUID")
    parser.add_argument("--depth", action="append", type=int, help="prefilled tokens, repeat for multiple depths")
    parser.add_argument("--profile", action="append", type=parse_profile, required=True, metavar="LABEL:K:V:UBATCH")
    parser.add_argument("--prompt", type=int, default=256)
    parser.add_argument("--generate", type=int, default=64)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--interval", type=float, default=0.1, help="seconds between peak VRAM samples")
    parser.add_argument("--timeout", type=float, default=600, help="seconds allowed per profile")
    args = parser.parse_args()
    depths = args.depth if args.depth is not None else [4096]
    if min(depths) < 0 or min(args.prompt, args.generate, args.batch, args.threads, args.repetitions) < 1:
        parser.error("depth must be nonnegative and token, batch, thread, and repetition counts must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (args.interval, args.timeout)):
        parser.error("interval and timeout must be finite and positive")
    if any(profile[3] > args.batch for profile in args.profile):
        parser.error("ubatch cannot exceed batch")
    gpu = gpu_query(args.gpu, "--query-gpu=uuid").strip()
    if not gpu.startswith("GPU-") or "\n" in gpu:
        parser.error("expected exactly one NVIDIA GPU")
    for depth in depths:
        for profile in args.profile:
            result = run(args, (args.prompt, args.generate, depth, args.batch), profile, gpu)
            print(json.dumps({
                "profile": profile[0], "key": profile[1], "value": profile[2], "ubatch": profile[3],
                "depth": depth, "prompt": args.prompt, "generate": args.generate,
                "batch": args.batch, "threads": args.threads, "repetitions": args.repetitions, **result,
            }), flush=True)


if __name__ == "__main__":
    main()
