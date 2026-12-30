#!/usr/bin/env python3
"""Measure GPU memory, throughput and optional board energy for llama-bench prefill and decode."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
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


def pcie_path(bus_id, devices=Path("/sys/bus/pci/devices")):
    # NVIDIA prints an eight-digit domain. Linux uses at least four digits.
    match = re.fullmatch(r"([0-9a-f]+):([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", bus_id.lower())
    if not match:
        return []
    device = (devices / f"{int(match[1], 16):04x}:{match[2]}").resolve()
    links = []
    for node in (device, *device.parents):
        if node.name.count(":") != 2:
            break
        try:
            links.append({
                "bus_id": node.name,
                "width": int((node / "current_link_width").read_text()),
                "max_width": int((node / "max_link_width").read_text()),
                "speed": (node / "current_link_speed").read_text().strip(),
            })
        except (OSError, ValueError):
            continue
    return links


def process_memory(text, pid):
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        if len(row) == 2 and row[0].strip() == str(pid):
            return int(row[1])
    return None


def vram_gb_seconds(samples, start, end):
    # Process memory is zero at launch and exit. Integrate the samples between them.
    points = [(start, 0)]
    for timestamp, mib in samples:
        if timestamp >= end:
            break
        if timestamp <= points[-1][0] or mib < 0:
            raise ValueError("invalid process memory sample")
        points.append((timestamp, mib))
    if sum(mib > 0 for _, mib in points) < 2:
        raise ValueError("need at least two nonzero GPU memory samples, use a longer task set")
    points.append((end, 0))
    return sum((t1 - t0) * (a + b) / 2 for (t0, a), (t1, b) in zip(points, points[1:])) * 2**20 / 1e9


def measure_task(cmd, env, gpu):
    def sample(proc):
        samples = []
        while proc.poll() is None:
            rows = gpu_query(gpu, "--query-compute-apps=pid,used_gpu_memory")
            samples.append((time.monotonic(), process_memory(rows, proc.pid) or 0))
            time.sleep(0.1)
        return samples

    with board_counter(gpu) as counter, ThreadPoolExecutor(max_workers=1) as pool:
        initial = counter()
        start = time.monotonic()
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace") as proc:
            try:
                memory = pool.submit(sample, proc)
                log, _ = proc.communicate()
            except BaseException:
                proc.kill()
                raise
            end = time.monotonic()
            joules = (counter() - initial) / 1000
            if proc.returncode:
                raise ValueError(f"task failed ({proc.returncode})\n{log[-1500:]}")
            if joules <= 0:
                raise ValueError("GPU energy counter did not advance")
            return log, dict(seconds=end - start, joules=joules,
                             vram_gb_seconds=vram_gb_seconds(memory.result(), start, end))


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


@contextmanager
def board_counter(gpu):
    # Read the same physical GPU even when CUDA_VISIBLE_DEVICES renumbers it.
    import ctypes as ct
    try:
        lib = ct.CDLL("libnvidia-ml.so.1")
    except OSError as error:
        raise RuntimeError("--energy needs the NVIDIA management library (libnvidia-ml.so.1)") from error

    def check(code):
        if code:
            raise RuntimeError(f"NVML energy query failed (status {code})")

    check(lib.nvmlInit_v2())
    try:
        device = ct.c_void_p()
        check(lib.nvmlDeviceGetHandleByUUID(gpu.encode("ascii"), ct.byref(device)))

        def read_mj():
            value = ct.c_ulonglong()
            check(lib.nvmlDeviceGetTotalEnergyConsumption(device, ct.byref(value)))
            return value.value

        read_mj()
        yield read_mj
    finally:
        lib.nvmlShutdown()


def measure_energy(stream, log, read_mj, workload, repetitions):
    # --progress marks the first timed run. -oe jsonl flushes each result before context teardown.
    expected = {"prompt": (workload[0], 0), "generation": (0, workload[1])}
    result = {}
    active = None
    for line in stream:
        log.write(line)
        match = re.search(r"llama-bench: benchmark \d+/\d+: (prompt|generation) run (\d+)/(\d+)", line)
        if match:
            kind, index, count = match.groups()
            if active is None:
                active, start, runs = kind, read_mj(), 0
            runs += 1
            if active != kind or int(index) != runs or int(count) != repetitions or kind in result:
                raise ValueError("unexpected benchmark progress")
        elif active and line.startswith("{"):
            end = read_mj()
            row = json.loads(line)
            if (row["n_prompt"], row["n_gen"]) != expected[active] or runs != repetitions or len(row["samples_ts"]) != runs:
                raise ValueError("energy interval does not match benchmark")
            if end <= start:
                raise ValueError("GPU energy counter did not advance, use a longer workload")
            result[active] = (end - start) / (1000 * runs * sum(expected[active]))
            active = None
    if active or result.keys() != expected.keys():
        raise ValueError("incomplete GPU energy measurements")
    return {"prefill_joules_per_token": result["prompt"], "decode_joules_per_token": result["generation"],
            "prefill_tokens_per_joule": 1 / result["prompt"], "decode_tokens_per_joule": 1 / result["generation"]}


def run(args, workload, profile, gpu, bus_id):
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
    links = []
    samples = 0
    with tempfile.TemporaryFile(mode="w+t") as out, tempfile.TemporaryFile(mode="w+t") as err:
        with ExitStack() as stack:
            if args.energy:
                counter = stack.enter_context(board_counter(gpu))
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
                cmd.extend(["--progress", "-oe", "jsonl"])
            proc = stack.enter_context(subprocess.Popen(cmd, stdout=out, stderr=subprocess.PIPE if args.energy else err,
                                                        env=env, text=True, errors="replace"))
            if args.energy:
                energy = pool.submit(measure_energy, proc.stderr, err, counter, workload, args.repetitions)
            deadline = time.monotonic() + args.timeout
            try:
                while proc.poll() is None:
                    if args.energy and energy.done():
                        energy.result()
                    if time.monotonic() >= deadline:
                        raise RuntimeError("llama-bench timed out")
                    used = process_memory(gpu_query(gpu, "--query-compute-apps=pid,used_gpu_memory"), proc.pid)
                    if used is not None:
                        if used > peak:
                            peak = used
                            links = pcie_path(bus_id)
                        samples += 1
                    time.sleep(args.interval)
            finally:
                if proc.poll() is None:
                    proc.kill()
            if args.energy and proc.returncode:
                # Drain stderr first so a failed benchmark keeps its own diagnostics.
                energy.exception()
            metrics = energy.result() if args.energy and not proc.returncode else {}
            out.seek(0)
            err.seek(0)
            stderr = err.read()
            if proc.returncode:
                raise RuntimeError(f"llama-bench exited {proc.returncode}:\n" + "\n".join(stderr.splitlines()[-20:]))
            if peak <= 0:
                raise RuntimeError("no GPU memory samples for llama-bench")
            return {**summarize(out.read(), stderr, workload, profile), **metrics,
                    "peak_process_mib": peak, "gpu_samples": samples, "pcie_path_at_peak": links}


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
    parser.add_argument("--energy", action="store_true", help="measure board joules per token via NVML (Linux)")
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
    gpu, _, bus_id = gpu_query(args.gpu, "--query-gpu=uuid,pci.bus_id").strip().partition(",")
    if not gpu.startswith("GPU-") or "\n" in bus_id or not bus_id:
        parser.error("expected exactly one NVIDIA GPU")
    for depth in depths:
        for profile in args.profile:
            result = run(args, (args.prompt, args.generate, depth, args.batch), profile, gpu, bus_id.strip())
            print(json.dumps({
                "profile": profile[0], "key": profile[1], "value": profile[2], "ubatch": profile[3],
                "depth": depth, "prompt": args.prompt, "generate": args.generate,
                "batch": args.batch, "threads": args.threads, "repetitions": args.repetitions, **result,
            }), flush=True)


if __name__ == "__main__":
    main()
