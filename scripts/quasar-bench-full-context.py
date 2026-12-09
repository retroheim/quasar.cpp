#!/usr/bin/env python3
"""Benchmark an occupied CUDA context with actual prompt and generation tokens."""

import argparse
import hashlib
import json
import os
import re
import runpy
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

gpu_helpers = runpy.run_path(str(Path(__file__).with_name("quasar-bench-vram.py")))
gpu_query = gpu_helpers["gpu_query"]
process_memory = gpu_helpers["process_memory"]


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def request(url, route, payload=None, timeout=1800):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url + route, body, {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def wait_ready(proc, url):
    deadline = time.monotonic() + 120
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            with request(url, "/health", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f"server failed to become ready, exit status {proc.poll()}")


def verify_timing(timing, ids, expected_prompt, expected_generation):
    if timing is None:
        raise ValueError("server did not return timing data")
    if timing["cache_n"] != 0 or timing["prompt_n"] != expected_prompt:
        raise ValueError(f"expected a fresh {expected_prompt}-token prefill, got {timing}")
    if timing["predicted_n"] != expected_generation or len(ids) != expected_generation:
        raise ValueError(f"expected {expected_generation} generated tokens, got {len(ids)} IDs and {timing}")


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def generated_tokens(ids, event):
    if event.get("prompt_progress") is not None:
        return ids
    tokens = event.get("tokens", [])
    if event.get("stop") and tokens:
        return tokens
    ids.extend(tokens)
    return ids


def stream_events(stream):
    for line in stream:
        if line.startswith(b"data: ") and line[6:].strip() != b"[DONE]":
            yield json.loads(line[6:])


def run(args, profile, gpu, server_log):
    label, key, value, ubatch = profile
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        str(args.server.resolve()), "-m", str(args.model), "-dev", "CUDA0", "-ngl", "99",
        "--fit", "off", "-fa", "on", "-ctk", key, "-ctv", value,
        "-np", "1", "-c", str(args.context), "-t", str(args.threads),
        "-b", str(args.batch), "-ub", str(ubatch),
        "--no-context-shift", "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(port),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    with server_log.open("xb") as log, subprocess.Popen(cmd, stdout=log, stderr=log, env=env) as proc:
        try:
            wait_ready(proc, url)
            if not re.search(rf"\bn_ctx_slot\s*=\s*{args.context}\b", server_log.read_text(errors="replace")):
                raise RuntimeError(f"server did not report a {args.context}-token slot")
            with request(url, "/tokenize", {"content": args.corpus.read_text(), "add_special": False}) as response:
                base = json.load(response)["tokens"]
            if not base:
                raise ValueError("corpus tokenized to an empty sequence")
            prompt_count = args.context - args.generate
            prompt = (base * ((prompt_count + len(base) - 1) // len(base)))[:prompt_count]
            emit(event="start", profile=label, context=args.context, prompt_count=len(prompt),
                 generation_count=args.generate, prompt_sha256=digest(prompt), server_log=str(server_log))

            memory = []
            memory_errors = []
            stop = threading.Event()

            def sample_memory():
                try:
                    while not stop.is_set():
                        used = process_memory(gpu_query(gpu, "--query-compute-apps=pid,used_gpu_memory"), proc.pid)
                        if used is not None:
                            memory.append(used)
                        stop.wait(2)
                except (ValueError, subprocess.SubprocessError) as error:
                    memory_errors.append(error)

            worker = threading.Thread(target=sample_memory, daemon=True)
            worker.start()
            ids = []
            timing = None
            first = None
            last_progress = 0
            start = time.monotonic()
            try:
                payload = {
                    "prompt": prompt, "n_predict": args.generate, "temperature": 0, "seed": 42,
                    "ignore_eos": True, "cache_prompt": False, "stream": not args.no_stream,
                    "return_tokens": True, "return_progress": not args.no_stream,
                }
                with request(url, "/completion", payload) as stream:
                    events = [json.load(stream)] if args.no_stream else stream_events(stream)
                    for obj in events:
                        progress = obj.get("prompt_progress")
                        if progress and progress["processed"] >= last_progress + 8192:
                            last_progress = progress["processed"]
                            emit(event="prefill", profile=label, processed=last_progress,
                                 total=progress["total"], seconds=round(time.monotonic() - start, 2))
                        if not args.no_stream and progress is None and obj.get("tokens") and first is None:
                            first = time.monotonic()
                        ids = generated_tokens(ids, obj)
                        if obj.get("timings"):
                            timing = obj["timings"]
            finally:
                stop.set()
                worker.join()
            verify_timing(timing, ids, prompt_count, args.generate)
            if not memory or memory_errors:
                raise RuntimeError(f"failed to sample process VRAM: {memory_errors}")
            emit(event="result", profile=label, peak_process_mib=max(memory), memory_samples=len(memory),
                 first_token_ms=None if first is None else 1000 * (first - start),
                 timings=timing, generated_sha256=digest(ids))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True, help="new directory for server logs")
    parser.add_argument("--profile", action="append", type=gpu_helpers["parse_profile"], required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--generate", type=int, default=64)
    parser.add_argument("--no-stream", action="store_true",
                        help="read exact token IDs from the final response; follow the server log for prefill progress")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.generate < args.context or min(args.batch, args.threads) < 1:
        parser.error("require 0 < generate < context and positive batch and thread counts")
    if any(ubatch > args.batch for _, _, _, ubatch in args.profile):
        parser.error("ubatch cannot exceed batch")
    gpu = gpu_query(args.gpu, "--query-gpu=uuid").strip()
    if not gpu.startswith("GPU-") or "\n" in gpu:
        parser.error("expected exactly one NVIDIA GPU")
    args.log_dir.mkdir()
    for i, profile in enumerate(args.profile):
        run(args, profile, gpu, args.log_dir / f"server-{i}.log")


if __name__ == "__main__":
    main()
