#!/usr/bin/env python3
"""Measure CPU or GPU serving with cold, repeated, and shared-prefix prompts."""

import argparse
import csv
import json
import statistics
import sys
import time
from urllib.request import Request, urlopen


def post(url, path, payload):
    request = Request(
        url.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def tokenize(url, content, add_special=False):
    return post(url, "/tokenize", {"content": content, "add_special": add_special})["tokens"]


def complete(url, prompt, predict, cache_prompt):
    started = time.perf_counter()
    result = post(url, "/completion", {
        "id_slot": 0,
        "prompt": prompt,
        "n_predict": predict,
        "temperature": 0.0,
        "ignore_eos": True,
        "return_tokens": True,
        "cache_prompt": cache_prompt,
    })
    wall_ms = (time.perf_counter() - started) * 1000
    timings = result["timings"]
    if (result["truncated"] or timings["cache_n"] + timings["prompt_n"] != len(prompt)
            or timings["predicted_n"] != predict or len(result["tokens"]) != predict):
        raise ValueError(f"unexpected completion lengths or truncation: {timings}")
    return result["tokens"], timings, wall_ms


def benchmark(url, prefix_tokens, predict, repetitions, ram_restore):
    phrase = "The farmer opened the gate and walked home. "
    prefix = tokenize(url, phrase * (prefix_tokens // 4 + 2), add_special=True)[:prefix_tokens]
    suffix = tokenize(url, " The dog followed him to")
    other = tokenize(url, " Bright stars covered the sky")
    overlap = next((i for i, (a, b) in enumerate(zip(suffix, other)) if a != b), None)
    if len(prefix) != prefix_tokens or overlap is None:
        raise ValueError("could not construct distinct prompt branches with this tokenizer")
    prompt = prefix + suffix[overlap:]
    scenarios = {
        "cold": (None, 0),
        "repeat": (prompt, len(prompt) - 1),
        "shared_prefix": (prefix + other[overlap:], len(prefix)),
    }
    if ram_restore:
        displacer = tokenize(url, " Lightning struck a distant mountain.")
        if not displacer or displacer[0] == prompt[0]:
            raise ValueError("could not construct an unrelated prompt for RAM restore")
        scenarios["ram_restore"] = (prompt, len(prompt) - 1)
    reference, _, _ = complete(url, prompt, predict, False)
    samples = {name: [] for name in scenarios}
    names = list(scenarios)
    for repetition in range(repetitions):
        offset = repetition % len(names)
        for name in names[offset:] + names[:offset]:
            seed, expected_cache = scenarios[name]
            if seed is not None:
                complete(url, seed, predict, False)
            if name == "ram_restore":
                complete(url, displacer, predict, False)
            tokens, timings, wall_ms = complete(url, prompt, predict, seed is not None)
            if tokens != reference:
                raise ValueError(f"{name}: generated token IDs differ from the cold reference")
            if timings["cache_n"] != expected_cache:
                raise ValueError(f"{name}: expected {expected_cache} cached tokens, got {timings['cache_n']}")
            samples[name].append((wall_ms, timings["prompt_ms"], timings["predicted_ms"]))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("scenario", "samples", "cached_tokens", "prompt_tokens",
                     "median_wall_ms", "median_prefill_ms", "median_decode_ms"))
    for name, rows in samples.items():
        medians = [f"{statistics.median(column):.3f}" for column in zip(*rows)]
        cache = scenarios[name][1]
        writer.writerow((name, len(rows), cache, len(prompt) - cache, *medians))


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Use a dedicated server with one slot, a text model with full KV reuse, "
        "and context large enough for the prompt and generation."
    ))
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--prefix-tokens", type=int, default=64)
    parser.add_argument("--predict", type=int, default=8)
    parser.add_argument("--repetitions", type=int, default=9)
    parser.add_argument("--ram-restore", action="store_true",
                        help="also check restoration after replacing the slot's prompt, with --cache-ram enabled")
    args = parser.parse_args()
    if min(args.prefix_tokens, args.predict, args.repetitions) < 1:
        parser.error("token counts and repetitions must be positive")
    try:
        benchmark(args.url, args.prefix_tokens, args.predict, args.repetitions, args.ram_restore)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
