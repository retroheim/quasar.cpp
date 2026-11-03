#!/usr/bin/env python3
"""Codegen serving benchmark for llama-server (OpenAI-compatible, stdlib only).

Builds code-generation requests from real source files of this repo (headers as
context + "implement X" questions), sends them to a running llama-server and
reports per-request TTFT (server prompt time), decode tok/s, draft acceptance,
and aggregate throughput.

Scenarios:
  distinct  - each request has a different repo context (no prefix sharing)
  shared    - all requests share the same context, different questions
              (measures prompt-cache reuse; first request is the cold one)

Usage:
  quasar-codegen-bench.py --url http://127.0.0.1:8099 --scenario distinct \
      --requests 8 --concurrency 4 --max-tokens 512 [--temp 0] [--json out.json]
"""

import argparse
import json
import os
import statistics
import threading
import time
import urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

CONTEXT_SETS = [
    ["src/llama-expert-cache.h", "src/llama-expert-io.h", "src/llama-expert-catalog.h"],
    ["common/speculative.h", "src/llama-batch.h"],
    ["ggml/include/gguf.h", "src/llama-sampler.h", "src/llama-expert-io.h"],
    ["src/llama-batch.h", "src/llama-expert-catalog.h"],
    ["src/llama-kv-cache.h"],
    ["common/speculative.h", "ggml/include/gguf.h"],
    ["src/llama-expert-cache.h", "src/llama-batch.h"],
    ["src/llama-kv-cache.h", "src/llama-sampler.h"],
]

QUESTIONS = [
    "Write a self-contained C++17 unit test (using only <cassert> and <cstdio>) that exercises the main public functions declared above. Include a main().",
    "Implement, in C++17, a small command-line tool that uses the API declared above to print a human-readable summary. Show the full source file.",
    "Write a thread-safe C++17 wrapper class around the main type declared above, with RAII ownership and a short usage example.",
    "Write a C++17 function that validates the invariants implied by the comments above, returning a std::string describing the first violation found (empty if valid). Include the full implementation.",
    "Write a Python 3 script (stdlib only) that mirrors the data structures declared above as dataclasses and can round-trip them to JSON.",
    "Refactor the most complex declaration above into a cleaner API. Show the new header and a short explanation of each change.",
    "Implement a benchmark harness in C++17 that measures the cost of the operations declared above. Print results as a table.",
    "Write the doxygen documentation for every public function above, as a complete annotated copy of the header.",
]


def read_ctx(files):
    parts = []
    for f in files:
        p = os.path.join(REPO, f)
        try:
            with open(p, "r", errors="replace") as fh:
                parts.append(f"// ===== {f} =====\n" + fh.read())
        except OSError:
            pass
    return "\n\n".join(parts)


def build_requests(scenario, n):
    reqs = []
    if scenario == "shared":
        ctx = read_ctx(CONTEXT_SETS[0] + CONTEXT_SETS[1])
        for i in range(n):
            reqs.append((ctx, QUESTIONS[i % len(QUESTIONS)]))
    else:
        for i in range(n):
            reqs.append((read_ctx(CONTEXT_SETS[i % len(CONTEXT_SETS)]), QUESTIONS[i % len(QUESTIONS)]))
    return reqs


def call(url, ctx, question, args):
    body = {
        "messages": [
            {"role": "system", "content": "You are an expert C++ and Python engineer. Answer with code."},
            {"role": "user", "content": "Here is part of the codebase:\n\n" + ctx + "\n\n" + question},
        ],
        "max_tokens": args.max_tokens,
        "temperature": args.temp,
        "top_p": args.top_p,
        "seed": 42,
        "stream": False,
    }
    if args.no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        resp = json.load(r)
    wall = time.time() - t0
    tm = resp.get("timings", {})
    text = resp["choices"][0]["message"].get("content") or ""
    reasoning = resp["choices"][0]["message"].get("reasoning_content") or ""
    return {
        "wall_s": wall,
        "prompt_n": tm.get("prompt_n", 0),
        "cache_n": tm.get("cache_n", 0),
        "prompt_ms": tm.get("prompt_ms", 0.0),
        "predicted_n": tm.get("predicted_n", 0),
        "predicted_ms": tm.get("predicted_ms", 0.0),
        "decode_tps": tm.get("predicted_per_second", 0.0),
        "draft_n": tm.get("draft_n", 0),
        "draft_acc": tm.get("draft_n_accepted", 0),
        "text": reasoning + text,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--scenario", choices=["distinct", "shared"], default="distinct")
    ap.add_argument("--requests", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--no-think", action="store_true", help="disable model thinking via chat_template_kwargs")
    ap.add_argument("--json", help="write per-request results (incl. text) to this file")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    reqs = build_requests(args.scenario, args.requests)
    results = [None] * len(reqs)
    sem = threading.Semaphore(args.concurrency)
    lock = threading.Lock()

    def worker(i):
        with sem:
            r = call(args.url, reqs[i][0], reqs[i][1], args)
            with lock:
                results[i] = r

    t0 = time.time()
    if args.scenario == "shared":
        worker(0)  # cold request first, then the rest reuse the prefix
        rest = range(1, len(reqs))
    else:
        rest = range(len(reqs))
    ths = [threading.Thread(target=worker, args=(i,)) for i in rest]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    total = time.time() - t0

    gen = sum(r["predicted_n"] for r in results)
    dn = sum(r["draft_n"] for r in results)
    da = sum(r["draft_acc"] for r in results)
    warm = results[1:] if args.scenario == "shared" else results
    summary = {
        "label": args.label,
        "scenario": args.scenario,
        "requests": len(results),
        "concurrency": args.concurrency,
        "prompt_tokens_avg": statistics.mean(r["prompt_n"] + r["cache_n"] for r in results),
        "ttft_ms_avg": statistics.mean(r["prompt_ms"] for r in warm),
        "ttft_ms_cold": results[0]["prompt_ms"],
        "cache_n_avg": statistics.mean(r["cache_n"] for r in warm),
        "decode_tps_avg": statistics.mean(r["decode_tps"] for r in results),
        "gen_tokens": gen,
        "aggregate_tps": gen / total if total > 0 else 0.0,
        "wall_s": total,
        "draft_accept": (da / dn) if dn else None,
    }
    print(json.dumps(summary))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"summary": summary, "results": results}, fh, indent=1)


if __name__ == "__main__":
    main()
