#!/usr/bin/env python3
"""Benchmark restoring an existing slot file on a dedicated llama-server."""

import argparse
import csv
import json
import statistics
import sys
import time
from urllib.request import Request, urlopen


def benchmark(url, filename, slot, repetitions, expected_bytes):
    request = Request(
        f"{url.rstrip('/')}/slots/{slot}?action=restore",
        data=json.dumps({"filename": filename}).encode(),
        headers={"Content-Type": "application/json"},
    )
    wall_ms = []
    server_ms = []
    restored = None
    for _ in range(repetitions):
        start = time.perf_counter()
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
        wall_ms.append((time.perf_counter() - start) * 1000)
        server_ms.append(result["timings"]["restore_ms"])
        current = result["n_restored"], result["n_read"]
        if result["id_slot"] != slot or result["filename"] != filename or current[1] == 0:
            raise ValueError("unexpected slot restore response")
        if expected_bytes is not None and current[1] != expected_bytes:
            raise ValueError(f"expected {expected_bytes} restored bytes, got {current[1]}")
        if restored is not None and current != restored:
            raise ValueError("restore token or byte counts changed across samples")
        restored = current

    if restored is None:
        raise ValueError("at least one restore sample is required")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("filename", "slot", "samples", "tokens", "bytes", "median_server_ms", "median_wall_ms"))
    writer.writerow((filename, slot, repetitions, *restored, f"{statistics.median(server_ms):.3f}",
                     f"{statistics.median(wall_ms):.3f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", help="existing file in the server's slot-save directory")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=25)
    parser.add_argument("--expect-bytes", type=int, help="require the server to consume this many bytes")
    args = parser.parse_args()
    if args.slot < 0 or args.repetitions < 1 or (args.expect_bytes is not None and args.expect_bytes < 1):
        parser.error("use a nonnegative slot and positive sample and byte counts")
    try:
        benchmark(args.url, args.filename, args.slot, args.repetitions, args.expect_bytes)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
