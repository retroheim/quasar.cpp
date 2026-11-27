#!/usr/bin/env python3
"""Model-free checks for the GPU benchmark's result validation."""

import argparse
import json
import runpy
import unittest
from pathlib import Path

bench = runpy.run_path(str(Path(__file__).with_name("quasar-bench-vram.py")))
full_context = runpy.run_path(str(Path(__file__).with_name("quasar-bench-full-context.py")))


class BenchmarkResults(unittest.TestCase):
    workload = (256, 64, 8192, 512)
    profile = ("mixed", "q8_0", "turbo3", 128)
    log = """load_tensors: offloaded 65/65 layers to GPU
load_tensors: CUDA0 model buffer size = 7292.00 MiB
llama_kv_cache: CUDA0 KV buffer size = 180.25 MiB
llama_kv_cache: CUDA0 KV buffer size = 186.10 MiB
sched_reserve: CUDA0 compute buffer size = 132.10 MiB
"""

    def rows(self, **overrides):
        common = {
            "n_depth": 8192, "n_batch": 512, "n_ubatch": 128,
            "type_k": "q8_0", "type_v": "turbo3", "flash_attn": 1,
            "backends": "CUDA", "gpu_info": "GPU", "no_kv_offload": False,
            "build_commit": "abc", **overrides,
        }
        return "\n".join(map(json.dumps, [
            dict(common, n_prompt=256, n_gen=0, samples_ts=[90, 200, 100]),
            dict(common, n_prompt=0, n_gen=64, samples_ts=[20, 30, 25]),
        ]))

    def summarize(self, rows=None, log=None):
        return bench["summarize"](rows if rows is not None else self.rows(),
                                  log if log is not None else self.log,
                                  self.workload, self.profile)

    def test_memory_and_throughput(self):
        result = self.summarize()
        self.assertEqual(result["model_mib"], 7292)
        self.assertEqual(result["kv_mib"], 186.10)
        self.assertEqual(result["compute_mib"], 132.10)
        self.assertEqual(result["prefill_tokens_per_s"], 100)
        self.assertEqual(result["decode_tokens_per_s"], 25)

    def test_rejects_incomplete_or_mismatched_results(self):
        with self.assertRaisesRegex(ValueError, "prompt row and one decode row"):
            self.summarize(self.rows().splitlines()[0])
        with self.assertRaisesRegex(ValueError, "reported settings"):
            self.summarize(self.rows(type_v="f16"))
        with self.assertRaisesRegex(ValueError, "GPU KV cache"):
            self.summarize(self.rows(no_kv_offload=True))
        with self.assertRaisesRegex(ValueError, "invalid throughput"):
            self.summarize(self.rows().replace("[20, 30, 25]", "[0]"))
        with self.assertRaisesRegex(ValueError, "offloaded"):
            self.summarize(log=self.log.replace("65/65", "59/65"))
        with self.assertRaisesRegex(ValueError, "compute buffer"):
            self.summarize(log="\n".join(self.log.splitlines()[:-1]))

    def test_memory_is_scoped_to_the_benchmark_process(self):
        rows = "48, 900\n123, 8500\n47, [Not Supported]\n"
        self.assertEqual(bench["process_memory"](rows, 123), 8500)
        self.assertIsNone(bench["process_memory"](rows, 12))
        self.assertIsNone(bench["process_memory"]("No running processes found", 123))

    def test_profile_validation(self):
        self.assertEqual(bench["parse_profile"]("mixed:q8_0:turbo3:128"), self.profile)
        for invalid in ("q8_0:turbo3", "mixed::turbo3:128", "mixed:q8_0:turbo3:0"):
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                bench["parse_profile"](invalid)

    def test_full_context_requires_actual_cold_prefill_and_decode(self):
        verify = full_context["verify_timing"]
        timing = {"cache_n": 0, "prompt_n": 262080, "predicted_n": 64}
        verify(timing, list(range(64)), 262080, 64)
        with self.assertRaisesRegex(ValueError, "fresh"):
            verify(dict(timing, cache_n=262079, prompt_n=1), list(range(64)), 262080, 64)
        with self.assertRaisesRegex(ValueError, "fresh"):
            verify(dict(timing, prompt_n=967), list(range(64)), 262080, 64)
        with self.assertRaisesRegex(ValueError, "generated tokens"):
            verify(timing, list(range(63)), 262080, 64)

    def test_stream_progress_tokens_are_not_generated_ids(self):
        collect = full_context["generated_tokens"]
        ids = collect([], {"prompt_progress": {"processed": 8192}, "tokens": [-1]})
        self.assertEqual(ids, [])
        ids = collect(ids, {"tokens": [13], "stop": False})
        self.assertEqual(collect(ids, {"tokens": [], "stop": True}), [13])
        self.assertEqual(collect(ids, {"tokens": [13, 27], "stop": True}), [13, 27])


if __name__ == "__main__":
    unittest.main()
