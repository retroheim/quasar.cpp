#!/usr/bin/env python3
"""Model-free checks for the GPU benchmark's result validation."""

import argparse
import io
import json
import os
import runpy
import tempfile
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

    def energy(self, readings, repetitions=3):
        lines = []
        for index, (kind, row) in enumerate(zip(("prompt", "generation"), self.rows().splitlines()), 1):
            prefix = f"llama-bench: benchmark {index}/2: "
            lines.extend([prefix + f"warmup {kind} run", prefix + "depth run 1/3"])
            lines.extend(prefix + f"{kind} run {i}/3" for i in range(1, 4))
            lines.append(row)
        log = io.StringIO()
        result = bench["measure_energy"](lines, log, iter(readings).__next__, self.workload, repetitions)
        self.assertEqual(log.getvalue(), "".join(lines))
        return result

    def test_energy_excludes_warmup_and_between_workloads(self):
        result = self.energy([1000, 39400, 60000, 252000])
        self.assertAlmostEqual(result["prefill_joules_per_token"], .05)
        self.assertAlmostEqual(result["decode_joules_per_token"], 1)
        self.assertAlmostEqual(result["prefill_tokens_per_joule"], 20)
        self.assertAlmostEqual(result["decode_tokens_per_joule"], 1)

    def test_reject_invalid_energy(self):
        for end in (10, 9):
            with self.assertRaisesRegex(ValueError, "did not advance"):
                self.energy([10, end])
        with self.assertRaisesRegex(ValueError, "progress"):
            self.energy([10], repetitions=2)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bench["measure_energy"]([], io.StringIO(), None, self.workload, 3)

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

    @unittest.skipIf(os.name == "nt", "Windows paths cannot represent Linux PCI addresses")
    def test_pcie_path_keeps_narrow_bridge_and_handles_missing_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bridge = root / "0000:03:01.0"
            gpu = bridge / "0000:05:00.0"
            gpu.mkdir(parents=True)
            (root / gpu.name).symlink_to(gpu, target_is_directory=True)
            for node, width in [(gpu, 16), (bridge, 4)]:
                (node / "current_link_width").write_text("4")
                (node / "max_link_width").write_text(str(width))
                (node / "current_link_speed").write_text("16.0 GT/s PCIe\n")
            links = bench["pcie_path"]("00000000:05:00.0", root)
            self.assertEqual([(link["width"], link["max_width"]) for link in links], [(4, 16), (4, 4)])
            self.assertEqual(bench["pcie_path"]("00000000:06:00.0", root), [])
            self.assertEqual(bench["pcie_path"]("N/A", root), [])

    def test_vram_time_integral(self):
        integrate = bench["vram_gb_seconds"]
        # Zero at launch and exit, 100 MiB at 1s and 200 MiB at 3s.
        self.assertAlmostEqual(integrate([(1, 100), (3, 200), (5, 400)], 0, 4), 450 * 2**20 / 1e9)
        for samples in ([], [(1, 10), (2, 0)], [(1, -1), (2, 3)], [(2, 3), (1, 4)]):
            with self.assertRaises(ValueError):
                integrate(samples, 0, 4)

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
