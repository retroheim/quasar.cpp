"""Check the Python replay against the cache rules in llama-moe-cache-lru.h."""

import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

tool = runpy.run_path(str(Path(__file__).with_name("moe-cache-tune.py")))


class ReplayTest(unittest.TestCase):
    def test_policy(self):
        log = "impl: CUDA0 MoE cache size = 32 MiB for 128 MiB of host experts, 0% of the misses on the CPU, "
        for name in ("SLRU", "ClassLRU"):
            self.assertEqual(tool["cache_policy"](log + name), name.lower())
        with self.assertRaises(SystemExit):
            tool["cache_policy"](log)
        with self.assertRaises(SystemExit):
            tool["cache_policy"](log + "SLRU\n" + log + "ClassLRU")

    def test_previous_runs(self):
        with tempfile.TemporaryDirectory() as out, patch.dict(os.environ, clear=True):
            Path(out, "command.txt").write_text("server -m model")
            result = Path(out, "run-64-0.log")
            result.write_text("keep")
            os.environ["LLAMA_ARG_MOE_CACHE_POLICY"] = "classlru"
            with self.assertRaisesRegex(SystemExit, "fresh --out"):
                tool["tune"](["server", "-m", "model"], out, None)
            self.assertEqual(result.read_text(), "keep")

    def test_protected(self):
        cache = tool["ExpertCache"]([0], 5, 2, "slru")
        for expert in (0, 0, 1, 1, 2):
            cache.plan(0, [expert], 1, 0, lambda n: 0)
        self.assertEqual(cache.n_protected, 1)
        self.assertEqual(cache.key_of[cache.head[1]], 1)
        self.assertEqual(cache.key_of[cache.head[0]], 2)
        # The selected hit survives promotion and eviction.
        cache.plan(0, [2, 3], 2, 0, lambda n: 0)
        self.assertEqual(sorted(cache.key_of), [2, 3])

    def test_traffic(self):
        mib = 1 << 20
        group = SimpleNamespace(layers=[0], n_expert=4, nb2=[mib], expert_bytes=mib, alignment=1,
                                host_bytes=4 * mib, dev_host_bytes=4 * mib, split=1, split_sum=1)
        trace = (1, 1, [group], [(0, 1, [e]) for e in (0, 0, 1, 2, 0, 0)])
        for policy, uploads in (("slru", 3), ("classlru", 4)):
            self.assertEqual(tool["replay"](trace, 3, 0, 0, policy), (uploads / 6144, 0))
        batch = (1, 1, [group], [(0, 1, [0] * 17)])
        with patch.dict(os.environ, clear=True):
            self.assertEqual(tool["replay"](batch, 5, 0, 0, "slru"), (0, 1 / 17408))
            os.environ["LLAMA_MOE_CACHE_MAX_BATCH"] = "17"
            self.assertEqual(tool["replay"](batch, 5, 0, 0, "slru"), (1 / 17408, 0))


if __name__ == "__main__":
    unittest.main()
