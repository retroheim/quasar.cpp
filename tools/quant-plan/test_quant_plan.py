#!/usr/bin/env python3
"""Unit tests for llama-quant-plan. Run: python3 -m unittest tools/quant-plan/test_quant_plan.py"""

import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("qp", os.path.join(HERE, "llama-quant-plan.py"))
assert _spec is not None and _spec.loader is not None
qp = importlib.util.module_from_spec(_spec)
sys.modules["qp"] = qp
_spec.loader.exec_module(qp)

def load(*parts):
    with open(os.path.join(HERE, *parts)) as f:
        return json.load(f)


HW = load("hardware", "quasar-server.json")


def write_gguf(path, arch, kv, tensors):
    """tiny GGUF writer: kv values are u32 or str, tensors are (name, shape, type_id); no tensor data needed"""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + 1)
    out += s("general.architecture") + struct.pack("<I", 8) + s(arch)
    for k, v in kv.items():
        out += s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    for name, shape, ty in tensors:
        out += s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", ty, 0)
    with open(path, "wb") as f:
        f.write(out)


def moe_model(n_layer=4, n_expert=64, n_used=4, h=2048, ff=1024, ty=8):
    tensors: list[tuple[str, tuple[int, ...], int]] = [("token_embd.weight", (h, 32000), ty), ("output.weight", (h, 32000), ty)]
    for i in range(n_layer):
        tensors += [
            (f"blk.{i}.attn_q.weight", (h, h), ty), (f"blk.{i}.attn_k.weight", (h, 256), ty),
            (f"blk.{i}.attn_v.weight", (h, 256), ty), (f"blk.{i}.attn_output.weight", (h, h), ty),
            (f"blk.{i}.attn_norm.weight", (h,), 0), (f"blk.{i}.ffn_gate_inp.weight", (h, n_expert), 0),
            (f"blk.{i}.ffn_up_exps.weight", (h, ff, n_expert), ty),
            (f"blk.{i}.ffn_gate_exps.weight", (h, ff, n_expert), ty),
            (f"blk.{i}.ffn_down_exps.weight", (ff, h, n_expert), ty),
        ]
    return tensors


class TestPlanner(unittest.TestCase):
    def test_hit_curve_calibration(self):
        # upstream #27861: LRU over 128 of 512 experts hit ~81%
        self.assertAlmostEqual(qp.hit_rate(0.25), 0.81, places=3)
        self.assertEqual(qp.hit_rate(0.0), 0.0)
        self.assertEqual(qp.hit_rate(1.0), 1.0)
        self.assertLess(qp.hit_rate(0.1), qp.hit_rate(0.5))

    def test_layer_split_equalizes_free_vram(self):
        G = qp.GIB
        vram = [24 * G, 24 * G, 16 * G]
        share = qp.layer_split(vram, 1.5 * G, 30 * G)
        self.assertAlmostEqual(sum(share), 1.0, places=9)
        free = [v - 1.5 * G - s * 30 * G for v, s in zip(vram, share)]
        self.assertAlmostEqual(max(free) / G, min(free) / G, places=6)
        # small dense part: the A4000 cannot reach the common free size -> proportional, all GPUs own layers
        share = qp.layer_split(vram, 1.5 * G, 5 * G)
        self.assertTrue(all(s > 0 for s in share))

    def test_gguf_reader_and_classes(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            write_gguf(p, "llama", {"llama.block_count": 4, "llama.expert_count": 64, "llama.expert_used_count": 4,
                                    "llama.attention.head_count_kv": 2, "llama.attention.key_length": 128,
                                    "llama.attention.value_length": 128}, moe_model())
            m = qp.model_from_gguf(p)
        self.assertEqual((m.n_layer, m.n_expert, m.n_expert_used, m.n_moe_layer), (4, 64, 4, 4))
        self.assertAlmostEqual(m.expert_params, 3 * 2048 * 1024)
        self.assertAlmostEqual(m.classes["routed"].per_token, 4 * 4 * 3 * 2048 * 1024)
        self.assertIn("attention", m.classes)
        self.assertEqual(m.kv_elems_per_token, 4 * 2 * 256)
        self.assertAlmostEqual(m.classes["routed"].src_bytes, 4 * 64 * 3 * 2048 * 1024 / 32 * 34)

    def test_profile_bound_and_speed_order(self):
        m = qp.model_from_hf(load("models", "deepseek-v4.1-flash.json"))
        for prof, spec in qp.PROFILES.items():
            p = qp.plan(m, HW, prof, 32768, 1, {})
            self.assertLessEqual(p.est_routed_kld, spec["max_kld"])
            # chosen type is the fastest candidate
            self.assertEqual(p.candidates[0]["type"], p.routed_type)
            self.assertTrue(all(p.tok_s >= c["tok_s"] for c in p.candidates))
        agg = qp.plan(m, HW, "aggressive", 32768, 1, {})
        qual = qp.plan(m, HW, "quality", 32768, 1, {})
        self.assertGreater(agg.tok_s, qual.tok_s)
        self.assertLess(qp.bpw(agg.routed_type), qp.bpw(qual.routed_type))

    def test_placement_conserves_bytes(self):
        m = qp.model_from_hf(load("models", "kimi-k3.json"))
        r = qp.evaluate(m, HW, "iq2_ks", "q6_K", "f16", 32768, 1, {}, qp.HIT_ALPHA)
        self.assertAlmostEqual(sum(r["placement"].values()), r["sizes"]["routed"], delta=1.0)
        self.assertAlmostEqual(sum(r["hit"].values()), 1.0, places=9)
        self.assertGreater(r["placement"]["nvme_experts"], 0)  # Kimi K3 does not fit this box

    def test_ternary_dense_keeps_source(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "Ternary-Bonsai-test.gguf")
            t = [("token_embd.weight", (1024, 32000), 142), ("output.weight", (1024, 32000), 142)]
            for i in range(2):
                t += [(f"blk.{i}.attn_q.weight", (1024, 1024), 142), (f"blk.{i}.ffn_up.weight", (1024, 4096), 142)]
            write_gguf(p, "qwen35", {"qwen35.block_count": 2}, t)
            m = qp.model_from_gguf(p)
            self.assertTrue(m.ternary)
            pl = qp.plan(m, HW, "balanced", 4096, 1, {})
            self.assertEqual(pl.dense_type, "source")
            self.assertTrue(any("no residency" in w for w in pl.warnings))
            self.assertTrue(qp.quantize_command(m, pl, p, "o.gguf")[0].startswith("none"))

    def test_ternary_types_excluded_for_ordinary_models(self):
        m = qp.model_from_hf(load("models", "deepseek-v4.1-flash.json"))
        types = [t for t, _ in qp.routed_candidates(m, "aggressive")]
        self.assertNotIn("ptq1_0", types)
        self.assertNotIn("pq2_0", types)

    def test_cpu_cost_cache_parse(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("v1|type:iq4_ks|ne0:1024|threads:4|t2:-|t3:-\tt 144 12.5 3e-11 t2 2 t3 5 ovh 6e-05\n")
            f.write("v1|type:iq4_ks|ne0:1024|threads:8|t2:-|t3:-\tt 144 30.0 3e-11 t2 2 t3 5 ovh 6e-05\n")
        try:
            r = qp.load_cpu_rates(f.name)
        finally:
            os.unlink(f.name)
        self.assertAlmostEqual(r["iq4_ks"], 15.0)  # normalized to 4 threads, best kept

    def test_quantize_lines_are_valid_regex_and_types(self):
        import re
        m = qp.model_from_hf(load("models", "deepseek-v4.1-flash.json"))
        p = qp.plan(m, HW, "balanced", 32768, 1, {})
        _, lines = qp.quantize_command(m, p, "src.gguf", "out.gguf")
        self.assertTrue(lines)
        for ln in lines:
            pat, ty = ln.rsplit("=", 1)
            re.compile(pat)
            self.assertIn(ty, qp.TYPE_BY_NAME)


if __name__ == "__main__":
    unittest.main()
