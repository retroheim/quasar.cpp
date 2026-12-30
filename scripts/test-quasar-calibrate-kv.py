"""Model-free checks for the on-demand KV calibration and its acceptance criteria."""

import json
from pathlib import Path
import runpy
import struct
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

tool = runpy.run_path(str(Path(__file__).with_name("quasar-calibrate-kv.py")))


class CalibrationTest(unittest.TestCase):
    def test_acceptance(self):
        base = dict(bytes=320, kld=.06, agreement_pct=90, ppl=10)
        better = dict(bytes=350, kld=.02, agreement_pct=94, ppl=10)
        self.assertTrue(tool["qualifies"](base, better, 350))
        for change in (dict(bytes=351), dict(kld=.06), dict(agreement_pct=90), dict(ppl=10.1)):
            self.assertFalse(tool["qualifies"](base, {**better, **change}, 350))

    def test_invalid_output(self):
        with self.assertRaises(ValueError):
            tool["layout"]("layer 3 KV: f16/f16")
        with self.assertRaises(ValueError):
            tool["scores"]("Mean    KLD: nan\nSame top p: 90\nMean PPL(Q) : 10")

    def calibrate(self, *, balanced_kld=.03, balanced_bytes=320, balanced_type="turbo5/turbo5",
                  agreement=94, validation="validation", q8_gain=True):
        args = SimpleNamespace(binary="tool", model="model", ctx=2, chunks=1, calibration="train",
                               validation=validation, device="CUDA0", gpu_layers=12, bench=None, kv_budget_pct=35)
        validated = []

        def run(cmd, **kwargs):
            if "--save-all-logits" in cmd:
                data = struct.pack("=8siii36xii", b"_qkld02_", 2, 32, 1, 1, int(cmd[-3] == "train"))
                cmd[-1].write_bytes(data)
                log = "layer 3 KV: f16/f16\nlayer 7 KV: f16/f16\nKV buffer size = 0.00 MiB (1000 bytes)"
            elif "turbo5" in cmd:
                self.assertEqual(cmd[cmd.index("--kv-auto-asym") + 1], "off")
                log = "".join(f"layer {i} KV: {balanced_type}\n" for i in (3, 7))
                log += f"KV buffer size = 0.00 MiB ({balanced_bytes} bytes)\n"
                log += f"Mean    KLD: {balanced_kld}\nSame top p: {agreement} %\nMean PPL(Q) : 10"
            else:
                selected = cmd[cmd.index("--turbo-kv-q8-layers") + 1].split(",") if "--turbo-kv-q8-layers" in cmd else []
                log = "".join(f"layer {i} KV: {'q8_0' if i in selected else 'turbo6'}/turbo4\n" for i in ("3", "7"))
                log += f"KV buffer size = 0.00 MiB ({320 + len(selected) * 20} bytes)\n"
                if selected:
                    log += "rotation buffer size = 0.00 MiB (10 bytes)\n"
                kld = 0.02 if "7" in selected else 0.04
                log += f"Mean    KLD: {kld if selected and q8_gain else 0.06}\n"
                log += f"Same top p: {agreement if selected else 90} %\nMean PPL(Q) : 10"
            if "--save-all-logits" not in cmd:
                self.assertIn("--kl-require-identity", cmd)
                self.assertNotIn("--kl-allow-model-mismatch", cmd)
                if cmd[-1].name == "valid.bin":
                    validated.append(cmd)
            return SimpleNamespace(returncode=0, stdout=log)

        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run", run):
            result = tool["calibrate"](args, Path(tmp))
            self.assertEqual(len(validated), 1 if result["validation_candidate"] is None else 2)
            return result

    def test_speed(self):
        args = SimpleNamespace(bench="bench", model="model", device="CUDA0", ctx=512, gpu_layers="all")
        rows = [dict(type_k="turbo5", type_v="turbo5", n_prompt=p, n_gen=n, samples_ts=[10, 12, 11, 999],
                     gpu_info="GPU", build_commit="rev", devices="CUDA0", n_batch=512, n_ubatch=512, flash_attn=1)
                for p, n in [(0, 32), (512, 0)]]
        with patch("subprocess.run") as run:
            run.return_value = SimpleNamespace(returncode=0, stdout=json.dumps(rows))
            self.assertEqual(tool["speed"](args, tool["BALANCED"], {})["pp"], 11.5)
            self.assertEqual(run.call_args.kwargs["env"]["TURBO_AUTO_ASYMMETRIC"], "0")
            for change in (dict(samples_ts=[0] * 4), dict(samples_ts=[float("inf")] * 4), dict(type_k="q8_0"),
                           dict(n_prompt=512, n_gen=0), dict(samples_ts=[]), dict(gpu_info="other"),
                           dict(devices="CPU"), dict(flash_attn=0), dict(n_batch=256)):
                run.return_value.stdout = json.dumps([{**rows[0], **change}, rows[1]])
                with self.assertRaises(ValueError):
                    tool["speed"](args, tool["BALANCED"], {})

    def test_tuning(self):
        args = SimpleNamespace(test_scale128=True, kv_budget_pct=35)
        calls = []

        def measure(ref, *, pair=tool["PRESET"], env=None):
            balanced = pair == tool["BALANCED"]
            scale = (env or {}).get("GGML_CUDA_MMQ_SCALE128")
            return dict(kld=.03 if balanced else .06, agreement_pct=94 if balanced else 90, bytes=320,
                        ppl=11 if scale and ref == "valid" else 10, flags=["balanced" if balanced else "base"])

        def speed(args, pair, env):
            calls.append((pair, env))
            return dict(pp=125 if "GGML_CUDA_MMQ_SCALE128" in env else 110 if env else 100, tg=100, gpu="GPU", build="rev")

        with patch.dict(tool["tune"].__globals__, speed=speed):
            report = tool["tune"](args, measure, "train", "valid", 350)
            self.assertEqual(calls[:8], calls[8:][::-1])
            self.assertEqual(report["recommended_env"], {"GGML_CUDA_PREFILL_OPT": "1"})
            self.assertEqual(report["recommended_flags"], ["balanced"])
            self.assertFalse(report["scale128_candidate"]["passed"])

        args.test_scale128 = False

        def faster_activation(args, pair, env):
            run = speed(args, pair, env)
            if env.get("GGML_CUDA_FWHT_MMQ_GLU") == "1":
                run["pp"] = 115
            return run

        with patch.dict(tool["tune"].__globals__, speed=faster_activation):
            report = tool["tune"](args, measure, "train", "valid", 350)
            self.assertEqual(report["recommended_env"], {"GGML_CUDA_PREFILL_OPT": "0", "GGML_CUDA_FWHT_MMQ": "1",
                                                         "GGML_CUDA_FWHT_MMQ_GLU": "1"})

        for bad in (dict(pp=102, tg=100), dict(pp=110, tg=96)):
            runs = iter([dict(pp=100, tg=100)] * 2 + [dict(pp=110, tg=100)] * 4 + [bad] * 4 + [dict(pp=100, tg=100)] * 2)
            with patch.dict(tool["tune"].__globals__, speed=lambda *args: dict(next(runs), gpu="GPU", build="rev")):
                report = tool["tune"](args, measure, "train", "valid", 350)
                self.assertFalse(report["accepted"])
                self.assertEqual(report["recommended_env"], {})
                self.assertEqual(report["recommended_flags"], ["base"])

    def test_larger_budget(self):
        args = SimpleNamespace(test_scale128=True, kv_budget_pct=67)
        q8 = ("q8_0", "q8_0")

        def measure(ref, *, pair=tool["PRESET"], env=None):
            return dict(kld=.01 if pair == q8 else .03, ppl=10, agreement_pct=95,
                        bytes=665 if pair == q8 else 330, flags=list(pair))

        def speed(args, pair, env):
            return dict(pp=120 if env else 100, tg=100, gpu="GPU", build="rev")

        with patch.dict(tool["tune"].__globals__, speed=speed):
            report = tool["tune"](args, measure, "train", "valid", 670)
            self.assertEqual(report["recommended_flags"], list(q8))
            self.assertTrue(report["scale128_candidate"]["passed"])
            self.assertNotIn("GGML_CUDA_MMQ_SCALE128", report["recommended_env"])
            report = tool["tune"](args, measure, "train", "valid", 660)
            self.assertNotEqual(report["recommended_flags"], list(q8))
            self.assertTrue(all(not t["runs"] for t in report["trials"] if t["pair"] == q8))

    def test_hybrid(self):
        flags = ["--turbo-kv", "--turbo-kv-q8-layers", "7"]
        self.assertEqual(self.calibrate()["recommended_flags"], flags)
        self.assertEqual(self.calibrate(balanced_kld=.01, balanced_bytes=351)["recommended_flags"], flags)
        self.assertEqual(self.calibrate(agreement=89)["recommended_flags"], ["--turbo-kv"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.calibrate(validation="train")

    def test_balanced(self):
        result = self.calibrate(balanced_kld=.01)
        self.assertEqual(result["recommended_flags"], ["-ctk", "turbo5", "-ctv", "turbo5", "--kv-auto-asym", "off"])
        self.assertEqual(self.calibrate(balanced_kld=.01, agreement=89)["recommended_flags"], ["--turbo-kv"])
        with self.assertRaisesRegex(ValueError, "effective KV layout"):
            self.calibrate(balanced_type="q8_0/turbo5")

    def test_no_q8_gain(self):
        self.assertTrue(self.calibrate(q8_gain=False)["accepted"])
        tie = self.calibrate(q8_gain=False, balanced_kld=.06)
        self.assertIsNone(tie["validation_candidate"])
        self.assertEqual(tie["recommended_flags"], ["--turbo-kv"])


if __name__ == "__main__":
    unittest.main()
