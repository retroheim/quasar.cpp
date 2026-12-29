"""Model-free checks for the on-demand KV calibration and its acceptance criteria."""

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
                               validation=validation, device="CUDA0", gpu_layers=12)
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
