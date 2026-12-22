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

    def test_hybrid(self):
        args = SimpleNamespace(binary="tool", model="model", ctx=2, chunks=1, calibration="train",
                               validation="validation", device="CUDA0", gpu_layers=12)
        agreement = 94

        def run(cmd, **kwargs):
            if "--save-all-logits" in cmd:
                data = struct.pack("=8siii36xii", b"_qkld02_", 2, 32, 1, 1, int(cmd[-3] == "train"))
                cmd[-1].write_bytes(data)
                log = "layer 3 KV: f16/f16\nlayer 7 KV: f16/f16\nKV buffer size = 0.00 MiB (1000 bytes)"
            else:
                selected = cmd[cmd.index("--turbo-kv-q8-layers") + 1].split(",") if "--turbo-kv-q8-layers" in cmd else []
                log = "".join(f"layer {i} KV: {'q8_0' if i in selected else 'turbo6'}/turbo4\n" for i in ("3", "7"))
                log += f"KV buffer size = 0.00 MiB ({320 + len(selected) * 20} bytes)\n"
                if selected:
                    log += "rotation buffer size = 0.00 MiB (10 bytes)\n"
                log += f"Mean    KLD: {0.02 if '7' in selected else 0.04 if selected else 0.06}\n"
                log += f"Same top p: {agreement if selected else 90} %\nMean PPL(Q) : 10"
            return SimpleNamespace(returncode=0, stdout=log)

        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run", run):
            result = tool["calibrate"](args, Path(tmp))
            self.assertEqual(result["recommended_flags"], ["--turbo-kv", "--turbo-kv-q8-layers", "7"])
            agreement = 89
            self.assertEqual(tool["calibrate"](args, Path(tmp))["recommended_flags"], ["--turbo-kv"])
            args.validation = args.calibration
            with self.assertRaisesRegex(ValueError, "distinct"):
                tool["calibrate"](args, Path(tmp))


if __name__ == "__main__":
    unittest.main()
