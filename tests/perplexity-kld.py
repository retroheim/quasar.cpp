"""Exercise perplexity scoring and KL references with the CTest stories model."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name) / "ref.bin"

    def run_tool(self, *args, tail="0", success=True, model_path=None):
        result = subprocess.run(
            [binary, "-m", model_path or model, "-ngl", "0", "-t", "2", "-c", "256", "-b", "256",
             "--chunks", "2", "--kl-divergence-base", str(self.base), *args],
            env={**os.environ, "LLAMA_PPL_SCORE_TAIL": tail},
            capture_output=True, encoding="utf-8", errors="replace", timeout=120,
        )
        self.assertEqual(result.returncode, 0 if success else 1, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_hellaswag_endings(self):
        prompt = "The cat\n0\nsat down\nran\nslept\njumped\n"
        self.assertIn("acc_norm", self.run_tool("--hellaswag", "-p", prompt))
        for endings in ("sat\nsat\nsat\nsat", "sat down\nsat\nsat still\nsat up"):
            log = self.run_tool("--hellaswag", "-p", "The cat\n0\n" + endings, success=False)
            self.assertIn("at least one token per ending", log)
        self.assertIn("invalid label", self.run_tool("--hellaswag", "-p", prompt.replace("0", "4"), success=False))

    def test_winogrande_choice_order(self):
        prompt = ("0,The _ sat.,cat,dog,1\n"
                  "1,The _ sat.,dog,cat,2\n"
                  "2,The _ sat on the mat in the house.,cat,dog,1\n"
                  "3,The _ sat on the mat in the house.,dog,cat,2")
        log = self.run_tool("--winogrande", "-p", prompt)
        rows = re.findall(r"^\d+\s+[\d.]+\s+([-\d.]+)\s+([-\d.]+)\s+[12]\s+[12]$", log, re.MULTILINE)
        self.assertEqual(len(rows), 4)
        for first, swapped in ((rows[0], rows[1]), (rows[2], rows[3])):
            for a, b in zip(first, reversed(swapped)):
                self.assertAlmostEqual(float(a), float(b), delta=1e-4)

    def test_winogrande_identical_choices(self):
        log = self.run_tool("--winogrande", "-p", "0,The _ sat.,cat,cat,1\n", success=False)
        self.assertIn("two distinct continuations", log)

    def test_failed_write(self):
        self.base.write_bytes(b"existing")
        for args in (("-p", "short"), ("-p", prompt, "--chunks", "0")):
            self.run_tool(*args, success=False)
            self.assertEqual(self.base.read_bytes(), b"existing")
        self.assertEqual(list(self.base.parent.iterdir()), [self.base])
        self.base = self.base / "not-a-directory"
        self.run_tool("-p", prompt, success=False)

    def test_q8_key_layers(self):
        for layers in ("0,", "-1", "4294967296", "0,0", "99999"):
            log = self.run_tool("--turbo-kv", "--turbo-kv-q8-layers", layers, "-p", prompt, success=False)
            self.assertIn("Q8 key layer", log)
        for flags in ((), ("--turbo-kv", "--kv-layer-adaptive", "1")):
            log = self.run_tool(*flags, "--turbo-kv-q8-layers", "0", "-p", prompt, success=False)
            self.assertIn("Q8 key layers require turbo6/turbo4", log)

    def test_identity(self):
        self.run_tool("-p", prompt)
        other = self.base.with_name("renamed.gguf")
        data = bytearray(Path(model).read_bytes())
        other.write_bytes(data)
        self.run_tool("--kl-divergence", model_path=other)

        # Same architecture, metadata, length and tokenizer, different weights.
        data[-64] ^= 1
        other.write_bytes(data)
        compare = ("--kl-divergence", "--kl-require-identity", "--kl-allow-model-mismatch")
        self.assertIn("model mismatch", self.run_tool("--kl-divergence", model_path=other, success=False))
        self.assertIn("Mean    KLD:", self.run_tool(*compare, model_path=other))

        self.assertIn("tokenizer mismatch", self.run_tool(
            *compare, "--override-kv", "tokenizer.ggml.add_bos_token=bool:false", success=False))

        # Swap two equal-length pieces in the stories vocabulary without changing the vocabulary size.
        data[-64] ^= 1
        a, b = (word.encode("utf-8") for word in ("\u2581the", "\u2581and"))
        prefix = len(a).to_bytes(8, sys.byteorder)
        i, j = (data.index(prefix + piece) + len(prefix) for piece in (a, b))
        data[i:i + len(a)], data[j:j + len(b)] = b, a
        other.write_bytes(data)
        self.assertIn("tokenizer mismatch", self.run_tool(*compare, model_path=other, success=False))

    def test_metadata_order(self):
        self.run_tool("-p", prompt)
        data = Path(model).read_bytes()

        # Exchange two uint32 fields in the stories GGUF, keeping their values with their keys.
        def field(key):
            start = data.index(len(key).to_bytes(8, sys.byteorder) + key)
            value_type = start + 8 + len(key)
            self.assertEqual(data[value_type:value_type + 4], (4).to_bytes(4, sys.byteorder))
            return start, value_type + 8

        (a, b), (c, d) = sorted(field(key) for key in (b"tokenizer.ggml.bos_token_id", b"tokenizer.ggml.eos_token_id"))
        other = self.base.with_name("reordered.gguf")
        other.write_bytes(data[:a] + data[c:d] + data[b:c] + data[a:b] + data[d:])
        self.assertIn("model mismatch", self.run_tool("--kl-divergence", model_path=other, success=False))
        compare = ("--kl-divergence", "--kl-require-identity", "--kl-allow-model-mismatch")
        self.assertIn("Mean    KLD:", self.run_tool(*compare, model_path=other))

    def test_legacy(self):
        self.run_tool("-p", prompt)
        ref = self.base.read_bytes()
        self.assertEqual(ref[:8], b"_qkld02_")
        # The original header has three 32-bit fields and no score offset or fingerprints.
        self.base.write_bytes(b"_logits_" + ref[8:20] + ref[56:])
        self.assertIn("identity unverified", self.run_tool("--kl-divergence"))
        for args in ((), ("--kl-allow-model-mismatch",)):
            self.assertIn("legacy KL reference", self.run_tool("--kl-divergence", "--kl-require-identity", *args, success=False))

    def test_layout(self):
        self.base.write_bytes(b"old")
        self.base.chmod(0o600)
        self.run_tool("-p", prompt)
        if os.name == "posix":
            self.assertEqual(self.base.stat().st_mode & 0o077, 0)
        self.assertIn("Mean    KLD:", self.run_tool("--kl-divergence", "--chunks", "1"))
        self.run_tool("--kl-divergence", tail="64", success=False)
        self.run_tool("-p", prompt, tail="64")
        self.assertIn("Mean    KLD:", self.run_tool("--kl-divergence", tail="64"))
        with self.base.open("r+b") as output:
            output.truncate(self.base.stat().st_size - 1)
        self.run_tool("--kl-divergence", "--chunks", "1", tail="64", success=False)


if __name__ == "__main__":
    binary, model = sys.argv[1:]
    prompt = "One day a small cat went for a walk. " * 100
    unittest.main(argv=sys.argv[:1])
