"""Exercise the production KL reference format with the CTest stories model."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name) / "ref.bin"

    def run_tool(self, *args, tail="0", success=True):
        result = subprocess.run(
            [binary, "-m", model, "-ngl", "0", "-t", "2", "-c", "256", "-b", "256",
             "--chunks", "2", "--kl-divergence-base", str(self.base), *args],
            env={**os.environ, "LLAMA_PPL_SCORE_TAIL": tail},
            capture_output=True, encoding="utf-8", errors="replace", timeout=120,
        )
        self.assertEqual(result.returncode, 0 if success else 1, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_failed_write(self):
        self.base.write_bytes(b"existing")
        for args in (("-p", "short"), ("-p", prompt, "--chunks", "0")):
            self.run_tool(*args, success=False)
            self.assertEqual(self.base.read_bytes(), b"existing")
        self.assertEqual(list(self.base.parent.iterdir()), [self.base])
        self.base = self.base / "not-a-directory"
        self.run_tool("-p", prompt, success=False)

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
