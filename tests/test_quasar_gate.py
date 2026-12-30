"""Exercise the sync gate without models or accelerator hardware."""

import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile
import unittest


class QuasarGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.build = Path(tmp.name)
        self.bin = self.build / "bin"
        self.bin.mkdir()
        self.command = [
            "bash", "scripts/quasar-gate.sh", "--build", tmp.name, "--backend", "CPU",
            "--baseline-dir", tmp.name, "--model", "test.gguf",
        ]

    def executable(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        path.chmod(0o755)

    def gate(self, *args, success=True, **env):
        result = subprocess.run(self.command + list(args), capture_output=True, text=True, env={**os.environ, **env})
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result.stdout

    def test_efficiency_version(self):
        scorer = runpy.run_path("scripts/quasar-efficiency.py")
        expected = "QIES v" + scorer["METRIC_VERSION"]
        version = subprocess.check_output(["python3", "scripts/quasar-efficiency.py", "--version"], text=True)
        self.assertEqual(version.strip(), expected)
        for page in [Path("README.md"), *Path("docs").rglob("*.md")]:
            text = page.read_text(encoding="utf-8")
            first = re.search(r"\bQIES(?: v[0-9]+(?:\.[0-9]+)*)?\b", text)
            if first:
                self.assertEqual(first[0], expected, page)
        guide = Path("docs/quasar/INTELLIGENCE-EFFICIENCY.md").read_text(encoding="utf-8")
        example = json.loads(guide.split("```json\n", 1)[1].split("```", 1)[0])
        self.assertEqual(example["metric_version"], scorer["METRIC_VERSION"])
        self.assertEqual(scorer["compare"](example["baseline"], example["candidate"])["score"], 200)

    def test_efficiency(self):
        baseline = dict(name="llama.cpp", model="model", hardware="host", workload="suite",
                        tasks=10, correct=8, joules=200, usd=2, vram_gb_seconds=80,
                        latency_metric="p95", latency_ms=50)
        compare = runpy.run_path("scripts/quasar-efficiency.py")["compare"]
        self.assertEqual(compare(baseline, baseline)["score"], 100)
        self.assertEqual(compare(baseline, dict(baseline, correct=0))["score"], 0)
        self.assertAlmostEqual(compare(baseline, dict(baseline, correct=9))["score"], 112.5)
        self.assertAlmostEqual(compare(baseline, dict(baseline, usd=0.25))["score"], 200)
        for change in (dict(correct=11), dict(tasks=11), dict(correct=True), dict(joules=0),
                       dict(usd=float("nan")), dict(vram_gb_seconds=-1), dict(latency_ms=float("inf")),
                       dict(latency_metric="mean"), dict(workload="other"), dict(model="other"), dict(hardware="other")):
            with self.assertRaises(ValueError):
                compare(baseline, {**baseline, **change})
        with self.assertRaises(ValueError):
            compare(dict(baseline, correct=0), baseline)

        pair = self.build / "pair.json"
        candidate = dict(baseline, name="Quasar", joules=100, usd=1, vram_gb_seconds=40)
        self.command.extend(["--efficiency", str(pair), "--no-speed"])
        pair.write_text(json.dumps(dict(baseline=baseline, candidate=candidate)))
        self.assertIn("no tests ran", self.gate(success=False))
        self.command.append("--no-correctness")
        self.bin.rmdir()
        self.assertIn("QIES v1.0 200.00 vs 100", self.gate())
        report = compare(baseline, candidate)
        pair.write_text(json.dumps(report))
        self.gate()
        for version in (None, "0.9", "2.0"):
            pair.write_text(json.dumps(dict(report, metric_version=version)))
            self.gate(success=False)
        del report["metric_version"]
        pair.write_text(json.dumps(report))
        self.gate(success=False)
        with self.assertRaises(ValueError):
            compare(dict(baseline, metric_version="1.0"), candidate)
        with self.assertRaises(ValueError):
            compare(dict(baseline, metric_version="1.0"), dict(candidate, metric_version="0.9"))
        for key, change in (("accuracy", dict(correct=7)), ("latency", dict(latency_ms=51)),
                            ("efficiency", dict(usd=10))):
            pair.write_text(json.dumps(dict(baseline=baseline, candidate={**candidate, **change}, passed=True)))
            self.assertIn("failed " + key, self.gate(success=False))
        pair.write_text("{}")
        self.gate(success=False)

    def test_speed(self):
        self.executable("llama-bench", r"""
while [[ $1 != -ctk ]]; do shift; done
kv=$2
key=$kv
if [[ $kv == turbo3 ]]; then key=${TURBO_KEY:-turbo3}; fi
row() {
    printf '{"type_k":"%s","type_v":"%s","n_prompt":%d,"n_gen":%d,"avg_ts":%s}\n' "$key" "$kv" "$1" "$2" "${SPEED:-10}"
}
row 512 0
if [[ $kv == turbo3 ]]; then
    case "${BAD:-}" in
        failed) exit 1 ;;
        missing) exit 0 ;;
        duplicate) row 512 0 ;;
        malformed) echo '{' ;;
        inconsistent) key=q8_0 ;;
    esac
fi
row 0 128
""")
        self.command.append("--no-correctness")
        self.gate("--update-baselines")
        baseline, = self.build.glob("*.json")
        original = baseline.read_bytes()
        self.gate(SPEED="9.5")
        self.gate(SPEED="9.4", success=False)
        for bad in ("failed", "missing", "duplicate", "malformed", "inconsistent"):
            with self.subTest(bad=bad):
                self.gate("--update-baselines", BAD=bad, SPEED="11", success=False)
                self.assertEqual(baseline.read_bytes(), original)
        for speed in ("NaN", "Infinity", "0"):
            self.gate(SPEED=speed, success=False)
        self.gate(TURBO_KEY="q8_0", success=False)
        self.gate("--update-baselines", TURBO_KEY="f16", success=False)
        self.assertEqual(baseline.read_bytes(), original)
        self.gate("--update-baselines", TURBO_KEY="q8_0")
        self.assertIn("tg128 q8_0/turbo3", self.gate(TURBO_KEY="q8_0"))
        self.gate(success=False)
        baseline.write_text('{"tok_s":{}}')
        self.gate(success=False)

    def test_peer(self):
        self.command.extend(["--no-correctness", "--peer-bench", str(self.bin / "peer bench")])
        body = r"""
while [[ $1 != -ctk ]]; do shift; done
kv=$2
threads=4
speed=10
gpu_info="visible GPU"
if [[ $0 == *"peer bench" ]]; then
    [[ $kv != turbo3 ]]
    gpu_info=""
    threads=${THREADS:-4}
    speed=${PEER_SPEED:-10}
fi
for workload in '512 0' '0 128'; do
    read -r pp tg <<<"$workload"
    echo "{\"type_k\":\"$kv\",\"type_v\":\"$kv\",\"n_prompt\":$pp,\"n_gen\":$tg,\"avg_ts\":$speed,\"n_threads\":$threads,\"model_n_params\":10,\"n_batch\":512,\"n_ubatch\":512,\"n_gpu_layers\":0,\"flash_attn\":1,\"n_depth\":0,\"devices\":\"none\",\"gpu_info\":\"$gpu_info\"}"
done
"""
        for name in ("llama-bench", "peer bench"):
            self.executable(name, body)
        self.assertIn("peer tg128 q8_0/q8_0", self.gate())
        self.gate(THREADS="3", success=False)
        self.gate(PEER_SPEED="11", success=False)
        self.gate("--update-baselines", success=False)
        self.assertEqual(list(self.build.glob("*.json")), [])

    def test_quality(self):
        self.executable("llama-perplexity", """
[[ " $* " == *" --kl-divergence "* ]]
[[ " $* " == *" --kl-require-identity "* ]]
if [[ ${LEGACY:-} == 1 ]]; then echo "legacy KL reference"; exit 1; fi
if [[ " $* " == *" --kl-allow-model-mismatch "* ]]; then echo "comparing different models"; fi
echo "$OUTPUT"
""")
        self.command.extend(["--no-speed", "--no-correctness", "--kl-base", "ref.bin"])
        self.gate(success=False)
        self.command.extend(["--max-kld", "0.01"])
        self.gate(OUTPUT="Mean    KLD:  0.010000")
        self.gate(OUTPUT="Mean KLD: -0.000001")
        self.assertIn("different models", self.gate("--kl-allow-model-mismatch", OUTPUT="Mean KLD: 0"))
        report = self.gate(LLAMA_ARG_CACHE_TYPE_K="turbo3", LLAMA_ARG_CACHE_TYPE_V="turbo3",
                           OUTPUT="Effective KV: q8_0/turbo3\nMean KLD: 0.0001")
        self.assertIn("q8_0/turbo3 (requested turbo3/turbo3)", report)
        for value in ("0.011", "-0.001", "NaN", "inf", "invalid", ""):
            self.gate(OUTPUT="Mean    KLD: " + value, success=False)
        self.gate(OUTPUT="Maximum KLD: 0", success=False)
        self.executable("llama-bench", 'touch "$0.ran"')
        self.command.remove("--no-speed")
        self.assertIn("unverified", self.gate("--update-baselines", "--kl-allow-model-mismatch", LEGACY="1", success=False))
        self.gate("--update-baselines", OUTPUT="Mean KLD: 1", success=False)
        self.assertFalse((self.bin / "llama-bench.ran").exists())

    def test_correctness(self):
        self.command.append("--no-speed")
        self.gate(success=False)
        self.executable("test-backend-ops", """
if [[ $4 == FLASH_ATTN_EXT ]]; then
    [[ hsk=128,hsv=128,type_K=turbo3,type_V=f16 =~ $6 ]]
fi
echo "  $COUNTS tests passed"
""")
        self.command.extend(["--backend", "Vulkan0", "--quick"])
        self.gate(COUNTS="2/2")
        for counts in ("0/0", "1/2", ""):
            self.gate(COUNTS=counts, success=False)
