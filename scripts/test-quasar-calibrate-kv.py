"""Model-free checks for the on-demand KV calibration and its acceptance criteria."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import struct
import sys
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
                  agreement=94, validation="validation", q8_gain=True, questions=False, budget=35, joint_kld=.02,
                  energy=False, duration=None):
        args = SimpleNamespace(binary="tool", model="model", ctx=4, chunks=1, calibration="train", winogrande=None,
                               validation=validation, device="CUDA0", gpu_layers=12, bench=None, kv_budget_pct=budget,
                               hellaswag=None, energy_gpu=None, usd_per_hour=None)
        validated = []

        def run(cmd, **kwargs):
            if "--version" in cmd:
                return SimpleNamespace(returncode=0, stdout="version: 1.1.1-dev (build 123, commit abcdef)\n")
            if "--save-all-logits" in cmd:
                data = struct.pack("=8siii36x4i", b"_qkld02_", 4, 32, 1, 1, 2, 3, int(cmd[-3] == "train"))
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
                kld = joint_kld if len(selected) > 1 else 0.02 if "7" in selected else 0.04
                log += f"Mean    KLD: {kld if selected and q8_gain else 0.06}\n"
                log += f"Same top p: {agreement if selected else 90} %\nMean PPL(Q) : 10"
            if "--hellaswag" in cmd:
                self.assertEqual(cmd[cmd.index("--hellaswag-tasks") + 1], "1")
                self.assertEqual(kwargs["env"].get("GGML_CUDA_Q8CACHE"), "0" if task_runs else None)
                task_runs.append(cmd)
                log += "\n1\t100.00000000%\t[0%, 100%]\n"
            elif "--winogrande" in cmd:
                self.assertEqual(cmd[cmd.index("-c") + 1], "1")
                self.assertEqual(cmd[cmd.index("-np") + 1], "4")
                self.assertEqual(cmd[-1].read_text(), "0,a _ b,x,y,1\n")
                prediction = 2 if "turbo5" in cmd or "--turbo-kv-q8-layers" in cmd else 1
                log += f"\n1\t0.0000\t -1.0  -2.0  {prediction}  1\n"
            elif "--save-all-logits" not in cmd:
                self.assertIn("--kl-require-identity", cmd)
                self.assertNotIn("--kl-allow-model-mismatch", cmd)
                if cmd[-1].name == "valid.bin":
                    validated.append(cmd)
            return SimpleNamespace(returncode=0, stdout=log)

        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run", run):
            if questions:
                args.winogrande = Path(tmp) / "held-out.csv"
                args.winogrande.write_text("0,a _ b,x,y,1\n")
            if energy:
                args.bench, args.energy_gpu, args.tune_decode, args.test_scale128 = "bench", "GPU", True, False
                args.hellaswag = Path(tmp) / "choices.txt"
                args.hellaswag.write_text("One plus two is\n2\none\ntwo\nthree\nfour\n")
                task_runs = []
                readings = iter([1000, 4000, 5000, 9000])
                helpers = {"board_counter": lambda gpu: nullcontext(readings.__next__)}
                if duration is not None:
                    args.usd_per_hour = 3.6

                    def measure_task(cmd, env, gpu):
                        trial = bool(task_runs)
                        return run(cmd, env=env).stdout, dict(seconds=duration if trial else 2,
                                                              joules=2 if trial else 4, vram_gb_seconds=8)

                    helpers["measure_task"] = measure_task

                def speed(args, pair, env):
                    cost = 90 if "GGML_CUDA_Q8CACHE" in env else 100
                    return dict(pp=100, tg=100, workload_joules=cost, gpu="GPU", build="rev")

                modules = {"quasar-bench-vram.py": helpers,
                           "quasar-efficiency.py": runpy.run_path(str(Path(__file__).with_name("quasar-efficiency.py")))}
                with patch.dict(tool["calibrate"].__globals__, speed=speed), patch("runpy.run_path", side_effect=lambda p: modules[Path(p).name]):
                    return tool["calibrate"](args, Path(tmp))
            result = tool["calibrate"](args, Path(tmp))
            self.assertEqual(len(validated), 1 if result["validation_candidate"] is None else 2)
            return result

    def test_question_veto(self):
        for kld in (.01, .03):
            result = self.calibrate(questions=True, balanced_kld=kld)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["recommended_flags"], ["--turbo-kv"])
            self.assertEqual(result["winogrande"]["losses"], 1)

    def test_question_pairs(self):
        parse = tool["winogrande_answers"]
        left = "1\t100.0\t -1.0 -2.0  1  1\n"
        right = "2\t50.0\t -2.0 -1.0  2  1\n"
        a = parse(left + right, 2)
        b = parse("1\t0.0\t -2 -1 2 1\n2\t50.0\t -1 -2 1 1\n", 2)
        report: dict = dict(accepted=True, recommended_env={"PREFILL": "1"}, validation_baseline={"flags": ["--turbo-kv"]})
        tool["check_answers"](report, a, b)
        self.assertTrue(report["accepted"])
        self.assertEqual(report["winogrande"]["gains"], 1)
        self.assertEqual(report["winogrande"]["losses"], 1)
        tool["check_answers"](report, a, [("1", False)] * 2)
        self.assertEqual(report["recommended_env"], {})
        with self.assertRaises(ValueError):
            tool["check_answers"](report, a, [("2", True)] * 2)
        for bad in (left, left + left, right + left, left.replace("-1.0", "nan") + right):
            with self.assertRaises(ValueError):
                parse(bad, 2)

    def test_four_choice(self):
        parse = tool["hellaswag_answers"]
        log = "1\t100.00000000%\t[0%, 100%]\n2\t50.00000000%\t[0%, 100%]\n3\t66.66666667%\t[0%, 100%]\n"
        self.assertEqual(parse(log, 3), [(1, True), (2, False), (3, True)])
        for bad in (log.replace("50.00000000", "0"), log.replace("66.66666667", "nan"), log.replace("3\t", "4\t")):
            with self.assertRaises(ValueError):
                parse(bad, 3)
        with self.assertRaises(ValueError):
            parse(log, 4)

    def test_efficiency_veto(self):
        result = self.calibrate(energy=True, duration=1)
        self.assertTrue(result["accepted"])
        efficiency = result["hellaswag"]["efficiency"]
        self.assertEqual(efficiency["metric"], "QIES")
        self.assertEqual(efficiency["metric_version"], "1.0")
        self.assertEqual(efficiency["candidate"]["binary_version"], "1.1.1-dev (build 123, commit abcdef)")
        self.assertAlmostEqual(efficiency["score"], 100 * 4 ** (1 / 3))
        self.assertAlmostEqual(efficiency["candidate"]["usd"], .001)
        self.assertEqual(efficiency["candidate"]["env"], {"GGML_CUDA_Q8CACHE": "0"})
        result = self.calibrate(energy=True, duration=3)
        self.assertGreater(result["hellaswag"]["efficiency"]["score"], 100)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["recommended_flags"], ["--turbo-kv"])
        self.assertEqual(result["recommended_env"], {})

    def test_task_energy(self):
        result = self.calibrate(energy=True)
        self.assertEqual(result["hellaswag"]["candidate_joules"], 4)
        self.assertEqual(result["hellaswag"]["baseline_joules"], 3)
        self.assertEqual(result["recommended_flags"], ["--turbo-kv"])
        self.assertEqual(result["recommended_env"], {})
        self.assertFalse(result["accepted"])
        answers = [(1, True), (2, False)]
        report: dict = dict(accepted=True, recommended_env={"X": "1"}, validation_baseline={"flags": ["base"]})
        tool["check_answers"](report, answers, answers, "hellaswag", [5, 6])
        self.assertEqual(report["hellaswag"]["baseline_correct_per_joule"], .2)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["recommended_env"], {})
        tool["check_answers"](report, answers, answers, "winogrande", [5, 4])
        self.assertTrue(report["winogrande"]["passed"])
        self.assertFalse(report["accepted"])
        with self.assertRaises(ValueError):
            tool["check_answers"](report, answers, answers, "hellaswag", [5, 0])

    def test_decode_tuning(self):
        args = SimpleNamespace(tune_decode=True, test_scale128=False, kv_budget_pct=35, energy_gpu=None)

        def measure(ref, *, pair=tool["PRESET"], env=None):
            return dict(kld=.02, agreement_pct=95, ppl=10, bytes=330, flags=pair)

        def speed(args, pair, env):
            return dict(pp=96 if "GGML_CUDA_FUSE_CHAIN" in env else 100,
                        tg=110 if "GGML_CUDA_FUSE_CHAIN" in env else 104 if env else 100, gpu="GPU", build="rev")

        with patch.dict(tool["tune"].__globals__, speed=speed):
            report = tool["tune"](args, measure, "train", "valid", 350)
        self.assertEqual(report["recommended_env"], {"GGML_CUDA_Q8CACHE": "0"})

    def test_speed(self):
        args = SimpleNamespace(bench="bench", model="model", device="CUDA0", ctx=512, gpu_layers="all", energy_gpu=None)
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

    def test_energy_device(self):
        gpu = "GPU-01234567-89ab-cdef-0123-456789abcdef"
        cmd = ["calibrate", "-m", "model", "--calibration", "train", "--validation", "valid",
               "--bench", "bench", "--energy-gpu", gpu]
        with patch.object(sys, "argv", cmd), patch.dict(os.environ, {}, clear=True):
            with patch.dict(tool["main"].__globals__, calibrate=lambda args, work: os.environ["CUDA_VISIBLE_DEVICES"]):
                with redirect_stdout(io.StringIO()) as out:
                    tool["main"]()
                self.assertEqual(json.loads(out.getvalue()), gpu)
            os.environ["CUDA_VISIBLE_DEVICES"] = "1"
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                tool["main"]()
            self.assertIn("CUDA_VISIBLE_DEVICES", err.getvalue())

    def test_energy_bench(self):
        helpers = runpy.run_path(str(Path(__file__).with_name("quasar-bench-vram.py")))
        readings = iter([1000, 9000, 12000, 16000])
        helpers["board_counter"] = lambda gpu: nullcontext(readings.__next__)
        lines = []
        for index, (kind, p, n) in enumerate([("prompt", 512, 0), ("generation", 0, 32)], 1):
            lines.extend(f"llama-bench: benchmark {index}/2: {kind} run {i}/4" for i in range(1, 5))
            lines.append(json.dumps(dict(n_prompt=p, n_gen=n, samples_ts=[1] * 4)))
        progress = "\n".join(lines)
        cmd = [sys.executable, "-c", f"import sys; print({progress!r}, file=sys.stderr); print('[]')"]
        with patch("runpy.run_path", return_value=helpers):
            rows, result = tool["energy_bench"](cmd, os.environ.copy(), "GPU", 512)
            self.assertEqual(rows, [])
            self.assertEqual(result["workload_joules"], 3)
            with self.assertRaisesRegex(ValueError, "bench failed"):
                tool["energy_bench"]([sys.executable, "-c", "import sys; sys.exit('bench failed')"], os.environ.copy(), "GPU", 512)

    def test_energy_tuning(self):
        args = SimpleNamespace(tune_decode=False, test_scale128=False, kv_budget_pct=35, energy_gpu="GPU")

        def measure(ref, *, pair=tool["PRESET"], env=None):
            return dict(bytes=320, kld=.03, agreement_pct=94, ppl=10, flags=pair)

        def tune(second, held_out=10):
            baseline = dict(pp=100, tg=100, workload_joules=100, gpu="GPU", build="rev")
            good = dict(baseline, pp=97, tg=97, workload_joules=97)
            runs = iter([good, dict(good, **second)])

            def speed(args, pair, env):
                if env or pair != tool["BALANCED"]:
                    return baseline
                return next(runs)

            def check(ref, **kwargs):
                result = measure(ref, **kwargs)
                if ref == "valid" and kwargs.get("pair") == tool["BALANCED"]:
                    result["ppl"] = held_out
                return result

            with patch.dict(tool["tune"].__globals__, speed=speed):
                return tool["tune"](args, check, "train", "valid", 350)

        self.assertEqual(tune({})["recommended_flags"], tool["BALANCED"])
        for change in (dict(pp=96), dict(tg=96), dict(workload_joules=98)):
            self.assertFalse(tune(change)["accepted"])
        self.assertEqual(tune({}, held_out=11)["recommended_flags"], tool["PRESET"])

    def test_tuning(self):
        args = SimpleNamespace(tune_decode=False, test_scale128=True, kv_budget_pct=35, energy_gpu=None)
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
        args = SimpleNamespace(tune_decode=False, test_scale128=True, kv_budget_pct=67, energy_gpu=None)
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

    def test_best_measured_prefix(self):
        self.assertEqual(self.calibrate(budget=40, joint_kld=.05)["recommended_flags"][-1], "7")
        self.assertEqual(self.calibrate(budget=40, joint_kld=.01)["recommended_flags"][-1], "3,7")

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
