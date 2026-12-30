#!/usr/bin/env python3
"""Calibrate KV precision or CUDA prefill against --turbo-kv. Write a JSON report to stdout."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import runpy
import statistics
import struct
import subprocess
import sys
import tempfile


def layout(log):
    layers = {}
    for index, types in re.findall(r"layer (\d+) KV: (\S+)", log):
        if int(index) in layers:
            raise ValueError("multiple KV allocations for the same layer")
        layers[int(index)] = types
    sizes = re.findall(r"(?:KV|rotation) buffer size = +[\d.]+ MiB \((\d+) bytes\)", log)
    total = sum(map(int, sizes))
    if not layers or not total:
        raise ValueError("missing KV layout or byte counts, check llama-perplexity version")
    return layers, total


def scores(log):
    def read(pattern):
        match = re.search(pattern, log)
        if not match or not math.isfinite(float(match[1])):
            raise ValueError(f"missing or invalid metric for {pattern}")
        return float(match[1])

    agreement = read(r"Same top p: +(\S+)")
    ppl = read(r"Mean PPL\(Q\) +: +(\S+)")
    if not 0 <= agreement <= 100 or ppl <= 0:
        raise ValueError("invalid top-token agreement or perplexity")
    return {"kld": read(r"Mean +KLD: +(\S+)"), "agreement_pct": agreement, "ppl": ppl}


def qualifies(base, candidate, budget):
    return (candidate["bytes"] <= budget and candidate["kld"] < base["kld"]
            and candidate["agreement_pct"] > base["agreement_pct"] and candidate["ppl"] <= base["ppl"])


def winogrande_answers(log, count):
    answers = []
    for line in log.splitlines():
        if not re.match(r"^\d+\t", line):
            continue
        index, _, left, right, prediction, gold = line.split()
        if (int(index) != len(answers) + 1 or prediction not in ("1", "2") or gold not in ("1", "2")
                or not all(math.isfinite(float(score)) for score in (left, right))):
            raise ValueError("invalid WinoGrande result")
        answers.append((gold, prediction == gold))
    if not count or len(answers) != count:
        raise ValueError(f"expected {count} WinoGrande results, got {len(answers)}")
    return answers


def hellaswag_answers(log, count):
    # llama-perplexity uses the same seeded order and prints cumulative accuracy.
    answers = []
    correct = 0
    for index, pct in re.findall(r"^(\d+)\t(\S+)%\t", log, re.MULTILINE):
        n = len(answers) + 1
        total = float(pct) * n / 100
        if (int(index) != n or not math.isfinite(total) or abs(total - round(total)) > 1e-4
                or round(total) - correct not in (0, 1)):
            raise ValueError("invalid HellaSwag result")
        answers.append((n, round(total) > correct))
        correct = round(total)
    if not count or len(answers) != count:
        raise ValueError(f"expected {count} HellaSwag results, got {len(answers)}")
    return answers


def check_answers(report, baseline, candidate, task="winogrande", joules=None, measurements=None):
    if not baseline or len(baseline) != len(candidate) or any(a[0] != b[0] for a, b in zip(baseline, candidate)):
        raise ValueError(f"{task} questions do not match")
    gains = sum(not a[1] and b[1] for a, b in zip(baseline, candidate))
    losses = sum(a[1] and not b[1] for a, b in zip(baseline, candidate))
    result = dict(total=len(baseline), baseline_correct=sum(a[1] for a in baseline),
                  candidate_correct=sum(b[1] for b in candidate), gains=gains, losses=losses,
                  passed=gains >= losses)
    if joules is not None:
        for name, energy in zip(("baseline", "candidate"), joules):
            if not 0 < energy < math.inf:
                raise ValueError("invalid task energy measurement")
            result[name + "_joules"] = energy
            result[name + "_correct_per_joule"] = result[name + "_correct"] / energy
        result["passed"] &= result["candidate_correct_per_joule"] >= result["baseline_correct_per_joule"]
    if measurements is not None:
        compare = runpy.run_path(str(Path(__file__).with_name("quasar-efficiency.py")))["compare"]
        result["efficiency"] = compare(*measurements)
        result["passed"] &= result["efficiency"]["passed"]
    report[task] = result
    if not result["passed"]:
        report["accepted"] = False
        report["recommended_flags"] = report["validation_baseline"]["flags"]
        if "recommended_env" in report:
            report["recommended_env"] = {}
    return report


PRESET = ("turbo6", "turbo4")
BALANCED = ("turbo5", "turbo5")


def energy_bench(cmd, env, gpu, ctx):
    helpers = runpy.run_path(str(Path(__file__).with_name("quasar-bench-vram.py")))
    log = io.StringIO()
    # Drain progress live. Keep stdout off the pipe so a full buffer cannot stall the counter.
    with helpers["board_counter"](gpu) as counter, tempfile.TemporaryFile(mode="w+") as out:
        with subprocess.Popen([*cmd, "--progress", "-oe", "jsonl"], env=env, stdout=out,
                              stderr=subprocess.PIPE, text=True, errors="replace") as proc:
            try:
                energy = helpers["measure_energy"](proc.stderr, log, counter, (ctx, 32), 4)
            except (ValueError, KeyError, TypeError) as error:
                proc.kill()
                raise ValueError(f"{error}\n{log.getvalue()[-1500:]}") from error
            except BaseException:
                proc.kill()
                raise
        if proc.returncode:
            raise ValueError(f"llama-bench failed ({proc.returncode})\n{log.getvalue()[-1500:]}")
        out.seek(0)
        energy["workload_joules"] = ctx * energy["prefill_joules_per_token"] + 32 * energy["decode_joules_per_token"]
        return json.load(out), energy


def speed(args, pair, env):
    k, v = pair
    ctx = str(args.ctx)
    ngl = "-1" if args.gpu_layers == "all" else str(args.gpu_layers)
    cmd = [args.bench, "-m", args.model, "-dev", args.device, "-ngl", ngl, "-fa", "on",
           "-b", ctx, "-ub", ctx, "-p", ctx, "-n", "32", "-ctk", k, "-ctv", v, "-r", "4", "-o", "json"]
    env = dict(os.environ, TURBO_LAYER_ADAPTIVE="0", TURBO_AUTO_ASYMMETRIC="0", **env)
    energy = {}
    if args.energy_gpu:
        rows, energy = energy_bench(cmd, env, args.energy_gpu, args.ctx)
    else:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
        if result.returncode:
            raise ValueError(f"llama-bench failed ({result.returncode})\n{result.stderr[-1500:]}")
        rows = json.loads(result.stdout)
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("expected prompt and decode results")
    times = {}
    identity = None
    for row in rows:
        if not isinstance(row, dict) or (
            row.get("devices"), row.get("n_batch"), row.get("n_ubatch"), row.get("flash_attn")
        ) != (args.device, args.ctx, args.ctx, 1):
            raise ValueError("unexpected device, batch size or flash attention setting")
        if (row.get("type_k"), row.get("type_v")) != (k, v):
            raise ValueError("unexpected effective benchmark cache types")
        current = (row.get("gpu_info"), row.get("build_commit"))
        if not all(isinstance(value, str) and value for value in current) or (identity and current != identity):
            raise ValueError("missing or inconsistent GPU or build identity")
        identity = current
        samples = row.get("samples_ts")
        if not isinstance(samples, list) or len(samples) != 4 or not all(
                type(x) in (int, float) and 0 < x < math.inf for x in samples):
            raise ValueError("invalid benchmark samples")
        key = (row.get("n_prompt"), row.get("n_gen"))
        times[key] = statistics.median(samples)
    if identity is None or times.keys() != {(args.ctx, 0), (0, 32)}:
        raise ValueError("unexpected benchmark workload")
    return {"pp": times[args.ctx, 0], "tg": times[0, 32], "gpu": identity[0], "build": identity[1], **energy}


def tune(args, measure, train, valid, budget):
    # Keep the rounding experiment independent of the default-precision recommendation.
    modes = {
        "default": {},
        "prefill": {"GGML_CUDA_PREFILL_OPT": "1"},
        # Test activation reuse independently of the J128 and gated delta net schedules.
        "activation": {"GGML_CUDA_PREFILL_OPT": "0", "GGML_CUDA_FWHT_MMQ": "1", "GGML_CUDA_FWHT_MMQ_GLU": "1"},
    }
    if args.tune_decode:
        modes = {
            "default": {},
            "no_q8_reuse": {"GGML_CUDA_Q8CACHE": "0"},
            "no_chain": {"GGML_CUDA_FUSE_CHAIN": "0"},
        }
    if args.test_scale128:
        modes["scale128"] = dict(modes["prefill"], GGML_CUDA_MMQ_SCALE128="1")
    pairs = [PRESET, BALANCED]
    if args.kv_budget_pct > 35:
        pairs.extend([("turbo6", "turbo5"), ("turbo6", "turbo6"), ("q8_0", "q8_0")])
    trials: list[dict] = []
    for mode, env in modes.items():
        for pair in pairs:
            trial = measure(train, pair=pair, env=env)
            trials.append(dict(trial, mode=mode, pair=pair, env=env, runs=[]))
    base = trials[0]
    reference = measure(valid)
    if max(reference["bytes"], base["bytes"]) > budget:
        raise ValueError("Turbo6/Turbo4 exceeds the KV budget")

    for order in (trials, reversed(trials)):
        for trial in order:
            if trial["bytes"] <= budget:
                trial["runs"].append(speed(args, trial["pair"], trial["env"]))

    if len({(r["gpu"], r["build"]) for t in trials for r in t["runs"]}) != 1:
        raise ValueError("benchmark hardware or build changed between runs")

    def faithful(original, trial):
        return (trial["bytes"] <= budget and trial["kld"] <= original["kld"]
                and trial["agreement_pct"] >= original["agreement_pct"] and trial["ppl"] <= original["ppl"])

    def improves(run, ref):
        if run["tg"] < ref["tg"] * .97 or run["pp"] < ref["pp"] * .97:
            return False
        if args.energy_gpu:
            return run["workload_joules"] <= ref["workload_joules"] * .97
        metric = "tg" if args.tune_decode else "pp"
        return run[metric] >= ref[metric] * 1.03

    def rank(trial):
        if args.energy_gpu:
            return sum(r["workload_joules"] for r in trial["runs"]), trial["kld"]
        if args.tune_decode:
            return -sum(r["tg"] for r in trial["runs"]), trial["kld"]
        return trial["kld"], -sum(r["pp"] for r in trial["runs"])

    def assess(experimental):
        candidates = []
        for trial in trials:
            if (trial["mode"] == "scale128") != experimental:
                continue
            if faithful(base, trial) and all(improves(run, ref) for run, ref in zip(trial["runs"], base["runs"])):
                candidates.append(trial)
        if not candidates:
            return None
        winner = min(candidates, key=rank)
        checked = measure(valid, pair=winner["pair"], env=winner["env"])
        return dict(checked, env=winner["env"], passed=faithful(reference, checked))

    candidate = assess(False)
    accepted = bool(candidate and candidate["passed"])
    return {"trials": trials, "validation_baseline": reference, "validation_candidate": candidate,
            "scale128_candidate": assess(True) if args.test_scale128 else None, "accepted": accepted,
            "recommended_flags": (candidate if accepted else reference)["flags"],
            "recommended_env": candidate["env"] if accepted else {}}


def calibrate(args, work):
    tasks = []
    if args.winogrande:
        # Keep the exact same questions for both profiles, even during long searches.
        dataset = work / "winogrande.csv"
        data = args.winogrande.read_bytes()
        count = sum(bool(line.strip()) for line in data.splitlines())
        if not count:
            raise ValueError("empty WinoGrande input")
        dataset.write_bytes(data)
        tasks.append(("winogrande", dataset, count, winogrande_answers))
    if args.hellaswag:
        lines = args.hellaswag.read_text(encoding="utf-8").splitlines()
        if (not lines or len(lines) % 6 or any(not line.strip() for line in lines)
                or any(label not in ("0", "1", "2", "3") for label in lines[1::6])):
            raise ValueError("expected six lines per HellaSwag task and a label from 0 to 3")
        dataset = work / "hellaswag.txt"
        dataset.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tasks.append(("hellaswag", dataset, len(lines) // 6, hellaswag_answers))

    ctx = str(args.ctx)
    cmd = [args.binary, "-m", args.model, "--fit", "off", "-fa", "on", "-lv", "5",
           "-b", ctx, "-ub", ctx, "--chunks", str(args.chunks), "--kv-layer-adaptive", "0",
           "-dev", args.device, "-ngl", str(args.gpu_layers)]

    def run(*options, env=None, context=ctx, measure_task=None):
        command = [*cmd, "-c", context, *options]
        environment = dict(os.environ, **(env or {}))
        if measure_task:
            return measure_task(command, environment, args.energy_gpu)
        result = subprocess.run(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace")
        if result.returncode:
            raise ValueError(f"llama-perplexity failed ({result.returncode})\n{result.stdout[-1500:]}")
        return result.stdout

    def reference(text, name):
        path = work / name
        log = run("-ctk", "f16", "-ctv", "f16", "-f", text, "--save-all-logits", path)
        layers, size = layout(log)
        if set(layers.values()) != {"f16/f16"}:
            raise ValueError("expected F16 keys and values")
        # Compare the actual scored inputs, including when two files share a prefix.
        with path.open("rb") as f:
            magic, context, _, chunks = struct.unpack("=8siii", f.read(20))
            if (magic, context, chunks) != (b"_qkld02_", args.ctx, args.chunks):
                raise ValueError("incompatible reference or insufficient input for requested chunks")
            f.seek(56)
            tokens = {f.read(4 * context) for _ in range(chunks)}
        return path, layers.keys(), size, tokens

    train, layers, f16, tokens = reference(args.calibration, "train.bin")
    valid, other, size, held_out = reference(args.validation, "valid.bin")
    if layers != other or f16 != size or not tokens.isdisjoint(held_out):
        raise ValueError("need distinct calibration and validation samples with matching F16 layouts")
    budget = f16 * args.kv_budget_pct // 100
    layouts = {}

    def measure(ref, selected=(), *, pair=PRESET, env=None):
        options = ["--turbo-kv"] if pair == PRESET else ["-ctk", pair[0], "-ctv", pair[1], "--kv-auto-asym", "off"]
        if selected:
            options += ["--turbo-kv-q8-layers", ",".join(map(str, sorted(selected)))]
        log = run(*options, "--kl-divergence", "--kl-require-identity", "--kl-divergence-base", ref, env=env)
        actual, total = layout(log)
        default = "/".join(pair)
        if actual != {i: "q8_0/turbo4" if i in selected else default for i in layers}:
            raise ValueError("effective KV layout differs from requested profile")
        layouts[tuple(options)] = actual
        return dict(scores(log), bytes=total, flags=options)

    def finish(report):
        if not tasks or not report["accepted"]:
            return report

        if args.energy_gpu:
            helpers = runpy.run_path(str(Path(__file__).with_name("quasar-bench-vram.py")))
        if args.usd_per_hour is not None:
            version = subprocess.run([args.binary, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     encoding="utf-8", errors="replace", check=True).stdout
            build = re.search(r"^version: (.+)$", version, re.MULTILINE)
            if not build:
                raise ValueError("missing llama-perplexity build version for QIES")
        for task, dataset, count, parse in tasks:
            answers = []
            joules = []
            measurements = [] if args.usd_per_hour is not None else None
            if measurements is not None:
                digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
            for name in ("baseline", "candidate"):
                profile = report["validation_" + name]
                # llama-perplexity multiplies context by the number of parallel sequences.
                flags = profile["flags"]
                options = [*flags, "--" + task, "--" + task + "-tasks", str(count), "-np", "4", "-f", dataset]
                kwargs = dict(context=str(args.ctx // 4), env=profile.get("env"))
                if measurements is not None:
                    log, stats = run(*options, **kwargs, measure_task=helpers["measure_task"])
                    joules.append(stats["joules"])
                elif args.energy_gpu:
                    with helpers["board_counter"](args.energy_gpu) as counter:
                        start = counter()
                        log = run(*options, **kwargs)
                        joules.append((counter() - start) / 1000)
                else:
                    log = run(*options, **kwargs)
                actual, total = layout(log)
                if actual != layouts[tuple(flags)] or total > budget:
                    raise ValueError(f"unexpected {task} KV layout or budget")
                answers.append(parse(log, count))
                if measurements is not None:
                    measurements.append(dict(
                        name="Quasar " + name, model=report["model"], hardware=args.energy_gpu,
                        binary=args.binary, binary_version=build[1], flags=flags, env=profile.get("env", {}),
                        workload=f"{task}:{digest}:ctx={args.ctx}:np=4", tasks=count,
                        correct=sum(ok for _, ok in answers[-1]), latency_metric="cold_batch",
                        latency_ms=stats["seconds"] * 1000, usd_per_hour=args.usd_per_hour,
                        usd=stats["seconds"] * args.usd_per_hour / 3600, **stats))
            check_answers(report, *answers, task, joules if args.energy_gpu else None, measurements)
        return report

    report = {"model": str(Path(args.model).resolve()), "device": args.device,
              "gpu_layers": args.gpu_layers, "ctx": args.ctx, "chunks": args.chunks,
              "f16_bytes": f16, "budget_bytes": budget}
    if args.bench:
        report["tune_decode"] = args.tune_decode
        if args.energy_gpu:
            report["energy_gpu"] = args.energy_gpu
        return finish(dict(report, **tune(args, measure, train, valid, budget)))

    baseline = measure(train)
    if baseline["bytes"] > budget:
        raise ValueError("Turbo6/Turbo4 exceeds the KV budget")
    balanced = measure(train, pair=BALANCED)

    singles = {}
    for i in layers:
        singles[i] = trial = measure(train, [i])
        print(f"layer {i}: KLD {trial['kld']:.6f}", file=sys.stderr, flush=True)

    # Rank on calibration only. Measure combined allocations because layers share rotation buffers.
    trials = {i: trial["kld"] for i, trial in singles.items()}
    ranked = sorted((i for i in trials if trials[i] < baseline["kld"]), key=trials.__getitem__)
    choices = [([i], singles[i]) for i in ranked if singles[i]["bytes"] <= budget]
    lo, hi = 0, len(ranked)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        trial = singles[ranked[0]] if mid == 1 else measure(train, ranked[:mid])
        if trial["bytes"] <= budget:
            lo = mid
            if mid > 1:
                choices.append((ranked[:mid], trial))
        else:
            hi = mid - 1

    # Extra upgrades can increase KL even when each layer helped in isolation.
    selected, hybrid = min(choices, key=lambda item: (item[1]["kld"], item[1]["bytes"]), default=([], None))
    # Choose once on calibration data. Never try the runner-up on the held-out sample.
    winner = min((p for p in (baseline, balanced, hybrid) if p and p["bytes"] <= budget),
                 key=lambda p: p["kld"])
    base = measure(valid)
    candidate = None
    if winner is balanced:
        candidate = measure(valid, pair=BALANCED)
    elif winner is hybrid:
        candidate = measure(valid, selected)
    accepted = bool(candidate and qualifies(base, candidate, budget))
    return finish({
        **report, "calibration_baseline": baseline, "layer_kld": trials,
        "calibration_balanced": balanced, "calibration_hybrid": hybrid,
        "validation_baseline": base, "validation_candidate": candidate, "accepted": accepted,
        "recommended_flags": candidate["flags"] if accepted else base["flags"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--winogrande", type=Path, help="reject a recommendation if it loses correct answers on this held-out CSV")
    parser.add_argument("--hellaswag", type=Path, help="also check a labeled four-choice file in llama-perplexity format")
    parser.add_argument("--binary", default="llama-perplexity")
    parser.add_argument("--device", default="CUDA0", help="CUDA device or none for CPU")
    parser.add_argument("-ngl", "--gpu-layers", type=int, help="GPU layers for partial offload (default: all)")
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--kv-budget-pct", type=int, default=35, help="max KV bytes as a percentage of F16 (35-100)")
    parser.add_argument("--bench", help="llama-bench path for CUDA prefill and uniform KV tuning instead of layer search")
    parser.add_argument("--energy-gpu", help="with --bench, minimize board joules on this physical GPU UUID")
    parser.add_argument("--usd-per-hour", type=float, help="calculate QIES using the whole-host hourly price and --energy-gpu")
    parser.add_argument("--test-scale128", action="store_true", help="also evaluate experimental activation rounding")
    parser.add_argument("--tune-decode", action="store_true", help="with --bench, compare decode activation reuse and operation fusion")
    args = parser.parse_args()
    if not 35 <= args.kv_budget_pct <= 100:
        parser.error("--kv-budget-pct must be between 35 and 100")
    if args.test_scale128 and not args.bench:
        parser.error("--test-scale128 requires --bench")
    if args.tune_decode and (not args.bench or args.test_scale128):
        parser.error("--tune-decode requires --bench without --test-scale128")
    if args.usd_per_hour is not None:
        if not (0 < args.usd_per_hour < math.inf and args.energy_gpu and (args.winogrande or args.hellaswag)):
            parser.error("--usd-per-hour requires a positive finite rate, --energy-gpu and a graded dataset")
    if args.energy_gpu is not None:
        if not args.bench or args.device != "CUDA0":
            parser.error("--energy-gpu requires --bench and logical device CUDA0")
        if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", args.energy_gpu):
            parser.error("--energy-gpu requires a full GPU UUID from nvidia-smi -L")
        if os.environ.get("CUDA_VISIBLE_DEVICES", args.energy_gpu) != args.energy_gpu:
            parser.error("unset CUDA_VISIBLE_DEVICES or set it to the same GPU UUID")
        os.environ["CUDA_VISIBLE_DEVICES"] = args.energy_gpu
    if args.bench:
        if not re.fullmatch(r"CUDA[0-9]+", args.device) or args.gpu_layers == 0:
            parser.error("--bench requires CUDA offload")
        knobs = ("PREFILL_OPT", "MMQ_SCALE128", "FWHT_MMQ", "FWHT_MMQ_GLU", "GDN_L8P", "PTQ1_J128")
        if args.tune_decode:
            knobs += ("Q8CACHE", "FUSE_CHAIN")
        for knob in knobs:
            if "GGML_CUDA_" + knob in os.environ:
                parser.error(f"unset GGML_CUDA_{knob} for tuning")
    if args.gpu_layers is None:
        args.gpu_layers = 0 if args.device == "none" else "all"
    elif args.gpu_layers < 0 or (args.device == "none" and args.gpu_layers):
        parser.error("invalid GPU layer count for selected device")
    if args.ctx < 2 or args.chunks < 1:
        parser.error("need --ctx >= 2 and --chunks >= 1")
    if (args.winogrande or args.hellaswag) and args.ctx < 4:
        parser.error("answer checks need --ctx >= 4")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(calibrate(args, Path(tmp)), indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError, struct.error, subprocess.SubprocessError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
