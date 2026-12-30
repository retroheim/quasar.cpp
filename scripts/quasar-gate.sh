#!/usr/bin/env bash
# quasar.cpp QIES, correctness and speed gate. Run it after every upstream sync and before
# landing a feature branch on prism.
#
# Usage:
#   scripts/quasar-gate.sh [options]
#
# Options:
#   --build <dir>          build directory with bin/ (default: build)
#   --backend <list>       comma-separated: Vulkan0, CUDA0, CPU, ... (default: Vulkan0 if present, else CPU)
#   --quick                smaller test-backend-ops subsets (FLASH_ATTN_EXT head size 128 only)
#   --no-correctness       skip the test suite
#   --no-speed             skip the benchmark
#   --efficiency <json>    check Quasar Intelligence Efficiency Score (QIES) against the baseline (100)
#   --model <gguf>         model for speed and KLD checks (default: $QUASAR_GATE_MODEL, else a generated tiny model)
#   --kl-base <file>       compare with fingerprinted Quasar logits (512 context, requires --model)
#   --kl-allow-model-mismatch  compare different weights with a matching tokenizer
#   --max-kld <value>      maximum mean KL divergence, required with --kl-base
#   --threshold <pct>      allowed speed regression before failing (default: 5); without a real
#                          model the generated tiny model is too noisy, so speed only warns
#   --peer-bench <path>    gate F16 and Q8 against another llama-bench (requires --model)
#   --reps <n>             llama-bench repetitions (default: 5)
#   --update-baselines     write the measured speeds as the new baseline instead of comparing
#   --baseline-dir <dir>   default: bench/baselines
#   --log-dir <dir>        default: <build>/quasar-gate-logs
#   --dry-run              print the commands without running them
#
# Exit status is non-zero if any required check fails. Markdown goes to stdout and logs to --log-dir.
#
# Speed baselines are per host, backend and model: bench/baselines/<host>-<backend>-<model>.json.

set -uo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT" || exit 1

build="build"
backends=""
quick=0
do_correct=1
do_speed=1
efficiency=""
model="${QUASAR_GATE_MODEL:-}"
kl_base=''
kl_args=()
max_kld=''
threshold=5
reps=5
peer=""
update=0
baseline_dir="bench/baselines"
log_dir=""
dry=0

while [ $# -gt 0 ]; do
    case "$1" in
        --build)            build="$2"; shift 2 ;;
        --backend)          backends="$2"; shift 2 ;;
        --quick)            quick=1; shift ;;
        --no-correctness)   do_correct=0; shift ;;
        --no-speed)         do_speed=0; shift ;;
        --efficiency)       efficiency="${2:?expected a paired benchmark JSON path}"; shift 2 ;;
        --model)            model="$2"; shift 2 ;;
        --kl-base)          kl_base="$2"; shift 2 ;;
        --kl-allow-model-mismatch) kl_args=("$1"); shift ;;
        --max-kld)          max_kld="$2"; shift 2 ;;
        --threshold)        threshold="$2"; shift 2 ;;
        --peer-bench)       peer="$2"; shift 2 ;;
        --reps)             reps="$2"; shift 2 ;;
        --update-baselines) update=1; shift ;;
        --baseline-dir)     baseline_dir="$2"; shift 2 ;;
        --log-dir)          log_dir="$2"; shift 2 ;;
        --dry-run)          dry=1; shift ;;
        -h|--help)          sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

if [ -n "$kl_base$max_kld${kl_args[*]}" ] && { [ -z "$kl_base" ] || [ -z "$max_kld" ] || [ -z "$model" ]; }; then
    echo "KLD requires --kl-base, --max-kld and --model" >&2
    exit 2
fi

if [ -n "$peer" ] && { [ -z "$model" ] || [ "$do_speed" = 0 ] || [ "$update" = 1 ]; }; then
    echo "--peer-bench requires --model and speed comparison without --update-baselines" >&2
    exit 2
fi

bin="$build/bin"
log_dir="${log_dir:-$build/quasar-gate-logs}"
host="$(hostname -s 2> /dev/null || echo host)"

if [ "$dry" = "0" ]; then
    if [ "$do_correct" = 1 ] || [ "$do_speed" = 1 ] || [ -n "$kl_base" ]; then
        [ -d "$bin" ] || { echo "no $bin; build first or pass --build" >&2; exit 2; }
    fi
    mkdir -p "$log_dir" || exit 1
fi

have() { [ -x "$bin/$1" ]; }

if [ -z "$backends" ]; then
    if [ "$do_correct" = 0 ] && [ "$do_speed" = 0 ] && [ -z "$kl_base" ]; then
        backends="offline"
    elif [ "$dry" = "0" ] && have test-backend-ops && "$bin/test-backend-ops" -o ADD -b Vulkan0 2>&1 | grep -q "Backend Vulkan0"; then
        backends="Vulkan0"
    else
        backends="CPU"
    fi
fi
IFS=',' read -r -a backend_list <<< "$backends"

failures=0
checks=0
report_rows=()

# markdown table row; escape | inside cells
row() { report_rows+=("| ${1//|/\\|} | $2 | ${3//|/\\|} |"); }

# run <log-name> <cmd...>: run (or print) a command, log output, return its status
run() {
    local name="$1"; shift
    if [ "$dry" = "1" ]; then
        echo "+ $*" >&2
        return 0
    fi
    checks=$((checks + 1))
    "$@" > "$log_dir/$name.log" 2>&1
}

# summarize test-backend-ops output: sum of "N/M tests passed" lines
tbo_counts() {
    awk '/tests passed/ { split($1, a, "/"); p += a[1]; t += a[2] } END { printf "%d/%d", p, t }' "$1"
}

# ---- correctness ------------------------------------------------------------

check_tbo() {
    local backend="$1" op="$2" filter="${3:-}" label log rc counts
    label="test-backend-ops $op${filter:+ ($filter)}"
    log="tbo-$backend-$op${filter:+-f}"
    local args=(-b "$backend" -o "$op")
    [ -n "$filter" ] && args+=(-p "$filter")
    run "$log" "$bin/test-backend-ops" "${args[@]}"
    rc=$?
    [ "$dry" = "1" ] && return
    counts="$(tbo_counts "$log_dir/$log.log")"
    if [ "$rc" -ne 0 ] || [ "${counts%/*}" != "${counts#*/}" ] || [ "${counts:-0/0}" = "0/0" ] || grep -q "FAIL" "$log_dir/$log.log"; then
        row "$backend · $label" "**FAIL**" "$counts passed, see $log.log"
        failures=$((failures + 1))
    else
        row "$backend · $label" "ok" "$counts"
    fi
}

check_bin() {
    local label="$1" log="$2"; shift 2
    local exe="$1"
    if [ "$dry" = "0" ] && ! have "$exe"; then
        row "$label" "skip" "$exe not built"
        return
    fi
    shift
    run "$log" "$bin/$exe" "$@"
    local rc=$?
    [ "$dry" = "1" ] && return
    if [ "$rc" -ne 0 ] || grep -q 'Summary: all 0 test(s) passed' "$log_dir/$log.log"; then
        row "$label" "**FAIL**" "exit $rc, see $log.log"
        failures=$((failures + 1))
    else
        row "$label" "ok" "$(grep -Eio '[0-9]+/[0-9]+ (tests )?passed|all tests? (ok|passed)|OK' "$log_dir/$log.log" | tail -1)"
    fi
}

correctness() {
    local initial_checks=$checks
    local fa_filter='type_K=(f16|q8_0|q4_0|turbo[2-6](_0)?),'
    [ "$quick" = "1" ] && fa_filter="hsk=128,.*$fa_filter"
    local b
    for b in "${backend_list[@]}"; do
        if [ "$b" != "CPU" ]; then
            if [ "$dry" = 0 ] && ! have test-backend-ops; then
                row "$b" "**FAIL**" "test-backend-ops not built"
                failures=$((failures + 1))
                continue
            fi
            check_tbo "$b" FLASH_ATTN_EXT "$fa_filter"
            local op
            for op in MUL_MAT MUL_MAT_ID GET_ROWS CPY SET_ROWS TURBO_WHT GATED_DELTA_NET; do
                check_tbo "$b" "$op"
            done
            check_tbo "$b" MUL_MAT_ID "table=1"
        fi
        if have test-llama-archs || [ "$dry" = "1" ]; then
            local archs_args=(-b "$b")
            if [ "$dry" = "0" ] && "$bin/test-llama-archs" -h 2>&1 | grep -qE '^ *-r'; then
                local rt="$log_dir/residency-$b"
                mkdir -p "$rt"
                check_bin "$b · test-llama-archs -r (expert residency)" "archs-r-$b" test-llama-archs -r "$rt" -b "$b"
            fi
            check_bin "$b · test-llama-archs" "archs-$b" test-llama-archs "${archs_args[@]}"
        fi
    done
    check_bin "test-turbo-quant" "turbo-quant" test-turbo-quant
    check_bin "test-kv-cache" "kv-cache" test-kv-cache
    check_bin "test-quantize-fns" "quantize-fns" test-quantize-fns
    check_bin "test-arg-parser" "arg-parser" test-arg-parser
    check_bin "test-expert-residency" "expert-residency" test-expert-residency
    if [ "$checks" = "$initial_checks" ] && [ "$dry" = 0 ]; then
        row "correctness" "**FAIL**" "no tests ran"
        failures=$((failures + 1))
    fi
}

# ---- quality and speed ------------------------------------------------------------------

quality() {
    local b log mean types effective k="${LLAMA_ARG_CACHE_TYPE_K:-f16}" v="${LLAMA_ARG_CACHE_TYPE_V:-f16}"
    for b in "${backend_list[@]}"; do
        local dev_args=(-dev "$b" -ngl 99)
        [ "$b" = "CPU" ] && dev_args=(-dev none -ngl 0)
        log="kld-$b"
        types="requested $k/$v"
        if run "$log" "$bin/llama-perplexity" -m "$model" "${dev_args[@]}" -c 512 -b 512 -ub 512 \
                -fa on -ctk "$k" -ctv "$v" --kl-divergence --kl-require-identity --kl-divergence-base "$kl_base" "${kl_args[@]}"; then
            [ "$dry" = "1" ] && continue
            if grep -q 'comparing different models' "$log_dir/$log.log"; then
                row "$b · KL reference" "note" "different models, matching tokenizer"
            fi
            effective="$(sed -n 's/^Effective KV: //p' "$log_dir/$log.log")"
            if [ "$effective" = "$k/$v" ]; then
                types="$effective"
            elif [ -n "$effective" ]; then
                types="$effective (requested $k/$v)"
            fi
            if mean="$(python3 - "$log_dir/$log.log" "$max_kld" <<'PY'
import math, re, sys

with open(sys.argv[1]) as log:
    values = re.findall(r"\bMean\s+KLD:\s+(\S+)", log.read())
if len(values) != 1:
    sys.exit("expected one mean KLD")
mean, limit = float(values[0]), float(sys.argv[2])
print(values[0])
# Quantized log probabilities can put a self-comparison one printed unit below zero.
sys.exit(not (0 <= limit < math.inf and -0.000001 <= mean <= limit))
PY
)"; then
                row "$b · KLD $types" "ok" "$mean <= $max_kld"
                continue
            fi
        else
            mean=""
            if grep -q 'legacy KL reference' "$log_dir/$log.log"; then
                row "$b · KLD $types" "**FAIL**" "unverified reference, regenerate with Quasar"
                failures=$((failures + 1))
                continue
            elif grep -q 'mismatch with KL reference' "$log_dir/$log.log"; then
                row "$b · KLD $types" "**FAIL**" "reference identity mismatch, see $log.log"
                failures=$((failures + 1))
                continue
            fi
        fi
        row "$b · KLD $types" "**FAIL**" "mean ${mean:-unavailable}, limit $max_kld, see $log.log"
        failures=$((failures + 1))
    done
}

speed_model() {
    if [ -n "$model" ]; then
        echo "$model"
        return
    fi
    local dir="$log_dir/models"
    local gen="$dir/llama-dense.gguf"
    if [ ! -f "$gen" ]; then
        mkdir -p "$dir"
        "$bin/test-llama-archs" -a '^llama$' -o "$dir" > "$log_dir/gen-model.log" 2>&1 || true
    fi
    [ -f "$gen" ] && echo "$gen"
}

speed() {
    if ! have llama-bench && [ "$dry" = "0" ]; then
        row "speed" "**FAIL**" "llama-bench not built"
        failures=$((failures + 1))
        return
    fi
    local m tag
    if [ "$dry" = "1" ]; then
        m="${model:-<generated tiny llama model>}"
    else
        m="$(speed_model)"
        if [ -z "$m" ]; then
            row "speed" "**FAIL**" "no model: set QUASAR_GATE_MODEL or --model"
            failures=$((failures + 1))
            return
        fi
    fi
    tag="$(basename "$m" .gguf)"
    tag="${tag//[^A-Za-z0-9._-]/_}"
    local synthetic=""
    [ -z "$model" ] && synthetic=" (synthetic, report only)"

    local b kv
    for b in "${backend_list[@]}"; do
        local dev_args=(-dev "$b" -ngl 99)
        [ "$b" = "CPU" ] && dev_args=(-dev none -ngl 0)
        [ -n "${LLAMA_ARG_THREADS:-}" ] && dev_args+=(-t "$LLAMA_ARG_THREADS")
        local out="$log_dir/bench-$b.jsonl" peer_out="" exe dest
        local -a executables=("$bin/llama-bench")
        [ -z "$peer" ] || executables+=("$peer")
        dest="$out"
        for exe in "${executables[@]}"; do
            if [ "$dry" = "0" ]; then
                : > "$dest" || exit 1
                : > "${dest%.jsonl}.err" || exit 1
            fi
            for kv in f16 q8_0 turbo3; do
                [ "$dest" = "$out" ] || [ "$kv" != turbo3 ] || continue
                local args=(-m "$m" "${dev_args[@]}" -fa 1 -p 512 -n 128 -r "$reps" -ctk "$kv" -ctv "$kv" -o jsonl)
                if [ "$dry" = "1" ]; then
                    echo "+ $exe ${args[*]}" >&2
                    continue
                fi
                "$exe" "${args[@]}" >> "$dest" 2>> "${dest%.jsonl}.err" || echo "{\"failed\": \"$kv\"}" >> "$dest"
            done
            dest="$log_dir/peer-$b.jsonl"
        done
        [ -z "$peer" ] || peer_out="$dest"
        [ "$dry" = "1" ] && continue

        local base_file="$baseline_dir/$host-$b-$tag.json"
        local verdict
        if ! verdict="$(python3 - "$out" "$base_file" "$threshold" "$update" "$host" "$b" "$m" "$(git rev-parse --short HEAD)" "$peer_out" <<'PY'
import datetime, json, math, os, sys, tempfile

out, base_file, thr, update, host, backend, model, commit, peer = sys.argv[1:]
thr = float(thr)
if not 0 <= thr < math.inf:
    sys.exit("invalid speed threshold")

def validate(scores, expected):
    if scores.keys() != expected or not all(0 < v < math.inf for v in scores.values()):
        sys.exit("incomplete, mismatched or invalid speed results")

def compare(key, value, ref):
    delta = 100 * (value / ref - 1)
    status = "fail" if delta < -thr and not math.isclose(delta, -thr, abs_tol=1e-12) else "ok"
    print(f"ROW|{key}|{value:.2f}|{delta:+.1f}% vs {ref:.2f}|{status}")

def read_results(out):
    cur, configs = {}, {}
    with open(out) as results:
        for line in results:
            if not line.strip():
                continue
            r = json.loads(line)
            if "failed" in r:
                sys.exit(f"benchmark failed for {r['failed']}")
            test = {(512, 0): "pp512", (0, 128): "tg128"}[r["n_prompt"], r["n_gen"]]
            key = f"{test} {r['type_k']}/{r['type_v']}"
            if key in cur:
                sys.exit(f"duplicate speed result for {key}")
            if peer:
                fields = ("model_n_params", "n_batch", "n_ubatch", "n_threads", "n_gpu_layers", "flash_attn", "n_depth", "devices")
                if backend != "CPU":
                    fields += ("gpu_info",)
                configs[key] = tuple(r[field] for field in fields)
            cur[key] = round(r["avg_ts"], 2)
    return cur, configs

cur, configs = read_results(out)
# llama-bench reports the effective K type after auto-asymmetric selection.
turbo = "q8_0/turbo3" if "pp512 q8_0/turbo3" in cur else "turbo3/turbo3"
expected = {f"{test} {pair}" for test in ("pp512", "tg128") for pair in ("f16/f16", "q8_0/q8_0", turbo)}
validate(cur, expected)
if peer:
    speeds, other = read_results(peer)
    validate(speeds, {k for k in expected if "turbo" not in k})
    for key, speed in sorted(speeds.items()):
        if other[key] != configs[key]:
            sys.exit(f"mismatched peer settings for {key}")
        compare(f"peer {key}", cur[key], speed)
if update == "1":
    directory = os.path.dirname(base_file)
    os.makedirs(directory, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = os.path.join(tmp, "baseline.json")
        with open(path, "w") as f:
            json.dump({"host": host, "backend": backend, "model": os.path.basename(model),
                       "commit": commit, "date": datetime.date.today().isoformat(), "tok_s": cur},
                      f, indent=2, sort_keys=True)
        os.replace(path, base_file)
    for k, v in sorted(cur.items()):
        print(f"ROW|{k}|{v:.2f}|baseline written|ok")
    sys.exit(0)
base = {}
if os.path.exists(base_file):
    with open(base_file) as f:
        base = json.load(f)["tok_s"]
    validate(base, expected)
else:
    print("NOBASE")
for k, v in sorted(cur.items()):
    if k in base:
        compare(k, v, base[k])
    else:
        print(f"ROW|{k}|{v:.2f}|no baseline|ok")
PY
)"; then
            row "$b · speed" "**FAIL**" "invalid results or baseline, see $out and $base_file"
            failures=$((failures + 1))
            continue
        fi
        if grep -q '^NOBASE' <<< "$verdict"; then
            row "$b · speed baseline" "note" "none at $base_file; run with --update-baselines"
        fi
        local k v d s
        while IFS='|' read -r _ k v d s; do
            [ -n "$k" ] || continue
            if [ "$s" = "fail" ] && [ -n "$synthetic" ]; then
                # the tiny generated model is too noisy to gate on; report only
                row "$b · $k$synthetic" "warn" "$v t/s, $d"
            elif [ "$s" = "fail" ]; then
                row "$b · $k" "**FAIL**" "$v t/s, $d"
                failures=$((failures + 1))
            else
                row "$b · $k${synthetic:+ (synthetic)}" "ok" "$v t/s, $d"
            fi
        done < <(grep '^ROW|' <<< "$verdict")
    done
}

# ---- main -------------------------------------------------------------------

start=$(date +%s)
if [ -n "$efficiency" ]; then
    status=ok
    if ! run efficiency python3 scripts/quasar-efficiency.py --summary -- "$efficiency"; then
        status="**FAIL**"
        failures=$((failures + 1))
    fi
    if [ "$dry" = 0 ]; then
        row "Graded workload" "$status" "$(tail -1 "$log_dir/efficiency.log")"
    fi
fi
[ "$do_correct" = "1" ] && correctness
[ -n "$kl_base" ] && quality
if [ "$do_speed" = "1" ] && { [ "$update" = "0" ] || [ "$failures" = "0" ]; }; then
    speed
fi

[ "$dry" = "1" ] && exit 0

echo "## quasar gate: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
echo
echo "host \`$host\` · build \`$build\` · backends \`$backends\` · $(( $(date +%s) - start ))s · logs \`$log_dir\`"
[ -z "$peer" ] || echo "Compared with $peer"
if [ -z "$efficiency" ] && [ "$do_speed" = 1 ]; then
    echo "QIES unscored. Supply paired measurements with --efficiency."
fi
echo
echo "| check | result | detail |"
echo "|---|---|---|"
printf '%s\n' "${report_rows[@]}"
echo
if [ "${#report_rows[@]}" = 0 ]; then
    echo "**No checks ran.**"
    exit 1
fi
if [ "$failures" -gt 0 ]; then
    echo "**$failures check(s) failed.**"
    exit 1
fi
echo "All checks passed."
