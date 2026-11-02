#!/usr/bin/env bash
# quasar.cpp correctness + speed gate. Run it after every upstream sync and before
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
#   --model <gguf>         model for the speed check (default: $QUASAR_GATE_MODEL, else a generated tiny model)
#   --threshold <pct>      allowed speed regression before failing (default: 5); without a real
#                          model the generated tiny model is too noisy, so speed only warns
#   --reps <n>             llama-bench repetitions (default: 5)
#   --update-baselines     write the measured speeds as the new baseline instead of comparing
#   --baseline-dir <dir>   default: bench/baselines
#   --log-dir <dir>        default: <build>/quasar-gate-logs
#   --dry-run              print the commands without running them
#
# Exit status is non-zero if any correctness check fails or any speed result regresses
# past the threshold. The markdown report goes to stdout; full logs go to --log-dir.
#
# Speed baselines are per host, backend and model: bench/baselines/<host>-<backend>-<model>.json.

set -uo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

build="build"
backends=""
quick=0
do_correct=1
do_speed=1
model="${QUASAR_GATE_MODEL:-}"
threshold=5
reps=5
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
        --model)            model="$2"; shift 2 ;;
        --threshold)        threshold="$2"; shift 2 ;;
        --reps)             reps="$2"; shift 2 ;;
        --update-baselines) update=1; shift ;;
        --baseline-dir)     baseline_dir="$2"; shift 2 ;;
        --log-dir)          log_dir="$2"; shift 2 ;;
        --dry-run)          dry=1; shift ;;
        -h|--help)          sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

bin="$build/bin"
log_dir="${log_dir:-$build/quasar-gate-logs}"
host="$(hostname -s 2> /dev/null || echo host)"

if [ "$dry" = "0" ]; then
    [ -d "$bin" ] || { echo "no $bin; build first or pass --build" >&2; exit 2; }
    mkdir -p "$log_dir"
fi

have() { [ -x "$bin/$1" ]; }

if [ -z "$backends" ]; then
    if [ "$dry" = "0" ] && have test-backend-ops && "$bin/test-backend-ops" -o ADD -b Vulkan0 2>&1 | grep -q "Backend Vulkan0"; then
        backends="Vulkan0"
    else
        backends="CPU"
    fi
fi
IFS=',' read -r -a backend_list <<< "$backends"

failures=0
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
    if [ "$rc" -ne 0 ] || grep -q "FAIL" "$log_dir/$log.log"; then
        row "$backend · $label" "**FAIL**" "$counts passed, see $log.log"
        failures=$((failures + 1))
    elif [ "$counts" = "0/0" ]; then
        row "$backend · $label" "n/a" "no matching cases"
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
    if [ "$rc" -ne 0 ]; then
        row "$label" "**FAIL**" "exit $rc, see $log.log"
        failures=$((failures + 1))
    else
        row "$label" "ok" "$(grep -Eio '[0-9]+/[0-9]+ (tests )?passed|all tests? (ok|passed)|OK' "$log_dir/$log.log" | tail -1)"
    fi
}

correctness() {
    local fa_filter='type_K=(f16|q8_0|q4_0|turbo[0-9]_0)'
    [ "$quick" = "1" ] && fa_filter='hsk=128,.*type_K=(f16|q8_0|q4_0|turbo[0-9]_0)'
    local b
    for b in "${backend_list[@]}"; do
        if [ "$b" != "CPU" ] && { have test-backend-ops || [ "$dry" = "1" ]; }; then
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
    check_bin "test-quantize-fns" "quantize-fns" test-quantize-fns
    check_bin "test-arg-parser" "arg-parser" test-arg-parser
    check_bin "test-expert-residency" "expert-residency" test-expert-residency
}

# ---- speed ------------------------------------------------------------------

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
        row "speed" "skip" "llama-bench not built"
        return
    fi
    local m tag
    if [ "$dry" = "1" ]; then
        m="${model:-<generated tiny llama model>}"
    else
        m="$(speed_model)"
        if [ -z "$m" ]; then
            row "speed" "skip" "no model: set QUASAR_GATE_MODEL or --model"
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
        local out="$log_dir/bench-$b.jsonl"
        [ "$dry" = "0" ] && : > "$out"
        for kv in f16 q8_0 turbo3; do
            if [ "$dry" = "1" ]; then
                echo "+ $bin/llama-bench -m $m ${dev_args[*]} -fa 1 -p 512 -n 128 -r $reps -ctk $kv -ctv $kv -o jsonl" >&2
                continue
            fi
            "$bin/llama-bench" -m "$m" "${dev_args[@]}" -fa 1 -p 512 -n 128 -r "$reps" \
                -ctk "$kv" -ctv "$kv" -o jsonl >> "$out" 2>> "$log_dir/bench-$b.err" \
                || echo "{\"failed\": \"$kv\"}" >> "$out"
        done
        [ "$dry" = "1" ] && continue

        local base_file="$baseline_dir/$host-$b-$tag.json"
        local verdict
        verdict="$(python3 - "$out" "$base_file" "$threshold" "$update" "$host" "$b" "$m" "$(git rev-parse --short HEAD)" <<'PY'
import json, os, sys, datetime
out, base_file, thr, update, host, backend, model, commit = sys.argv[1:9]
thr = float(thr)
cur = {}
failed = []
for line in open(out):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    if "failed" in r:
        failed.append(r["failed"])
        continue
    test = f"pp{r['n_prompt']}" if r.get("n_prompt", 0) > 0 else f"tg{r['n_gen']}"
    cur[f"{test} {r['type_k']}/{r['type_v']}"] = round(r["avg_ts"], 2)
if update == "1":
    os.makedirs(os.path.dirname(base_file), exist_ok=True)
    json.dump({"host": host, "backend": backend, "model": os.path.basename(model),
               "commit": commit, "date": datetime.date.today().isoformat(), "tok_s": cur},
              open(base_file, "w"), indent=2, sort_keys=True)
    print("UPDATED")
    for k, v in sorted(cur.items()):
        print(f"ROW|{k}|{v:.2f}|baseline written|ok")
    for f in failed:
        print(f"ROW|{f}/{f}|-|benchmark failed|fail")
    sys.exit(0)
base = {}
if os.path.exists(base_file):
    base = json.load(open(base_file)).get("tok_s", {})
else:
    print("NOBASE")
for k, v in sorted(cur.items()):
    if k in base:
        d = (v / base[k] - 1.0) * 100.0
        status = "fail" if d < -thr else "ok"
        print(f"ROW|{k}|{v:.2f}|{d:+.1f}% vs {base[k]:.2f}|{status}")
    else:
        print(f"ROW|{k}|{v:.2f}|no baseline|ok")
for f in failed:
    print(f"ROW|{f}/{f}|-|benchmark failed|fail")
PY
)"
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
[ "$do_correct" = "1" ] && correctness
[ "$do_speed" = "1" ] && speed

[ "$dry" = "1" ] && exit 0

echo "## quasar gate: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
echo
echo "host \`$host\` · build \`$build\` · backends \`$backends\` · $(( $(date +%s) - start ))s · logs \`$log_dir\`"
echo
echo "| check | result | detail |"
echo "|---|---|---|"
printf '%s\n' "${report_rows[@]}"
echo
if [ "$failures" -gt 0 ]; then
    echo "**$failures check(s) failed.**"
    exit 1
fi
echo "All checks passed."
