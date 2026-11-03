#!/usr/bin/env bash
# Run one MoE offload configuration through llama-batched-bench and print a result line.
#
#   scripts/quasar-bench-moe.sh <name> <reps> [extra args...]
#
# Environment: MODEL (GGUF), BIN (llama-batched-bench dir), OUT (log dir), LOCK (flock file),
# NPP (prompt sizes, default 512,4096), NTG (default 128). Prints
#   <name> pp512=<t/s> pp4096=<t/s> tg128=<t/s> peakrss=<MiB> | <stat lines>
# with the median over reps; raw logs land in $OUT/<name>.<rep>.log.
set -euo pipefail
name="$1"; reps="$2"; shift 2
: "${MODEL:?}" "${BIN:?}" "${OUT:?}"
lock="${LOCK:-/dev/null}"
npp="${NPP:-512,4096}"; ntg="${NTG:-128}"
mkdir -p "$OUT"
for r in $(seq 1 "$reps"); do
    log="$OUT/$name.$r.log"
    flock "$lock" /usr/bin/env time -f 'peakrss_kib=%M wall_s=%e' \
        "$BIN/llama-batched-bench" -m "$MODEL" -c 8192 -b 2048 -ub 512 -npp "$npp" -ntg "$ntg" -npl 1 \
        -fa on "$@" > "$log" 2>&1 || echo "run failed (rc=$?)" >> "$log"
done
python3 - "$name" "$OUT" "$reps" <<'EOF'
import re, statistics, sys, glob
name, out, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
pp, tg, rss, stats, fail = {}, [], [], [], False
for r in range(1, reps + 1):
    t = open(f"{out}/{name}.{r}.log", errors="replace").read()
    if "run failed" in t: fail = True
    for m in re.finditer(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*1\s*\|\s*\d+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", t, re.M):
        npp, ntg, spp, stg = int(m[1]), int(m[2]), float(m[3]), float(m[4])
        pp.setdefault(npp, []).append(spp); tg.append(stg)
    m = re.search(r"peakrss_kib=(\d+)", t)
    if m: rss.append(int(m[1]) / 1024)
    if r == reps:
        stats = [l.strip() for l in t.splitlines() if re.search(r"llama_moe_offload|expert_runtime|stream mode|resident mode|prefetch|route|wave", l)][-8:]
med = lambda v: f"{statistics.median(v):.1f}" if v else "n/a"
fields = " ".join(f"pp{k}={med(v)}" for k, v in sorted(pp.items()))
print(f"{name} {'FAILED ' if fail else ''}{fields} tg{128}={med(tg)} peakrss={med(rss)}MiB")
for s in stats: print("    " + s[:220])
EOF
