#!/usr/bin/env bash
# P0 baseline benchmarks of quasar.cpp's expert residency (see docs/quasar/P0-BENCH.md).
#
#   MODEL=/path/model.gguf OUT=/path/out scripts/quasar-p0-bench.sh [config ...]
#
# Environment:
#   MODEL       model GGUF (required)
#   OUT         output directory (default: ./p0-<model stem>-<date>)
#   BIN         directory with llama-batched-bench (default: build-cuda/bin)
#   RAM_MIB     expert RAM tier (default: 92160)
#   BLOB_DIR    expert blob cache directory, e.g. an Optane mount (default: /mnt/optane)
#   BLOB_MIB    expert blob cache size (default: 102400)
#   VRAM_MIB    expert VRAM tier per GPU (default: 16384)
#   MOE_CACHE_MIB  upstream MoE cache size for the `moecache` config (default: 16384)
#   CTX         context size (default: 24576)
#   DRY_RUN=1   print the commands only
#
# Configs (default: all): mmap moecache res res-pf res-cpu res-zc

set -euo pipefail

: "${MODEL:?set MODEL to the model GGUF}"
BIN=${BIN:-build-cuda/bin}
RAM_MIB=${RAM_MIB:-92160}
BLOB_DIR=${BLOB_DIR:-/mnt/optane}
BLOB_MIB=${BLOB_MIB:-102400}
VRAM_MIB=${VRAM_MIB:-16384}
MOE_CACHE_MIB=${MOE_CACHE_MIB:-16384}
CTX=${CTX:-24576}
stem=$(basename "$MODEL" .gguf)
OUT=${OUT:-./p0-$stem-$(date +%Y%m%d-%H%M)}

configs=("$@")
if [ ${#configs[@]} -eq 0 ]; then
    configs=(mmap moecache res res-pf res-cpu res-zc)
fi

res_flags=(--expert-ram-mib "$RAM_MIB" --expert-blob-dir "$BLOB_DIR" --expert-blob-mib "$BLOB_MIB" --expert-vram-mib "$VRAM_MIB")

flags_for() {
    case "$1" in
        mmap)     echo "-ot exps=CPU" ;;
        moecache) echo "-ot exps=CPU --moe-cache-mib $MOE_CACHE_MIB" ;;
        res)      echo "${res_flags[*]}" ;;
        res-pf)   echo "${res_flags[*]} --prefetch-experts router+temporal" ;;
        res-cpu)  echo "${res_flags[*]} --moe-stream-prefill-route cpu" ;;
        res-zc)   echo "${res_flags[*]}" ;;
        *) echo "unknown config $1" >&2; return 1 ;;
    esac
}

env_for() {
    case "$1" in
        res-zc) echo "LLAMA_EXPERT_ROUTE=zero-copy" ;;
        *)      echo "" ;;
    esac
}

run() {
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "$*"
    else
        echo "+ $*" >&2
        eval "$@"
    fi
}

mkdir -p "$OUT"
summary="$OUT/summary.txt"
: > "$summary"

for cfg in "${configs[@]}"; do
    flags=$(flags_for "$cfg")
    envs=$(env_for "$cfg")
    common="-m $MODEL -ngl 999 -fa on -c $CTX $flags"

    if [ "${DRY_RUN:-0}" != 1 ] && [ -w /proc/sys/vm/drop_caches ]; then
        sync; echo 3 > /proc/sys/vm/drop_caches
    fi

    # single stream: 4096-token prompt, 256 generated
    run "$envs $BIN/llama-batched-bench $common -npp 4096 -ntg 256 -npl 1 > $OUT/$cfg-single.md 2> $OUT/$cfg-single.log"
    # parallel sequences: the codegen worker workload
    run "$envs $BIN/llama-batched-bench $common -npp 2048 -ntg 256 -npl 1,4,8 > $OUT/$cfg-batched.md 2> $OUT/$cfg-batched.log"

    if [ "${DRY_RUN:-0}" != 1 ]; then
        {
            echo "== $cfg"
            cat "$OUT/$cfg-single.md" "$OUT/$cfg-batched.md"
            grep -h -E "llama_expert_cost_measure|llama_expert_runtime|~llama_expert_runtime|pipeline parallelism" \
                "$OUT/$cfg-single.log" "$OUT/$cfg-batched.log" | sort -u || true
            echo
        } >> "$summary"
    fi
done

if [ "${DRY_RUN:-0}" != 1 ]; then
    echo "results: $OUT (summary: $summary)"
fi
