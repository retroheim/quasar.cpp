#!/usr/bin/env bash
# Launch llama-server with the measured-best settings for Ternary Bonsai 2 on a single
# 16 GB GPU (tuned on an RX 9070 XT, Vulkan). See docs/quasar/LOCAL-SERVING.md.
#
#   scripts/quasar-serve-bonsai.sh 9b   [extra llama-server args]   # fast codegen worker (default)
#   scripts/quasar-serve-bonsai.sh 27b  [extra llama-server args]   # higher quality, slower
#
# Environment:
#   BONSAI_DIR   directory with the GGUFs        (default: $HOME/models/bonsai-2)
#   QUASAR_BIN   directory with llama-server     (default: build-vk/bin, then build/bin, of this repo)
#   PORT         listen port                     (default: 8091)
#   NP           parallel slots                  (default: 4)
#   CTX          total context, shared by slots  (default: 65536)

set -euo pipefail

variant="${1:-9b}"
shift || true

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dir="${BONSAI_DIR:-$HOME/models/bonsai-2}"
port="${PORT:-8091}"
np="${NP:-4}"
ctx="${CTX:-65536}"

bin="${QUASAR_BIN:-}"
if [[ -z "$bin" ]]; then
    for d in "$repo/build-vk/bin" "$repo/build/bin" "$repo/build-sync/bin"; do
        if [[ -x "$d/llama-server" ]]; then bin="$d"; break; fi
    done
fi
if [[ -z "$bin" || ! -x "$bin/llama-server" ]]; then
    echo "llama-server not found; set QUASAR_BIN" >&2
    exit 1
fi

common=(--host 127.0.0.1 --port "$port" -ngl 99 -fa on -c "$ctx" -np "$np" --kv-unified --jinja)

case "$variant" in
    9b)
        model="$dir/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf"
        # built-in MTP head + ngram-mod drafting, 2 tokens per step;
        # drafting turns itself off while more than 2 slots are generating
        spec=(--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-max-slots 2)
        ;;
    27b)
        model="$dir/Ternary-Bonsai-2-27B-PTQ1_0.gguf"
        # no MTP head in this GGUF; 9B/DFlash2 drafts and ngram-mod measured slower or unused here
        spec=()
        ;;
    *)
        echo "unknown variant '$variant' (use 9b or 27b)" >&2
        exit 1
        ;;
esac

if [[ ! -f "$model" ]]; then
    echo "model not found: $model" >&2
    exit 1
fi

exec "$bin/llama-server" -m "$model" "${common[@]}" "${spec[@]}" "$@"
