#!/usr/bin/env bash
# Launch llama-server with the measured-best settings for Ternary Bonsai 2 on a single
# 16 GB GPU (tuned on an RX 9070 XT, Vulkan). See docs/quasar/LOCAL-SERVING.md.
#
#   scripts/quasar-serve-bonsai.sh 9b   [extra llama-server args]   # fast codegen worker (default)
#   scripts/quasar-serve-bonsai.sh 27b  [extra llama-server args]   # higher quality, slower
#   scripts/quasar-serve-bonsai.sh both                             # 9B on :8091 + 27B on :8092
#
# Environment:
#   BONSAI_DIR   directory with the GGUFs        (default: $HOME/models/bonsai-2)
#   QUASAR_BIN   directory with llama-server     (default: build-vk/bin, then build/bin, of this repo)
#   PORT         listen port                     (default: 8091 for 9b, 8092 for 27b)
#   NP           parallel slots                  (default: 4 for 9b, 2 for 27b)
#   CTX          total context, shared by slots  (default: 65536 for 9b, 32768 for 27b)
#   SPEC_MAX_SLOTS  9b: drafting turns off above this many generating slots (default: NP)
#   REASONING    on / off: hidden thinking before the answer (default: off for 9b, on for 27b).
#                With it on, short codegen requests can spend their whole max_tokens on
#                reasoning and return empty content; clients can still override per request
#                with chat_template_kwargs.enable_thinking.
#
# "both" runs the two servers side by side on one GPU (9B: 4 slots / 32k context, 27B: 2 slots /
# 32k context; ~12.2 GiB VRAM together, override with CTX9 / CTX27); Ctrl-C stops both.

set -euo pipefail

variant="${1:-9b}"
shift || true

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dir="${BONSAI_DIR:-$HOME/models/bonsai-2}"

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

if [[ "$variant" == "both" ]]; then
    self="${BASH_SOURCE[0]}"
    PORT=8091 NP=4 CTX="${CTX9:-32768}" "$self" 9b "$@" &
    pid9=$!
    PORT=8092 NP=2 CTX="${CTX27:-32768}" "$self" 27b "$@" &
    pid27=$!
    trap 'kill $pid9 $pid27 2>/dev/null; wait' INT TERM EXIT
    wait -n
    exit $?
fi

case "$variant" in
    9b)
        model="$dir/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf"
        port="${PORT:-8091}"; np="${NP:-4}"; ctx="${CTX:-65536}"
        # built-in MTP head + ngram-mod drafting, 2 tokens per step, on every slot: drafting at 4
        # concurrent requests doubles per-request decode over plain (re-measured 2026-11-03, see
        # docs/quasar/LOCAL-SERVING.md); the earlier max-slots=2 gate lost ~10% at 4 requests
        spec=(--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-draft-max-slots "${SPEC_MAX_SLOTS:-$np}")
        reasoning="${REASONING:-off}"
        ;;
    27b)
        model="$dir/Ternary-Bonsai-2-27B-PTQ1_0.gguf"
        port="${PORT:-8092}"; np="${NP:-2}"; ctx="${CTX:-32768}"
        # no MTP head in this GGUF; 2B/4B/9B draft models and ngram-mod all measured slower on
        # Vulkan (each draft token costs 20-45% of a 27B step), so plain decoding
        spec=()
        reasoning="${REASONING:-on}"
        ;;
    *)
        echo "unknown variant '$variant' (use 9b, 27b or both)" >&2
        exit 1
        ;;
esac

if [[ ! -f "$model" ]]; then
    echo "model not found: $model" >&2
    exit 1
fi

exec "$bin/llama-server" -m "$model" --host 127.0.0.1 --port "$port" -ngl 99 -fa on \
    -c "$ctx" -np "$np" --kv-unified --jinja --reasoning "$reasoning" "${spec[@]}" "$@"
