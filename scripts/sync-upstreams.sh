#!/usr/bin/env bash
# Keep quasar.cpp in sync with the forks it is built from.
#
# Sources (in merge order):
#   prismml    github.com/PrismML-Eng/llama.cpp            prism                        merge (first: it carries upstream llama.cpp)
#   turboquant github.com/TheTom/llama-cpp-turboquant       feature/turboquant-kv-cache  merge
#   ggml       github.com/ggml-org/llama.cpp                master                       status only (merge with --with-ggml)
#   ik_llama   github.com/ikawrakow/ik_llama.cpp            main                         watch only (features are ported, never merged)
#   inferssd   github.com/wici-ai/inferssd                  main                         watch only (vendored snapshot, not a git fork)
#
# Usage:
#   scripts/sync-upstreams.sh [status]               fetch everything, show divergence and new commits since the last sync
#   scripts/sync-upstreams.sh fetch                  fetch only
#   scripts/sync-upstreams.sh merge [options]        merge prismml then turboquant into the current branch
#       --yes              do not prompt before each merge
#       --with-ggml        also merge ggml-org/llama.cpp master directly (normally it arrives through prismml)
#       --gate[=ARGS]      run scripts/quasar-gate.sh ARGS after all merges succeed
#   scripts/sync-upstreams.sh ack <name> [sha]       record a watch-only source as reviewed (default: its current tip)
#
# The last synced / reviewed commit of each source is kept in scripts/sync-upstreams.state.
# Conflicts are never resolved automatically. rerere is enabled so a resolution recorded once is reused.
# See docs/quasar/PATCH-SURFACE.md for which side wins in each conflicting area.
#
# Commits made by this script (the state update) use the repository identity, or
# QUASAR_GIT_NAME / QUASAR_GIT_EMAIL when set.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

STATE_FILE="scripts/sync-upstreams.state"
PATCH_SURFACE="docs/quasar/PATCH-SURFACE.md"
CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/quasar"
N_SUBJECTS="${QUASAR_SYNC_SUBJECTS:-5}"

# name|url|ref|mode
SOURCES=(
    "prismml|https://github.com/PrismML-Eng/llama.cpp.git|prism|merge"
    "turboquant|https://github.com/TheTom/llama-cpp-turboquant.git|feature/turboquant-kv-cache|merge"
    "ggml|https://github.com/ggml-org/llama.cpp.git|master|status"
    "ik_llama|https://github.com/ikawrakow/ik_llama.cpp.git|main|watch"
    "inferssd|https://github.com/wici-ai/inferssd.git|main|external"
)

if [ -t 1 ]; then
    c_reset=$'\033[0m' c_bold=$'\033[1m' c_dim=$'\033[2m'
    c_green=$'\033[32m' c_yellow=$'\033[33m' c_red=$'\033[31m' c_cyan=$'\033[36m'
else
    c_reset="" c_bold="" c_dim="" c_green="" c_yellow="" c_red="" c_cyan=""
fi

die() { echo "${c_red}error:${c_reset} $*" >&2; exit 1; }

git_commit() {
    if [ -n "${QUASAR_GIT_NAME:-}" ] && [ -n "${QUASAR_GIT_EMAIL:-}" ]; then
        git -c user.name="$QUASAR_GIT_NAME" -c user.email="$QUASAR_GIT_EMAIL" commit "$@"
    else
        git commit "$@"
    fi
}

# ---- state file -------------------------------------------------------------

state_get() {
    local name="$1"
    [ -f "$STATE_FILE" ] || return 0
    awk -v n="$name" '$1 == n { print $2 }' "$STATE_FILE"
}

state_set() {
    local name="$1" sha="$2" today
    today="$(date -u +%F)"
    if [ -f "$STATE_FILE" ] && grep -q "^${name}[[:space:]]" "$STATE_FILE"; then
        awk -v n="$name" -v s="$sha" -v d="$today" \
            '$1 == n { printf "%-10s %s %s\n", n, s, d; next } { print }' "$STATE_FILE" > "$STATE_FILE.tmp"
        mv "$STATE_FILE.tmp" "$STATE_FILE"
    else
        printf "%-10s %s %s\n" "$name" "$sha" "$today" >> "$STATE_FILE"
    fi
}

# ---- fetching ---------------------------------------------------------------

ensure_remote() {
    local name="$1" url="$2"
    if ! git remote get-url "$name" > /dev/null 2>&1; then
        echo "${c_yellow}+ adding remote $name -> $url${c_reset}"
        git remote add "$name" "$url"
    fi
}

# inferssd is not a git fork of llama.cpp: keep it in a separate blobless bare repo
external_dir() { echo "$CACHE_DIR/$1.git"; }

fetch_source() {
    local name="$1" url="$2" ref="$3" mode="$4"
    echo "${c_dim}fetch $name $ref${c_reset}"
    if [ "$mode" = "external" ]; then
        local dir
        dir="$(external_dir "$name")"
        if [ ! -d "$dir" ]; then
            mkdir -p "$CACHE_DIR"
            git init -q --bare "$dir"
            git -C "$dir" remote add origin "$url"
        fi
        git -C "$dir" fetch -q --filter=blob:none origin "+refs/heads/$ref:refs/heads/$ref" || echo "${c_yellow}  fetch failed for $name${c_reset}"
    else
        ensure_remote "$name" "$url"
        git fetch -q "$name" "$ref" || echo "${c_yellow}  fetch failed for $name${c_reset}"
    fi
}

cmd_fetch() {
    local entry name url ref mode
    for entry in "${SOURCES[@]}"; do
        IFS='|' read -r name url ref mode <<< "$entry"
        fetch_source "$name" "$url" "$ref" "$mode"
    done
}

# git invocation for a source: the main repo, or the external bare repo
src_git() {
    local name="$1" mode="$2"; shift 2
    if [ "$mode" = "external" ]; then
        git -C "$(external_dir "$name")" "$@"
    else
        git "$@"
    fi
}

src_tip_ref() {
    local name="$1" ref="$2" mode="$3"
    if [ "$mode" = "external" ]; then echo "refs/heads/$ref"; else echo "$name/$ref"; fi
}

# ---- status -----------------------------------------------------------------

print_new_since_state() {
    local name="$1" ref="$2" mode="$3"
    local tip last n
    tip="$(src_tip_ref "$name" "$ref" "$mode")"
    last="$(state_get "$name")"
    if ! src_git "$name" "$mode" rev-parse -q --verify "$tip^{commit}" > /dev/null; then
        echo "  ${c_yellow}not fetched${c_reset}"
        return
    fi
    if [ -z "$last" ]; then
        echo "  ${c_yellow}no recorded sync in $STATE_FILE${c_reset}"
        return
    fi
    if ! src_git "$name" "$mode" cat-file -e "$last^{commit}" 2> /dev/null; then
        echo "  ${c_yellow}recorded commit ${last:0:9} not found (history rewritten upstream?)${c_reset}"
        return
    fi
    n="$(src_git "$name" "$mode" rev-list --count "$last..$tip")"
    if [ "$n" = "0" ]; then
        echo "  ${c_green}0 new commits since last sync (${last:0:9})${c_reset}"
    else
        echo "  ${c_yellow}${n} new commits since last sync (${last:0:9})${c_reset}"
        src_git "$name" "$mode" log --no-merges --format='    %h %<(60,trunc)%s' -n "$N_SUBJECTS" "$last..$tip"
    fi
}

cmd_status() {
    cmd_fetch
    local branch entry name url ref mode
    branch="$(git rev-parse --abbrev-ref HEAD)"
    echo
    echo "${c_bold}Branch:${c_reset} $branch ($(git rev-parse --short HEAD))"
    for entry in "${SOURCES[@]}"; do
        IFS='|' read -r name url ref mode <<< "$entry"
        echo
        echo "${c_bold}${c_cyan}$name${c_reset} ${c_dim}$ref [$mode]${c_reset}"
        if [ "$mode" = "merge" ] || [ "$mode" = "status" ]; then
            local tip
            tip="$name/$ref"
            if git rev-parse -q --verify "$tip^{commit}" > /dev/null; then
                echo "  behind $(git rev-list --count "HEAD..$tip"), ahead $(git rev-list --count "$tip..HEAD") (tip $(git rev-parse --short "$tip"))"
            fi
        fi
        print_new_since_state "$name" "$ref" "$mode"
    done
}

# ---- merge ------------------------------------------------------------------

ensure_rerere() {
    if [ "$(git config --get rerere.enabled || true)" != "true" ]; then
        echo "${c_dim}enabling rerere (local config)${c_reset}"
        git config rerere.enabled true
    fi
    git config rerere.autoupdate true
}

report_conflicts() {
    local name="$1" files f
    files="$(git diff --name-only --diff-filter=U)"
    echo
    echo "${c_red}${c_bold}merge of $name stopped on conflicts:${c_reset}"
    while IFS= read -r f; do
        [ -n "$f" ] || continue
        if [ -f "$PATCH_SURFACE" ] && grep -qF "\`$f\`" "$PATCH_SURFACE"; then
            echo "  $f  ${c_cyan}(listed in $PATCH_SURFACE)${c_reset}"
        else
            echo "  $f"
        fi
    done <<< "$files"
    echo
    echo "Resolve using the 'wins' column in $PATCH_SURFACE, then:"
    echo "  git add <files> && git commit --no-edit"
    echo "  scripts/sync-upstreams.sh merge   # continues with the remaining sources"
}

merge_one() {
    local name="$1" ref="$2" assume_yes="$3"
    local tip behind
    tip="$name/$ref"
    git rev-parse -q --verify "$tip^{commit}" > /dev/null || die "$tip not fetched"
    behind="$(git rev-list --count "HEAD..$tip")"
    if [ "$behind" = "0" ]; then
        echo "${c_green}$name: up to date${c_reset}"
        state_set "$name" "$(git rev-parse "$tip")"
        return 0
    fi
    echo
    echo "${c_bold}$name:${c_reset} $behind commits to merge from $tip"
    if [ "$assume_yes" != "1" ]; then
        local ans
        read -r -p "merge $tip now? [y/N/q] " ans
        case "$ans" in
            y|Y) ;;
            q|Q) echo "stopped"; exit 0 ;;
            *)   echo "skipped $name"; return 0 ;;
        esac
    fi
    if ! git merge --no-edit "$tip"; then
        report_conflicts "$name"
        exit 1
    fi
    state_set "$name" "$(git rev-parse "$tip")"
}

cmd_merge() {
    local assume_yes=0 with_ggml=0 gate="" run_gate=0 arg
    for arg in "$@"; do
        case "$arg" in
            --yes|-y)    assume_yes=1 ;;
            --with-ggml) with_ggml=1 ;;
            --gate)      run_gate=1 ;;
            --gate=*)    run_gate=1; gate="${arg#--gate=}" ;;
            *) die "unknown merge option: $arg" ;;
        esac
    done

    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
        die "working tree has uncommitted changes; commit or stash first"
    fi
    if [ -f "$(git rev-parse --git-path MERGE_HEAD)" ]; then
        die "a merge is in progress; finish it (git commit) or abort it (git merge --abort)"
    fi

    ensure_rerere
    cmd_fetch

    local entry name url ref mode
    for entry in "${SOURCES[@]}"; do
        IFS='|' read -r name url ref mode <<< "$entry"
        if [ "$mode" = "merge" ] || { [ "$mode" = "status" ] && [ "$with_ggml" = "1" ]; }; then
            merge_one "$name" "$ref" "$assume_yes"
        fi
    done

    if ! git diff --quiet -- "$STATE_FILE"; then
        git add "$STATE_FILE"
        git_commit -q -m "sync: record upstream sync state" -- "$STATE_FILE"
        echo "${c_green}recorded sync state${c_reset}"
    fi

    if [ "$run_gate" = "1" ]; then
        echo
        echo "${c_bold}running gate${c_reset}: scripts/quasar-gate.sh $gate"
        # shellcheck disable=SC2086
        scripts/quasar-gate.sh $gate
    fi
}

# ---- ack (watch-only sources) ----------------------------------------------

cmd_ack() {
    local target="${1:-}" sha="${2:-}" entry name url ref mode
    [ -n "$target" ] || die "usage: $0 ack <name> [sha]"
    for entry in "${SOURCES[@]}"; do
        IFS='|' read -r name url ref mode <<< "$entry"
        [ "$name" = "$target" ] || continue
        if [ -z "$sha" ]; then
            sha="$(src_git "$name" "$mode" rev-parse "$(src_tip_ref "$name" "$ref" "$mode")")"
        fi
        state_set "$name" "$sha"
        echo "recorded $name at ${sha:0:9}; commit $STATE_FILE to keep it"
        return 0
    done
    die "unknown source: $target"
}

cmd="${1:-status}"
shift || true
case "$cmd" in
    status) cmd_status ;;
    fetch)  cmd_fetch ;;
    merge)  cmd_merge "$@" ;;
    ack)    cmd_ack "$@" ;;
    -h|--help|help) sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//' ;;
    *) die "unknown command: $cmd (try --help)" ;;
esac
