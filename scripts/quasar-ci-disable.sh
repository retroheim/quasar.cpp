#!/usr/bin/env bash
# Disable the inherited upstream workflows that cannot run on this private fork.
#
# Upstream llama.cpp (and PrismML / TurboQuant) ship ~60 workflows. Many need self-hosted or
# HF-jobs runners, publish releases to ggml-org infrastructure, use secrets this repo does not
# have, or target runner labels that private repositories cannot use. They are renamed to
# *.yml.disabled (same convention as bench.yml.disabled): GitHub ignores them, git keeps the history,
# and a later sync that edits one shows up as a rename/modify conflict that this script resolves.
#
# Usage:
#   scripts/quasar-ci-disable.sh            rename every listed workflow that is still enabled
#   scripts/quasar-ci-disable.sh --check    exit 1 if a listed workflow is enabled (use after syncs)
#   scripts/quasar-ci-disable.sh --table    print the table used in docs/quasar/CI.md
#
# Re-enable one: git mv .github/workflows/<name>.yml.disabled .github/workflows/<name>.yml
# and delete its line below.

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
WF=.github/workflows

# name | reason (group: S = self-hosted / HF-jobs runner, P = publish / upstream infra / secrets,
#                       A = arm64 / ppc64le / s390x / riscv runner label, W = scheduled and superseded)
LIST=(
"ai-issues|P|opencode agent on a self-hosted runner, reacts to upstream issues"
"behavior-check|A|needs HF_TOKEN secrets and an arm64 runner"
"build-and-test-snapdragon|P|needs the QDC_API_KEY device-farm secret"
"build-cache|S|fills ggml-org's HF ccache buckets (HF_TOKEN_CACHE_OUTPUT), failing on a schedule here"
"build-cmake-pkg|S|self-hosted runner (called by build-cpu)"
"build-cpu|S|calls build-cmake-pkg; superseded by the CPU and Windows jobs in quasar-ci"
"build-cross|A|arm64 runner label, cross-compile jobs for architectures we do not target"
"build-ibm|A|ppc64le and s390x runners"
"build-msys|W|weekly Windows MSYS2 build; the quasar-ci Windows job covers MSVC"
"build-openvino|S|self-hosted Intel runner plus a Windows job we do not target"
"build-riscv|A|riscv64 runner"
"build-sanitize|S|matrix of self-hosted machines"
"build-3rd-party|A|arm64 runner label"
"build-virtgpu|A|arm64 runner label"
"build-wasi|A|arm64 runner label"
"build-wasm|A|arm64 runner label"
"ci-self-hosted-cpu|S|self-hosted CPU runners"
"ci-self-hosted-cuda|S|self-hosted / HF-jobs GPU runners"
"ci-self-hosted-kleidiai|S|self-hosted Arm runner"
"ci-self-hosted-metal|S|self-hosted macOS runner"
"ci-self-hosted-openvino|S|self-hosted Intel runner"
"ci-self-hosted-vulkan|S|self-hosted / HF-jobs GPU runners"
"ci-self-hosted-webgpu|S|self-hosted / HF-jobs runners"
"close-issue|P|closes stale upstream issues"
"copilot-setup-steps|P|GitHub Copilot agent setup"
"docker|P|publishes images to ghcr.io/ggml-org (DEPLOY_KEY_RELEASE), scheduled"
"gguf-publish|P|publishes gguf-py to PyPI (PYPI_API_TOKEN)"
"labeler|P|labels upstream pull requests (pull_request_target)"
"make-release|P|upstream tagging (DEPLOY_KEY_RELEASE)"
"models-check|S|HF-jobs and self-hosted GPU runners"
"pr-draft-label|P|labels upstream pull requests (pull_request_target)"
"python-check-requirements|A|arm64 runner label; re-enable with ubuntu-24.04 if the requirements check is wanted"
"release|S|upstream release matrix on self-hosted runners with DEPLOY_KEY_RELEASE"
"release-publish|P|publishes upstream releases (DEPLOY_KEY_RELEASE, HF_TOKEN_UI_STATIC_OUTPUT)"
"server-sanitize|S|HF-jobs runner"
"server-self-hosted|S|self-hosted / HF-jobs GPU runners"
"ui-build-self-hosted|S|self-hosted runner (called by ui-self-hosted)"
"ui-publish|P|publishes the UI bundle to HF (hf_token)"
"ui-self-hosted|S|self-hosted Playwright runner"
"winget|P|updates the upstream winget package (WINGET_GITHUB_TOKEN)"
)

mode=${1:-apply}
if [[ $mode == --table ]]; then
    echo '| workflow | group | why disabled |'
    echo '|---|---|---|'
    for e in "${LIST[@]}"; do IFS='|' read -r n g r <<<"$e"; echo "| \`$n.yml\` | $g | $r |"; done
    exit 0
fi

pending=0
for e in "${LIST[@]}"; do
    IFS='|' read -r n g r <<<"$e"
    if [[ -f $WF/$n.yml ]]; then
        pending=$((pending + 1))
        if [[ $mode == --check ]]; then
            echo "still enabled: $WF/$n.yml ($r)" >&2
        else
            git mv "$WF/$n.yml" "$WF/$n.yml.disabled"
            echo "disabled $n.yml"
        fi
    fi
done

if [[ $mode == --check ]]; then
    [[ $pending -eq 0 ]] || exit 1
    echo "all listed workflows are disabled"
fi
