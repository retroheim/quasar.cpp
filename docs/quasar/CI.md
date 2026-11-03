# CI

quasar.cpp is a private repository, so CI runs on GitHub-hosted runners only: no GPUs, no
self-hosted machines, and a limited minute budget (macOS minutes cost 10x). Two consequences shape
everything below.

- The inherited upstream workflows that need other infrastructure are disabled (list further down).
- `quasar-ci.yml` proves that the CPU-side logic is correct and that **every backend still compiles**.
  It cannot prove that a GPU kernel is correct or fast. That stays on real hardware with
  `scripts/quasar-gate.sh` and the staged bring-up.

## quasar-ci

Workflow: `.github/workflows/quasar-ci.yml`. Triggers: push to `main`, `feat/**`, `fix/**`, `ci/**`,
`chore/**`; pull requests to `main`; a nightly run at 03:17 UTC; manual dispatch (with a `full`
switch). Docs-only changes (`*.md`, `docs/**`, `bench/**`) are skipped. A push and its pull request
share one concurrency group, so the newer run cancels the older one.

| job | what it proves | when it runs | required |
|---|---|---|---|
| `changes` | decides which backend jobs a branch needs | always | yes |
| `cpu-tests` | AVX2 build with liburing, then `test-llama-archs -r` (all 44 residency configs on the DeepSeek-V4.1 and Kimi K3 test models, bit-exact against residency off), `test-expert-residency`, `-cost`, `-prefetch`, `test-mul-mat-id-table`, `test-quantize-fns`, `test-iqk-moe`, `test-arg-parser`, `test-speculative-adaptive`, `test-repack-lossless`, and `test-backend-ops -b CPU` for `GET_ROWS` and `MUL_MAT_ID`. Fails if liburing is missing, because the I/O engine would silently fall back to `pread` and the io_uring path would go untested. | every run | yes |
| `cuda-build` | CUDA 12.6 compiles `llama`, `test-backend-ops`, `test-mul-mat-id-table`: expert pointer tables, ik MMQ, fused turbo MMA decode, CUDA-graph prefill. sm_86 on a branch push, sm_75, 86 and 89 on the nightly. | CUDA/HIP/musa directories or core ggml changed; always on `main` and nightly | yes |
| `hip-build` | ROCm 7.2 compiles the same targets for gfx1201 (nightly: gfx1030, gfx1100, gfx1201). The CUDA sources are compiled as HIP here, and the turbo MMA instances are excluded on HIP, so this catches the break class that matters. | same as `cuda-build` | yes |
| `vulkan-build` | Compiles the backend and every shader with `glslc` and the apt `spirv-headers`. | Vulkan directory or core ggml changed; always on `main` and nightly | yes |
| `windows-cpu` | MSVC builds `llama` and the CPU-side tests and runs them. The expert I/O code has Windows branches that nobody has built, so this is the first time they get compiled. | source or core changes; always on `main` and nightly | no, informational (`continue-on-error`) |
| `macos-metal` | Builds `llama` and `test-backend-ops` with `GGML_METAL=ON` and the embedded shader library. This compiles the Metal turbo kernels that were ported by hand. Compile only. | Metal changes; `main` and nightly | no, informational |
| `sycl-build` | oneAPI compiles `llama` and `test-backend-ops` with `GGML_SYCL=ON`. | nightly and manual `full` runs only | no, informational |
| `quasar-ci-ok` | one check that fails if a required job failed or was cancelled. Skipped jobs count as green. | always | **the check to require on `main`** |

How to read it:

- A red `cpu-tests` is a logic regression; the step summary lists each test with its time. Re-run
  the failing command from `build/bin` with the same arguments.
- A red `cuda-build` or `hip-build` is a compile break on a backend you cannot build locally. The
  log shows which file; fix it on that branch.
- A skipped GPU job means the branch did not touch that backend or core ggml. It is not a pass for
  that backend. `main` and the nightly run build everything.
- The nightly widens the architecture lists, so a break that only shows on sm_75, sm_89 or gfx1100
  appears the next morning, not on the branch.

## What CI cannot tell you

- Whether any GPU kernel gives the right answer or runs fast. There are no GPUs on hosted runners.
  Use `scripts/quasar-gate.sh --build <dir> --backend <CUDA0|Vulkan0>` on real hardware, plus the
  server commands each feature's agent left in its commit message and docs.
- Whether `-DCMAKE_CUDA_ARCHITECTURES` values outside the list actually compile (sm_90 and newer are
  PrismML's untouched Hopper code).
- Metal and SYCL runtime behaviour.
- Cold build time on 2-core private runners: a full CUDA build with three architectures is long.
  The first run of a branch is slow and later runs use the ccache restored from the cache. Caches
  are keyed per job and per architecture list, and the repository cache limit is 10 GB.

## Inherited workflows

`scripts/quasar-ci-disable.sh` renames every inherited workflow that cannot work here to
`*.yml.disabled` (the `bench.yml.disabled` convention): GitHub ignores them and git keeps them. It
is idempotent. After an upstream sync, run `scripts/quasar-ci-disable.sh` again: if a sync edited a
disabled workflow, git reports a rename/modify conflict; resolve it with `git rm` of the modified
file and rerun the script. `scripts/quasar-ci-disable.sh --check` fails if a listed workflow is
enabled. To re-enable one, `git mv` it back and delete its line in the script.

Most upstream workflows trigger on pushes to `master`, which this fork does not have (the default
branch is `main`), so on pushes they were already inert. Their pull request triggers would still
fire, which is why the unusable ones are disabled.

Groups: **S** self-hosted or HF-jobs runner, **P** publishing or upstream infrastructure or secrets
this repository does not have, **A** arm64, ppc64le, s390x or riscv runner label (assumed to be
unavailable on private repositories, which is worth verifying with one pull request), **W** scheduled
and superseded by `quasar-ci`.

| workflow | group | why disabled |
|---|---|---|
| `ai-issues.yml` | P | opencode agent on a self-hosted runner, reacts to upstream issues |
| `behavior-check.yml` | A | needs HF_TOKEN secrets and an arm64 runner |
| `build-and-test-snapdragon.yml` | P | needs the QDC_API_KEY device-farm secret |
| `build-cache.yml` | S | fills ggml-org's HF ccache buckets (HF_TOKEN_CACHE_OUTPUT), failing on a schedule here |
| `build-cmake-pkg.yml` | S | self-hosted runner (called by build-cpu) |
| `build-cpu.yml` | S | calls build-cmake-pkg; superseded by the CPU and Windows jobs in quasar-ci |
| `build-cross.yml` | A | arm64 runner label, cross-compile jobs for architectures we do not target |
| `build-ibm.yml` | A | ppc64le and s390x runners |
| `build-msys.yml` | W | weekly Windows MSYS2 build; the quasar-ci Windows job covers MSVC |
| `build-openvino.yml` | S | self-hosted Intel runner plus a Windows job we do not target |
| `build-riscv.yml` | A | riscv64 runner |
| `build-sanitize.yml` | S | matrix of self-hosted machines |
| `build-3rd-party.yml` | A | arm64 runner label |
| `build-virtgpu.yml` | A | arm64 runner label |
| `build-wasi.yml` | A | arm64 runner label |
| `build-wasm.yml` | A | arm64 runner label |
| `ci-self-hosted-cpu.yml` | S | self-hosted CPU runners |
| `ci-self-hosted-cuda.yml` | S | self-hosted / HF-jobs GPU runners |
| `ci-self-hosted-kleidiai.yml` | S | self-hosted Arm runner |
| `ci-self-hosted-metal.yml` | S | self-hosted macOS runner |
| `ci-self-hosted-openvino.yml` | S | self-hosted Intel runner |
| `ci-self-hosted-vulkan.yml` | S | self-hosted / HF-jobs GPU runners |
| `ci-self-hosted-webgpu.yml` | S | self-hosted / HF-jobs runners |
| `close-issue.yml` | P | closes stale upstream issues |
| `copilot-setup-steps.yml` | P | GitHub Copilot agent setup |
| `docker.yml` | P | publishes images to ghcr.io/ggml-org (DEPLOY_KEY_RELEASE), scheduled |
| `gguf-publish.yml` | P | publishes gguf-py to PyPI (PYPI_API_TOKEN) |
| `labeler.yml` | P | labels upstream pull requests (pull_request_target) |
| `make-release.yml` | P | upstream tagging (DEPLOY_KEY_RELEASE) |
| `models-check.yml` | S | HF-jobs and self-hosted GPU runners |
| `pr-draft-label.yml` | P | labels upstream pull requests (pull_request_target) |
| `python-check-requirements.yml` | A | arm64 runner label; re-enable with ubuntu-24.04 if the requirements check is wanted |
| `release.yml` | S | upstream release matrix on self-hosted runners with DEPLOY_KEY_RELEASE |
| `release-publish.yml` | P | publishes upstream releases (DEPLOY_KEY_RELEASE, HF_TOKEN_UI_STATIC_OUTPUT) |
| `server-sanitize.yml` | S | HF-jobs runner |
| `server-self-hosted.yml` | S | self-hosted / HF-jobs GPU runners |
| `ui-build-self-hosted.yml` | S | self-hosted runner (called by ui-self-hosted) |
| `ui-publish.yml` | P | publishes the UI bundle to HF (hf_token) |
| `ui-self-hosted.yml` | S | self-hosted Playwright runner |
| `winget.yml` | P | updates the upstream winget package (WINGET_GITHUB_TOKEN) |

### Kept (they run on hosted runners)

| workflow | trigger here | note |
|---|---|---|
| `build-android`, `build-cann`, `build-opencl`, `build-webgpu` | PR path filters, manual | upstream backends we do not change; cheap compile checks |
| `build-apple` | PR on `ggml/src/ggml-metal/**`, manual | macOS, 10x minutes; `quasar-ci` has its own single Metal job |
| `build-cuda-ubuntu` | PR on `ggml/src/ggml-cuda/**`, manual | upstream CUDA 12.6 / sm_89, HIP gfx1030 and MUSA jobs; overlaps `cuda-build` and `hip-build`, adds MUSA |
| `build-cuda-windows` | manual | |
| `build-sycl` | PR path filters, manual | overlaps `sycl-build`; its jobs are `continue-on-error` |
| `build-vulkan` | PR path filters, manual | includes an arm64 and a Windows job; the arm64 job may queue forever on a private repo |
| `hip-quality-check` | PR on `.cu`/`.cuh` | VGPR spill check for CDNA; useful for the turbo kernels |
| `server`, `ui`, `ui-build` | PR path filters, manual | server tests; `server` has an arm64 job that may queue |
| `check-vendor`, `code-style`, `editorconfig`, `pre-tokenizer-hashes`, `update-ops-docs` | push / PR on matching paths | lint-style checks |
| `python-lint`, `python-type-check` | push / PR on Python files | type-check is green again (see below) |
| `release-prism`, `tqp-release`, `tqp-linux-release` | manual or tag push | PrismML's and TheTom's release builds; unused until we cut a release |

They use ggml-org's ccache-in-HF-buckets setup. Without `HF_TOKEN_CI` the restore step only prints
"No ccache found", so they still work, just cold.

## Python type-check

`ty` ran on every push and failed. Two causes were fixed.

1. `gguf-py/gguf/gguf_writer.py` used `Keys.Attention.VALUE_SCALE` and
   `Keys.Clip.HAS_GEN_AUDIO_ENCODER`, which the TurboQuant merge had dropped from
   `gguf-py/gguf/constants.py`. `add_value_scale` and the clip writer raised `AttributeError`. Both
   keys are restored from `prismml/prism`.
2. The rest were TurboQuant's `examples/drama3` and `benchmarks` (they need sglang and torch stacks
   that CI does not install) and quasar's own stdlib helpers. `ty.toml` now excludes the first and
   relaxes five rules for the second. Core `gguf-py` and `conversion/` are still checked in full.

## Adding a backend job

Copy the closest job in `quasar-ci.yml`: install the toolchain, restore a ccache keyed by the job,
configure with `-DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF`, and build only `llama`,
`test-backend-ops` and the tests that link the backend. Run `actionlint` before pushing:
`nix run nixpkgs#actionlint -- .github/workflows/quasar-ci.yml`.
