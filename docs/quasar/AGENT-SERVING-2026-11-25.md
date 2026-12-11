# Agent serving on the AMD host: log forensics and backlog (2026-11-25)

Workload: opencode 2.3.0 against Ternary Bonsai 2 27B (hybrid: 48 GDN + 16 attention layers, MTP head,
PQ2_0 weights), `-c 262144 -np 2 --kv-unified`, turbo3 K/V, `--cache-ram 16384`, one instance on the
RX 9070 XT (default) and one on the RTX A4000. Sources: opencode.db, opencode.log, both units' journals,
kernel log, and three code-reading research passes (opencode bundle, upstream llama.cpp/ik, ggml-vulkan).

## What failed and what fixed it

| Failure in the logs | Cause | Fix |
|---|---|---|
| 15x "Timed out waiting for response headers", 65 cancelled tasks, subagents respawned 3x | headers held until the first token; opencode headers timeout 300 s | `TAG_QUASAR_STREAM_EARLY_HEADERS` (c17a932b1); the host config `headerTimeout`/`chunkTimeout` 30 min |
| two sessions failed together, "Context size has been exceeded" | 161K + 151K prompts in one 262144-cell unified pool | `TAG_QUASAR_UNIFIED_ADMIT` |
| 400 `reasoning_effort "high"` | upstream #32332 400 pre-empted the allow/fallback | `TAG_QUASAR_EFFORT_NEAREST` (high -> xhigh) |
| main agent re-processed 90-100K tokens after each subagent round | `select()` read the cache only when the slot lost its own tokens | `TAG_QUASAR_CACHE_SHORT_MATCH` (upstream #28992 does the same; drop on sync) |
| every wake from sleep would re-prefill 160K tokens | `load_model()` built a new prompt cache; slot states died with the contexts | `TAG_QUASAR_SLEEP_KEEPS_CACHE` |
| one turn kept 3725 of 161609 cached tokens | client changed its prompt early; cause unproven | `TAG_QUASAR_PROMPT_DIVERGENCE` logs position + text |
| VRAM held for 12 h past the 30 min idle | LiteLLM 1.108 model-info refresh polls `/v1/models` every 5 min; proxyd arms its exit timer only after a connection closes | the host config 2ed2ed50 (`--sleep-idle-seconds`), e4db7e8c (`disable_model_info_refresh`) |
| 92% of generated text was reasoning, 14-16K-token thinks | Bonsai 2 template defaults to `xhigh`; opencode sends no effort (all 277 turns: variant `default`) | `--chat-template-kwargs {"reasoning_effort":"medium"}` |
| A4000 ErrorOutOfDeviceMemory (2542796800 B) at 160K, 24x | LM head PQ2_0 [5120, 248320] dequantized to f16 (exactly 2425 MiB) when a matmul has 5-8 rows on coopmat2 (2 slots x MTP verify = 6); also re-expands every PQ2_0 weight per such step | `GGML_VK_DISABLE_NARROW_MUL_MAT=1` on the A4000 unit; code fix `TAG_QUASAR_VK_PRISM_MATVEC` on branch `feat/vk-nvidia-prism-turbo-cm2` (unvalidated) |
| A4000 prefill 205 -> 38 t/s by 140K, decode 6.4 t/s at 160K (9070 XT: 234 / 22) | turbo K/V gated off the coopmat2 FA path by a stale check; coopmat1 Br=16 decodes each KV head 192x per layer per 512-token ubatch | `TAG_QUASAR_VK_TURBO_CM2` on the same branch (unvalidated) |

Checked clean: socket proxies, LiteLLM logs, kernel (no amdgpu/NVRM faults since the move), model tool calls
(no format or parse errors since 11-15). opencode's `doom_loop` permission is a no-op in 2.3 (removed).

## Backlog, ranked by expected effect

1. **A4000 window** (owner stops the nvidia-0 unit and its socket): validate `feat/vk-nvidia-prism-turbo-cm2`
   (`test-backend-ops -o FLASH_ATTN_EXT` turbo2/3/4 hsk=256 GQA; `-o MUL_MAT` PQ2_0/PTQ1_0 n=5..8), KLD gate,
   alternating-build A/B. Also run `.context/kv-27b-256k/run27b.sh`: turbo3 KLD on the 27B was never measured
   (9B: turbo3/turbo3 mean KLD 0.0149 vs q8_0/q4_0 0.0016).
2. **MTP drafts past EOG stay in the KV** (upstream #32771, open; #28049): accepted draft tokens after the stop
   token are written to the slot, so the next turn diverges there and falls back to a checkpoint. **Done**
   (11824619e, port of #32771; Bonsai 4B MTP: 4 of 12 stop points kept 1-2 stale tokens before, none after).
3. **Disk prompt cache** (upstream #32303, open, `--cache-disk`): survives restarts, deploys and the proxy idle
   stop. For quasar: add turbo types, `--kv-auto-asym`, `LLAMA_ATTN_ROT_*` and draft KV types to its
   compatibility id; write from host copies off the main thread (temp + rename + checksum, as the spill code
   does); raise `TimeoutStopSec` so the shutdown save completes. Fold `--cache-spill-dir` into it.
   **Ported** on `feat/cache-disk` (on the sync branch): the compatibility id covers the turbo/rotation options
   and env, the draft KV and the speculative types; the PR already writes temp + rename; flushed on sleep and
   shutdown. Not done: the write still runs on the main thread (a pop_oldest of a 27B prompt with 32
   checkpoints writes several GiB), and the spill directory is separate. Deploy is the owner's call.
4. **Checkpoint economy** (150 MiB each, 32 per slot): pin three anchors (end of system+tools, start of the
   last real user turn, prompt end) and evict the rest by largest remaining gap instead of oldest-first (ideas
   from ik #2020/#2491, ggml #25592); try `-ctxcp 16`; port #30683 (no re-copy of existing checkpoints);
   f16 recurrent state (#31810) only after a GDN KLD gate. #30683 is approved upstream but not merged: it keeps
   an existing checkpoint at the same position instead of copying it again (25-45% of prompt time on a shared
   prefix with a new user message), and fixes `--cache-reuse` restoring a checkpoint over shifted tokens (quasar
   has the same bug; the AMD host does not set `--cache-reuse`). Take it with the sync that brings it.
5. **Unified pool on Vulkan**: FA row lists (#29510) are refused by ggml-vulkan, so every ubatch builds a dense
   mask over the whole pool and attention walks the other slot's cells; #28495 measured prefill -42..54% with
   a resident second session. A/B first (other slot empty vs 150K), then row-list support in Vulkan FA and a
   cheaper mask build (ik #2924 idea).
6. **Vulkan turbo prefill**: a `dequant_turbo*_transpose` shader would let `use_dequant_kv` decode K/V once
   per ubatch (needs a turbo-specific reuse threshold <= 3072, or `-ub 1024`). Decode on NVIDIA: GQA
   `split_k = 2*SMs/(tokens*4)` gives 24 splits on the A4000; try ~8x SMs for large KV.
7. **Sleep robustness**: a wake that cannot reload (VRAM taken by a game on the 9070 XT) hits
   `GGML_ABORT("failed to reload model after sleeping")`; answer 503 and stay asleep instead. **Done**
   (d3c9eb0b7, `TAG_QUASAR_SLEEP_WAKE_FAIL`).
8. **Reasoning in history**: the template keeps reasoning in assistant turns, opencode does not send it back,
   so each turn diverges at the previous answer (small re-process). Compare `interleaved` reasoning against
   `preserve_thinking=false`; see #30357 (reasoning whitespace round trip).
9. **Upstream sync notes**: #28992 supersedes CACHE_SHORT_MATCH; #32828 + #30997 overlap UNIFIED_RESTORE
   (keep the make_room callback only if its test fails without it; **kept**: upstream #30997 retries after a
   failed restore and saves the idle slots in between, which under the RAM limit can evict the very entry it
   retries; make_room takes the entry out of the list first and skips the failed attempt); #31669/#32721 GDN replay vs PrismML replay
   (compare Vulkan prefill first). Watch #32358 (cross-slot shared prefix), #27210 (adaptive MTP depth).
10. **opencode** (no server change): no subagent concurrency cap in 2.3 (PRs #55983/#63227 pending) - queueing
    now works, or set `permission.task = "ask"`; `agent.title.disable` saves one request per new session;
    the `ollama` provider is polled every 30 s (`/api/tags`, harmless); `OPENCODE_DISABLE_MODELS_FETCH=1`
    silences the failing models.dev refresh.
