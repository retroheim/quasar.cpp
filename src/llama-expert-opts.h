#pragma once

#include <cstdlib>
#include <string>
#include <unordered_map>

// Tuning options of the expert residency runtime of a context, from llama_context_params::expert_opts:
// "key=value,key=value". Each key falls back to its LLAMA_EXPERT_* environment variable, which stays as a deprecated
// alias. Keys (see docs/quasar/BENCH-MOE-AMD-HOST.md and the CLI help):
//   route, prefill_route, prefill_min_tokens, prefill_slots, skip_weight, upload_mib, upload_per_layer,
//   heat_decay, score_gain, prefetch, prefetch_alpha, prefetch_tau, prefetch_depth, prefetch_temporal_depth,
//   prefetch_decay, prefetch_max, prefetch_inflight, heat_file (warm start: per-expert selections saved at the end,
//   seeding the heat of the next start)
// and, for the upstream MoE cache (--moe-cache-mib) that shares this string: moe_cache_policy = slru | classlru
struct llama_expert_opts {
    std::unordered_map<std::string, std::string> kv;

    // unknown keys are kept (and warned about) so a typo is visible in the log
    static llama_expert_opts parse(const char * s);

    // the value of key, else the environment variable env, else nullptr
    const char * get(const char * key, const char * env) const {
        const auto it = kv.find(key);
        if (it != kv.end()) {
            return it->second.c_str();
        }
        return env ? std::getenv(env) : nullptr;
    }
};
