#include "llama-expert-opts.h"

#include "llama-impl.h"

#include <cstdlib>
#include <cstring>
#include <unordered_set>

static const std::unordered_set<std::string> llama_expert_opt_keys = {
    "route", "prefill_route", "prefill_min_tokens", "prefill_slots", "skip_weight", "upload_mib", "upload_per_layer",
    "heat_decay", "score_gain", "offload_min_tokens", "prefetch", "prefetch_alpha", "prefetch_tau", "prefetch_depth",
    "prefetch_temporal_depth", "prefetch_decay", "prefetch_max", "prefetch_inflight", "heat_file",
    "moe_cache_policy", // read by the upstream MoE cache (llama-moe-cache.cpp), not by the residency runtime
};

llama_expert_opts llama_expert_opts::parse(const char * s) {
    llama_expert_opts res;
    if (s == nullptr) {
        return res;
    }
    std::string str(s);
    size_t pos = 0;
    while (pos <= str.size()) {
        size_t end = str.find(',', pos);
        if (end == std::string::npos) {
            end = str.size();
        }
        const std::string item = str.substr(pos, end - pos);
        pos = end + 1;
        if (item.empty()) {
            continue;
        }
        const size_t eq = item.find('=');
        if (eq == std::string::npos || eq == 0) {
            LLAMA_LOG_WARN("%s: ignoring malformed expert option '%s' (expected key=value)\n", __func__, item.c_str());
            continue;
        }
        const std::string key = item.substr(0, eq);
        if (llama_expert_opt_keys.count(key) == 0) {
            LLAMA_LOG_WARN("%s: unknown expert option '%s'\n", __func__, key.c_str());
        }
        res.kv[key] = item.substr(eq + 1);
    }
    return res;
}

const char * llama_expert_opts::get(const char * key, const char * env) const {
    const auto it = kv.find(key);
    if (it != kv.end()) {
        return it->second.c_str();
    }
    return env ? getenv(env) : nullptr;
}
