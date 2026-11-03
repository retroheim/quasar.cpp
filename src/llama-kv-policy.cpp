#include "llama-kv-policy.h"

#include <cstdlib>

static int32_t env_int(const char * name, int32_t def) {
    const char * env = getenv(name);
    return env ? atoi(env) : def;
}

llama_kv_policy llama_kv_policy_resolve(
        int32_t layer_adaptive, int32_t auto_asym, int32_t rot_k, int32_t rot_v, int32_t rot_k_nrot) {
    llama_kv_policy p;

    if (auto_asym >= 0) {
        p.auto_asym = auto_asym != 0;
    } else {
        const char * env = getenv("TURBO_AUTO_ASYMMETRIC");
        p.auto_asym = !(env && env[0] == '0');
    }

    p.layer_adaptive = layer_adaptive >= 0 ? layer_adaptive : env_int("TURBO_LAYER_ADAPTIVE", -1);

    p.rot_disable = env_int("LLAMA_ATTN_ROT_DISABLE", 0) != 0;

    if (rot_k >= 0) {
        p.rot_k = rot_k != 0;
    } else if (getenv("LLAMA_ATTN_ROT_K_OVERRIDE")) {
        p.rot_k = env_int("LLAMA_ATTN_ROT_K_OVERRIDE", 0) != 0;
    }
    if (rot_v >= 0) {
        p.rot_v = rot_v != 0;
    } else if (getenv("LLAMA_ATTN_ROT_V_OVERRIDE")) {
        p.rot_v = env_int("LLAMA_ATTN_ROT_V_OVERRIDE", 0) != 0;
    }

    p.rot_k_nrot = rot_k_nrot >= 0 ? rot_k_nrot : env_int("LLAMA_ATTN_ROT_K_NROT", 0);

#ifdef GGML_USE_CUDA
    // the CUDA backend calibrates and finalizes the InnerQ scales; elsewhere they stay identity
    p.innerq = env_int("TURBO_INNERQ", 0) > 0;
#endif

    return p;
}

static thread_local const llama_kv_policy * g_kv_policy_current = nullptr;

const llama_kv_policy & llama_kv_policy_current() {
    if (g_kv_policy_current) {
        return *g_kv_policy_current;
    }
    // outside of a context constructor (tools/tests building caches directly): env only
    static thread_local llama_kv_policy env_policy;
    env_policy = llama_kv_policy_resolve(-1, -1, -1, -1, -1);
    return env_policy;
}

llama_kv_policy_scope::llama_kv_policy_scope(const llama_kv_policy & policy) : prev(g_kv_policy_current) {
    g_kv_policy_current = &policy;
}

llama_kv_policy_scope::~llama_kv_policy_scope() {
    g_kv_policy_current = prev;
}
