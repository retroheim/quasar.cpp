#include "llama-kv-policy.h"

#include <cstdlib>
#include <thread>

int main() {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s("TURBO_LAYER_ADAPTIVE", "") == 0);
#else
    GGML_ASSERT(unsetenv("TURBO_LAYER_ADAPTIVE") == 0);
#endif
    GGML_ASSERT(!llama_kv_policy_current().layer_adaptive_explicit());

#ifdef _WIN32
    GGML_ASSERT(_putenv_s("TURBO_LAYER_ADAPTIVE", "7") == 0);
#else
    GGML_ASSERT(setenv("TURBO_LAYER_ADAPTIVE", "7", 1) == 0);
#endif
    const auto off = llama_kv_policy_resolve(0, -1, -1, -1, -1);
    const auto custom = llama_kv_policy_resolve(3, -1, -1, -1, -1);
    GGML_ASSERT(off.layer_adaptive == 0 && off.layer_adaptive_explicit());
    GGML_ASSERT(llama_kv_policy_current().layer_adaptive == 7);
    {
        llama_kv_policy_scope outer(off);
        {
            llama_kv_policy_scope inner(custom);
            GGML_ASSERT(llama_kv_policy_current().layer_adaptive == 3);
            std::thread([] {
                GGML_ASSERT(llama_kv_policy_current().layer_adaptive == 7);
            }).join();
        }
        GGML_ASSERT(llama_kv_policy_current().layer_adaptive == 0);
    }
    GGML_ASSERT(llama_kv_policy_current().layer_adaptive == 7);
}
