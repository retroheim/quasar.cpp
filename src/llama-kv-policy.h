#pragma once

#include "ggml.h"

#include <cstdint>
#include <set>

// KV cache policy for the fork's TurboQuant and attention-rotation knobs, resolved once per
// context from llama_context_params (CLI) with the legacy environment variables as fallbacks.
//
//   field           CLI / context param        legacy env alias
//   auto_asym       kv_auto_asym                TURBO_AUTO_ASYMMETRIC (=0 disables)
//   layer_adaptive  kv_layer_adaptive           TURBO_LAYER_ADAPTIVE
//   rot_k, rot_v    kv_rot_k, kv_rot_v          LLAMA_ATTN_ROT_K_OVERRIDE, LLAMA_ATTN_ROT_V_OVERRIDE
//   rot_k_nrot      kv_rot_k_nrot               LLAMA_ATTN_ROT_K_NROT
//   rot_disable     (llama_model_set_attn_rot)  LLAMA_ATTN_ROT_DISABLE
//   innerq          -                           TURBO_INNERQ (CUDA calibration)
//
// Sparse-V is not part of this policy: it is a backend-side kernel choice that does not change the
// graph, and the name covers two different mechanisms. CUDA (quantized V) and Metal (TURBO_SPARSE_V,
// default on) skip the V dequant where every attention weight is below 1e-6, which is approximate.
// Vulkan (GGML_VK_FA_SPARSE_DISABLE) gathers only the finite mask positions named by the sparse-mask
// hint, which is exact. See docs/quasar/FA-COVERAGE.md.
struct llama_kv_policy {
    bool auto_asym      = true;  // turbo K -> q8_0 when K == V type and GQA ratio >= 6 (non-MLA)
    int  layer_adaptive = -1;    // -1: default rule (turbo2 V on >= 8 layers -> mode 7), >= 0: explicit mode
    bool rot_disable    = false; // hard lock-out of attention rotation for both sides
    int  rot_k          = -1;    // -1: default (on for quantized non-turbo K), 0: off, 1: on
    int  rot_v          = -1;    // same for V
    int  rot_k_nrot     = 0;     // 0: upstream's largest power of 2 dividing head_dim, > 0: forced size
    bool innerq         = false; // InnerQ per-channel equalization of Q/V around the WHT (CUDA only)

    std::set<uint32_t> q8_k_layers;

    bool layer_adaptive_explicit() const { return layer_adaptive >= 0; }
};

// cli values: < 0 means "not set" (fall back to the env alias, then the default)
llama_kv_policy llama_kv_policy_resolve(
        int32_t layer_adaptive, int32_t auto_asym, int32_t rot_k, int32_t rot_v, int32_t rot_k_nrot);

// the policy of the context being constructed, or the env-resolved default outside of one
const llama_kv_policy & llama_kv_policy_current();

// makes `policy` current for the lifetime of the scope (memory modules copy it at construction)
struct llama_kv_policy_scope {
    explicit llama_kv_policy_scope(const llama_kv_policy & policy);
    ~llama_kv_policy_scope();

    llama_kv_policy_scope(const llama_kv_policy_scope &) = delete;
    llama_kv_policy_scope & operator=(const llama_kv_policy_scope &) = delete;

private:
    const llama_kv_policy * prev;
};

// TurboQuant WHT rotation constants handed to the graph (all null when no KV layer is turbo).
// The rotation s2 * (H/sqrt(g)) * s1 is built from upstream's Hadamard mul_mat hint, so every
// backend's FWHT path and PrismML's signed-FWHT fusions run it.
struct llm_turbo_wht {
    ggml_tensor * h64    = nullptr; // normalized 64x64 Sylvester Hadamard
    ggml_tensor * h128   = nullptr; // normalized 128x128 Sylvester Hadamard
    ggml_tensor * signs  = nullptr; // [128, 2]: row 0 = s1, row 1 = s2 (64-groups use the first 64)
    ggml_tensor * innerq = nullptr; // InnerQ per-channel scale_inv, null when InnerQ is off

    bool valid() const { return signs != nullptr; }
};
