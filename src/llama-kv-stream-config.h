#pragma once

#include <cstdint>
#include <string>

constexpr uint32_t LLAMA_KV_STREAM_PAGE_TOKENS = 256;
constexpr uint32_t LLAMA_KV_STREAM_MAX_DECODE_QUERY = 32;

constexpr uint32_t llama_kv_stream_page_count(uint32_t tokens) {
    return tokens / LLAMA_KV_STREAM_PAGE_TOKENS + (tokens % LLAMA_KV_STREAM_PAGE_TOKENS != 0);
}

// A zero target keeps the uniform layout for long prompts and resident caches.
constexpr uint32_t llama_kv_stream_layout_tokens(uint32_t active, uint32_t query, uint32_t resident_pages) {
    return query <= LLAMA_KV_STREAM_MAX_DECODE_QUERY && llama_kv_stream_page_count(active) > resident_pages ? active : 0;
}

// Borrow whole rounds of ring slots only if all active layers fit and a full layer can still be staged.
constexpr uint32_t llama_kv_stream_decode_slots(uint32_t ring, uint32_t resident, uint32_t layers, uint32_t active) {
    if (active <= resident || layers == 0) {
        return ring;
    }
    const uint64_t extra = uint64_t(active - resident)*layers;
    return extra + active <= ring ? ring - uint32_t(extra) : ring;
}

// A speculative rollback must not resize the same pool again on the next verification.
struct llama_kv_stream_decode_ring {
    uint32_t peak_pages = 0;

    uint32_t slots(uint32_t ring, uint32_t resident, uint32_t layers, uint32_t active) {
        if (active > peak_pages) {
            peak_pages = active;
        }
        return llama_kv_stream_decode_slots(ring, resident, layers, peak_pages);
    }
};

struct llama_kv_stream_config {
    uint64_t arena_bytes         = 0;
    uint64_t minimum_arena_bytes = 0;

    // TurboQuant: replaces upstream's single-architecture ("Qwen3.5 only")
    // allowlist with the same "does this cache have a standard, uniform
    // per-layer geometry" test used elsewhere in this fork (MLA/hybrid-SWA
    // caches and recurrent architectures need their own region-planning
    // logic block KV streaming does not implement). Real (type_k, type_v)
    // backend-capability support is checked later, per-layer, inside
    // llama_kv_cache's constructor where the actual device is known - not
    // duplicated here.
    bool unified_kv_cache = false;

    bool context_default = false;
    bool single_sequence = false;
    bool flash_attention = false;
    bool kv_offload      = false;

    // For an iSWA-shaped cache (llama_kv_cache_iswa: separate kv_base +
    // kv_swa), --swa-full makes kv_swa full-context-length too, so both
    // sub-caches would try to attach a streaming runtime to the same
    // single-lease CUDA phase arena - the second one to construct always
    // fails. Set this to (params.swa_full && hparams.is_swa_any()) so that
    // failure surfaces here with a clear reason instead of the generic
    // "failed to create CUDA block KV streaming runtime" from whichever
    // sub-cache loses the race to bind the arena.
    bool swa_full_conflict = false;
};

struct llama_kv_stream_config_result {
    bool valid   = false;
    bool enabled = false;
    std::string error;
};

llama_kv_stream_config_result llama_kv_stream_config_validate(const llama_kv_stream_config & config);

struct llama_kv_stream_phase_plan_params {
    uint64_t arena_bytes        = 0;
    uint64_t compute_bytes      = 0;
    uint64_t compute_alignment  = 0;
    uint64_t page_bytes         = 0;
    uint64_t conversion_bytes   = 0;
    uint32_t layer_count        = 0;
    uint32_t minimum_ring_pages = 0;
};

struct llama_kv_stream_phase_plan {
    bool valid = false;
    std::string error;

    uint64_t kv_offset        = 0;
    uint64_t kv_bytes         = 0;
    uint64_t compute_offset   = 0;
    uint64_t compute_bytes    = 0;
    uint64_t resident_bytes   = 0;
    uint64_t ring_bytes       = 0;
    uint64_t conversion_bytes = 0;
    uint64_t unused_bytes     = 0;

    uint32_t resident_pages_per_layer = 0;
    uint32_t ring_pages = 0;
};

llama_kv_stream_phase_plan llama_kv_stream_phase_plan_make(
    const llama_kv_stream_phase_plan_params & params);

enum llama_kv_stream_phase {
    LLAMA_KV_STREAM_PHASE_AUTOMATIC,
    LLAMA_KV_STREAM_PHASE_PROMPT,
    LLAMA_KV_STREAM_PHASE_GENERATION,
};

bool llama_kv_stream_phase_is_generation(
    llama_kv_stream_phase phase, uint32_t batch_tokens, uint32_t outputs = 0, uint32_t verify_max = 1);
