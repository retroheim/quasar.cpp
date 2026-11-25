#pragma once

#include "server-common.h"
#include "server-task.h"

#include <functional>
#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;

    // quasar: the bounds get_reuse() checked, for a checkpoint found outside the prompt (spill directory) [TAG_QUASAR_CKPT_SPILL]
    bool      need_ckpt     = false; // the live state cannot be used as it is
    llama_pos pos_min_thold = 0;     // a checkpoint is usable when pos_min < pos_min_thold or pos_min == 0
    llama_pos pos_next_max  = 0;     // pos_next of the shared prefix, a usable checkpoint ends at or before it
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    // quasar: point res at ckpt, which must pass the res.pos_min_thold / res.pos_next_max checks [TAG_QUASAR_CKPT_SPILL]
    void use_ckpt(server_prompt_reuse & res, std::shared_ptr<const common_prompt_checkpoint> ckpt) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // quasar: reasoning-aware prompt matching, nullptr = raw tokens [TAG_QUASAR_REASONING_STRIP]
    const struct server_reasoning_strip * reasoning_strip = nullptr;

    // quasar: dropped checkpoints are spilled to disk, nullptr = dropped [TAG_QUASAR_CKPT_SPILL]
    struct server_ckpt_spill * spill = nullptr;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the entry load() would restore instead of the slot's own state, or end; lcp_out gets its LCP with tokens_new
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new,
            const std::vector<common_adapter_lora_info> & lora_new, int * lcp_out) const;

    // the cache holds a better match for tokens_new than prompt (upstream #28992): the slot scheduler then
    // runs the cache update even when the slot itself would keep most of its tokens
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    // make_room: called with the entry to restore once it is out of the list, so whatever the caller
    //            saves to the cache to free memory cannot evict it [TAG_QUASAR_UNIFIED_RESTORE]
    // returns false if a restore failed, the entry is then back in the cache
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
              const std::function<void(const server_prompt &)> & make_room = {});

    void update();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // quasar: reasoning-aware prompt matching, nullptr = raw tokens [TAG_QUASAR_REASONING_STRIP]
    const struct server_reasoning_strip * reasoning_strip = nullptr;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora) const;
};
