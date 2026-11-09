#pragma once

// quasar: host prompt cache and slot matching helpers
// ideas from ik_llama.cpp (Iwan Kawrakow): PR #2641 (checkpoint trim), PR #1079 (reasoning-aware slot match)

#include "server-common.h"

#include "common.h"

#include <list>
#include <string>
#include <unordered_set>

struct server_prompt_cache;
struct llama_vocab;

// removes reasoning spans from a token list before prompt matching
// clients strip reasoning from the chat history they send back, but the slot keeps it, so the raw LCP stops at the first reasoning block
struct server_reasoning_strip {
    llama_token beg = LLAMA_TOKEN_NULL;
    llama_token end = LLAMA_TOKEN_NULL;

    // whitespace tokens dropped right after the end token (templates render "</think>\n\n" but omit it in history)
    std::unordered_set<llama_token> ws_after_end;

    bool enabled() const {
        return beg != LLAMA_TOKEN_NULL && end != LLAMA_TOKEN_NULL;
    }

    // spec: "none", "auto" (<think>,</think>) or "BEGIN,END"; both must be single tokens
    // returns false and sets err when the spec cannot be used
    bool init(const llama_vocab * vocab, const std::string & spec, std::string & err);

    // a span runs from beg to end inclusive; an unclosed span runs to the end of the list
    llama_tokens strip(const llama_tokens & tokens) const;
};

struct server_prompt_match {
    size_t lcp = 0;
    size_t n_a = 0;
    size_t n_b = 0;
};

// LCP of a and b and their lengths; reasoning spans are excluded when rs is enabled and neither list has mtmd chunks
server_prompt_match server_prompt_match_tokens(const server_reasoning_strip * rs, const server_tokens & a, const server_tokens & b);

// mark checkpoints to drop until at least n_over bytes are freed, oldest first
// the prompt-end checkpoint (largest n_tokens) goes last, and never when keep_end is set
// returns the bytes freed; drop is resized to ckpts.size()
size_t server_prompt_checkpoints_pick_drop(const std::list<common_prompt_checkpoint> & ckpts, size_t n_over, bool keep_end, std::vector<bool> & drop);

// copy of ckpts without the entries marked in drop (an empty drop keeps all)
std::list<common_prompt_checkpoint> server_prompt_checkpoints_copy_kept(const std::list<common_prompt_checkpoint> & ckpts, const std::vector<bool> & drop);

// drop context checkpoints until size() + size_reserve fits in limit_size: oldest state first, oldest checkpoint first
// the prompt-end checkpoint (largest n_tokens) of each state is kept, it is the restore point of the next turn
void server_prompt_cache_trim_checkpoints(server_prompt_cache & cache, size_t size_reserve);
