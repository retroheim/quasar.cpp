#pragma once

#include <algorithm>
#include <array>
#include <memory>

// quasar: host prompt cache and slot matching helpers
// ideas from ik_llama.cpp (Iwan Kawrakow): PR #2641 (checkpoint trim), PR #1079 (reasoning-aware slot match)

#include "server-common.h"

#include "common.h"

#include <list>
#include <optional>
#include <string>
#include <unordered_set>

struct server_prompt_cache;
struct server_ckpt_spill;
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

class server_prompt_matcher {
public:
    server_prompt_matcher(const server_reasoning_strip * strip, const server_tokens & input);
    server_prompt_match match(const server_tokens & candidate);

private:
    const server_tokens & input;
    const server_reasoning_strip * strip;
    std::optional<llama_tokens> stripped_input;
};

// prompt checkpoints as kept by the server prompt cache (upstream: shared, immutable)
using server_ckpt_list = std::list<std::shared_ptr<const common_prompt_checkpoint>>;

// mark checkpoints to drop until at least n_over bytes are freed, oldest first except the first one
// the first checkpoint goes after the others, the prompt-end one (largest n_tokens) goes last, and never when keep_end is set
// returns the bytes freed; drop is resized to ckpts.size()
size_t server_prompt_checkpoints_pick_drop(const server_ckpt_list & ckpts, size_t n_over, bool keep_end, std::vector<bool> & drop);

// copy of ckpts without the entries marked in drop (an empty drop keeps all)
// dropped entries are written to spill when it is set, tokens is the prompt they belong to
server_ckpt_list server_prompt_checkpoints_copy_kept(const server_ckpt_list & ckpts, const std::vector<bool> & drop,
        const server_tokens * tokens = nullptr, server_ckpt_spill * spill = nullptr);

// drop context checkpoints until size() + size_reserve fits in limit_size: oldest state first, checkpoints in the order above
// the prompt-end checkpoint (largest n_tokens) of each state is kept, it is the restore point of the next turn
// dropped checkpoints go to cache.spill when it is set. Returns the remaining cached bytes.
size_t server_prompt_cache_trim_checkpoints(server_prompt_cache & cache, size_t size_reserve);

// quasar: context checkpoints spilled to disk instead of dropped [TAG_QUASAR_CKPT_SPILL]
// idea from ik_llama.cpp (PR #2446, TitanMamo): a checkpoint evicted by the slot cap or the prompt
// cache limit is written to a directory (meant for an Optane/NVMe drive) and read back when a later
// prompt shares its token prefix and no resident checkpoint is as close
// entries are keyed by a hash of the token prefix they cover; the file also stores the tokens, a
// context identity and a payload checksum, and any mismatch on load removes the file
// files belong to this process only: they are removed on clear(), on destruction and when over the cap
struct server_ckpt_spill {
    struct entry {
        uint64_t    key      = 0; // server_ckpt_spill::hash_tokens of the first n_tokens tokens
        int64_t     n_tokens = 0;
        llama_pos   pos_min  = 0;
        llama_pos   pos_max  = 0;
        size_t      size     = 0; // file size in bytes
        uint64_t    used     = 0; // last put/load, for LRU eviction
        std::string path;
    };

    server_ckpt_spill() = default;
    server_ckpt_spill(const server_ckpt_spill &) = delete;
    server_ckpt_spill & operator=(const server_ckpt_spill &) = delete;
    ~server_ckpt_spill();

    // dir: directory, created if missing; empty disables spilling
    // max_size: bytes on disk, 0 = no limit
    // ident: identity of the model and context, see server_ckpt_spill_ident
    // removes files left by processes that are no longer running
    bool init(const std::string & dir, size_t max_size, uint64_t ident, std::string & err);

    bool enabled() const { return !dir.empty(); }

    // bytes on disk
    size_t size() const;

    const std::vector<entry> & entries() const { return list; }

    // write ckpt, which covers tokens[0, ckpt.n_tokens), to a new file (tmp + rename)
    // an entry with the same prefix is only marked as used; LRU entries are removed to stay under the cap
    // returns false if nothing was written (disabled, too short a token list, too large, I/O error)
    bool put(const llama_tokens & tokens, const common_prompt_checkpoint & ckpt);

    // the entry with the most tokens such that n_tokens <= n_max, tokens[0, n_tokens) matches and accept() is true
    // returns nullptr if there is none
    template <typename F>
    const entry * find(const llama_tokens & tokens, int64_t n_max, F && accept) const {
        struct prefix_hash {
            int64_t length = 0;
            uint64_t hash = 0;
        };
        std::array<prefix_hash, 4> recent{};
        size_t next = 0;
        const entry * best = nullptr;
        for (const auto & e : list) {
            if (e.n_tokens > n_max || e.n_tokens > (int64_t) tokens.size() || (best && best->n_tokens >= e.n_tokens)) {
                continue;
            }
            uint64_t hash;
            if (e.n_tokens < 64) {
                hash = hash_tokens(tokens.data(), e.n_tokens);
            } else {
                const auto hit = std::find_if(recent.begin(), recent.end(), [&](const auto & r) { return r.length == e.n_tokens; });
                if (hit == recent.end()) {
                    hash = hash_tokens(tokens.data(), e.n_tokens);
                    recent[next] = {e.n_tokens, hash};
                    next = (next + 1) % recent.size();
                } else {
                    hash = hit->hash;
                }
            }
            if (e.key == hash && accept(e)) {
                best = &e;
            }
        }
        return best;
    }

    // read and validate the file of e into out (id_task = -1); on any mismatch the file and the entry are removed
    // e must come from entries() / find(), it is invalid after this call
    bool load(const entry & e, const llama_tokens & tokens, common_prompt_checkpoint & out);

    // remove every file and entry
    void clear();

    static uint64_t hash_tokens(const llama_token * tokens, size_t n);
    static uint64_t hash_bytes(uint64_t h, const void * data, size_t size);

private:
    std::string dir;
    size_t   max_size = 0;
    size_t   disk_bytes    = 0;
    uint64_t ident    = 0;
    uint64_t n_used   = 0;
    uint64_t n_files  = 0;

    std::vector<entry> list;

    void remove_file(const entry & e);
    void erase(size_t i);
    void make_room(size_t size_limit);
};

// identity of a target (+ draft) context: model description, size and parameter count, sequence
// context size and the llama sequence state version; a spilled file from another identity is rejected
uint64_t server_ckpt_spill_ident(const llama_context * ctx_tgt, const llama_context * ctx_dft);
