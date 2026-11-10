#pragma once

// Replacement policies of the device slot cache of host-resident MoE experts (llama_moe_cache).
//
// Header-only so that tests/test-moe-cache-policy.cpp can drive the production code with recorded expert-access traces.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace llama_moe_cache_policy_detail {

// a miss: expert goes to slot
struct fill {
    int32_t expert;
    int32_t slot;
};

// SLRU of the experts of a group of layers, the slot of each expert is kept in the slot map of its layer
struct slru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;

    std::vector<int32_t *> slot_map; // [n_layer] data of the slot maps, -1 if the expert is not cached
    std::vector<int32_t>   key_of;   // [n_slots] il*n_expert + expert, -1 if empty

    // probation and protected LRU lists; hits promote slots to the protected half
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int32_t head[2] = { -1, -1 };
    int32_t tail[2] = { -1, -1 };
    std::vector<bool> is_protected;
    int32_t n_protected = 0;

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        is_protected.assign(n_slots, false);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of a segment
    void move(int32_t s, bool protect) {
        const bool from = is_protected[s];
        if (from == protect && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[protect];
        next[s] = -1;
        if (tail[protect] >= 0) {
            next[tail[protect]] = s;
        } else {
            head[protect] = s;
        }
        tail[protect] = s;
        is_protected[s] = protect;
        n_protected += int(protect) - int(from);
    }

    void touch(int32_t s) {
        move(s, true);
        if (n_protected > n_slots/2) {
            move(head[1], false);
        }
    }

    int32_t victim(int32_t il) const {
        for (int segment = 0; segment < 2; ++segment) {
            for (int32_t s = head[segment]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                // keep every expert selected by this request, including earlier fills
                if (key < 0 || key / n_expert != il || seen[key % n_expert] != seen_gen) {
                    return s;
                }
            }
        }
        GGML_ABORT("no SLRU victim");
    }

    using fill = llama_moe_cache_policy_detail::fill;

    // give a slot to each expert selected by ids in layer il, evicting from probation first
    // returns false if the ids select more distinct experts than there are slots
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, std::vector<fill> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // promote hits before choosing victims for misses
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch(slots[e]);
                n_hit++;
            }
        }
        // sorted misses usually get consecutive slots, so the uploads can be merged
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                continue;
            }
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_of[s] / n_expert][key_of[s] % n_expert] = -1;
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s;
            move(s, false);
            fills.push_back({ e, s });
        }
        return true;
    }
};

// ClassLRU, ported from ik_llama.cpp PR 2861 (MIT, Copyright (c) 2023-2026 The ik_llama.cpp authors); opt-in, see
// docs/quasar/IK-TRIAGE-W2-MOE.md for the hit-rate numbers that justify it.
//
// SLRU only knows recency: when the cache is smaller than what one token touches in all layers (the layers run one
// after the other, so an expert of layer 0 is reused only after every other layer has filled its experts), every
// expert is evicted before its next use and the hit rate collapses. ClassLRU keeps a combined recency/frequency value
// crf per (layer, expert) that survives eviction: a use adds 1 to crf decayed by 2^(-dt/half_life), dt in tokens of
// that layer. A slot is in class min(n_class - 1, floor(log2(crf))) of its expert (LRU order inside a class). The
// victim is the first slot of a class, not selected by this request, that has the highest age * 2^-class.
struct classlru {
    static constexpr int n_class = 8;
    float half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;

    std::vector<int32_t *> slot_map; // [n_layer] data of the slot maps, -1 if the expert is not cached
    std::vector<int32_t>   key_of;   // [n_slots] il*n_expert + expert, -1 if empty

    std::vector<int32_t> prev;       // per class LRU lists
    std::vector<int32_t> next;
    std::vector<int8_t>  list_of;    // [n_slots] class of a slot
    int32_t class_head[n_class];
    int32_t class_tail[n_class];

    std::vector<float>   crf;        // [n_layer*n_expert]
    std::vector<int64_t> last_use;   // [n_layer*n_expert] clock of the layer at the last use
    std::vector<int64_t> clock;      // [n_layer] tokens served

    std::vector<uint32_t> seen;      // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;

    using fill = llama_moe_cache_policy_detail::fill;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        list_of.assign(n_slots, 0);
        for (int c = 0; c < n_class; ++c) {
            class_head[c] = -1;
            class_tail[c] = -1;
        }
        if (n_slots > 0) {
            class_head[0] = 0;
            class_tail[0] = n_slots - 1;
        }
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of class c
    void move_class(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == class_tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            class_head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            class_tail[from] = prev[s];
        }

        prev[s] = class_tail[c];
        next[s] = -1;
        if (class_tail[c] >= 0) {
            next[class_tail[c]] = s;
        } else {
            class_head[c] = s;
        }
        class_tail[c] = s;
        list_of[s] = (int8_t) c;
    }

    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    void use(int32_t il, int32_t key) {
        crf[key] = crf[key]*std::exp2(-(float) (clock[il] - last_use[key])/half_life) + 1.0f;
        last_use[key] = clock[il];
        GGML_ASSERT(std::isfinite(crf[key]) && crf[key] >= 1.0f);
    }

    bool is_selected(int32_t il, int32_t key) const {
        return key >= 0 && key/n_expert == il && seen[key%n_expert] == seen_gen;
    }

    int32_t victim(int32_t il) const {
        int32_t best = -1;
        double best_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            int32_t s = class_head[c];
            while (s >= 0 && is_selected(il, key_of[s])) {
                s = next[s];
            }
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s;
            }
            const double score = std::ldexp((double) (clock[key/n_expert] - last_use[key]), -c);
            if (score > best_score) {
                best = s;
                best_score = score;
            }
        }
        GGML_ASSERT(best >= 0);
        return best;
    }

    // give a slot to each expert selected by ids in layer il; n_tokens is the number of tokens of the request, it only
    // advances the clock of the layer
    // returns false if the ids select more distinct experts than there are slots
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, std::vector<fill> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // count the use of every selected expert, cached or not, before choosing victims
        for (int32_t e : uniq) {
            const int32_t key = il*n_expert + e;
            use(il, key);
            if (slots[e] >= 0) {
                move_class(slots[e], class_of(key));
                n_hit++;
            }
        }
        // sorted misses usually get consecutive slots, so the uploads can be merged
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                continue;
            }
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_of[s] / n_expert][key_of[s] % n_expert] = -1;
            }
            const int32_t key = il*n_expert + e;
            key_of[s] = key;
            slots[e] = s;
            move_class(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += std::max<int64_t>(1, n_tokens);
        return true;
    }
};

enum class kind {
    slru, // default
    classlru,
};

// "slru", "classlru"; "lru" is ik_llama.cpp's name of its default policy and selects our default (SLRU)
inline bool parse_kind(const char * s, kind & out) {
    if (s == nullptr) {
        return false;
    }
    if (strcmp(s, "slru") == 0 || strcmp(s, "lru") == 0) {
        out = kind::slru;
        return true;
    }
    if (strcmp(s, "classlru") == 0) {
        out = kind::classlru;
        return true;
    }
    return false;
}

inline const char * kind_name(kind k) {
    return k == kind::classlru ? "classlru" : "slru";
}

// The selected experts reach the cache as a flat ids tensor, a reshape of [n_expert_used, n_tokens]: read the
// tokens from it, else assume n_expert_used ids per token
inline int64_t request_tokens(const ggml_tensor * flattened, size_t n_ids, int64_t n_expert_used) {
    if (flattened != nullptr && flattened->op == GGML_OP_RESHAPE && flattened->src[0] != nullptr &&
            flattened->src[0]->ne[1] > 0 && flattened->src[0]->ne[2] == 1 && flattened->src[0]->ne[3] == 1 &&
            (size_t) ggml_nelements(flattened->src[0]) == n_ids) {
        return flattened->src[0]->ne[1];
    }
    return n_expert_used > 0 && n_ids >= (size_t) n_expert_used ? (int64_t) (n_ids/n_expert_used) : 1;
}

} // namespace llama_moe_cache_policy_detail
