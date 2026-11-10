// Replacement policies of the MoE device slot cache (src/llama-moe-cache-policy.h) on expert-access traces.
//
//   test-moe-cache-policy                      self test: invariants of the production SLRU and of the reference
//                                              policies on synthetic traces (this is the ctest entry)
//   test-moe-cache-policy --trace a.csv ...    hit rates of LRU, SLRU (production), ClassLRU and Belady's OPT on
//                                              recorded traces (llama-moe-trace output, one "layer,expert" row per
//                                              routed activation, one token per ubatch), one table row per
//                                              (scenario, cache size)
//
// Options for trace mode: --k N (experts per token, default 8), --layers N, --experts N, --fracs f1,f2,...
// (cache size as a fraction of layers*experts), --seqs 1,2,4 (merge that many traces into one batched request
// stream, token i of every sequence in the same ubatch), --halflife h1,h2,... (extra ClassLRU half-lives)
//
// SLRU and ClassLRU are the production policies of src/llama-moe-cache-policy.h (--moe-cache-policy). LRU (the policy
// of ik_llama.cpp before PR 2861) and an independent copy of ik's ClassLRU (MIT, Copyright (c) 2023-2026 The
// ik_llama.cpp authors) are kept here as references: LRU as a baseline, the copy to check that the port makes the
// same decisions as ik's code.
// Hit rate = cached experts / distinct experts requested, counted per (ubatch, layer) request, as the cache counts it.

#include "llama-moe-cache-policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); n_failed++; } } while (0)

namespace {

using llama_moe_cache_policy_detail::slru;
using llama_moe_cache_policy_detail::classlru;

// ---------------------------------------------------------------------------------------------------------------
// reference policies
// ---------------------------------------------------------------------------------------------------------------

using fill_t = llama_moe_cache_policy_detail::fill;

// the cache before PR 2861 (and what the PR calls "lru"): plain LRU, hits and fills go to the most recent end
struct ref_lru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    std::vector<int32_t *> slot_map;
    std::vector<int32_t> key_of, prev, next;
    std::vector<uint32_t> seen;
    std::vector<int32_t> uniq;
    uint32_t seen_gen = 0;
    int32_t head = -1, tail = -1;

    void init(int32_t n_layer, int32_t n_expert_, int32_t n_slots_) {
        n_expert = n_expert_;
        n_slots  = n_slots_;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        head = 0;
        tail = n_slots - 1;
        seen.assign(n_expert, 0);
    }

    void touch(int32_t s) {
        if (s == tail) return;
        if (prev[s] >= 0) next[prev[s]] = next[s]; else head = next[s];
        prev[next[s]] = prev[s];
        prev[s] = tail;
        next[s] = -1;
        next[tail] = s;
        tail = s;
    }

    bool plan(int32_t il, const int32_t * ids, size_t n_ids, std::vector<fill_t> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) return false;
        int32_t * slots = slot_map[il];
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch(slots[e]);
                ++n_hit;
            }
        }
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) continue;
            const int32_t s = head;
            if (key_of[s] >= 0) {
                const int32_t old = key_of[s];
                slot_map[old / n_expert][old % n_expert] = -1;
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s;
            touch(s);
            fills.push_back({ e, s });
        }
        return true;
    }
};

// ClassLRU of ik_llama.cpp PR 2861, as ik wrote it (see classlru in src/llama-moe-cache-policy.h for the port). Every (layer, expert) has a combined recency/frequency value crf (a use adds 1 to
// the value decayed by 2^-(dt/half_life), dt in tokens of that layer, and it survives eviction). A slot sits in
// class min(n_class-1, floor(log2(crf))) of its expert, LRU order inside the class. The victim is the first
// unselected slot of the class with the highest age * 2^-class.
struct ref_classlru {
    static constexpr int n_class = 8;
    float half_life = 128.0f;

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    std::vector<int32_t *> slot_map;
    std::vector<int32_t> key_of, prev, next;
    std::vector<uint32_t> seen;
    std::vector<int32_t> uniq;
    uint32_t seen_gen = 0;
    std::vector<int8_t> list_of;
    std::array<int32_t, n_class> class_head, class_tail;
    std::vector<float> crf;
    std::vector<int64_t> last_use, clock;

    void init(int32_t n_layer, int32_t n_expert_, int32_t n_slots_) {
        n_expert = n_expert_;
        n_slots  = n_slots_;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        seen.assign(n_expert, 0);
        list_of.assign(n_slots, 0);
        class_head.fill(-1);
        class_tail.fill(-1);
        if (n_slots > 0) {
            class_head[0] = 0;
            class_tail[0] = n_slots - 1;
        }
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
    }

    void move_class(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == class_tail[from]) return;
        if (prev[s] >= 0) next[prev[s]] = next[s]; else class_head[from] = next[s];
        if (next[s] >= 0) prev[next[s]] = prev[s]; else class_tail[from] = prev[s];
        prev[s] = class_tail[c];
        next[s] = -1;
        if (class_tail[c] >= 0) next[class_tail[c]] = s; else class_head[c] = s;
        class_tail[c] = s;
        list_of[s] = (int8_t) c;
    }

    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int class_of(int32_t key) const { return std::min(n_class - 1, (int) std::log2(crf[key])); }
    float decayed_crf(int32_t il, int32_t key) const { return crf[key]*std::exp2(-(clock[il] - last_use[key])/half_life); }

    void use(int32_t il, int32_t key) {
        crf[key] = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    bool is_selected(int32_t il, int32_t key) const {
        return key >= 0 && key/n_expert == il && seen[key%n_expert] == seen_gen;
    }

    int32_t victim(int32_t il) const {
        int32_t best = -1;
        double best_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            int32_t s = class_head[c];
            while (s >= 0 && is_selected(il, key_of[s])) s = next[s];
            if (s < 0) continue;
            const int32_t key = key_of[s];
            if (key < 0) return s;
            const int64_t age = clock[key/n_expert] - last_use[key];
            const double score = std::ldexp((double) age, -c);
            if (score > best_score) {
                best = s;
                best_score = score;
            }
        }
        GGML_ASSERT(best >= 0);
        return best;
    }

    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, std::vector<fill_t> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;
        if (n_tokens <= 0 || n_ids == 0 || n_ids % (size_t) n_tokens != 0) return false;
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) return false;
        int32_t * slots = slot_map[il];
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] >= 0) {
                move_class(slots[e], class_of(key));
                ++n_hit;
            }
        }
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) continue;
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                const int32_t old = key_of[s];
                slot_map[old/n_expert][old%n_expert] = -1;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e] = s;
            move_class(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// traces
// ---------------------------------------------------------------------------------------------------------------

// one ubatch: for every layer the routed experts of all its tokens, token major
struct step_t {
    int n_tokens = 1;
    std::vector<std::vector<int32_t>> layer_ids;
};
using steps_t = std::vector<step_t>;

// Rows "layer,expert" in execution order: a run of equal layer indices is the ids tensor of one layer of one
// ubatch (n_tokens*k rows); a layer index that does not increase starts the next ubatch.
static bool load_trace(const std::string & path, int n_layer, int k, steps_t & out) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::string line;
    int cur_layer = -1;
    std::vector<int32_t> run;
    int last_layer = -1;
    step_t step;
    step.layer_ids.assign(n_layer, {});
    auto flush_run = [&]() {
        if (cur_layer < 0) return;
        if (cur_layer <= last_layer) {
            out.push_back(step);
            for (auto & v : step.layer_ids) v.clear();
        }
        step.layer_ids[cur_layer] = run;
        step.n_tokens = (int) (run.size()/k);
        last_layer = cur_layer;
        run.clear();
    };
    while (std::getline(f, line)) {
        int il = 0, e = 0;
        if (sscanf(line.c_str(), "%d,%d", &il, &e) != 2 || il < 0 || il >= n_layer) {
            continue;
        }
        if (il != cur_layer) {
            flush_run();
            cur_layer = il;
        }
        run.push_back(e);
    }
    flush_run();
    // the last, complete step
    bool complete = true;
    for (const auto & v : step.layer_ids) complete = complete && !v.empty();
    if (complete) out.push_back(step);
    return !out.empty();
}

// token i of every sequence in the same ubatch
static steps_t merge_seqs(const std::vector<const steps_t *> & seqs) {
    size_t n = std::numeric_limits<size_t>::max();
    for (const steps_t * s : seqs) n = std::min(n, s->size());
    steps_t out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i].n_tokens = 0;
        out[i].layer_ids.assign(seqs[0]->at(i).layer_ids.size(), {});
        for (const steps_t * s : seqs) {
            const step_t & st = s->at(i);
            out[i].n_tokens += st.n_tokens;
            for (size_t il = 0; il < st.layer_ids.size(); ++il) {
                out[i].layer_ids[il].insert(out[i].layer_ids[il].end(), st.layer_ids[il].begin(), st.layer_ids[il].end());
            }
        }
    }
    return out;
}

// synthetic: per layer a Zipf popularity, a slowly drifting "topic" that biases the choice, and token to token reuse
static steps_t synth_trace(int n_layer, int n_expert, int k, int n_steps, uint32_t seed, int tokens_per_step = 1) {
    std::mt19937 rng(seed);
    std::vector<std::vector<double>> pop(n_layer, std::vector<double>(n_expert));
    for (int il = 0; il < n_layer; ++il) {
        std::vector<int> perm(n_expert);
        for (int e = 0; e < n_expert; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int r = 0; r < n_expert; ++r) pop[il][perm[r]] = 1.0/std::pow(r + 1.0, 0.7);
    }
    std::vector<std::vector<int32_t>> topic(n_layer);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    steps_t out;
    for (int s = 0; s < n_steps; ++s) {
        step_t st;
        st.n_tokens = tokens_per_step;
        st.layer_ids.assign(n_layer, {});
        for (int il = 0; il < n_layer; ++il) {
            if (s % 40 == 0) {
                std::discrete_distribution<int> d(pop[il].begin(), pop[il].end());
                topic[il].clear();
                for (int i = 0; i < 2*k; ++i) topic[il].push_back(d(rng));
            }
            for (int t = 0; t < tokens_per_step; ++t) {
                std::vector<int32_t> pick;
                std::discrete_distribution<int> d(pop[il].begin(), pop[il].end());
                while ((int) pick.size() < k) {
                    int e = u01(rng) < 0.5 ? topic[il][rng() % topic[il].size()] : d(rng);
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                st.layer_ids[il].insert(st.layer_ids[il].end(), pick.begin(), pick.end());
            }
        }
        out.push_back(std::move(st));
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// simulation
// ---------------------------------------------------------------------------------------------------------------

struct stats_t {
    size_t hit = 0, miss = 0;          // all requests
    size_t hit_warm = 0, miss_warm = 0; // second half of the trace
    size_t n_req = 0;
    double rate() const { return hit + miss ? 100.0*hit/(hit + miss) : 0.0; }
    double rate_warm() const { return hit_warm + miss_warm ? 100.0*hit_warm/(hit_warm + miss_warm) : 0.0; }
};

struct request_t { int il; int n_tokens; const std::vector<int32_t> * ids; };

static std::vector<request_t> requests_of(const steps_t & steps) {
    std::vector<request_t> reqs;
    for (const step_t & st : steps) {
        for (size_t il = 0; il < st.layer_ids.size(); ++il) {
            reqs.push_back({ (int) il, st.n_tokens, &st.layer_ids[il] });
        }
    }
    return reqs;
}

// full consistency of the slot maps and the slot table (production slru and the references share the layout)
template <class P>
static bool consistent(const P & p, const std::vector<std::vector<int32_t>> & maps) {
    int n_mapped = 0;
    for (size_t il = 0; il < maps.size(); ++il) {
        for (size_t e = 0; e < maps[il].size(); ++e) {
            const int32_t s = maps[il][e];
            if (s < 0) continue;
            n_mapped++;
            if (s >= p.n_slots || p.key_of[s] != (int32_t) (il*p.n_expert + e)) return false;
        }
    }
    int n_used = 0;
    for (int32_t s = 0; s < p.n_slots; ++s) n_used += p.key_of[s] >= 0;
    return n_mapped == n_used;
}

enum class kind_t { lru, slru, classlru };

struct sim_opts {
    float half_life = 128.0f;
    bool  check     = false; // verify the slot maps while running
};

static stats_t simulate(kind_t kind, const std::vector<request_t> & reqs, int n_layer, int n_expert, int n_slots, const sim_opts & o) {
    std::vector<std::vector<int32_t>> maps(n_layer, std::vector<int32_t>(n_expert, -1));
    ref_lru       lru;
    slru          sl;
    classlru      cl;
    cl.half_life = o.half_life;
    switch (kind) {
        case kind_t::lru:      lru.init(n_layer, n_expert, n_slots); for (int i = 0; i < n_layer; ++i) lru.slot_map[i] = maps[i].data(); break;
        case kind_t::slru:     sl.init (n_layer, n_expert, n_slots); for (int i = 0; i < n_layer; ++i) sl.slot_map[i]  = maps[i].data(); break;
        case kind_t::classlru: cl.init (n_layer, n_expert, n_slots); for (int i = 0; i < n_layer; ++i) cl.slot_map[i]  = maps[i].data(); break;
    }
    stats_t st;
    std::vector<fill_t> fills_ref;
    std::vector<slru::fill> fills_sl;
    std::vector<int32_t> uniq;
    for (size_t r = 0; r < reqs.size(); ++r) {
        const request_t & q = reqs[r];
        size_t n_hit = 0;
        bool ok = false;
        switch (kind) {
            case kind_t::lru:      ok = lru.plan(q.il, q.ids->data(), q.ids->size(), fills_ref, n_hit); break;
            case kind_t::slru:     ok = sl.plan (q.il, q.ids->data(), q.ids->size(), fills_sl,  n_hit); break;
            case kind_t::classlru: ok = cl.plan (q.il, q.ids->data(), q.ids->size(), q.n_tokens, fills_ref, n_hit); break;
        }
        if (!ok) {
            fprintf(stderr, "request %zu does not fit in %d slots\n", r, n_slots);
            n_failed++;
            return st;
        }
        const size_t n_fill = kind == kind_t::slru ? fills_sl.size() : fills_ref.size();
        st.hit += n_hit;
        st.miss += n_fill;
        if (r >= reqs.size()/2) {
            st.hit_warm += n_hit;
            st.miss_warm += n_fill;
        }
        st.n_req++;
        if (o.check) {
            // every requested expert is resident, in its own slot
            uniq = *q.ids;
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            CHECK(n_hit + n_fill == uniq.size());
            for (int32_t e : uniq) CHECK(maps[q.il][e] >= 0);
            if (r % 53 == 0 || r + 1 == reqs.size()) {
                switch (kind) {
                    case kind_t::lru:      CHECK(consistent(lru, maps)); break;
                    case kind_t::slru:     CHECK(consistent(sl, maps)); break;
                    case kind_t::classlru: CHECK(consistent(cl, maps)); break;
                }
            }
        }
    }
    return st;
}

// Belady's farthest-next-use eviction with the same demand-fill and "keep the experts of this request" rules: an
// upper bound for any of the policies above (exact for requests of one expert, a very tight bound for sets)
static stats_t simulate_opt(const std::vector<request_t> & reqs, int n_layer, int n_expert, int n_slots) {
    const size_t n_keys = (size_t) n_layer*n_expert;
    std::vector<std::vector<int32_t>> req_keys(reqs.size());
    std::vector<std::vector<uint32_t>> occ(n_keys);
    for (size_t r = 0; r < reqs.size(); ++r) {
        std::vector<int32_t> u = *reqs[r].ids;
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        for (int32_t & e : u) {
            e = reqs[r].il*n_expert + e;
            occ[e].push_back((uint32_t) r);
        }
        req_keys[r] = std::move(u);
    }
    const uint32_t INF = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> pos(n_keys, 0);
    std::vector<int32_t> slot_of(n_keys, -1), key_of(n_slots, -1);
    std::vector<uint32_t> in_req(n_keys, INF);
    stats_t st;
    for (size_t r = 0; r < reqs.size(); ++r) {
        for (int32_t k : req_keys[r]) {
            pos[k]++; // occ[k][pos[k]-1] == r, the next use is occ[k][pos[k]]
            in_req[k] = (uint32_t) r;
        }
        size_t n_hit = 0, n_fill = 0;
        for (int32_t k : req_keys[r]) {
            if (slot_of[k] >= 0) {
                n_hit++;
                continue;
            }
            n_fill++;
            int32_t best = -1;
            uint64_t best_next = 0;
            for (int32_t s = 0; s < n_slots; ++s) {
                const int32_t kk = key_of[s];
                if (kk < 0) {
                    best = s;
                    break;
                }
                if (in_req[kk] == (uint32_t) r) continue;
                const uint64_t nx = pos[kk] < occ[kk].size() ? occ[kk][pos[kk]] : INF;
                if (best < 0 || nx > best_next) {
                    best = s;
                    best_next = nx;
                }
            }
            if (best < 0) {
                fprintf(stderr, "OPT: request %zu does not fit\n", r);
                n_failed++;
                return st;
            }
            if (key_of[best] >= 0) slot_of[key_of[best]] = -1;
            key_of[best] = k;
            slot_of[k] = best;
        }
        st.hit += n_hit;
        st.miss += n_fill;
        if (r >= reqs.size()/2) {
            st.hit_warm += n_hit;
            st.miss_warm += n_fill;
        }
        st.n_req++;
    }
    return st;
}

// ---------------------------------------------------------------------------------------------------------------
// self test
// ---------------------------------------------------------------------------------------------------------------

static void test_slru_unit() {
    // 2 layers x 8 experts, 4 slots
    slru p;
    p.init(2, 8, 4);
    std::vector<int32_t> m0(8, -1), m1(8, -1);
    p.slot_map[0] = m0.data();
    p.slot_map[1] = m1.data();
    std::vector<slru::fill> fills;
    size_t hit = 0;

    const int32_t a[] = { 0, 1, 1 };
    CHECK(p.plan(0, a, 3, fills, hit));
    CHECK(hit == 0 && fills.size() == 2);
    CHECK(m0[0] == 0 && m0[1] == 1); // consecutive experts get consecutive slots, so uploads can be merged

    const int32_t b[] = { 1, 2 };
    CHECK(p.plan(0, b, 2, fills, hit));
    CHECK(hit == 1 && fills.size() == 1 && fills[0].expert == 2);

    // a request never evicts its own experts and a new layer evicts from probation first
    const int32_t c[] = { 3, 4, 5 };
    CHECK(p.plan(1, c, 3, fills, hit));
    CHECK(hit == 0 && fills.size() == 3);
    CHECK(m0[1] >= 0);            // expert 1 of layer 0 was hit twice: protected, survives the scan
    CHECK(m1[3] >= 0 && m1[4] >= 0 && m1[5] >= 0);
    CHECK(consistent(p, std::vector<std::vector<int32_t>>{ m0, m1 }));

    // more distinct experts than slots is refused and leaves the cache untouched
    const int32_t d[] = { 0, 1, 2, 3, 4 };
    const auto before = p.key_of;
    CHECK(!p.plan(0, d, 5, fills, hit));
    CHECK(before == p.key_of);
}

static void test_classlru_unit() {
    classlru p;
    p.init(2, 8, 3);
    std::vector<int32_t> m0(8, -1), m1(8, -1);
    p.slot_map[0] = m0.data();
    p.slot_map[1] = m1.data();
    std::vector<fill_t> fills;
    size_t hit = 0;
    // three tokens with one expert each
    const int32_t a[] = { 0, 1, 2 };
    CHECK(p.plan(0, a, 3, 3, fills, hit));
    CHECK(hit == 0 && fills.size() == 3 && p.clock[0] == 3);
    // two tokens: expert 0 is a hit, expert 3 evicts one of the others and never expert 0
    const int32_t b[] = { 0, 3 };
    CHECK(p.plan(0, b, 2, 2, fills, hit));
    CHECK(hit == 1 && fills.size() == 1 && fills[0].expert == 3 && m0[0] >= 0 && m0[3] >= 0);
    CHECK(m0[1] < 0 || m0[2] < 0);
    CHECK(p.crf[0] > 1.0f && p.crf[3] >= 1.0f); // the frequency of a re-used expert grows
    CHECK(consistent(p, std::vector<std::vector<int32_t>>{ m0, m1 }));
    // the token count only advances the clock: any value is accepted, a missing one counts as one token
    const int64_t clock0 = p.clock[0];
    CHECK(p.plan(0, a, 3, 2, fills, hit) && p.clock[0] == clock0 + 2);
    CHECK(p.plan(0, a, 3, 0, fills, hit) && p.clock[0] == clock0 + 3);
    CHECK(consistent(p, std::vector<std::vector<int32_t>>{ m0, m1 }));
    // more distinct experts than slots is refused and leaves the cache untouched
    const int32_t many[] = { 0, 1, 2, 3 };
    const auto before = p.key_of;
    CHECK(!p.plan(0, many, 4, 4, fills, hit) && before == p.key_of);
}

// the port decides exactly like ik's code
static void test_classlru_equivalence() {
    const int n_layer = 6, n_expert = 32, k = 4;
    for (int tps : { 1, 2, 5 }) {
        const steps_t tr = synth_trace(n_layer, n_expert, k, 150, 99 + tps, tps);
        const auto reqs = requests_of(tr);
        for (int n_slots : { 40, 64, 120 }) {
            std::vector<std::vector<int32_t>> ma(n_layer, std::vector<int32_t>(n_expert, -1)), mb = ma;
            classlru     a;
            ref_classlru b;
            a.init(n_layer, n_expert, n_slots);
            b.init(n_layer, n_expert, n_slots);
            for (int i = 0; i < n_layer; ++i) { a.slot_map[i] = ma[i].data(); b.slot_map[i] = mb[i].data(); }
            std::vector<classlru::fill> fa;
            std::vector<fill_t> fb;
            for (const request_t & q : reqs) {
                size_t ha = 0, hb = 0;
                const bool oka = a.plan(q.il, q.ids->data(), q.ids->size(), q.n_tokens, fa, ha);
                const bool okb = b.plan(q.il, q.ids->data(), q.ids->size(), q.n_tokens, fb, hb);
                CHECK(oka && okb && ha == hb && fa.size() == fb.size());
                for (size_t i = 0; i < fa.size() && i < fb.size(); ++i) CHECK(fa[i].expert == fb[i].expert && fa[i].slot == fb[i].slot);
            }
            CHECK(ma == mb);
            CHECK(a.key_of == b.key_of);
        }
    }
}

static void test_request_tokens() {
    ggml_init_params params = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);
    if (!ctx) return;
    ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 5);
    ggml_tensor * flat = ggml_reshape_1d(ctx, sel, 40);
    using llama_moe_cache_policy_detail::request_tokens;
    CHECK(request_tokens(flat, 40, 8) == 5);   // from the geometry of the reshape source
    CHECK(request_tokens(sel, 40, 8) == 5);    // a plain tensor: ids per token
    CHECK(request_tokens(nullptr, 24, 8) == 3);
    CHECK(request_tokens(nullptr, 3, 8) == 1);
    CHECK(request_tokens(flat, 24, 8) == 3);   // the ids do not match the source: fall back
    ggml_free(ctx);

    using llama_moe_cache_policy_detail::kind;
    using llama_moe_cache_policy_detail::parse_kind;
    kind k = kind::classlru;
    CHECK(parse_kind("slru", k) && k == kind::slru);
    CHECK(parse_kind("classlru", k) && k == kind::classlru);
    CHECK(parse_kind("lru", k) && k == kind::slru);
    k = kind::classlru;
    CHECK(!parse_kind("bogus", k) && k == kind::classlru);
    CHECK(!parse_kind(nullptr, k));
}

static void test_synthetic() {
    const int n_layer = 6, n_expert = 32, k = 4;
    for (int tps : { 1, 3 }) {
        const steps_t tr = synth_trace(n_layer, n_expert, k, 120, 1234 + tps, tps);
        const auto reqs = requests_of(tr);
        for (int n_slots : { 3*k*tps > 24 ? 3*k*tps : 24, 48, 96, 160 }) {
            sim_opts o;
            o.check = true;
            const stats_t lru = simulate(kind_t::lru,      reqs, n_layer, n_expert, n_slots, o);
            const stats_t sl  = simulate(kind_t::slru,     reqs, n_layer, n_expert, n_slots, o);
            const stats_t cl  = simulate(kind_t::classlru, reqs, n_layer, n_expert, n_slots, o);
            const stats_t opt = simulate_opt(reqs, n_layer, n_expert, n_slots);
            // every policy sees the same distinct experts
            CHECK(lru.hit + lru.miss == sl.hit + sl.miss);
            CHECK(cl.hit + cl.miss == sl.hit + sl.miss);
            CHECK(opt.hit + opt.miss == sl.hit + sl.miss);
            // nothing beats OPT, which here is also a lower bound of the cold misses
            CHECK(opt.hit >= lru.hit && opt.hit >= sl.hit && opt.hit >= cl.hit);
            // a cache that holds everything only misses once per expert
            if (n_slots >= n_layer*n_expert) CHECK(sl.miss == opt.miss);
        }
    }
    // a cache of all layers*experts slots: misses are exactly the distinct (layer, expert) pairs
    {
        const steps_t tr = synth_trace(n_layer, n_expert, k, 60, 7, 1);
        const auto reqs = requests_of(tr);
        std::vector<uint8_t> seen((size_t) n_layer*n_expert, 0);
        size_t distinct = 0;
        for (const auto & q : reqs) for (int32_t e : *q.ids) if (!seen[q.il*n_expert + e]) { seen[q.il*n_expert + e] = 1; distinct++; }
        sim_opts o;
        o.check = true;
        const stats_t sl = simulate(kind_t::slru, reqs, n_layer, n_expert, n_layer*n_expert, o);
        const stats_t cl = simulate(kind_t::classlru, reqs, n_layer, n_expert, n_layer*n_expert, o);
        CHECK(sl.miss == distinct);
        CHECK(cl.miss == distinct);
    }
}

static void test_trace_parser() {
    const std::string path = "test-moe-cache-policy.tmp.csv";
    {
        std::ofstream f(path);
        // 2 layers, k = 2: ubatch 0 has 1 token, ubatch 1 has 2 tokens
        f << "0,1\n0,2\n1,3\n1,4\n" << "0,1\n0,2\n0,5\n0,6\n1,3\n1,4\n1,7\n1,8\n";
    }
    steps_t tr;
    CHECK(load_trace(path, 2, 2, tr));
    CHECK(tr.size() == 2);
    if (tr.size() == 2) {
        CHECK(tr[0].n_tokens == 1 && tr[0].layer_ids[0].size() == 2 && tr[0].layer_ids[1].size() == 2);
        CHECK(tr[1].n_tokens == 2 && tr[1].layer_ids[0].size() == 4 && tr[1].layer_ids[1][3] == 8);
    }
    remove(path.c_str());
}

// ---------------------------------------------------------------------------------------------------------------
// trace mode
// ---------------------------------------------------------------------------------------------------------------

static std::vector<double> parse_list(const std::string & s) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back(atof(tok.c_str()));
    return v;
}

static int run_traces(int argc, char ** argv) {
    int n_layer = 48, n_expert = 128, k = 8;
    std::vector<std::string> paths;
    std::vector<double> fracs = { 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50 };
    std::vector<int> seqs = { 1 };
    std::vector<double> half_lives;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--trace")         paths.push_back(next());
        else if (a == "--k")        k = atoi(next());
        else if (a == "--layers")   n_layer = atoi(next());
        else if (a == "--experts")  n_expert = atoi(next());
        else if (a == "--fracs")    fracs = parse_list(next());
        else if (a == "--halflife") half_lives = parse_list(next());
        else if (a == "--seqs")     { seqs.clear(); for (double d : parse_list(next())) seqs.push_back((int) d); }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    std::vector<steps_t> traces(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!load_trace(paths[i], n_layer, k, traces[i])) {
            fprintf(stderr, "cannot read a trace from %s\n", paths[i].c_str());
            return 2;
        }
        size_t rows = 0;
        for (const auto & st : traces[i]) for (const auto & v : st.layer_ids) rows += v.size();
        fprintf(stderr, "trace %zu: %s: %zu ubatches, %zu routed activations\n", i, paths[i].c_str(), traces[i].size(), rows);
    }

    printf("| scenario | cache | slots | LRU | SLRU (ours) | ClassLRU");
    for (double h : half_lives) printf(" | ClassLRU hl=%g", h);
    printf(" | OPT | ClassLRU-SLRU |\n|---|---|---:|---:|---:|---:");
    for (size_t i = 0; i < half_lives.size(); ++i) printf("|---:");
    printf("|---:|---:|\n");

    struct acc_t { double sl = 0, cl = 0; int n = 0, cl_wins = 0, sl_wins = 0; };
    std::vector<acc_t> acc(fracs.size());
    for (int n_seq : seqs) {
        // scenarios: every trace alone for n_seq == 1, else the traces merged n_seq at a time (rotating)
        std::vector<std::pair<std::string, steps_t>> scen;
        if (n_seq == 1) {
            for (size_t i = 0; i < traces.size(); ++i) scen.push_back({ std::string("trace ") + (char) ('A' + i) + " x1", traces[i] });
        } else {
            for (size_t i = 0; i < traces.size(); ++i) {
                std::vector<const steps_t *> sel;
                std::string name = "trace ";
                for (int j = 0; j < n_seq; ++j) {
                    const size_t t = (i + j) % traces.size();
                    sel.push_back(&traces[t]);
                    name += (char) ('A' + t);
                }
                scen.push_back({ name + " x" + std::to_string(n_seq), merge_seqs(sel) });
            }
        }
        for (const auto & sc : scen) {
            const auto reqs = requests_of(sc.second);
            for (size_t fi = 0; fi < fracs.size(); ++fi) {
                const int n_slots = (int) std::lround(fracs[fi]*n_layer*n_expert);
                size_t need = 0;
                for (const auto & q : reqs) {
                    std::vector<int32_t> u = *q.ids;
                    std::sort(u.begin(), u.end());
                    need = std::max<size_t>(need, std::unique(u.begin(), u.end()) - u.begin());
                }
                if ((size_t) n_slots < need) {
                    continue; // the cache refuses requests larger than itself (they bypass it)
                }
                sim_opts o;
                const stats_t lru = simulate(kind_t::lru, reqs, n_layer, n_expert, n_slots, o);
                const stats_t sl  = simulate(kind_t::slru, reqs, n_layer, n_expert, n_slots, o);
                const stats_t cl  = simulate(kind_t::classlru, reqs, n_layer, n_expert, n_slots, o);
                const stats_t opt = simulate_opt(reqs, n_layer, n_expert, n_slots);
                printf("| %s | %.0f%% | %d | %.1f | %.1f | %.1f", sc.first.c_str(), 100*fracs[fi], n_slots, lru.rate(), sl.rate(), cl.rate());
                for (double h : half_lives) {
                    sim_opts oh;
                    oh.half_life = (float) h;
                    printf(" | %.1f", simulate(kind_t::classlru, reqs, n_layer, n_expert, n_slots, oh).rate());
                }
                printf(" | %.1f | %+.2f |\n", opt.rate(), cl.rate() - sl.rate());
                fflush(stdout);
                acc[fi].sl += sl.rate();
                acc[fi].cl += cl.rate();
                acc[fi].n++;
                if (cl.rate() > sl.rate() + 0.05) acc[fi].cl_wins++;
                if (sl.rate() > cl.rate() + 0.05) acc[fi].sl_wins++;
            }
        }
    }
    printf("\n| cache | scenarios | mean SLRU | mean ClassLRU | mean delta | ClassLRU better | SLRU better |\n|---|---:|---:|---:|---:|---:|---:|\n");
    for (size_t fi = 0; fi < fracs.size(); ++fi) {
        if (!acc[fi].n) continue;
        printf("| %.0f%% | %d | %.2f | %.2f | %+.2f | %d | %d |\n", 100*fracs[fi], acc[fi].n, acc[fi].sl/acc[fi].n, acc[fi].cl/acc[fi].n,
                (acc[fi].cl - acc[fi].sl)/acc[fi].n, acc[fi].cl_wins, acc[fi].sl_wins);
    }
    return n_failed ? 1 : 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc > 1) {
        return run_traces(argc, argv);
    }
    test_slru_unit();
    test_classlru_unit();
    test_classlru_equivalence();
    test_request_tokens();
    test_trace_parser();
    test_synthetic();
    if (n_failed) {
        fprintf(stderr, "%d checks failed\n", n_failed);
        return 1;
    }
    printf("OK\n");
    return 0;
}
