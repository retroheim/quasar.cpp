#include "testing.h"

#include "log.h"
#include "../tools/server/server-quasar-cache.h"
#include "../tools/server/server-task.h"
#include "../tools/server/server-slot-sched.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>

#ifndef _WIN32
#include <unistd.h>
#endif

// unit tests for the quasar prompt cache helpers, no model required

static const size_t MiB = 1024*1024;

static common_prompt_checkpoint make_ckpt(int64_t n_tokens, size_t size) {
    common_prompt_checkpoint c;
    c.n_tokens = n_tokens;
    c.pos_min  = 0;
    c.pos_max  = n_tokens - 1;
    c.data_tgt.resize(size);
    return c;
}

static server_prompt_cache_state make_state(const llama_tokens & tokens, size_t data_size, const std::vector<std::pair<int64_t, size_t>> & ckpts) {
    server_prompt_cache_state s;
    s.prompt.tokens = server_tokens(tokens, false);
    for (const auto & [n, sz] : ckpts) {
        s.prompt.checkpoints.push_back(std::make_shared<const common_prompt_checkpoint>(make_ckpt(n, sz)));
    }
    s.data.main.resize(data_size);
    return s;
}

static std::vector<int64_t> ckpt_tokens(const server_prompt_cache_state & s) {
    std::vector<int64_t> res;
    for (const auto & c : s.prompt.checkpoints) {
        res.push_back(c->n_tokens);
    }
    return res;
}

static llama_tokens strip_token_by_token(const server_reasoning_strip & rs, const llama_tokens & tokens) {
    llama_tokens result;
    result.reserve(tokens.size());
    bool in_span = false;
    bool after_end = false;
    for (llama_token token : tokens) {
        if (in_span) {
            if (token == rs.end) {
                in_span = false;
                after_end = true;
            }
        } else if (token == rs.beg) {
            in_span = true;
        } else if (!after_end || !rs.ws_after_end.count(token)) {
            after_end = false;
            result.push_back(token);
        }
    }
    return result;
}

static void test_reasoning_strip(testing & t) {
    server_reasoning_strip rs;
    rs.beg = 100;
    rs.end = 101;
    rs.ws_after_end.insert(10);

    t.test("strip", [&](testing & t) {
        t.assert_true("closed span and trailing ws", rs.strip({1, 2, 100, 5, 6, 101, 10, 10, 7, 8}) == llama_tokens({1, 2, 7, 8}));
        t.assert_true("ws inside text kept", rs.strip({1, 10, 2}) == llama_tokens({1, 10, 2}));
        t.assert_true("two spans", rs.strip({1, 100, 5, 101, 2, 100, 6, 101, 3}) == llama_tokens({1, 2, 3}));
        t.assert_true("unclosed span runs to the end", rs.strip({1, 2, 100, 5}) == llama_tokens({1, 2}));
        t.assert_true("stray end kept", rs.strip({1, 101, 2}) == llama_tokens({1, 101, 2}));
    });

    t.test("disabled", [&](testing & t) {
        server_reasoning_strip off;
        t.assert_true("not enabled", !off.enabled());
        t.assert_true("unchanged", off.strip({1, 100, 5, 101}) == llama_tokens({1, 100, 5, 101}));
    });

    t.test("exhaustive short histories", [&](testing & t) {
        const llama_token alphabet[] = {1, 10, 100, 101, LLAMA_TOKEN_NULL};
        constexpr size_t choices = sizeof(alphabet) / sizeof(alphabet[0]);
        for (llama_token end : {101, 100}) {
            server_reasoning_strip config = rs;
            config.end = end;
            config.ws_after_end.insert(config.beg);
            config.ws_after_end.insert(config.end);
            size_t count = 1;
            for (size_t length = 0; length <= 7; ++length, count *= choices) {
                for (size_t index = 0; index < count; ++index) {
                    llama_tokens tokens(length);
                    size_t digits = index;
                    for (auto & token : tokens) {
                        token = alphabet[digits % choices];
                        digits /= choices;
                    }
                    if (config.strip(tokens) != strip_token_by_token(config, tokens)) {
                        t.assert_true("strip mismatch at end=" + std::to_string(end) +
                                      " length=" + std::to_string(length) + " sequence=" + std::to_string(index), false);
                        return;
                    }
                }
            }
        }
        t.assert_true("195312 histories match the reference", true);
    });

    t.test("match", [&](testing & t) {
        // slot: system + user + generated "<think>...</think>\n\nanswer"; client resends the answer without reasoning
        const server_tokens cache (llama_tokens{1, 2, 3, 100, 50, 51, 52, 53, 54, 55, 101, 10, 7, 8}, false);
        const server_tokens prompt(llama_tokens{1, 2, 3, 7, 8, 4, 5}, false);

        const auto raw = server_prompt_matcher(nullptr, prompt).match(cache);
        t.assert_equal("raw lcp", (size_t) 3, raw.lcp);
        t.assert_equal("raw n_a", (size_t) 14, raw.n_a);

        const auto m = server_prompt_matcher(&rs, prompt).match(cache);
        t.assert_equal("lcp", (size_t) 5, m.lcp);
        t.assert_equal("n_a", (size_t) 5, m.n_a);
        t.assert_equal("n_b", (size_t) 7, m.n_b);
    });

    t.test("mixed text and media candidates", [&](testing & t) {
        const server_tokens prompt(llama_tokens{1, 100, 70, 101, 10, 2}, false);
        const server_tokens first(llama_tokens{1, 2, 3}, false);
        const server_tokens last(llama_tokens{1, 7}, false);
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        server_tokens media(llama_tokens{1}, true);
        media.push_back(chunks[1]);

        server_prompt_matcher matcher(&rs, prompt);
        const auto a = matcher.match(first);
        const auto b = matcher.match(media);
        const auto c = matcher.match(last);
        const auto d = server_prompt_matcher(&rs, media).match(prompt);
        t.assert_true("first text match", a.lcp == 2 && a.n_a == 3 && a.n_b == 2);
        t.assert_true("media candidate uses raw tokens", b.lcp == 1 && b.n_a == media.size() && b.n_b == prompt.size());
        t.assert_true("next text match", c.lcp == 1 && c.n_a == 2 && c.n_b == 2);
        t.assert_true("media prompt uses raw tokens", d.lcp == 1 && d.n_a == prompt.size() && d.n_b == media.size());
    });

    t.test("empty stripped request", [&](testing & t) {
        const server_tokens prompt(llama_tokens{100, 70, 101, 10}, false);
        const server_tokens candidate(llama_tokens{1, 2}, false);
        server_prompt_matcher matcher(&rs, prompt);
        for (int i = 0; i < 2; ++i) {
            const auto match = matcher.match(candidate);
            t.assert_true("no visible request tokens", match.lcp == 0 && match.n_a == 2 && match.n_b == 0);
        }
    });
}

// slot choice by LCP similarity with reasoning spans excluded [TAG_QUASAR_REASONING_STRIP]
static void test_slot_select(testing & t) {
    server_reasoning_strip rs;
    rs.beg = 100;
    rs.end = 101;
    rs.ws_after_end.insert(10);

    // slot 0 holds the last turn with its reasoning, slot 1 another conversation and is the least recently used
    server_prompt p0;
    p0.tokens = server_tokens(llama_tokens{1, 2, 3, 100, 50, 51, 52, 53, 54, 55, 101, 10, 7, 8}, false);
    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens{1, 2, 3, 9, 9, 9, 9}, false);

    std::vector<server_slot_info> slots(2);
    slots[0].id = 0; slots[0].t_last_used = 2; slots[0].prompt = &p0;
    slots[1].id = 1; slots[1].t_last_used = 1; slots[1].prompt = &p1;

    // the client resends the answer without the reasoning
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.tokens = server_tokens(llama_tokens{1, 2, 3, 7, 8, 4, 5}, false);

    server_slot_sched sched;
    sched.slot_prompt_similarity = 0.5f;

    t.test("raw", [&](testing & t) {
        // raw LCP 3/7 is under the threshold: LRU picks slot 1 and caches its prompt
        const auto plan = sched.select(slots, task, {});
        t.assert_equal("slot", 1, plan.id_slot);
        t.assert_true("update cache", plan.update_cache);
    });

    t.test("stripped", [&](testing & t) {
        // LCP 5/7 without the reasoning span: slot 0 keeps all of its 5 stripped tokens
        sched.reasoning_strip = &rs;
        const auto plan = sched.select(slots, task, {});
        sched.reasoning_strip = nullptr;
        t.assert_equal("slot", 0, plan.id_slot);
        t.assert_true("no cache update", !plan.update_cache);
    });
}

static void test_trim_checkpoints(testing & t) {
    t.test("remaining bytes after trim with reserve", [](testing & t) {
        server_prompt_cache cache(0, 0);
        cache.states.push_back(make_state({1}, 4, {{5, 2}, {15, 2}}));
        cache.states.push_back(make_state({2}, 4, {{10, 1}, {20, 2}}));
        t.assert_equal("unlimited cache", size_t(15), server_prompt_cache_trim_checkpoints(cache, 2));

        cache.limit_size = 14;
        const auto remaining = server_prompt_cache_trim_checkpoints(cache, 2);
        t.assert_equal("exact fit after dropping both old checkpoints", size_t(12), remaining);
        t.assert_equal("matches recount", cache.size(), remaining);
        t.assert_true("first prompt end retained", ckpt_tokens(cache.states.front()) == std::vector<int64_t>({15}));
        t.assert_true("second prompt end retained", ckpt_tokens(cache.states.back()) == std::vector<int64_t>({20}));

        cache.limit_size = 1;
        t.assert_equal("shortfall returns actual remaining bytes", remaining, server_prompt_cache_trim_checkpoints(cache, 0));
    });

    t.test("first checkpoint outlives the middle ones", [](testing & t) {
        server_prompt_cache cache(0, 0);
        cache.limit_size = 6;
        cache.states.push_back(make_state({1}, 0, {{10, 2}, {20, 2}, {30, 2}, {40, 2}}));
        t.assert_equal("one middle checkpoint dropped", size_t(6), server_prompt_cache_trim_checkpoints(cache, 0));
        t.assert_true("second oldest goes first", ckpt_tokens(cache.states.front()) == std::vector<int64_t>({10, 30, 40}));

        t.assert_equal("then the other middle one and the first", size_t(2), server_prompt_cache_trim_checkpoints(cache, 4));
        t.assert_true("prompt end retained", ckpt_tokens(cache.states.front()) == std::vector<int64_t>({40}));
    });

    t.test("equal prompt ends and zero-byte checkpoints", [](testing & t) {
        const auto state = make_state({1}, 0, {{40, 7}, {10, 0}, {40, 3}, {20, 2}});
        std::vector<bool> drop;
        t.assert_equal("exact budget", size_t(3), server_prompt_checkpoints_pick_drop(state.prompt.checkpoints, 3, true, drop));
        t.assert_true("first maximum and newest checkpoint kept", drop == std::vector<bool>({false, true, true, false}));
        t.assert_equal("protected maximum survives shortfall", size_t(5),
                server_prompt_checkpoints_pick_drop(state.prompt.checkpoints, 6, true, drop));
        t.assert_true("only first maximum retained", drop == std::vector<bool>({false, true, true, true}));
        t.assert_equal("unprotected maximum can go last", size_t(12),
                server_prompt_checkpoints_pick_drop(state.prompt.checkpoints, 6, false, drop));
        t.assert_true("all checkpoints selected", drop == std::vector<bool>({true, true, true, true}));
        t.assert_equal("zero budget frees nothing", size_t(0), server_prompt_checkpoints_pick_drop(state.prompt.checkpoints, 0, false, drop));
        t.assert_true("reused mask reset", drop == std::vector<bool>({false, false, false, false}));

        server_prompt_cache cache(0, 0);
        cache.limit_size = 9;
        cache.states.push_back(make_state({1}, 0, {{40, 7}, {10, 0}, {40, 3}, {20, 2}}));
        t.assert_equal("direct trim reaches the exact byte cap", size_t(9), server_prompt_cache_trim_checkpoints(cache, 0));
        t.assert_true("direct trim drops the zero-byte entry and second maximum",
                ckpt_tokens(cache.states.front()) == std::vector<int64_t>({40, 20}));
    });

    t.test("single state keeps data and prompt-end checkpoint", [](testing & t) {
        server_prompt_cache cache(2, 0);
        cache.states.push_back(make_state({1, 2, 3}, 1*MiB, {{10, MiB}, {20, MiB}, {30, MiB}, {40, MiB}}));
        cache.update();
        t.assert_equal("state kept", (size_t) 1, cache.states.size());
        t.assert_true("prompt-end checkpoint kept", ckpt_tokens(cache.states.front()) == std::vector<int64_t>({40}));
        t.assert_equal("size at limit", 2*MiB, cache.size());
    });

    t.test("checkpoints trimmed before whole states", [](testing & t) {
        server_prompt_cache cache(3, 0);
        cache.states.push_back(make_state({1, 2, 3}, MiB, {{10, MiB/2}, {20, MiB/2}}));
        cache.states.push_back(make_state({4, 5, 6}, MiB, {{10, MiB/2}, {20, MiB/2}}));
        cache.update();
        t.assert_equal("both states kept", (size_t) 2, cache.states.size());
        t.assert_true("old state keeps end", ckpt_tokens(cache.states.front()) == std::vector<int64_t>({20}));
        t.assert_true("new state keeps end", ckpt_tokens(cache.states.back())  == std::vector<int64_t>({20}));
        t.assert_equal("size at limit", 3*MiB, cache.size());
    });

    t.test("oldest checkpoint first, prompt-end not at back", [](testing & t) {
        server_prompt_cache cache(3, 0);
        cache.states.push_back(make_state({1}, MiB, {{40, MiB}, {10, MiB}, {20, MiB}}));
        cache.update();
        t.assert_true("dropped 10 only", ckpt_tokens(cache.states.front()) == std::vector<int64_t>({40, 20}));
    });

    t.test("state still evicted when checkpoints do not suffice", [](testing & t) {
        server_prompt_cache cache(2, 0);
        cache.states.push_back(make_state({1}, 2*MiB, {{10, MiB}}));
        cache.states.push_back(make_state({2}, MiB, {}));
        cache.update();
        t.assert_equal("oldest evicted", (size_t) 1, cache.states.size());
        t.assert_true("newest left", cache.states.front().prompt.tokens.get_tokens() == llama_tokens({2}));
    });

    t.test("under limit untouched", [](testing & t) {
        server_prompt_cache cache(10, 0);
        cache.states.push_back(make_state({1}, MiB, {{10, MiB}, {20, MiB}}));
        cache.update();
        t.assert_equal("all checkpoints kept", (size_t) 2, cache.states.front().prompt.checkpoints.size());
    });

    t.test("alloc trims the new state instead of skipping it", [](testing & t) {
        server_prompt_cache cache(2, 0);
        server_prompt prompt;
        prompt.tokens = server_tokens(llama_tokens{1, 2, 3}, false);
        for (int64_t n : {10, 20, 30, 40}) {
            prompt.checkpoints.push_back(std::make_shared<const common_prompt_checkpoint>(make_ckpt(n, MiB)));
        }
        auto * s = cache.alloc(prompt, MiB, 0);
        t.assert_true("allocated", s != nullptr);
        t.assert_true("prompt-end checkpoint kept", s && ckpt_tokens(*s) == std::vector<int64_t>({40}));
        t.assert_equal("source checkpoints untouched", (size_t) 4, prompt.checkpoints.size());
        t.assert_equal("size at limit", 2*MiB, cache.size());
    });

    t.test("alloc trims cached states before evicting them", [](testing & t) {
        server_prompt_cache cache(3, 0);
        cache.states.push_back(make_state({7, 8, 9}, MiB, {{10, MiB/2}, {20, MiB/2}}));
        server_prompt prompt;
        prompt.tokens = server_tokens(llama_tokens{1, 2, 3}, false);
        prompt.checkpoints.push_back(std::make_shared<const common_prompt_checkpoint>(make_ckpt(10, MiB/2)));
        auto * s = cache.alloc(prompt, MiB, 0);
        t.assert_true("allocated", s != nullptr);
        t.assert_equal("old state kept", (size_t) 2, cache.states.size());
        t.assert_true("old state keeps end", ckpt_tokens(cache.states.front()) == std::vector<int64_t>({20}));
    });
}

// [TAG_QUASAR_CKPT_SPILL]

namespace fs = std::filesystem;

static fs::path spill_test_dir(const char * name) {
#ifdef _WIN32
    const long pid = 0;
#else
    const long pid = (long) getpid();
#endif
    const fs::path p = fs::temp_directory_path() / ("quasar-spill-test-" + std::to_string(pid)) / name;
    fs::remove_all(p);
    return p;
}

static common_prompt_checkpoint make_spill_ckpt(int64_t n_tokens, size_t size, uint8_t seed) {
    common_prompt_checkpoint c;
    c.n_tokens = n_tokens;
    c.id_task  = 7;
    c.pos_min  = (llama_pos) n_tokens - 2;
    c.pos_max  = (llama_pos) n_tokens - 1;
    c.data_tgt.resize(size);
    for (size_t i = 0; i < size; ++i) {
        c.data_tgt[i] = (uint8_t) (seed + i*31);
    }
    c.data_dft  = { seed, 1, 2 };
    c.data_spec = { 9, seed };
    return c;
}

static llama_tokens seq_tokens(int n, int base = 1000) {
    llama_tokens res;
    for (int i = 0; i < n; ++i) {
        res.push_back(base + i);
    }
    return res;
}

static size_t n_files(const fs::path & dir) {
    size_t n = 0;
    for (const auto & de : fs::directory_iterator(dir)) {
        (void) de;
        n++;
    }
    return n;
}

static bool accept_all(const server_ckpt_spill::entry &) {
    return true;
}

static void patch_file(const std::string & path, size_t offset, uint8_t x) {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    f.seekg(offset);
    char c = 0;
    f.read(&c, 1);
    c ^= (char) x;
    f.seekp(offset);
    f.write(&c, 1);
}

static const size_t KiB = 1024;

static void spill_reject(testing & t, const char * name, const std::function<void(const std::string &)> & damage, const llama_tokens & toks_load) {
    const llama_tokens toks = seq_tokens(100);
    const auto dir = spill_test_dir(name);
    server_ckpt_spill sp;
    std::string err;
    sp.init(dir.string(), 0, 42, err);
    sp.put(toks, make_spill_ckpt(50, 4*KiB, 9));
    const auto * e = sp.find(toks, 100, accept_all);
    t.assert_true("found", e != nullptr);
    if (!e) {
        return;
    }
    damage(e->path);
    common_prompt_checkpoint out;
    t.assert_true("rejected", !sp.load(*e, toks_load, out));
    t.assert_equal("entry removed", (size_t) 0, sp.entries().size());
    t.assert_equal("removed entry bytes", size_t(0), sp.size());
    t.assert_equal("file removed", (size_t) 0, n_files(dir));
    t.assert_true("out untouched", out.data_tgt.empty());
}

static void test_ckpt_spill(testing & t) {
    const llama_tokens toks = seq_tokens(100);

    t.test("disabled", [&](testing & t) {
        server_ckpt_spill sp;
        std::string err;
        t.assert_true("init", sp.init("", 0, 1, err));
        t.assert_true("not enabled", !sp.enabled());
        t.assert_true("put refused", !sp.put(toks, make_spill_ckpt(10, KiB, 1)));
    });

    t.test("roundtrip", [&](testing & t) {
        const auto dir = spill_test_dir("roundtrip");
        server_ckpt_spill sp;
        std::string err;
        t.assert_true("init", sp.init(dir.string(), 0, 42, err));
        t.assert_true("dir created", fs::is_directory(dir));
        const auto c = make_spill_ckpt(50, 64*KiB + 3, 5);
        t.assert_true("put", sp.put(toks, c));
        t.assert_true("put same prefix again is a no-op", sp.put(toks, c));
        t.assert_equal("one entry", (size_t) 1, sp.entries().size());
        t.assert_equal("one file, no tmp left", (size_t) 1, n_files(dir));
        const auto * e = sp.find(toks, 100, accept_all);
        t.assert_true("found", e != nullptr);
        common_prompt_checkpoint out;
        t.assert_true("load", e && sp.load(*e, toks, out));
        t.assert_true("tgt equal", out.data_tgt == c.data_tgt);
        t.assert_true("dft equal", out.data_dft == c.data_dft);
        t.assert_true("spec equal", out.data_spec == c.data_spec);
        t.assert_equal("n_tokens", c.n_tokens, out.n_tokens);
        t.assert_equal("pos_min", c.pos_min, out.pos_min);
        t.assert_equal("pos_max", c.pos_max, out.pos_max);
        t.assert_equal("restored checkpoint may fail softly", -1, out.id_task);
        t.assert_equal("still on disk after load", (size_t) 1, sp.entries().size());
        sp.clear();
        t.assert_equal("clear removes files", (size_t) 0, n_files(dir));
    });

    t.test("find", [&](testing & t) {
        const auto dir = spill_test_dir("find");
        server_ckpt_spill sp;
        std::string err;
        sp.init(dir.string(), 0, 42, err);
        sp.put(toks, make_spill_ckpt(20, KiB, 1));
        sp.put(toks, make_spill_ckpt(60, KiB, 2));
        sp.put(toks, make_spill_ckpt(40, KiB, 3));
        const auto * e = sp.find(toks, 100, accept_all);
        t.assert_true("longest prefix", e && e->n_tokens == 60);
        e = sp.find(toks, 59, accept_all);
        t.assert_true("n_max respected", e && e->n_tokens == 40);
        e = sp.find(toks, 100, [](const server_ckpt_spill::entry & x) { return x.n_tokens < 30; });
        t.assert_true("predicate respected", e && e->n_tokens == 20);
        llama_tokens other = toks;
        other[30] = 7;
        e = sp.find(other, 100, accept_all);
        t.assert_true("diverging prompt matches only the shorter prefix", e && e->n_tokens == 20);
        e = sp.find(seq_tokens(100, 5000), 100, accept_all);
        t.assert_true("unrelated prompt has no match", e == nullptr);
        e = sp.find(seq_tokens(30), 100, accept_all);
        t.assert_true("short prompt", e && e->n_tokens == 20);
    });

    t.test("same length keeps predicate order and corrupt fallback", [&](testing & t) {
        const auto dir = spill_test_dir("find-same-length");
        server_ckpt_spill sp;
        std::string err;
        const auto tokens = seq_tokens(256);
        auto first = make_spill_ckpt(192, KiB, 1);
        const auto shorter = make_spill_ckpt(128, KiB, 2);
        auto last = make_spill_ckpt(192, KiB, 3);
        --last.pos_min;
        t.assert_true("init", sp.init(dir.string(), 0, 42, err));
        t.assert_true("write first", sp.put(tokens, first));
        t.assert_true("write shorter", sp.put(tokens, shorter));
        t.assert_true("write same length with different positions", sp.put(tokens, last));

        std::vector<llama_pos> observed;
        const auto * e = sp.find(tokens, 256, [&](const server_ckpt_spill::entry & x) {
            observed.push_back(x.pos_min);
            return x.pos_min != first.pos_min;
        });
        t.assert_true("predicate called in insertion order", observed == std::vector<llama_pos>({first.pos_min, shorter.pos_min, last.pos_min}));
        t.assert_true("same length can match after rejection", e && e->n_tokens == 192 && e->pos_min == last.pos_min);

        e = sp.find(tokens, 256, accept_all);
        if (!t.assert_true("first equal-length match wins", e && e->pos_min == first.pos_min)) {
            return;
        }
        patch_file(e->path, fs::file_size(e->path) - 100, 0x40);
        common_prompt_checkpoint out;
        t.assert_true("corrupt first choice removed", !sp.load(*e, tokens, out));
        e = sp.find(tokens, 256, accept_all);
        t.assert_true("next equal-length candidate still loads", e && e->pos_min == last.pos_min && sp.load(*e, tokens, out));
        t.assert_true("fallback snapshot bytes", out.data_tgt == last.data_tgt);
    });

    // ik_llama.cpp PR #2827 (duplicate tokens after a checkpoint restore): the server asks for an entry covering at most
    // the prefix the cached tokens share with the new prompt, and matches the entry's hash against the cached tokens.
    // A restore that reached past that prefix would keep cache tokens the new prompt does not have.
    t.test("restore never reaches past the shared prefix", [&](testing & t) {
        const auto dir = spill_test_dir("shared_prefix");
        server_ckpt_spill sp;
        std::string err;
        sp.init(dir.string(), 0, 42, err);
        const auto cache = seq_tokens(100); // what the slot holds
        sp.put(cache, make_spill_ckpt(20, KiB, 1));
        sp.put(cache, make_spill_ckpt(60, KiB, 2));

        // the new prompt shares 45 tokens with the cache (n_prefix = 45): the 60-token entry is out of reach
        const auto * e = sp.find(cache, 45, accept_all);
        t.assert_true("entry past n_prefix is not offered", e && e->n_tokens == 20);
        common_prompt_checkpoint out;
        t.assert_true("restored", e && sp.load(*e, cache, out));
        t.assert_true("restored checkpoint ends inside the shared prefix", out.n_tokens <= 45);

        // the same entry cannot be matched against a cache that has since diverged inside its span
        llama_tokens diverged = cache;
        diverged[50] = 7;
        e = sp.find(diverged, 100, accept_all);
        t.assert_true("diverged cache only matches the shorter entry", e && e->n_tokens == 20);
        sp.clear();
    });

    t.test("cap evicts least recently used", [&](testing & t) {
        const auto dir = spill_test_dir("cap");
        server_ckpt_spill sp;
        std::string err;
        // each file is 64 KiB + header + tokens: two fit under 150 KiB, three do not
        sp.init(dir.string(), 150*KiB, 42, err);
        sp.put(toks, make_spill_ckpt(10, 64*KiB, 1));
        sp.put(toks, make_spill_ckpt(20, 64*KiB, 2));
        // use 10 so 20 becomes the least recently used
        common_prompt_checkpoint out;
        const auto * e = sp.find(toks, 10, accept_all);
        t.assert_true("load 10", e && sp.load(*e, toks, out));
        sp.put(toks, make_spill_ckpt(30, 64*KiB, 3));
        std::vector<int64_t> left;
        for (const auto & x : sp.entries()) {
            left.push_back(x.n_tokens);
        }
        std::sort(left.begin(), left.end());
        t.assert_true("20 evicted", left == std::vector<int64_t>({10, 30}));
        t.assert_true("under cap", sp.size() <= 150*KiB);
        t.assert_equal("files follow entries", (size_t) 2, n_files(dir));
        t.assert_true("too large refused", !sp.put(toks, make_spill_ckpt(40, 200*KiB, 4)));
        t.assert_equal("nothing evicted for a refused put", (size_t) 2, sp.entries().size());
    });

    t.test("multi-entry eviction keeps LRU and insertion order", [](testing & t) {
        const auto dir = spill_test_dir("cap-multi");
        server_ckpt_spill sp;
        std::string err;
        const auto ckpt = make_spill_ckpt(16, 64, 1);
        if (!t.assert_true("probe file", sp.init(dir.string(), 0, 42, err) && sp.put(seq_tokens(16), ckpt))) {
            return;
        }
        const size_t bytes = fs::file_size(sp.entries().front().path);
        t.assert_equal("initial size matches file", bytes, sp.size());
        t.assert_true("reset cache with cap", sp.init(dir.string(), 4 * bytes, 42, err));
        t.assert_equal("reset clears bytes", size_t(0), sp.size());
        for (int id = 1; id <= 4; ++id) {
            t.assert_true("write", sp.put(seq_tokens(16, id * 100), ckpt));
        }
        const auto second = seq_tokens(16, 200);
        const auto * e = sp.find(second, 16, accept_all);
        common_prompt_checkpoint out;
        t.assert_true("touch second entry", e && sp.load(*e, second, out));
        const auto incoming = seq_tokens(16, 500);
        const auto bigger = make_spill_ckpt(16, ckpt.data_tgt.size() + bytes, 5);
        t.assert_true("large write evicts two entries", sp.put(incoming, bigger));
        size_t on_disk = 0;
        std::vector<uint64_t> keys;
        for (const auto & entry : sp.entries()) {
            on_disk += fs::file_size(entry.path);
            keys.push_back(entry.key);
        }
        const auto fourth = seq_tokens(16, 400);
        t.assert_true("survivors keep insertion order", keys == std::vector<uint64_t>({
            server_ckpt_spill::hash_tokens(second.data(), second.size()),
            server_ckpt_spill::hash_tokens(fourth.data(), fourth.size()),
            server_ckpt_spill::hash_tokens(incoming.data(), incoming.size()),
        }));
        t.assert_equal("three files", size_t(3), n_files(dir));
        t.assert_equal("exact cap", 4 * bytes, sp.size());
        t.assert_equal("matches on-disk bytes", on_disk, sp.size());
        t.assert_true("duplicate updates recency", sp.put(incoming, bigger));
        t.assert_equal("duplicate keeps byte total", on_disk, sp.size());
        sp.clear();
        t.assert_equal("clear resets bytes", size_t(0), sp.size());
        t.assert_equal("clear removes files", size_t(0), n_files(dir));
    });

    t.test("write error does not add bytes", [](testing & t) {
        const auto dir = spill_test_dir("write-failure");
        const auto moved = spill_test_dir("write-failure-moved");
        server_ckpt_spill sp;
        std::string err;
        const auto ckpt = make_spill_ckpt(16, 64, 1);
        if (!t.assert_true("original file", sp.init(dir.string(), 0, 42, err) && sp.put(seq_tokens(16), ckpt))) {
            return;
        }
        const size_t bytes = sp.size();
        fs::rename(dir, moved);
        const bool written = sp.put(seq_tokens(16, 200), ckpt);
        fs::rename(moved, dir);
        t.assert_true("failed write reported", !written);
        t.assert_equal("existing bytes retained", bytes, sp.size());
        t.assert_equal("existing file retained", size_t(1), n_files(dir));
    });

    t.test("corrupt payload rejected",  [](testing & t) { spill_reject(t, "payload", [](const std::string & p) { patch_file(p, fs::file_size(p) - 100, 0x40); }, seq_tokens(100)); });
    t.test("corrupt token rejected",    [](testing & t) { spill_reject(t, "token",   [](const std::string & p) { patch_file(p, 72 + 4*10, 0x01); }, seq_tokens(100)); });
    t.test("invalid payload length rejected", [](testing & t) { spill_reject(t, "length", [](const std::string & p) { patch_file(p, 47, 0x80); }, seq_tokens(100)); });
    t.test("other identity rejected",   [](testing & t) { spill_reject(t, "ident",   [](const std::string & p) { patch_file(p, 8, 0x01); }, seq_tokens(100)); });
    t.test("other version rejected",    [](testing & t) { spill_reject(t, "version", [](const std::string & p) { patch_file(p, 4, 0x02); }, seq_tokens(100)); });
    t.test("truncated file rejected",   [](testing & t) { spill_reject(t, "trunc",   [](const std::string & p) { fs::resize_file(p, fs::file_size(p) - 1); }, seq_tokens(100)); });
    t.test("extra file byte rejected",  [](testing & t) { spill_reject(t, "append",  [](const std::string & p) { fs::resize_file(p, fs::file_size(p) + 1); }, seq_tokens(100)); });
    t.test("missing file rejected",     [](testing & t) { spill_reject(t, "missing", [](const std::string & p) { fs::remove(p); }, seq_tokens(100)); });
    t.test("short caller prompt rejected", [](testing & t) { spill_reject(t, "short-prompt", [](const std::string &) {}, seq_tokens(49)); });
    t.test("different prompt rejected", [](testing & t) {
        llama_tokens other = seq_tokens(100);
        other[3] = 1;
        spill_reject(t, "prompt", [](const std::string &) {}, other);
    });

    t.test("multi-block prefix and failed load output", [](testing & t) {
        const auto dir = spill_test_dir("read-multi-block");
        server_ckpt_spill sp;
        std::string err;
        const auto tokens = seq_tokens(2051);
        const auto ckpt = make_spill_ckpt(2050, KiB, 5);
        if (!t.assert_true("write", sp.init(dir.string(), 0, 42, err) && sp.put(tokens, ckpt))) {
            return;
        }
        common_prompt_checkpoint out;
        t.assert_true("longer caller can restore partial last block", sp.load(sp.entries().front(), tokens, out));
        t.assert_true("all payloads restored", out.data_tgt == ckpt.data_tgt && out.data_dft == ckpt.data_dft && out.data_spec == ckpt.data_spec);

        auto mismatch = tokens;
        mismatch[1024] = 1;
        const auto sentinel = make_spill_ckpt(7, 128, 8);
        out = sentinel;
        if (!t.assert_true("valid load keeps indexed file", !sp.entries().empty())) {
            return;
        }
        t.assert_true("mismatch past first block rejected", !sp.load(sp.entries().front(), mismatch, out));
        t.assert_true("failure keeps caller checkpoint", out.n_tokens == sentinel.n_tokens && out.id_task == sentinel.id_task &&
                out.data_tgt == sentinel.data_tgt && out.data_dft == sentinel.data_dft && out.data_spec == sentinel.data_spec);
        t.assert_equal("rejected file unlinked", size_t(0), n_files(dir));
        t.assert_equal("rejected file removed from byte total", size_t(0), sp.size());
    });

    t.test("stale files removed on init", [](testing & t) {
        const auto dir = spill_test_dir("stale");
        fs::create_directories(dir);
        // pid 2^31-2 is not running; a file without the prefix is left alone
        std::ofstream(dir / "qckpt-2147483646-0.bin") << "x";
        std::ofstream(dir / "qckpt-2147483646-1.bin.tmp") << "x";
        std::ofstream(dir / "keep.txt") << "x";
        server_ckpt_spill sp;
        std::string err;
        t.assert_true("init", sp.init(dir.string(), 0, 42, err));
        t.assert_equal("only keep.txt left", (size_t) 1, n_files(dir));
        t.assert_true("keep.txt kept", fs::exists(dir / "keep.txt"));
    });

    t.test("destructor removes files", [&](testing & t) {
        const auto dir = spill_test_dir("dtor");
        {
            server_ckpt_spill sp;
            std::string err;
            sp.init(dir.string(), 0, 42, err);
            sp.put(toks, make_spill_ckpt(10, KiB, 1));
            t.assert_equal("written", (size_t) 1, n_files(dir));
        }
        t.assert_equal("removed", (size_t) 0, n_files(dir));
    });

    t.test("prompt cache trim spills dropped checkpoints", [](testing & t) {
        const auto dir = spill_test_dir("trim");
        server_ckpt_spill sp;
        std::string err;
        sp.init(dir.string(), 0, 42, err);
        server_prompt_cache cache(2, 0);
        cache.spill = &sp;
        auto st = make_state(seq_tokens(60), MiB, {});
        for (int64_t n : {10, 20, 30, 40}) {
            st.prompt.checkpoints.push_back(std::make_shared<const common_prompt_checkpoint>(make_spill_ckpt(n, MiB/2, (uint8_t) n)));
        }
        cache.states.push_back(std::move(st));
        cache.update();
        t.assert_equal("state kept", (size_t) 1, cache.states.size());
        t.assert_true("prompt-end checkpoint kept", !cache.states.empty() && ckpt_tokens(cache.states.front()) == std::vector<int64_t>({40}));
        t.assert_equal("three spilled", (size_t) 3, sp.entries().size());
        const auto * e = sp.find(seq_tokens(60), 60, accept_all);
        t.assert_true("restorable", e && e->n_tokens == 30);
    });

    t.test("alloc spills checkpoints it does not cache", [](testing & t) {
        const auto dir = spill_test_dir("alloc");
        server_ckpt_spill sp;
        std::string err;
        sp.init(dir.string(), 0, 42, err);
        server_prompt_cache cache(2, 0);
        cache.spill = &sp;
        server_prompt prompt;
        prompt.tokens = server_tokens(seq_tokens(60), false);
        for (int64_t n : {10, 20, 30, 40}) {
            prompt.checkpoints.push_back(std::make_shared<const common_prompt_checkpoint>(make_spill_ckpt(n, MiB/2, (uint8_t) n)));
        }
        t.assert_true("allocated", cache.alloc(prompt, MiB, 0) != nullptr);
        t.assert_equal("three spilled", (size_t) 3, sp.entries().size());
    });

    std::error_code ec;
    fs::remove_all(spill_test_dir("x").parent_path(), ec);
}

// a recurrent checkpoint: one position, the last token it covers
static std::shared_ptr<const common_prompt_checkpoint> make_rec_ckpt(int64_t n_tokens) {
    common_prompt_checkpoint c = make_ckpt(n_tokens, 1);
    c.pos_min = n_tokens - 1;
    return std::make_shared<const common_prompt_checkpoint>(std::move(c));
}

// a checkpoint found outside the prompt (spill directory) goes through the same bounds as a resident one [TAG_QUASAR_CKPT_SPILL]
static void test_reuse_ckpt(testing & t) {
    server_prompt p;
    p.tokens = server_tokens(seq_tokens(100), false);

    t.test("live state", [&](testing & t) {
        const auto r = p.get_reuse(90, true, 0, 0);
        t.assert_true("no checkpoint needed", !r.need_ckpt && !r.ckpt);
        t.assert_equal("n_past", 90, r.n_past);
    });

    t.test("resident, then a closer spilled one", [&](testing & t) {
        p.checkpoints = { make_rec_ckpt(40) };
        auto r = p.get_reuse(90, true, 0, 99);
        t.assert_true("need", r.need_ckpt);
        t.assert_equal("thold", 90, r.pos_min_thold);
        t.assert_equal("pos_next_max", 90, r.pos_next_max);
        t.assert_equal("resident n_past", 40, r.n_past);
        t.assert_equal("resident pos_next", 40, r.pos_next);

        p.use_ckpt(r, make_rec_ckpt(80));
        t.assert_equal("spilled n_past", 80, r.n_past);
        t.assert_equal("spilled pos_next", 80, r.pos_next);
        t.assert_equal("spilled ckpt", (int64_t) 80, r.ckpt->n_tokens);
    });

    t.test("no resident checkpoint", [&](testing & t) {
        p.checkpoints.clear();
        auto r = p.get_reuse(90, true, 0, 99);
        t.assert_true("need", r.need_ckpt && !r.ckpt);
        t.assert_equal("n_past", 0, r.n_past);

        p.use_ckpt(r, make_rec_ckpt(60));
        t.assert_equal("spilled n_past", 60, r.n_past);
        t.assert_equal("spilled pos_next", 60, r.pos_next);
    });
}

static void test_cache_eviction(testing & t) {
    t.test("byte cap after checkpoint trim", [](testing & t) {
        server_prompt_cache cache(0, 0);
        cache.limit_size = 7;
        cache.states.push_back(make_state({1}, 4, {{1, 1}, {2, 1}}));
        cache.states.push_back(make_state({2}, 4, {}));
        cache.states.push_back(make_state({3}, 2, {}));
        cache.update();
        t.assert_equal("two newest kept", size_t(2), cache.states.size());
        t.assert_true("oldest remaining prompt", !cache.states.empty() && cache.states.front().prompt.tokens.get_tokens() == llama_tokens({2}));
        t.assert_equal("remaining bytes", size_t(6), cache.size());
    });

    t.test("token cap uses full prompt lengths", [](testing & t) {
        server_prompt_cache cache(0, 3);
        cache.states.push_back(make_state({1, 1, 1, 1}, 0, {}));
        cache.states.push_back(make_state({2, 2}, 0, {}));
        cache.states.push_back(make_state({3}, 0, {}));
        cache.update();
        t.assert_equal("two newest kept", size_t(2), cache.states.size());
        t.assert_true("oldest remaining prompt", !cache.states.empty() && cache.states.front().prompt.tokens.get_tokens() == llama_tokens({2, 2}));
        t.assert_equal("exact token cap", size_t(3), cache.n_tokens());
        cache.limit_tokens = 1;
        cache.update();
        t.assert_equal("newest kept on repeat", size_t(1), cache.states.size());
        t.assert_true("newest prompt", !cache.states.empty() && cache.states.front().prompt.tokens.get_tokens() == llama_tokens({3}));
    });

    t.test("admission reserves both state buffers", [](testing & t) {
        server_prompt_cache cache(0, 0);
        cache.limit_size = 16;
        for (llama_token token = 1; token <= 4; ++token) {
            cache.states.push_back(make_state({token}, 4, {}));
        }
        server_prompt prompt;
        prompt.tokens.push_back(5);
        auto * state = cache.alloc(prompt, 5, 3);
        t.assert_true("new state added", state != nullptr);
        t.assert_equal("two old states plus new", size_t(3), cache.states.size());
        t.assert_true("oldest remaining prompt", !cache.states.empty() && cache.states.front().prompt.tokens.get_tokens() == llama_tokens({3}));
        t.assert_equal("exact byte cap", size_t(16), cache.size());
    });
}

static int bench_cache_pressure() {
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    enum workload { no_pressure, evict_bytes, evict_tokens, admit };
    const char * names[] = {"no_pressure", "evict_bytes", "evict_tokens", "admit"};
    constexpr size_t bytes = 64;
    constexpr size_t runs = 11;
    std::puts("workload,entries,samples,median_us");
    for (size_t entries : {32, 512, 2048}) {
        for (workload mode : {no_pressure, evict_bytes, evict_tokens, admit}) {
            double timings[runs];
            for (double & timing : timings) {
                server_prompt_cache cache(0, mode == evict_tokens ? entries / 4 : 0);
                if (mode != evict_tokens) {
                    cache.limit_size = bytes * (mode == evict_bytes ? entries / 4 : entries);
                }
                for (size_t i = 0; i < entries; ++i) {
                    cache.states.push_back(make_state({llama_token(i + 1)}, bytes, {}));
                }
                server_prompt prompt;
                prompt.tokens.push_back(llama_token(entries + 1));
                const auto start = std::chrono::steady_clock::now();
                bool ok = true;
                if (mode == admit) {
                    ok = cache.alloc(prompt, bytes * entries * 3 / 4, 0) != nullptr;
                } else {
                    cache.update();
                }
                timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                const size_t evicted = mode == no_pressure ? 0 : entries * 3 / 4;
                if (!ok || cache.states.size() != entries - evicted + (mode == admit) ||
                        cache.states.front().prompt.tokens.get_tokens() != llama_tokens({llama_token(evicted + 1)})) {
                    std::fprintf(stderr, "%s entries=%zu: unexpected eviction\n", names[mode], entries);
                    return 1;
                }
            }
            std::sort(timings, timings + runs);
            std::printf("%s,%zu,%zu,%.3f\n", names[mode], entries, runs, timings[runs / 2]);
        }
    }
    return 0;
}

template <typename F>
static const server_ckpt_spill::entry * find_spilled_reference(const server_ckpt_spill & spill, const llama_tokens & tokens,
        int64_t n_max, F && accept) {
    const server_ckpt_spill::entry * best = nullptr;
    for (const auto & e : spill.entries()) {
        if (e.n_tokens > n_max || e.n_tokens > int64_t(tokens.size()) || (best && best->n_tokens >= e.n_tokens)) {
            continue;
        }
        if (e.key == server_ckpt_spill::hash_tokens(tokens.data(), e.n_tokens) && accept(e)) {
            best = &e;
        }
    }
    return best;
}

static int bench_spill_lookup() {
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    enum workload { same_length, interleaved, distinct, filtered_hit };
    const char * names[] = {"same_length", "interleaved", "distinct", "filtered_hit"};
    constexpr size_t samples = 9;
    constexpr size_t repeats = 16;
    std::puts("workload,entries,tokens,variant,samples,median_us");
    for (size_t n_tokens : {32, 1024, 8192}) {
        const size_t entries = n_tokens == 8192 ? 64 : 8;
        const size_t spacing = n_tokens < 64 ? 1 : 16;
        const auto prompt = seq_tokens(n_tokens);
        for (workload mode : {same_length, interleaved, distinct, filtered_hit}) {
            server_ckpt_spill spill;
            std::string err;
            if (!spill.init(spill_test_dir(names[mode]).string(), 0, 42, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            for (size_t i = 0; i < entries; ++i) {
                size_t n = n_tokens;
                if (mode == distinct) {
                    n -= spacing * i;
                } else if (mode == interleaved) {
                    n -= 4 * spacing * (i % 4);
                }
                auto tokens = prompt;
                auto ckpt = make_spill_ckpt(n, 64, (uint8_t) i);
                if (mode == filtered_hit) {
                    ckpt.pos_min = llama_pos(i);
                } else {
                    tokens[0] = llama_token(10000 + i);
                }
                if (!spill.put(tokens, ckpt)) {
                    return 1;
                }
            }
            const auto accept = [&](const auto & e) {
                return mode != filtered_hit || e.pos_min == llama_pos(entries - 1);
            };
            for (bool reuse : {false, true}) {
                double timings[samples];
                for (double & timing : timings) {
                    const auto start = std::chrono::steady_clock::now();
                    for (size_t i = 0; i < repeats; ++i) {
                        const auto * entry = reuse ? spill.find(prompt, n_tokens, accept) :
                            find_spilled_reference(spill, prompt, n_tokens, accept);
                        if (mode == filtered_hit ? !entry || entry->pos_min != llama_pos(entries - 1) : entry != nullptr) {
                            return 1;
                        }
                    }
                    timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
                }
                std::sort(timings, timings + samples);
                std::printf("%s,%zu,%zu,%s,%zu,%.3f\n", names[mode], entries, n_tokens,
                        reuse ? "reuse" : "reference", samples, timings[samples / 2]);
            }
        }
    }
    return 0;
}

static int bench_spill_writes() {
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    constexpr size_t samples = 9;
    constexpr size_t reads = 4096;
    const auto ckpt = make_spill_ckpt(4, 64, 1);
    const auto dir = spill_test_dir("bench-spill-writes");
    std::puts("workload,entries,samples,median_us");
    for (size_t entries : {32, 512, 2048}) {
        for (size_t victims : {size_t(0), size_t(1), entries / 4}) {
            double timings[samples];
            for (double & timing : timings) {
                server_ckpt_spill spill;
                std::string err;
                if (!spill.init(dir.string(), 0, 42, err) || !spill.put(seq_tokens(4), ckpt)) {
                    return 1;
                }
                const size_t file_bytes = spill.size();
                const size_t cap = entries * file_bytes;
                if (!spill.init(dir.string(), cap, 42, err)) {
                    return 1;
                }
                for (size_t i = 0; i < entries; ++i) {
                    if (!spill.put(seq_tokens(4, 1000 + i), ckpt)) {
                        return 1;
                    }
                }
                if (victims == 0) {
                    size_t observed = 0;
                    const auto start = std::chrono::steady_clock::now();
                    for (size_t i = 0; i < reads; ++i) {
                        observed += spill.size();
                    }
                    timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reads;
                    if (observed != cap * reads) {
                        return 1;
                    }
                } else {
                    const auto incoming = seq_tokens(4, 1000 + entries);
                    const auto bigger = make_spill_ckpt(4, ckpt.data_tgt.size() + (victims - 1) * file_bytes, 2);
                    const auto start = std::chrono::steady_clock::now();
                    const bool written = spill.put(incoming, bigger);
                    timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                    const auto oldest = seq_tokens(4, 1000 + victims);
                    if (!written || spill.size() != cap || spill.entries().size() != entries - victims + 1 ||
                            spill.entries().front().key != server_ckpt_spill::hash_tokens(oldest.data(), oldest.size())) {
                        return 1;
                    }
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%zu,%zu,%.6f\n", victims == 0 ? "bytes" : victims == 1 ? "evict_one" : "evict_quarter",
                    entries, samples, timings[samples / 2]);
        }
    }
    return 0;
}

static int bench_spill_reads() {
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    enum workload { valid, early_mismatch, late_mismatch, bad_checksum };
    const char * names[] = {"valid", "early_mismatch", "late_mismatch", "bad_checksum"};
    constexpr size_t samples = 11;
    const auto dir = spill_test_dir("bench-spill-reads");
    std::puts("workload,tokens,payload_bytes,samples,median_us");
    for (size_t n_tokens : {1024, 8192}) {
        const size_t payload = n_tokens == 1024 ? 64 * KiB : 4096 * KiB;
        const auto prompt = seq_tokens(n_tokens);
        const auto ckpt = make_spill_ckpt(n_tokens, payload, 5);
        for (workload mode : {valid, early_mismatch, late_mismatch, bad_checksum}) {
            auto incoming = prompt;
            if (mode == early_mismatch) {
                incoming.front() = 1;
            } else if (mode == late_mismatch) {
                incoming.back() = 1;
            }
            server_ckpt_spill spill;
            std::string err;
            if (!spill.init(dir.string(), 0, 42, err)) {
                return 1;
            }
            double timings[samples];
            for (double & timing : timings) {
                if (!spill.put(prompt, ckpt)) {
                    return 1;
                }
                const auto & entry = spill.entries().front();
                if (mode == bad_checksum) {
                    patch_file(entry.path, entry.size - 1, 1);
                }
                common_prompt_checkpoint out;
                const auto start = std::chrono::steady_clock::now();
                const bool loaded = spill.load(entry, incoming, out);
                timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                if (mode == valid) {
                    if (!loaded || out.data_tgt != ckpt.data_tgt || out.data_dft != ckpt.data_dft || out.data_spec != ckpt.data_spec) {
                        return 1;
                    }
                } else if (loaded || !spill.entries().empty() || spill.size() != 0 || !out.data_tgt.empty()) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%zu,%zu,%zu,%.3f\n", names[mode], n_tokens, payload, samples, timings[samples / 2]);
        }
    }
    return 0;
}

static int bench_checkpoint_pressure() {
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    enum workload { roomy, trim, trim_then_evict, admit };
    const char * names[] = {"roomy", "trim", "trim_then_evict", "admit"};
    constexpr size_t state_size = 64;
    constexpr size_t checkpoint_size = 16;
    constexpr size_t runs = 17;
    std::puts("workload,entries,checkpoints,samples,median_us");
    for (size_t entries : {32, 512}) {
        const size_t checkpoints = entries == 32 ? 8 : 32;
        std::vector<std::pair<int64_t, size_t>> marks;
        for (size_t i = 1; i <= checkpoints; ++i) {
            marks.emplace_back(i, checkpoint_size);
        }
        const size_t total_size = entries * (state_size + checkpoints * checkpoint_size);
        const size_t pressure = entries * checkpoints * checkpoint_size / 2;
        for (workload mode : {roomy, trim, trim_then_evict, admit}) {
            double timings[runs];
            for (double & timing : timings) {
                server_prompt_cache cache(0, 0);
                cache.limit_size = mode == trim ? total_size - pressure : total_size;
                if (mode == trim_then_evict) {
                    cache.limit_size = entries / 2 * (state_size + checkpoint_size);
                }
                for (size_t i = 0; i < entries; ++i) {
                    std::rotate(marks.begin(), marks.begin() + 1, marks.end());
                    cache.states.push_back(make_state({llama_token(i + 1)}, state_size, marks));
                }
                server_prompt incoming;
                incoming.tokens.push_back(llama_token(entries + 1));
                const auto start = std::chrono::steady_clock::now();
                bool ok = true;
                if (mode == admit) {
                    ok = cache.alloc(incoming, pressure, 0) != nullptr;
                } else {
                    cache.update();
                }
                timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                const size_t survivors = mode == trim_then_evict ? entries / 2 : entries;
                if (!ok || cache.size() != cache.limit_size || cache.states.size() != survivors + (mode == admit) ||
                        cache.states.front().prompt.tokens.get_tokens() != llama_tokens({llama_token(entries - survivors + 1)})) {
                    std::fprintf(stderr, "%s entries=%zu: wrong cache size or survivors\n", names[mode], entries);
                    return 1;
                }
                for (const auto & state : cache.states) {
                    if (state.prompt.tokens.get_tokens().front() == llama_token(entries + 1)) {
                        continue;
                    }
                    const auto & list = state.prompt.checkpoints;
                    if (std::none_of(list.begin(), list.end(), [&](const auto & ckpt) { return ckpt->n_tokens == int64_t(checkpoints); })) {
                        std::fprintf(stderr, "%s entries=%zu: missing prompt-end checkpoint\n", names[mode], entries);
                        return 1;
                    }
                }
            }
            std::sort(timings, timings + runs);
            std::printf("%s,%zu,%zu,%zu,%.3f\n", names[mode], entries, checkpoints, runs, timings[runs / 2]);
        }
    }
    return 0;
}

template <bool reuse>
static int bench_cache_lookup() {
    server_reasoning_strip rs;
    rs.beg = 100;
    rs.end = 101;
    rs.ws_after_end.insert(10);
    const server_reasoning_strip * modes[] = {nullptr, &rs};
    constexpr size_t samples = 17;
    std::puts("workload,tokens,entries,samples,median_us");
    for (size_t n_tokens : {512, 8192}) {
        const size_t insert_at = n_tokens / 4;
        const llama_tokens reasoning = {100, 200, 201, 202, 101, 10};
        llama_tokens tokens(n_tokens, 1);
        tokens.insert(tokens.begin() + insert_at, reasoning.begin(), reasoning.end());
        const server_tokens prompt(tokens, false);
        for (size_t entries : {1, 8, 64}) {
            std::vector<server_tokens> cached;
            for (size_t i = 0; i < entries; ++i) {
                llama_tokens history(n_tokens, 1);
                history.back() = llama_token(300 + i);
                cached.emplace_back(history, false);
            }
            for (const server_reasoning_strip * strip : modes) {
                const size_t repeats = strip ? 1 : 64;
                double timings[samples];
                for (double & timing : timings) {
                    size_t total = 0;
                    const auto start = std::chrono::steady_clock::now();
                    for (size_t i = 0; i < repeats; ++i) {
                        if constexpr (reuse) {
                            server_prompt_matcher matcher(strip, prompt);
                            for (const auto & history : cached) {
                                total += matcher.match(history).lcp;
                            }
                        } else {
                            for (const auto & history : cached) {
                                total += server_prompt_matcher(strip, prompt).match(history).lcp;
                            }
                        }
                    }
                    timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
                    if (total != repeats * entries * (strip ? n_tokens - 1 : insert_at)) {
                        std::fprintf(stderr, "lookup tokens=%zu entries=%zu: unexpected prefix\n", n_tokens, entries);
                        return 1;
                    }
                }
                std::sort(timings, timings + samples);
                std::printf("%s,%zu,%zu,%zu,%.3f\n", strip ? "reasoning" : "raw", n_tokens, entries, samples, timings[samples / 2]);
            }
        }
    }
    return 0;
}

static int bench_reasoning_strip() {
    server_reasoning_strip rs;
    rs.beg = 100;
    rs.end = 101;
    rs.ws_after_end.insert(10);
    constexpr size_t count = 16384;
    constexpr size_t repeats = 64;
    constexpr size_t samples = 17;
    std::puts("history,tokens,variant,samples,median_us");
    enum history { clean, sparse, dense, mixed, truncated };
    const char * names[] = {"clean", "sparse", "dense", "mixed", "truncated"};
    for (history mode : {clean, sparse, dense, mixed, truncated}) {
        llama_tokens tokens(count, 1);
        const char * name = names[mode];
        if (mode == truncated) {
            tokens[count / 2] = rs.beg;
        } else if (mode != clean) {
            for (size_t i = 1; i + 4 < count;) {
                tokens[i] = rs.beg;
                tokens[i + 3] = rs.end;
                tokens[i + 4] = 10;
                i += mode == dense || (mode == mixed && i < 64) ? 8 : 512;
            }
        }
        const auto expected = strip_token_by_token(rs, tokens);
        if (rs.strip(tokens) != expected) {
            std::fprintf(stderr, "%s: output differs from reference\n", name);
            return 1;
        }
        for (bool optimized : {false, true}) {
            double timings[samples];
            for (double & timing : timings) {
                size_t kept = 0;
                const auto start = std::chrono::steady_clock::now();
                for (size_t i = 0; i < repeats; ++i) {
                    const auto stripped = optimized ? rs.strip(tokens) : strip_token_by_token(rs, tokens);
                    kept += stripped.size();
                }
                timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
                if (kept != repeats * expected.size()) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%zu,%s,%zu,%.3f\n", name, count, optimized ? "optimized" : "reference", samples, timings[samples / 2]);
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--bench-cache-pressure") == 0) {
        return bench_cache_pressure();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-checkpoint-pressure") == 0) {
        return bench_checkpoint_pressure();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-spill-lookup") == 0) {
        return bench_spill_lookup();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-spill-writes") == 0) {
        return bench_spill_writes();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-spill-reads") == 0) {
        return bench_spill_reads();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-cache-lookup") == 0) {
        return bench_cache_lookup<true>();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-cache-lookup-unprepared") == 0) {
        return bench_cache_lookup<false>();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-reasoning-strip") == 0) {
        return bench_reasoning_strip();
    }
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("reasoning_strip",  test_reasoning_strip);
    t.test("slot_select",      test_slot_select);
    t.test("reuse_ckpt",       test_reuse_ckpt);
    t.test("trim_checkpoints", test_trim_checkpoints);
    t.test("cache_eviction",    test_cache_eviction);
    t.test("ckpt_spill",       test_ckpt_spill);

    return t.summary();
}
