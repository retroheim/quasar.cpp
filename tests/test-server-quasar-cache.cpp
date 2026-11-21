#include "testing.h"

#include "../tools/server/server-quasar-cache.h"
#include "../tools/server/server-task.h"
#include "../tools/server/server-slot-sched.h"

#include <algorithm>
#include <cstdlib>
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

    t.test("match", [&](testing & t) {
        // slot: system + user + generated "<think>...</think>\n\nanswer"; client resends the answer without reasoning
        const server_tokens cache (llama_tokens{1, 2, 3, 100, 50, 51, 52, 53, 54, 55, 101, 10, 7, 8}, false);
        const server_tokens prompt(llama_tokens{1, 2, 3, 7, 8, 4, 5}, false);

        const auto raw = server_prompt_match_tokens(nullptr, cache, prompt);
        t.assert_equal("raw lcp", (size_t) 3, raw.lcp);
        t.assert_equal("raw n_a", (size_t) 14, raw.n_a);

        const auto m = server_prompt_match_tokens(&rs, cache, prompt);
        t.assert_equal("lcp", (size_t) 5, m.lcp);
        t.assert_equal("n_a", (size_t) 5, m.n_a);
        t.assert_equal("n_b", (size_t) 7, m.n_b);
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

    t.test("corrupt payload rejected",  [](testing & t) { spill_reject(t, "payload", [](const std::string & p) { patch_file(p, fs::file_size(p) - 100, 0x40); }, seq_tokens(100)); });
    t.test("corrupt token rejected",    [](testing & t) { spill_reject(t, "token",   [](const std::string & p) { patch_file(p, 72 + 4*10, 0x01); }, seq_tokens(100)); });
    t.test("other identity rejected",   [](testing & t) { spill_reject(t, "ident",   [](const std::string & p) { patch_file(p, 8, 0x01); }, seq_tokens(100)); });
    t.test("other version rejected",    [](testing & t) { spill_reject(t, "version", [](const std::string & p) { patch_file(p, 4, 0x02); }, seq_tokens(100)); });
    t.test("truncated file rejected",   [](testing & t) { spill_reject(t, "trunc",   [](const std::string & p) { fs::resize_file(p, fs::file_size(p) - 1); }, seq_tokens(100)); });
    t.test("missing file rejected",     [](testing & t) { spill_reject(t, "missing", [](const std::string & p) { fs::remove(p); }, seq_tokens(100)); });
    t.test("different prompt rejected", [](testing & t) {
        llama_tokens other = seq_tokens(100);
        other[3] = 1;
        spill_reject(t, "prompt", [](const std::string &) {}, other);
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

int main(int argc, char ** argv) {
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
    t.test("ckpt_spill",       test_ckpt_spill);

    return t.summary();
}
