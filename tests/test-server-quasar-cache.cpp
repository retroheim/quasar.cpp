#include "testing.h"

#include "../tools/server/server-quasar-cache.h"
#include "../tools/server/server-task.h"

#include <cstdlib>
#include <string>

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
        s.prompt.checkpoints.push_back(make_ckpt(n, sz));
    }
    s.data.main.resize(data_size);
    return s;
}

static std::vector<int64_t> ckpt_tokens(const server_prompt_cache_state & s) {
    std::vector<int64_t> res;
    for (const auto & c : s.prompt.checkpoints) {
        res.push_back(c.n_tokens);
    }
    return res;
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
            prompt.checkpoints.push_back(make_ckpt(n, MiB));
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
        prompt.checkpoints.push_back(make_ckpt(10, MiB/2));
        auto * s = cache.alloc(prompt, MiB, 0);
        t.assert_true("allocated", s != nullptr);
        t.assert_equal("old state kept", (size_t) 2, cache.states.size());
        t.assert_true("old state keeps end", ckpt_tokens(cache.states.front()) == std::vector<int64_t>({20}));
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

    t.test("trim_checkpoints", test_trim_checkpoints);

    return t.summary();
}
