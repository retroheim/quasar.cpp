#include "testing.h"
#include "base64.hpp"
#include "chat-peg-parser.h"
#include "json-schema-to-grammar.h"
#include "trie.h"

#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"
#include "../tools/server/server-task.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));

    t.test("media boundaries", [](testing & t) {
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const auto * normal = chunks[1];
        const auto * mrope = chunks[2];
        t.assert_true("fixture has a compressed position axis", size_t(mtmd_input_chunk_get_n_pos(mrope)) < mtmd_input_chunk_get_n_tokens(mrope));

        for (bool leading_media : {false, true}) {
            server_tokens prompt(llama_tokens{}, true);
            std::vector<std::pair<size_t, llama_pos>> ends;
            std::vector<llama_pos> prefix_positions{0};
            llama_pos pos = 0;
            const auto add = [&](const mtmd_input_chunk * chunk) {
                const size_t before = prompt.size();
                prompt.push_back(chunk);
                pos += mtmd_input_chunk_get_n_pos(chunk);
                ends.emplace_back(prompt.size(), pos);
                prefix_positions.insert(prefix_positions.end(), prompt.size() - before, pos);
            };
            const auto add_text = [&] {
                for (llama_token token : {3, 4, 5}) {
                    prompt.push_back(token);
                    ends.emplace_back(prompt.size(), ++pos);
                    prefix_positions.push_back(pos);
                }
            };
            if (!leading_media) {
                add_text();
            }
            add(mrope);
            add(normal);
            add_text();
            add(mrope);

            for (size_t n = 0; n <= prompt.size(); ++n) {
                t.assert_equal("token prefix " + std::to_string(n), prefix_positions[n], prompt.pos_next(n));
            }
            for (llama_pos p = -1; p <= pos + 2; ++p) {
                const auto end = std::find_if(ends.begin(), ends.end(), [&](const auto & item) { return item.second >= p; });
                const size_t expected = end == ends.end() ? prompt.size() : end->first;
                t.assert_equal("position cutoff " + std::to_string(p), expected, prompt.size_up_to_pos(p));
            }
            t.assert_equal("total positions", pos, prompt.pos_next());

            server_prompt cached;
            cached.tokens = std::move(prompt);
            const auto [reuse_tokens, reuse_pos] = ends[ends.size() / 2];
            for (const auto & [count, end] : {std::make_pair(reuse_tokens, reuse_pos), std::make_pair(cached.tokens.size(), pos)}) {
                auto checkpoint = std::make_shared<common_prompt_checkpoint>();
                checkpoint->n_tokens = count;
                checkpoint->pos_min = end - 1;
                checkpoint->pos_max = end - 1;
                cached.checkpoints.push_back(std::move(checkpoint));
            }
            const auto reuse = cached.get_reuse(cached.tokens.size(), false, 0, pos - 1);
            t.assert_true("checkpoint position is independent of token count", reuse.ckpt == cached.checkpoints.front() &&
                    reuse.n_past == int32_t(reuse_tokens) && reuse.pos_next == reuse_pos);
        }
        const server_tokens empty(llama_tokens{}, true);
        t.assert_equal("empty media stream", size_t(0), empty.size_up_to_pos(0));
        const server_tokens marked_text(llama_tokens{1, 2}, true);
        t.assert_equal("zero cutoff consumes first segment in media mode", size_t(1), marked_text.size_up_to_pos(0));
    });
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed, bool media = false) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, media);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });

    t.test("version one with mixed media", [&](testing & t) {
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const llama_tokens head(130, 7);
        server_tokens prompt(head, true);
        std::vector<uint32_t> offsets;
        llama_tokens cells = head;
        for (const auto * chunk : {chunks[1], chunks[2]}) {
            offsets.push_back(cells.size());
            cells.insert(cells.end(), mtmd_input_chunk_get_n_tokens(chunk), LLAMA_TOKEN_NULL);
            prompt.push_back(chunk);
        }
        cells.push_back(8);
        prompt.push_back(8);

        std::vector<char> expected;
        const auto bytes = [&](const void * ptr, size_t n) {
            const auto * first = static_cast<const char *>(ptr);
            expected.insert(expected.end(), first, first + n);
        };
        const auto word = [&](uint32_t v) { bytes(&v, sizeof(v)); };
        word(uint32_t(LLAMA_TOKEN_NULL));
        word(1);
        word(cells.size());
        bytes(cells.data(), cells.size() * sizeof(llama_token));
        word(offsets.size());
        bytes(offsets.data(), offsets.size() * sizeof(uint32_t));
        const size_t first_blob = expected.size() / sizeof(llama_token);
        for (const auto * chunk : {chunks[1], chunks[2]}) {
            size_t size = 0;
            if (!t.assert_true("media size", mtmd_input_chunk_save(chunk, nullptr, 0, &size) == 0 && size > 0)) {
                return;
            }
            std::vector<char> blob(size);
            if (!t.assert_true("media bytes", mtmd_input_chunk_save(chunk, blob.data(), blob.size(), nullptr) == 0)) {
                return;
            }
            word(blob.size());
            bytes(blob.data(), blob.size());
        }
        while (expected.size() % sizeof(llama_token) != 0) {
            expected.push_back(0);
        }

        t.assert_true("serialized layout and padding match", prompt.serialize() == expected);
        const auto packed = pack(expected);
        const auto restored = server_tokens::deserialize(packed, true);
        t.assert_true("restored prefix hashes match", restored.get_prefix_hashes() == prompt.get_prefix_hashes());
        t.assert_equal("restored token prefix", prompt.size(), restored.get_common_prefix(prompt));
        t.assert_equal("restored positions", prompt.pos_next(), restored.pos_next());
        t.assert_true("restored bytes round-trip", restored.serialize() == expected);

        expect_throw(t, "media requires a projector", packed);
        auto invalid = packed;
        invalid[first_blob] = 0;
        expect_throw(t, "empty media blob rejected", invalid, true);
        invalid[first_blob] = 0x7fffffff;
        expect_throw(t, "oversized media blob rejected", invalid, true);
        invalid = packed;
        invalid.pop_back();
        expect_throw(t, "truncated final media blob rejected", invalid, true);
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens_prefix_hashes(testing & t) {
    const size_t n_blk = server_tokens::hash_block_size;

    auto make_tokens = [](size_t n) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = 100 + (llama_token) i;
        }
        return res;
    };

    {
        server_tokens a(make_tokens(3 * n_blk + 10), false);
        t.assert_equal("full blocks only", (size_t) 3, a.get_prefix_hashes().size());
        t.assert_equal("same tokens", 3 * n_blk, a.get_common_prefix_lower(a.clone().get_prefix_hashes()));
        t.assert_equal("no hashes",   (size_t) 0, a.get_common_prefix_lower({}));

        // the exact value is 2 * n_blk + 5
        llama_tokens toks = make_tokens(3 * n_blk + 10);
        toks[2 * n_blk + 5] = 7;
        server_tokens b(toks, false);
        t.assert_equal("diverge in block 2", 2 * n_blk, a.get_common_prefix_lower(b.get_prefix_hashes()));
        t.assert_equal("exact, diverge in block 2", 2 * n_blk + 5, a.get_common_prefix(b));
        t.assert_equal("exact, same tokens",        3 * n_blk + 10, a.get_common_prefix(a.clone()));
        t.assert_equal("b is shorter",       1 * n_blk, a.get_common_prefix_lower(server_tokens(make_tokens(n_blk + 3), false).get_prefix_hashes()));

        toks[0] = 7;
        t.assert_equal("diverge in block 0", (size_t) 0, a.get_common_prefix_lower(server_tokens(toks, false).get_prefix_hashes()));
    }

    {
        server_tokens a(make_tokens(3 * n_blk), false);
        const auto hashes = a.get_prefix_hashes();

        server_tokens b = a.clone();
        b.set_token(n_blk + 1, 7);
        t.assert_equal("set_token", n_blk, b.get_common_prefix_lower(hashes));

        b = a.clone();
        b.keep_first(n_blk + 1);
        for (size_t i = n_blk + 1; i < 3 * n_blk; i++) {
            b.push_back(7);
        }
        t.assert_equal("keep_first + push_back", n_blk, b.get_common_prefix_lower(hashes));

        b.clear();
        t.assert_equal("clear", (size_t) 0, b.get_prefix_hashes().size());
    }

    {
        const auto tokens = make_tokens(256 * n_blk + 1);
        const server_tokens bulk(tokens, false);
        server_tokens incremental;
        for (llama_token token : tokens) {
            incremental.push_back(token);
        }
        t.assert_true("incremental and bulk hashes match", incremental.get_prefix_hashes() == bulk.get_prefix_hashes());
        t.assert_equal("incremental and bulk prefix match", tokens.size(), incremental.get_common_prefix(bulk));
    }

    for (size_t count : {7 * n_blk + 3, 15 * n_blk + 3, 16 * n_blk + 3, 33 * n_blk + 3}) {
        const auto tokens = make_tokens(count);
        const server_tokens full(tokens, false);
        for (size_t split : {size_t(0), n_blk - 1, n_blk, n_blk + 1, count / 2, count - 1, count}) {
            auto modified = tokens;
            if (split < count) {
                modified[split] = 0;
            }
            const server_tokens peer(modified, false);
            const server_tokens shorter(llama_tokens(tokens.begin(), tokens.begin() + split), false);
            const std::string detail = " count=" + std::to_string(count) + " split=" + std::to_string(split);
            t.assert_equal("mutated prefix" + detail, split, full.get_common_prefix(peer));
            t.assert_equal("hash boundary" + detail, split / n_blk * n_blk, full.get_common_prefix_lower(peer.get_prefix_hashes()));
            t.assert_equal("shorter candidate" + detail, split, full.get_common_prefix(shorter));
            t.assert_equal("shorter request" + detail, split, shorter.get_common_prefix(full));
        }
    }

    {
        const server_tokens full(make_tokens(16 * n_blk), false);
        auto hashes = full.get_prefix_hashes();
        hashes.back().back() ^= 1;
        t.assert_equal("last hash requires full equality", 15 * n_blk, full.get_common_prefix_lower(hashes));
        for (auto & hash : hashes) {
            hash.back() ^= 2;
        }
        t.assert_equal("first hash can differ after its first byte", size_t(0), full.get_common_prefix_lower(hashes));
    }

    for (size_t i_image : {n_blk - 4, 16 * n_blk - 4}) {
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);

        auto make_mtmd = [&](bool with_image, llama_token last) {
            server_tokens res(make_tokens(i_image), true);
            if (with_image) {
                res.push_back(image);
            }
            while (res.size() < i_image + n_image) {
                res.push_back(5);
            }
            res.push_back(last);
            return res;
        };

        server_tokens a = make_mtmd(true, 1);
        t.assert_true("image is longer than a block", n_image > n_blk);
        t.assert_equal("exact value", i_image + n_image, a.get_common_prefix(make_mtmd(true, 2)));
        t.assert_equal("block ends inside the image", i_image, a.get_common_prefix_lower(make_mtmd(true, 2).get_prefix_hashes()));
        t.assert_equal("text in place of the image", i_image / n_blk * n_blk, a.get_common_prefix_lower(make_mtmd(false, 1).get_prefix_hashes()));
    }
}

//
// server_prompt_cache_disk
//

// the prompts share the first n_tokens - 1 tokens when only "last" differs
static server_prompt_cache_state make_cache_state(size_t n_tokens, llama_token last, size_t size_main) {
    llama_tokens toks(n_tokens);
    for (size_t i = 0; i < n_tokens; i++) {
        toks[i] = 100 + (llama_token) i;
    }
    toks.back() = last;

    server_prompt_cache_state res;
    res.prompt.tokens = server_tokens(toks, false);
    res.data.main.assign(size_main, (uint8_t) last);
    res.data.drft.assign(3, 7);

    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    ckpt->n_tokens  = n_tokens / 2;
    ckpt->pos_min   = 1;
    ckpt->pos_max   = (llama_pos) n_tokens / 2;
    ckpt->data_tgt  = { 1, 2, 3, 4 };
    ckpt->data_spec = { 5 };
    res.prompt.checkpoints.push_back(std::move(ckpt));

    return res;
}

static void test_server_prompt_cache_disk(testing & t) {
    namespace fs = std::filesystem;

    const size_t n_blk = server_tokens::hash_block_size;
    const size_t n_tok = 2 * n_blk + 10;

    const fs::path dir = fs::temp_directory_path() / ("test-server-cache-disk-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);

    const std::string compat   = "0123456789abcdef";
    const auto        state    = make_cache_state(n_tok, 1, 1000);
    const auto &      tokens   = state.prompt.tokens;

    {
        const auto other = make_cache_state(n_tok, 2, 1000);
        t.assert_true("get_hash, same tokens",      tokens.get_hash(n_tok) == tokens.clone().get_hash(n_tok));
        t.assert_true("get_hash, same prefix",      tokens.get_hash(n_tok - 1) == other.prompt.tokens.get_hash(n_tok - 1));
        t.assert_true("get_hash, other last token", tokens.get_hash(n_tok) != other.prompt.tokens.get_hash(n_tok));
        t.assert_true("get_hash, other length",     tokens.get_hash(n_tok) != tokens.get_hash(n_tok - 1));
        t.assert_true("get_hash, not a chain hash", tokens.get_hash(n_blk) != tokens.get_prefix_hashes()[0]);
    }

    {
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_equal("empty dir", (size_t) 0, disk.get_entries().size());
        t.assert_true("save", disk.save(state));
        t.assert_true("save again", disk.save(state));
        t.assert_equal("one file", (size_t) 1, disk.get_entries().size());
        t.assert_equal("size", (size_t) fs::file_size(dir / disk.get_entries().front().name), disk.size());
    }

    {
        // the files are found again after a restart
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_equal("scan", (size_t) 1, disk.get_entries().size());

        const auto & entry = disk.get_entries().front();
        t.assert_equal("n_tokens", n_tok, entry.n_tokens);
        t.assert_true("hashes", entry.hashes == tokens.get_prefix_hashes());

        const auto other = make_cache_state(n_tok + 50, 2, 10);
        t.assert_equal("lookup", 2 * n_blk, other.prompt.tokens.get_common_prefix_lower(entry.hashes));

        const size_t n_max = 100000;

        server_prompt_cache_state loaded;
        t.assert_true("load, not enough shared",  !disk.load(other.prompt.tokens, 2 * n_blk, n_max, loaded));
        t.assert_true("load, prompt is too long", !disk.load(other.prompt.tokens, 0, n_tok - 1, loaded));
        t.assert_true("load", disk.load(other.prompt.tokens, 2 * n_blk - 1, n_max, loaded));
        t.assert_equal("tokens", n_tok, loaded.prompt.tokens.get_common_prefix(tokens));
        t.assert_equal("tokens size", n_tok, loaded.prompt.tokens.size());
        t.assert_true("state", loaded.data.main == state.data.main);
        t.assert_true("draft state", loaded.data.drft == state.data.drft);
        t.assert_equal("checkpoints", (size_t) 1, loaded.prompt.checkpoints.size());

        const auto & ckpt     = *loaded.prompt.checkpoints.front();
        const auto & ckpt_ref = *state.prompt.checkpoints.front();
        t.assert_equal("checkpoint n_tokens", ckpt_ref.n_tokens, ckpt.n_tokens);
        t.assert_equal("checkpoint pos_min", ckpt_ref.pos_min, ckpt.pos_min);
        t.assert_equal("checkpoint pos_max", ckpt_ref.pos_max, ckpt.pos_max);
        t.assert_true("checkpoint data", ckpt.data_tgt == ckpt_ref.data_tgt && ckpt.data_dft.empty() && ckpt.data_spec == ckpt_ref.data_spec);

        // same length, other last token: both are kept
        t.assert_true("save other", disk.save(make_cache_state(n_tok, 2, 1000)));
        t.assert_equal("two files", (size_t) 2, disk.get_entries().size());

        // a longer prompt replaces the prompts that are its prefix
        auto longer = make_cache_state(n_tok, 1, 1000);
        longer.prompt.tokens.push_back(3);
        t.assert_true("save longer", disk.save(longer));
        t.assert_equal("prefix removed", (size_t) 2, disk.get_entries().size());
        t.assert_equal("longer is the newest", n_tok + 1, disk.get_entries().back().n_tokens);
    }

    {
        // a file that is not a cache file is left alone
        const fs::path path_other = dir / "notes.cache";
        std::ofstream(path_other) << "not a cache file";

        // another model sees the files but cannot use them
        server_prompt_cache_disk disk(dir.string(), "fedcba9876543210", 0, false);
        t.assert_equal("other compat, files", (size_t) 2, disk.get_entries().size());
        t.assert_equal("other compat, n_tokens", (size_t) 0, disk.get_entries().front().n_tokens);
        t.assert_true("other compat, size", disk.size() > 2000);
        t.assert_true("file name", string_starts_with(disk.get_entries().front().name, "0123456789abcdef-") && string_ends_with(disk.get_entries().front().name, ".cache"));
    }

    {
        // room for two files of this size
        server_prompt_cache_disk disk(dir.string(), compat, 4000, false);
        const std::string oldest = disk.get_entries().front().name;

        t.assert_true("save over the limit", disk.save(make_cache_state(n_tok, 4, 1000)));
        t.assert_equal("oldest removed", (size_t) 2, disk.get_entries().size());
        t.assert_true("oldest file removed", !fs::exists(dir / oldest));
        t.assert_true("too large", !disk.save(make_cache_state(n_tok, 5, 5000)));
    }

    {
        // a broken file is removed
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        const auto & entry = disk.get_entries().front();
        const fs::path path = dir / entry.name;
        fs::resize_file(path, fs::file_size(path) - 1);

        // the other file matches the same prompt and is loaded in its place
        server_prompt_cache_state loaded;
        t.assert_true("load with a broken file", disk.load(tokens, 0, 100000, loaded));
        t.assert_equal("broken file removed", (size_t) 1, disk.get_entries().size());
        t.assert_true("broken file deleted", !fs::exists(path));

        const fs::path path_last = dir / disk.get_entries().front().name;
        fs::resize_file(path_last, fs::file_size(path_last) - 1);
        server_prompt_cache_disk disk_new(dir.string(), compat, 0, false);
        t.assert_equal("broken file removed by the scan", (size_t) 0, disk_new.get_entries().size());
    }

    t.assert_true("other file is kept", fs::exists(dir / "notes.cache"));

    {
        // two servers with different models share the directory, both started on an empty directory
        fs::remove_all(dir);
        fs::create_directories(dir);

        server_prompt_cache_disk disk_a(dir.string(), compat, 0, false);
        server_prompt_cache_disk disk_b(dir.string(), "fedcba9876543210", 4000, false);

        t.assert_true("shared, save a", disk_a.save(make_cache_state(n_tok, 1, 1000)));
        t.assert_true("shared, save a again", disk_a.save(make_cache_state(n_tok, 2, 1000)));
        const std::string oldest = disk_a.get_entries().front().name;

        // b sees the files of a and removes the oldest one to stay under its limit
        t.assert_true("shared, save b", disk_b.save(make_cache_state(n_tok, 3, 1000)));
        t.assert_equal("shared, b sees all files", (size_t) 2, disk_b.get_entries().size());
        t.assert_true("shared, oldest file removed", !fs::exists(dir / oldest));

        // a finds out when it looks for the removed prompt, the other one is still there
        const auto state_1 = make_cache_state(n_tok, 1, 1000);
        const auto state_2 = make_cache_state(n_tok, 2, 1000);
        server_prompt_cache_state loaded;
        t.assert_true("shared, removed prompt", !disk_a.load(state_1.prompt.tokens, n_tok - 1, 100000, loaded));
        t.assert_equal("shared, a sees all files", (size_t) 2, disk_a.get_entries().size());
        t.assert_true("shared, kept prompt", disk_a.load(state_2.prompt.tokens, 0, 100000, loaded));
        t.assert_equal("shared, kept prompt tokens", n_tok, loaded.prompt.tokens.get_common_prefix(state_2.prompt.tokens));

        // a file left by a killed server is removed
        const fs::path path_tmp = dir / (oldest + ".tmp");
        std::ofstream(path_tmp) << "partial";
        t.assert_true("shared, save a after tmp", disk_a.save(make_cache_state(n_tok, 4, 1000)));
        t.assert_true("shared, tmp file removed", !fs::exists(path_tmp));
    }

    fs::remove_all(dir);
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
    t.test("prefix_hashes", test_server_tokens_prefix_hashes);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });

    const json mixed = json::array({
        json{{"event", ""}, {"data", std::string("a\0b\nc", 5)}},
        json{{"event", "partial"}},
        json{{"data", "x\xFF"}},
        json::array({1, 2}),
    });
    t.assert_equal("mixed named and unnamed events preserve wire order",
            std::string("event: \ndata: \"a\\u0000b\\nc\"\n\ndata: {\"event\":\"partial\"}\n\n"
                        "data: {\"data\":\"x\xEF\xBF\xBD\"}\n\ndata: [1,2]\n\n"), format_anthropic_sse(mixed));
    t.assert_equal("null data event", std::string("data: null\n\n"), format_oai_sse(nullptr));
    t.assert_true("empty batches emit no bytes", format_oai_sse(json::array()).empty() &&
            format_oai_resp_sse(json::array()).empty() && format_anthropic_sse(json::array()).empty());
    for (const auto & invalid : {json{{"event", "missing-data"}}, json{{"event", 7}, {"data", nullptr}}, json(nullptr)}) {
        bool rejected = false;
        try {
            format_oai_resp_sse(invalid);
        } catch (const common_json_error &) {
            rejected = true;
        }
        t.assert_true("Responses rejects malformed event envelopes", rejected);
    }
}

static int bench_sse() {
    constexpr size_t samples = 9;
    const json chunk = {{"delta", "hello"}};
    const json large = {{"delta", std::string(16384, 'a')}};
    const json named = {{"event", "response.output_text.delta"}, {"data", chunk}};
    const json ping = {{"type", "ping"}};
    const std::string data_line = "data: {\"delta\":\"hello\"}\n\n";
    const std::string event = "event: response.output_text.delta\n" + data_line;
    json chat_batch = json::array();
    json resp_batch = json::array();
    json anthropic_batch = json::array();
    std::string chat_wire;
    std::string resp_wire;
    std::string anthropic_wire;
    for (size_t i = 0; i < 64; ++i) {
        chat_batch.push_back(chunk);
        resp_batch.push_back(named);
        anthropic_batch.push_back(i % 2 == 0 ? named : ping);
        chat_wire += data_line;
        resp_wire += event;
        anthropic_wire += i % 2 == 0 ? event : "data: {\"type\":\"ping\"}\n\n";
    }
    const struct {
        const char * name;
        const json & input;
        std::string expected;
        std::string (*format)(const json &);
        size_t repeats;
    } workloads[] = {
        {"chat_single", chunk, data_line, format_oai_sse, 2048},
        {"chat_batch", chat_batch, chat_wire, format_oai_sse, 128},
        {"chat_large", large, "data: {\"delta\":\"" + std::string(16384, 'a') + "\"}\n\n", format_oai_sse, 128},
        {"responses_single", named, event, format_oai_resp_sse, 2048},
        {"responses_batch", resp_batch, resp_wire, format_oai_resp_sse, 128},
        {"anthropic_mixed", anthropic_batch, anthropic_wire, format_anthropic_sse, 128},
    };
    std::puts("workload,bytes,median_us");
    for (const auto & work : workloads) {
        if (work.format(work.input) != work.expected) {
            return 1;
        }
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < work.repeats; ++i) {
                observed += work.format(work.input).size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / work.repeats;
            if (observed != work.repeats * work.expected.size()) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", work.name, work.expected.size(), timings[samples / 2]);
    }
    return 0;
}

static void test_json_helpers(testing & t) {
    t.test("json object iteration", [](testing & t) {
        json object = {{"z", 1}, {"a", 2}, {"", 3}};
        std::vector<std::string> keys;
        for (const auto & item : object.items()) {
            keys.push_back(item.key());
            item.value() = item.value().get<int>() + 10;
        }
        t.assert_true("items retain order and expose the original values", keys == std::vector<std::string>({"z", "a", ""}) &&
                object.dump() == R"({"z":11,"a":12,"":13})");
        std::vector<int> values;
        size_t i = 0;
        for (auto it = object.begin(); it != object.end(); ++it) {
            t.assert_true("iterator key matches items order", it.key() == keys.at(i++));
            values.push_back((*it).get<int>());
        }
        t.assert_true("value iteration retains order", values == std::vector<int>({11, 12, 13}));
    });

    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
        const json edge = json::parse(R"({"":{"":null,"leaf":true},"arr":[1,2],"object":{"":3},"a/b":9})");
        auto projection = json_get_nested_values({"/leaf", "arr/0", "object/", "/", "/leaf", "", "a/b"}, edge);
        t.assert_equal("empty keys, order, duplicates and arrays", std::string(R"({"/leaf":true,"object/":3,"/":null,"":{"":null,"leaf":true}})"),
                projection.dump());
        projection.at("")["leaf"] = false;
        t.assert_true("selected objects are independent of their source", edge.at("").at("leaf") == true);
    });
}

static int bench_response_fields() {
    constexpr size_t samples = 9;
    std::puts("workload,bytes,median_us");
    for (size_t payload : {256, 16384, 1048576}) {
        const json timings = {{"predicted_ms", 1.25}, {"count", 32}};
        const json data = {{"content", std::string(payload, 'a')}, {"timings", timings}, {"tokens_evaluated", 16}};
        const std::vector<std::string> paths = {"timings/predicted_ms", "timings/count", "tokens_evaluated", "missing"};
        const json expected = {{"timings/predicted_ms", 1.25}, {"timings/count", 32}, {"tokens_evaluated", 16}};
        if (json_get_nested_values(paths, data).dump() != expected.dump()) {
            return 1;
        }
        const size_t repeats = std::max<size_t>(16, 262144 / payload);
        double durations[samples];
        for (double & duration : durations) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += json_get_nested_values(paths, data).size();
            }
            duration = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * expected.size()) {
                return 1;
            }
        }
        std::sort(durations, durations + samples);
        std::printf("projection,%zu,%.3f\n", payload, durations[samples / 2]);
    }
    return 0;
}

//
// server_prompt
//

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                int x = i;
                p.write(std::move(x));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_response
//

static void test_server_response_terminate(testing & t) {
    auto is_unavailable = [](const server_task_result_ptr & res) {
        const auto * err = dynamic_cast<const server_task_result_error *>(res.get());
        return err != nullptr && err->err_type == ERROR_TYPE_UNAVAILABLE;
    };
    auto post_completion = [](server_response_reader & rd) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    };
    auto stop_now = []() { return true; };

    server_queue    queue_tasks;
    server_response queue_results;

    // task loop is not running, so no result will ever be sent
    server_response_reader rd(queue_tasks, queue_results, 1);
    post_completion(rd);
    queue_results.terminate();
    t.assert_true("waiting reader gets an error", is_unavailable(rd.next(stop_now)));

    server_response_reader rd_late(queue_tasks, queue_results, 1);
    post_completion(rd_late);
    t.assert_true("reader added later gets an error", is_unavailable(rd_late.next(stop_now)));
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
    const std::string marker = get_media_marker();
    const std::string binary("a\0b", 3);
    t.assert_equal("binary text and repeated media stay in placeholder order", binary + marker + "|d" + marker + marker + "|" + binary + marker,
            format_rerank_template("{query}|{document}|{query}", binary, "d", 1, 2));
    t.assert_equal("missing placeholder emits no media", std::string("fixed"), format_rerank_template("fixed", binary, "d", 1, 2));
    const std::string prefix(4096, '{');
    t.assert_equal("long literal braces and embedded NUL", prefix + binary + "d", format_rerank_template(prefix + "{query}{document}", binary, "d"));
    const std::string layout = std::string("L\0", 2) + "{query}ignored";
    t.assert_equal("template view preserves literal NUL and stops at its end", std::string("L\0", 2) + binary,
            format_rerank_template(std::string_view(layout).substr(0, 9), binary, "d"));
}

static int bench_rerank_prompt() {
    constexpr size_t samples = 9;
    const std::string instruction(8192, 'a');
    const std::string short_doc(128, 'd');
    const std::string long_doc(16384, 'd');
    const std::string marker = get_media_marker();
    const struct {
        const char * name;
        std::string layout;
        const std::string & doc;
        size_t query_media;
        size_t doc_media;
        std::string expected;
    } workloads[] = {
        {"short", "Q:{query}\nD:{document}", short_doc, 0, 0, "Q:query\nD:" + short_doc},
        {"long_document", "Q:{query}\nD:{document}", long_doc, 0, 0, "Q:query\nD:" + long_doc},
        {"long_template", instruction + "{query}|{document}", short_doc, 0, 0, instruction + "query|" + short_doc},
        {"media", "{query}|{document}|{query}", short_doc, 1, 2, "query" + marker + "|" + short_doc + marker + marker + "|query" + marker},
    };
    std::puts("workload,bytes,median_us");
    for (const auto & work : workloads) {
        const auto render = [&] { return format_rerank_template(work.layout, "query", work.doc, work.query_media, work.doc_media); };
        if (render() != work.expected) {
            return 1;
        }
        const size_t repeats = 1024;
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += render().size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * work.expected.size()) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", work.name, work.expected.size(), timings[samples / 2]);
    }
    return 0;
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body, false);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context::parse_state: "images" and "audio" are aliases of "files"
//

static void test_decision_media_fields(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_CLEF_OMNI;

    // only base64-decoded, the media itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";
    const std::string audio = "data:audio/wav;base64,AQID";

    std::vector<raw_buffer> files;
    ctx.parse_state({{"state", "x"}, {"audio", json::array({audio})}}, files);
    t.assert_equal("audio is read", (size_t) 1, files.size());
    t.assert_true("audio content", files[0] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"files", json::array({image})}, {"images", json::array({image})}, {"audio", json::array({audio})}}, files);
    t.assert_equal("all fields are read", (size_t) 3, files.size());
    t.assert_true("audio after files and images", files[2] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"audio", nullptr}}, files);
    t.assert_true("null audio", files.empty());

    std::string error;
    try {
        ctx.parse_state({{"state", "x"}, {"audio", audio}}, files);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("audio must be an array: " + error, error.find("\"audio\" must be an array") != std::string::npos);
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

//
// server_decision_context: the joint head reads media grouped by kind (images, then audio, then video)
//

static std::vector<uint8_t> make_wav_16khz(size_t n_samples) {
    std::vector<uint8_t> b(44 + 2 * n_samples, 0);
    const auto put32 = [&](size_t o, uint32_t v) { b[o] = v; b[o + 1] = v >> 8; b[o + 2] = v >> 16; b[o + 3] = v >> 24; };
    const auto put16 = [&](size_t o, uint16_t v) { b[o] = v; b[o + 1] = v >> 8; };
    memcpy(b.data(),      "RIFF", 4);
    put32(4,  36 + (uint32_t) (2 * n_samples));
    memcpy(b.data() +  8, "WAVEfmt ", 8);
    put32(16, 16);             // fmt chunk size
    put16(20, 1);              // PCM
    put16(22, 1);              // channels
    put32(24, 16000);          // sample rate
    put32(28, 16000 * 2);      // byte rate
    put16(32, 2);              // block align
    put16(34, 16);             // bits per sample
    memcpy(b.data() + 36, "data", 4);
    put32(40, (uint32_t) (2 * n_samples));
    return b;
}

static void test_decision_media_order(testing & t) {
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();

    const std::vector<uint8_t> png = { // a 1x1 grayscale PNG
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a, 0x7e, 0x9b,
        0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x01, 0x48, 0xaf, 0xa4, 0x71, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
        0x42, 0x60, 0x82,
    };
    const raw_buffer image   = png;
    const raw_buffer audio_a = make_wav_16khz(16);
    const raw_buffer audio_b = make_wav_16khz(32);

    // the detector recognizes the buffers, so the test exercises the real grouping
    mtmd_helper_media_meta meta;
    t.assert_true("image detected", mtmd_helper_get_media_meta(image.data(),   image.size(),   opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE);
    t.assert_true("audio detected", mtmd_helper_get_media_meta(audio_a.data(), audio_a.size(), opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO);

    // images come first even when the request lists audio first
    const std::vector<raw_buffer> grouped = decision_order_media({audio_a, image}, opt);
    t.assert_equal("count", (size_t) 2, grouped.size());
    t.assert_true("image first", grouped[0] == image);
    t.assert_true("audio last",  grouped[1] == audio_a);

    // the order within a kind is kept
    const std::vector<raw_buffer> stable = decision_order_media({audio_b, image, audio_a}, opt);
    t.assert_equal("stable count", (size_t) 3, stable.size());
    t.assert_true("stable image first", stable[0] == image);
    t.assert_true("stable audio order", stable[1] == audio_b && stable[2] == audio_a);

    // a decoder that reads any buffer as a video, the built-in one needs ffmpeg
    static int decoder_state = 0;
    mtmd_helper_video_decoder decoder = {};
    decoder.open = [](void *, const char *, const unsigned char *, size_t, mtmd_helper_video_stream_info * info) -> void * {
        *info = {16, 16, 2.0f, 4, 2.0f, 0, 0};
        return &decoder_state;
    };
    decoder.read_frame = [](void *, unsigned char *, uint32_t, uint32_t) { return false; };
    decoder.close      = [](void *) {};

    mtmd_helper_init_opt opt_video = opt;
    opt_video.video_params.decoder = &decoder;

    const raw_buffer video = {'v', 'i', 'd', 'e', 'o'};
    t.assert_true("video detected", mtmd_helper_get_media_meta(video.data(), video.size(), opt_video, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_VIDEO);

    const std::vector<raw_buffer> with_video = decision_order_media({video, audio_a, image}, opt_video);
    t.assert_true("video last", with_video.size() == 3 && with_video[0] == image && with_video[1] == audio_a && with_video[2] == video);

    // cloudflare-clef-omni
    std::string error;
    try {
        decision_order_media({image, video}, opt_video, false);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("video rejected: " + error, error.find("video input is not supported") != std::string::npos);
    t.assert_equal("no video, nothing rejected", (size_t) 2, decision_order_media({audio_a, image}, opt_video, false).size());
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static common_peg_arena make_test_tool_parser() {
    return build_chat_peg_parser([](common_chat_peg_builder & p) {
        return p.content(p.until("<tool>")) +
            p.tool(p.tool_open(p.literal("<tool>")) + p.tool_id(p.until("|")) + p.literal("|") +
                p.tool_name(p.until("|")) + p.literal("|") + p.tool_args(p.until("</tool>")) +
                p.tool_close(p.literal("</tool>"))) + p.end();
    });
}

static void test_chat_utf8_tool_fields(testing & t) {
    common_chat_parser_params params;
    params.parser = make_test_tool_parser();
    const std::string clean = "<tool>id|lookup|{\"value\":\"ok\"}</tool>";
    const std::string literal = "<tool>id|lookup|{\"value\":\"\xEF\xBF\xBD\"}</tool>";
    const std::string bad_byte(1, char(0xFF));
    const std::string corrupt = "<tool>id|lookup|{\"value\":\"" + bad_byte + "\"}</tool>";

    for (bool partial : {false, true}) {
        const auto valid = common_chat_parse(common_chat_input("text" + literal), partial, params);
        t.assert_true("literal replacement character in valid tool field", valid.tool_calls.size() == 1 &&
                valid.tool_calls[0].arguments.find("\xEF\xBF\xBD") != std::string::npos);
        const auto recovered = common_chat_parse(common_chat_input("text" + bad_byte + clean), partial, params);
        t.assert_true("malformed content with a clean tool is recovered", recovered.content == "text\xEF\xBF\xBD" &&
                recovered.tool_calls.size() == 1 && recovered.tool_calls[0].arguments == "{\"value\":\"ok\"}");

        const auto rejects = [&](const std::string & text) {
            try {
                common_chat_parse(common_chat_input(text), partial, params);
                return false;
            } catch (const std::runtime_error &) {
                return true;
            }
        };
        t.assert_true("malformed tool field rejected", rejects("text" + corrupt));
        t.assert_true("replacement in a tool with malformed input rejected", rejects("text" + bad_byte + literal));
    }
}

static void test_chat_result_deltas(testing & t) {
    task_result_state state;
    for (const std::string & chunk : {std::string("hello"), std::string(" \xE2\x82\xAC"), std::string()}) {
        server_task_result_cmpl_partial partial;
        partial.content = common_chat_input(chunk);
        partial.update(state);
        const auto & diffs = partial.oaicompat_msg_diffs;
        t.assert_true("partial result emits only the new content", chunk.empty() ? diffs.empty() :
                diffs.size() == 1 && diffs[0].content_delta == chunk && diffs[0].reasoning_content_delta.empty() &&
                diffs[0].tool_call_index == std::string::npos);
    }

    server_task_result_cmpl_final final;
    final.content = common_chat_input("!");
    final.update(state);
    t.assert_true("final result owns the accumulated message", final.oaicompat_msg.content == "hello \xE2\x82\xAC!");
    t.assert_true("final result emits only the last chunk", final.oaicompat_msg_diffs.size() == 1 &&
            final.oaicompat_msg_diffs[0].content_delta == "!");
    state.chat_msg.content.clear();
    t.assert_true("final message survives state changes", final.oaicompat_msg.content == "hello \xE2\x82\xAC!");
}

static server_stop_match reference_stop(const std::string & text, const std::vector<std::string> & words, size_t last_token_size, bool full) {
    server_stop_match match;
    for (const auto & word : words) {
        if (word.empty()) {
            continue;
        }
        const size_t window = word.size() + last_token_size;
        const size_t from = text.size() > window ? text.size() - window : 0;
        const size_t pos = full ? text.find(word, from) : string_find_partial_stop(text, word);
        if (pos < match.pos) {
            match = {pos, &word};
        }
    }
    return match;
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }

    t.test("ordering and window bounds", [](testing & t) {
        const std::vector<std::string> stops = {"END", "E", "BEG", ""};
        const auto first = server_find_stop("BEG END", stops, 7, true);
        t.assert_true("earliest match wins", first.pos == 0 && first.word == &stops[2]);
        const auto tied = server_find_stop("END", stops, 3, true);
        t.assert_true("declaration order breaks ties", tied.pos == 0 && tied.word == &stops[0]);
        t.assert_true("a stop in sent history is outside the window", !server_find_stop("END trailing", stops, 1, true).word);
        const std::vector<std::string> utf8 = {"\xE2\x82\xAC!"};
        const auto partial = server_find_stop("x\xE2\x82\xAC", utf8, 1, false);
        t.assert_true("partial UTF-8 stop is withheld", partial.pos == 1 && partial.word == &utf8[0]);
        const auto full = server_find_stop("x\xE2\x82\xAC!", utf8, 1, true);
        t.assert_true("full UTF-8 stop is found", full.pos == 1 && full.word == &utf8[0]);
    });

    t.test("exhaustive short stop windows", [](testing & t) {
        const char alphabet[] = {'a', 'b', '\0'};
        const std::vector<std::string> stops = {"", "ab", "ba", std::string("a\0", 2), "aba", "bba"};
        size_t count = 1;
        for (size_t size = 0; size <= 7; ++size, count *= 3) {
            for (size_t key = 0; key < count; ++key) {
                std::string text(size, '\0');
                size_t digits = key;
                for (char & byte : text) {
                    byte = alphabet[digits % 3];
                    digits /= 3;
                }
                for (size_t last = 0; last <= size + 2; ++last) {
                    for (bool full : {false, true}) {
                        const auto expected = reference_stop(text, stops, last, full);
                        const auto actual = server_find_stop(text, stops, last, full);
                        if (actual.pos != expected.pos || actual.word != expected.word) {
                            t.assert_true("stop mismatch at size=" + std::to_string(size) + " key=" + std::to_string(key) +
                                    " last=" + std::to_string(last) + " full=" + std::to_string(full), false);
                            return;
                        }
                    }
                }
            }
        }
        t.assert_true("all windows match", true);
    });
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static std::string reference_pcm_f32_to_s16(const std::vector<float> & samples) {
    std::string bytes(samples.size() * sizeof(int16_t), '\0');
    for (size_t i = 0; i < samples.size(); ++i) {
        const int16_t pcm = (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, samples[i])) * 32767.0f);
        memcpy(bytes.data() + i * sizeof(pcm), &pcm, sizeof(pcm));
    }
    return bytes;
}

static void test_anthropic_text_content(testing & t) {
    auto convert = [](const char * role, const json & content) {
        return server_chat_convert_anthropic_to_oai({
            {"messages", json::array({{{"role", role}, {"content", content}}})}
        }).at("messages");
    };
    const json cache_control = {{"type", "ephemeral"}, {"ttl", "1h"}};

    t.test("single_text", [&](testing & t) {
        for (const char * role : {"system", "user", "assistant"}) {
            for (const char * text : {"# Environment\nKeep this prefix unchanged.", ""}) {
                json block = {{"type", "text"}, {"text", text}};
                const json expected = convert(role, text);
                t.assert_equal("plain block", expected.dump(), convert(role, json::array({block})).dump());
                block["cache_control"] = cache_control;
                t.assert_equal("cached block", expected.dump(), convert(role, json::array({block})).dump());
            }
        }
    });

    t.test("system_parameter", [&](testing & t) {
        json body = {{"system", "Environment"}, {"messages", json::array({{{"role", "user"}, {"content", "Hello"}}})}};
        const json expected = server_chat_convert_anthropic_to_oai(body);
        body["system"] = json::array({{{"type", "text"}, {"text", "Environment"}, {"cache_control", cache_control}}});
        t.assert_equal("system block", expected.dump(), server_chat_convert_anthropic_to_oai(body).dump());
    });

    t.test("multipart_text", [&](testing & t) {
        const json expected = json::array({
            {{"type", "text"}, {"text", "First"}},
            {{"type", "text"}, {"text", "Second"}}
        });
        json content = expected;
        content[0]["cache_control"] = cache_control;
        content[1]["cache_control"] = cache_control;
        const json messages = convert("user", content);
        t.assert_equal("parts preserved without metadata", expected.dump(), messages.at(0).at("content").dump());
    });

    t.test("image", [&](testing & t) {
        const json image = {{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://example.com/image.png"}}}};
        const json expected_image = {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/image.png"}}}};
        const json text = {{"type", "text"}, {"text", "Describe this"}};
        json cached_text = text;
        cached_text["cache_control"] = cache_control;
        const json messages = convert("user", json::array({cached_text, image}));
        t.assert_equal("text and image preserved", json::array({text, expected_image}).dump(), messages.at(0).at("content").dump());
        const json image_only = convert("user", json::array({image}));
        t.assert_equal("single image stays an array", json::array({expected_image}).dump(), image_only.at(0).at("content").dump());
    });

    t.test("thinking_and_tool_use", [&](testing & t) {
        const json messages = convert("assistant", json::array({
            {{"type", "thinking"}, {"thinking", "Check the weather"}},
            {{"type", "text"}, {"text", "Looking it up"}, {"cache_control", cache_control}},
            {{"type", "tool_use"}, {"id", "call_1"}, {"name", "weather"}, {"input", {{"city", "Chicago"}}}}
        }));
        const json expected = json::array({{
            {"role", "assistant"},
            {"content", "Looking it up"},
            {"reasoning_content", "Check the weather"},
            {"tool_calls", json::array({{
                {"id", "call_1"}, {"type", "function"},
                {"function", {{"name", "weather"}, {"arguments", "{\"city\":\"Chicago\"}"}}}
            }})}
        }});
        t.assert_equal("one assistant message", expected.size(), messages.size());
        for (const char * field : {"role", "content", "reasoning_content", "tool_calls"}) {
            t.assert_equal(field, expected.at(0).at(field).dump(), messages.at(0).at(field).dump());
        }
    });
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());

    std::vector<float> boundary_samples = {
        -0.0f, std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    for (int i = -32767; i < 32767; ++i) {
        const float center = (i + 0.5f) / 32767.0f;
        boundary_samples.push_back(std::nextafter(center, -1.0f));
        boundary_samples.push_back(center);
        boundary_samples.push_back(std::nextafter(center, 1.0f));
    }
    t.assert_true("all PCM rounding thresholds match lround",
            pcm_f32_to_s16(boundary_samples.data(), boundary_samples.size()) == reference_pcm_f32_to_s16(boundary_samples));
    for (size_t n : {1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33}) {
        const std::vector<float> tail(boundary_samples.end() - n, boundary_samples.end());
        t.assert_true("short PCM buffers match lround", pcm_f32_to_s16(tail.data(), n) == reference_pcm_f32_to_s16(tail));
    }
}

static int bench_pcm_output() {
    constexpr size_t samples = 9;
    std::puts("workload,samples,median_us");
    for (size_t n : {240, 480, 24000}) {
        std::vector<float> audio(n);
        for (size_t i = 0; i < n; ++i) {
            audio[i] = (std::sin(float(i) * 0.1152f) + 0.25f * std::sin(float(i) * 0.2304f)) * 0.85f;
        }
        const auto expected = reference_pcm_f32_to_s16(audio);
        if (pcm_f32_to_s16(audio.data(), n) != expected) {
            return 1;
        }
        const size_t repeats = std::max<size_t>(16, 48000 / n);
        for (bool encode : {false, true}) {
            const size_t output_size = encode ? base64::encode(expected).size() : expected.size();
            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const auto start = std::chrono::steady_clock::now();
                for (size_t i = 0; i < repeats; ++i) {
                    const auto pcm = pcm_f32_to_s16(audio.data(), n);
                    observed += encode ? base64::encode(pcm).size() : pcm.size();
                }
                timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
                if (observed != repeats * output_size) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%zu,%.3f\n", encode ? "pcm_base64" : "pcm", n, timings[samples / 2]);
        }
    }
    return 0;
}

static void test_media_base64(testing & t) {
    const auto expect = [&](const std::string & input, const raw_buffer & bytes) {
        std::vector<raw_buffer> files = {{0x42}};
        handle_media(files, input, "", false);
        t.assert_true("decoded bytes appended to existing files", files == std::vector<raw_buffer>({{0x42}, bytes}));
    };
    expect("Zg==", {'f'});
    expect("Zm8", {'f', 'o'});
    expect("Zm9v", {'f', 'o', 'o'});
    expect("+///", {0xFB, 0xFF, 0xFF});
    expect("Zm9!AAAA", {'f', 'o'});
    expect("Zm9vZ!AAAA", {'f', 'o', 'o'});
    expect("Zm9v=AAAA", {'f', 'o', 'o'});
    expect("Zm8-AAAA", {'f', 'o'});
    expect("Zm8\nAAAA", {'f', 'o'});
    expect(std::string("Zm8\0AAAA", 8), {'f', 'o'});
    expect("data:image/png;base64,", {});
    expect("data:video/mp4;base64,Zg==", {'f'});
    expect("data:audio/wav;base64,Zm8=", {'f', 'o'});

    for (size_t size : {256, 257, 258}) {
        raw_buffer bytes(size);
        for (size_t i = 0; i < size; ++i) {
            bytes[i] = uint8_t(i);
        }
        const auto encoded = base64::encode(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        expect(encoded, bytes);
        expect("data:image/png;base64," + encoded, bytes);
    }

    for (const char * invalid : {"data:image/png;base64", "data:image/png;base64,Zg==,",
                                "data:text/plain;base64,Zg==", "data:image/png,Zg=="}) {
        std::vector<raw_buffer> files;
        bool rejected = false;
        try {
            handle_media(files, invalid, "", false);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        t.assert_true("malformed data URI rejected", rejected && files.empty());
    }
    for (const char * invalid : {"", "=Zg", "Z!"}) {
        std::vector<raw_buffer> files;
        bool rejected = false;
        try {
            handle_media(files, invalid, "", false);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        t.assert_true("raw input with no decodable bytes rejected", rejected && files.empty());
    }
}

static int bench_media_base64() {
    constexpr size_t samples = 9;
    std::puts("workload,bytes,median_us");
    for (size_t size : {960, 65536, 1048576}) {
        raw_buffer bytes(size);
        uint32_t value = 0xDA95EAA5;
        for (auto & byte : bytes) {
            value = value * 1664525u + 1013904223u;
            byte = uint8_t(value >> 24);
        }
        const auto encoded = base64::encode(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        const size_t repeats = std::max<size_t>(2, 262144 / size);
        for (bool uri : {false, true}) {
            const std::string input = uri ? "data:image/png;base64," + encoded : encoded;
            std::vector<raw_buffer> check;
            handle_media(check, input, "", false);
            if (check.size() != 1 || check.front() != bytes) {
                return 1;
            }
            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const auto start = std::chrono::steady_clock::now();
                for (size_t i = 0; i < repeats; ++i) {
                    std::vector<raw_buffer> files;
                    handle_media(files, input, "", false);
                    observed += files.front().size();
                }
                timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
                if (observed != repeats * size) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%zu,%.3f\n", uri ? "data_uri" : "raw", size, timings[samples / 2]);
        }
    }
    return 0;
}

static std::string reference_base64_encode(const std::string & input, base64::alphabet alphabet) {
    std::string out;
    base64::encode(input.begin(), input.end(), std::back_inserter(out), alphabet);
    return out;
}

static void test_base64_output(testing & t) {
    for (const auto & fixture : {std::make_pair("", ""), std::make_pair("f", "Zg=="),
                                 std::make_pair("fo", "Zm8="), std::make_pair("foo", "Zm9v"),
                                 std::make_pair("foob", "Zm9vYg=="), std::make_pair("fooba", "Zm9vYmE="),
                                 std::make_pair("foobar", "Zm9vYmFy")}) {
        t.assert_true("RFC Base64 vector", base64::encode(std::string(fixture.first)) == fixture.second);
        t.assert_true("RFC Base64 pointer vector", base64::encode(fixture.first, strlen(fixture.first)) == fixture.second);
    }
    t.assert_true("URL-safe alphabet", base64::encode("\xFB\xFF", 2, base64::alphabet::url_filename_safe) == "-_8=");

    std::string binary;
    for (size_t i = 0; i < 260; ++i) {
        binary.push_back(char(uint8_t(i)));
        for (auto alphabet : {base64::alphabet::standard, base64::alphabet::url_filename_safe, base64::alphabet::auto_}) {
            const auto expected = reference_base64_encode(binary, alphabet);
            const auto encoded = base64::encode(binary.data(), binary.size(), alphabet);
            t.assert_true("binary encoders match iterator output", encoded == expected && base64::encode(binary, alphabet) == expected);
            t.assert_true("binary round trip", base64::decode(encoded, alphabet) == binary);
        }
    }
}

static json assemble_test_embeddings(const json & request, const std::vector<server_task_result_ptr> & results, bool use_base64) {
    return format_embeddings_response_oaicompat(request, "fixture", results, use_base64);
}

static server_task_result_ptr make_embedding_result(std::vector<float> values, size_t index, int32_t tokens) {
    auto result = std::make_unique<server_task_result_embd>();
    result->res_type = TASK_RESPONSE_TYPE_OAI_EMBD;
    result->embedding.push_back(std::move(values));
    result->index = index;
    result->n_tokens = tokens;
    return result;
}

static bool matches_embedding(const json & row, const std::vector<float> & expected, bool use_base64) {
    if (use_base64) {
        const auto bytes = base64::decode(row.at("embedding").get<std::string>());
        const size_t size = expected.size() * sizeof(float);
        return row.at("encoding_format") == "base64" && bytes.size() == size &&
               (size == 0 || memcmp(bytes.data(), expected.data(), size) == 0);
    }
    return !row.contains("encoding_format") && row.at("embedding").get<std::vector<float>>() == expected;
}

static void test_embedding_response(testing & t) {
    const std::vector<std::vector<float>> values = {{-0.0f, -1.0f, 0.25f}, {}, {1024.0f, -42.0f}};
    std::vector<server_task_result_ptr> results;
    for (size_t i = 0; i < values.size(); ++i) {
        results.push_back(make_embedding_result(values[i], i, 7 + i));
    }
    for (bool use_base64 : {false, true}) {
        const auto response = assemble_test_embeddings(json{{"model", "requested"}}, results, use_base64);
        const auto & data = response.at("data");
        const auto & usage = response.at("usage");
        t.assert_true("embedding response envelope", response.at("model") == "requested" && response.at("object") == "list" &&
                usage.at("prompt_tokens") == 24 && usage.at("total_tokens") == 24 && data.size() == values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            const auto & row = data.at(i);
            t.assert_true("embedding row preserves index and values", row.at("index") == i && row.at("object") == "embedding" &&
                    matches_embedding(row, values[i], use_base64));
        }
        const auto empty = assemble_test_embeddings(json::object(), {}, use_base64);
        t.assert_true("empty embedding batch uses defaults", empty.at("model") == "fixture" && empty.at("data").is_array() &&
                empty.at("data").empty() && empty.at("usage").at("total_tokens") == 0);
    }
}

static int bench_embedding_response() {
    constexpr size_t samples = 9;
    std::puts("workload,dimensions,median_us");
    for (const auto & shape : {std::make_pair(size_t(1), size_t(768)), {16, 768}, {64, 3072}}) {
        const auto [count, dims] = shape;
        std::vector<server_task_result_ptr> results;
        for (size_t row = 0; row < count; ++row) {
            std::vector<float> values(dims);
            for (size_t i = 0; i < dims; ++i) {
                values[i] = float(int(i % 127) - 63 + int(row)) / 128.0f;
            }
            results.push_back(make_embedding_result(std::move(values), row, 4 + row));
        }
        const json request = json::object();
        const size_t repeats = std::max<size_t>(2, 24576 / (count * dims));
        for (bool use_base64 : {false, true}) {
            const auto response = assemble_test_embeddings(request, results, use_base64);
            if (response.at("data").size() != count) {
                return 1;
            }
            for (size_t row = 0; row < count; ++row) {
                const auto & values = static_cast<const server_task_result_embd &>(*results[row]).embedding.front();
                if (!matches_embedding(response.at("data").at(row), values, use_base64)) {
                    return 1;
                }
            }
            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const auto start = std::chrono::steady_clock::now();
                for (size_t i = 0; i < repeats; ++i) {
                    observed += assemble_test_embeddings(request, results, use_base64).at("data").size();
                }
                timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
                if (observed != repeats * count) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s_%zu,%zu,%.3f\n", use_base64 ? "base64" : "float", count, dims, timings[samples / 2]);
        }
    }
    return 0;
}

template <typename T>
static json reference_json_array(const std::vector<T> & values) {
    json out = json::array();
    for (const auto & value : values) {
        out.push_back(value);
    }
    return out;
}

template <typename T>
static void check_json_array(testing & t, const std::vector<T> & values) {
    const json expected = reference_json_array(values);
    const json array(values);
    json object;
    object["array"] = values;
    t.assert_true("vector matches scalar array construction", array.is_array() && array.dump() == expected.dump());
    t.assert_true("vector assignment preserves array", object.at("array").dump() == expected.dump());
}

static void test_json_arrays(testing & t) {
    check_json_array(t, std::vector<int>{std::numeric_limits<int>::min(), 0, std::numeric_limits<int>::max()});
    check_json_array(t, std::vector<unsigned char>{0, 128, 255});
    check_json_array(t, std::vector<unsigned int>{0, std::numeric_limits<unsigned int>::max()});
    check_json_array(t, std::vector<long>{std::numeric_limits<long>::min(), std::numeric_limits<long>::max()});
    check_json_array(t, std::vector<unsigned long>{0, std::numeric_limits<unsigned long>::max()});
    check_json_array(t, std::vector<long long>{std::numeric_limits<long long>::min(), std::numeric_limits<long long>::max()});
    check_json_array(t, std::vector<unsigned long long>{0, std::numeric_limits<unsigned long long>::max()});
    check_json_array(t, std::vector<double>{-0.0, 0.125, std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max()});
    check_json_array(t, std::vector<std::string>{"", std::string("a\0b", 3), "\xE2\x82\xAC\n"});
    check_json_array(t, std::vector<json>{json{{"z", 1}, {"a", 2}}, json::array({1, true}), nullptr});
    check_json_array(t, std::vector<json>{});
    check_json_array(t, std::vector<float>{});

    const std::vector<float> special = {-0.0f, std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    check_json_array(t, special);
    const json numbers(special);
    t.assert_true("float array retains special values before serialization", std::signbit(numbers.at(0).get<float>()) &&
            numbers.at(1).get<float>() == special[1] && numbers.at(2).get<float>() == special[2] &&
            numbers.at(3).get<float>() == special[3] && std::isnan(numbers.at(4).get<float>()));

    const std::vector<std::vector<float>> nested = {{-0.0f, 1.25f}, {}, {-2.0f}};
    const json array(nested);
    t.assert_true("nested float arrays preserve row order and empties", array.dump() == "[[-0.0,1.25],[],[-2.0]]");
}

template <typename T>
static bool bench_json_array(const char * name, const std::vector<T> & values, const json & expected, size_t repeats = 16) {
    constexpr size_t samples = 9;
    if (json(values).dump() != expected.dump()) {
        return false;
    }
    double timings[samples];
    for (double & timing : timings) {
        size_t observed = 0;
        const auto start = std::clock();
        for (size_t i = 0; i < repeats; ++i) {
            observed += json(values).size();
        }
        timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
        if (observed != repeats * values.size()) {
            return false;
        }
    }
    std::sort(timings, timings + samples);
    std::printf("%s,%zu,%.3f\n", name, values.size(), timings[samples / 2]);
    return true;
}

static int bench_json_arrays() {
    std::puts("workload,elements,median_us");
    for (size_t size : {768, 3072}) {
        std::vector<float> values(size);
        for (size_t i = 0; i < size; ++i) {
            values[i] = float(int(i % 127) - 63) / 128.0f;
        }
        if (!bench_json_array("embedding", values, reference_json_array(values))) {
            return 1;
        }
    }
    std::vector<int> tokens(16384);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = int(i * 31 % 32768);
    }
    std::vector<std::string> strings;
    std::vector<json> pieces;
    for (size_t i = 0; i < 1024; ++i) {
        strings.push_back("piece_" + std::to_string(i));
        pieces.push_back(json{{"id", tokens[i]}, {"piece", strings.back()}});
    }
    std::vector<std::vector<float>> nested(64, std::vector<float>(768, 0.125f));
    json expected_nested = json::array();
    for (const auto & row : nested) {
        expected_nested.push_back(reference_json_array(row));
    }
    return !(bench_json_array("token_ids", tokens, reference_json_array(tokens)) &&
             bench_json_array("strings", strings, reference_json_array(strings)) &&
             bench_json_array("token_objects", pieces, reference_json_array(pieces)) &&
             bench_json_array("embedding_batch", nested, expected_nested, 4));
}

static bool matches_token_piece(const json & entry, llama_token token, const std::string & piece, bool valid) {
    if (entry.at("id") != token) {
        return false;
    }
    const auto & value = entry.at("piece");
    if (valid) {
        return value.is_string() && value.get<std::string>() == piece;
    }
    if (!value.is_array() || value.size() != piece.size()) {
        return false;
    }
    for (size_t i = 0; i < piece.size(); ++i) {
        if (value.at(i).get<int>() != uint8_t(piece[i])) {
            return false;
        }
    }
    return true;
}

static void test_token_piece_response(testing & t) {
    const std::vector<std::pair<std::string, bool>> fixtures = {
        {"", true}, {" word", true}, {std::string("a\0b", 3), true}, {"\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80", true},
        {"\xE2\x82", false}, {"\xAC", false}, {std::string("\0\xFF", 2), false}, {"\xC3\x41", false},
        {"\xC2\x80\xE0\xA0\x80\xED\x9F\xBF\xEE\x80\x80\xF0\x90\x80\x80\xF4\x8F\xBF\xBF", true},
        {"\xC0\x80", false}, {"\xE0\x9F\xBF", false}, {"\xED\xA0\x80", false},
        {"\xF0\x8F\xBF\xBF", false}, {"\xF4\x90\x80\x80", false}, {"\xF5\x80\x80\x80", false},
    };
    json tokens = json::array();
    for (size_t i = 0; i < fixtures.size(); ++i) {
        append_token_piece(tokens, static_cast<llama_token>(100 - i), fixtures[i].first);
    }
    const auto response = json::parse(safe_json_to_str(json{{"tokens", std::move(tokens)}}));
    const auto & entries = response.at("tokens");
    t.assert_true("response retains every token", entries.size() == fixtures.size());
    for (size_t i = 0; i < fixtures.size(); ++i) {
        t.assert_true("serialized token preserves ID and exact bytes", matches_token_piece(entries.at(i),
                static_cast<llama_token>(100 - i), fixtures[i].first, fixtures[i].second));
    }
}

static int bench_token_pieces() {
    constexpr size_t samples = 9;
    struct fixture {
        const char * name;
        std::string piece;
        bool valid;
    };
    const fixture fixtures[] = {
        {"ascii", " token", true}, {"utf8", "\xE2\x82\xAC\xE6\x97\xA5", true}, {"raw_bytes", "\xE2\x82", false},
    };
    std::puts("workload,elements,median_us");
    for (size_t count : {256, 16384}) {
        for (const auto & f : fixtures) {
            const auto assemble = [&] {
                json tokens = json::array();
                for (size_t i = 0; i < count; ++i) {
                    append_token_piece(tokens, static_cast<llama_token>(i), f.piece);
                }
                return tokens;
            };
            const auto check = assemble();
            for (size_t i = 0; i < count; ++i) {
                if (!matches_token_piece(check.at(i), static_cast<llama_token>(i), f.piece, f.valid)) {
                    return 1;
                }
            }
            const size_t repeats = std::max<size_t>(2, 4096 / count);
            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const auto start = std::clock();
                for (size_t i = 0; i < repeats; ++i) {
                    observed += assemble().size();
                }
                timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
                if (observed != repeats * count) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%zu,%.3f\n", f.name, count, timings[samples / 2]);
        }
    }
    return 0;
}

static int bench_base64_output() {
    constexpr size_t samples = 9;
    std::puts("workload,bytes,median_us");
    for (size_t size : {480, 3072, 12288, 1048576}) {
        std::string bytes(size, '\0');
        uint32_t value = 0xDA95EAA5;
        for (auto & byte : bytes) {
            value = value * 1664525u + 1013904223u;
            byte = char(value >> 24);
        }
        const auto expected = reference_base64_encode(bytes, base64::alphabet::standard);
        if (base64::encode(bytes) != expected || base64::encode(bytes.data(), bytes.size()) != expected) {
            return 1;
        }
        const size_t repeats = std::max<size_t>(2, 262144 / size);
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::chrono::steady_clock::now();
            for (size_t i = 0; i < repeats; ++i) {
                observed += base64::encode(bytes.data(), bytes.size()).size();
            }
            timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
            if (observed != repeats * expected.size()) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("encode,%zu,%.3f\n", size, timings[samples / 2]);
    }
    return 0;
}

static void test_rerank_response(testing & t) {
    json ranks = json::array();
    std::vector<std::string> texts;
    std::vector<size_t> order;
    const auto score = [](size_t i) { return double(i % 5) / 4.0 - 0.5; };
    for (size_t i = 0; i < 39; ++i) {
        ranks.push_back({{"index", i}, {"score", score(i)}, {"tokens_evaluated", i + 1}});
        texts.push_back(std::string("x\0", 2) + std::to_string(i));
        order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return score(a) > score(b); });

    for (bool tei : {false, true}) {
        for (bool return_text : {false, true}) {
            for (int limit : {0, 8, 60}) {
                auto documents = texts;
                const auto response = format_response_rerank(json{{"model", "requested"}, {"return_text", return_text}},
                        "default", ranks, tei, documents, limit);
                const auto & results = tei ? response : response.at("results");
                t.assert_true("top_n clamps to available ranks", results.is_array() &&
                        results.size() == std::min(size_t(limit), order.size()));
                if (!tei) {
                    t.assert_true("usage includes discarded documents", response.at("model") == "requested" &&
                            response.at("object") == "list" && response.at("usage").at("prompt_tokens") == 780 &&
                            response.at("usage").at("total_tokens") == 780);
                }
                const char * field = tei ? "score" : "relevance_score";
                for (size_t i = 0; i < results.size(); ++i) {
                    const auto & row = results.at(i);
                    t.assert_true("score and tie order preserved", row.at("index") == order[i] && row.at(field).get<double>() == score(order[i]));
                    t.assert_true("only requested TEI text is returned", tei && return_text ?
                            row.at("text").get<std::string>() == texts[order[i]] : !row.contains("text"));
                }
            }
        }
    }
    const auto empty = format_response_rerank(json::object(), "default", json::array(), false, texts, 20);
    t.assert_true("empty response uses model default", empty.at("model") == "default" && empty.at("results").is_array() &&
            empty.at("results").empty() && empty.at("usage").at("total_tokens") == 0);
}

static int bench_rerank_response() {
    constexpr size_t samples = 9;
    std::puts("workload,documents,median_us");
    for (const auto & limits : {std::make_pair(32, 8), {2048, 20}, {2048, 2048}}) {
        const auto [count, limit] = limits;
        json ranks = json::array();
        std::vector<std::string> texts;
        for (int i = 0; i < count; ++i) {
            ranks.push_back({{"index", i}, {"score", (i * 31 % count) / double(count)}, {"tokens_evaluated", 16}});
            texts.push_back(std::to_string(i) + std::string(256, 'a'));
        }
        for (bool tei : {false, true}) {
            const json request = {{"return_text", tei}};
            auto documents = texts;
            const auto check = format_response_rerank(request, "fixture", ranks, tei, documents, limit);
            const auto & rows = tei ? check : check.at("results");
            if (rows.size() != size_t(limit) || (!tei && check.at("usage").at("total_tokens") != count * 16)) {
                return 1;
            }
            for (int i = 0; i < limit; ++i) {
                const auto & row = rows.at(i);
                const int index = row.at("index").get<int>();
                if (index < 0 || index >= count || index * 31 % count != count - 1 - i ||
                        row.at(tei ? "score" : "relevance_score").get<double>() != (count - 1 - i) / double(count) ||
                        (tei && row.at("text").get<std::string>() != texts[index])) {
                    return 1;
                }
            }
            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const size_t repeats = count <= 32 ? 24 : 2;
                double elapsed = 0;
                for (size_t i = 0; i < repeats; ++i) {
                    documents = texts;
                    const auto start = std::clock();
                    const auto result = format_response_rerank(request, "fixture", ranks, tei, documents, limit);
                    elapsed += std::clock() - start;
                    observed += (tei ? result : result.at("results")).size();
                }
                timing = elapsed * 1e6 / CLOCKS_PER_SEC / repeats;
                if (observed != repeats * size_t(limit)) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s_top%d,%d,%.3f\n", tei ? "tei_text" : "cohere", limit, count, timings[samples / 2]);
        }
    }
    return 0;
}

static void test_numeric_tokenize(testing & t) {
    const llama_tokens expected = {0, 42, -1, std::numeric_limits<llama_token>::max()};
    for (bool add_special : {false, true}) {
        t.assert_true("explicit token IDs stay in order", tokenize_mixed(nullptr, json(expected), add_special, true) == expected);
        t.assert_true("empty token arrays stay empty", tokenize_mixed(nullptr, json::array(), add_special, true).empty());
    }
    const auto fallback = json::array({0, 7.75, -3.5});
    t.assert_true("noninteger numeric values retain scalar conversion", tokenize_mixed(nullptr, fallback, false, true) == llama_tokens({0, 7, -3}));
    for (const auto & invalid : {json::array({0, nullptr}), json::array({0, json::object()})}) {
        bool rejected = false;
        try {
            tokenize_mixed(nullptr, invalid, false, true);
        } catch (const common_json_error &) {
            rejected = true;
        }
        t.assert_true("malformed token array rejected", rejected);
    }
}

static int bench_mixed_tokenize(const char * model_path) {
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(model_path, params), llama_model_free);
    if (!model) {
        return 1;
    }
    const auto * vocab = llama_model_get_vocab(model.get());
    const std::string text = " phrase \xE2\x82\xAC <s>";
    const auto ordinary = common_tokenize(vocab, text, false, true);
    const auto with_special = common_tokenize(vocab, text, true, true);

    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (const char * name : {"ids", "mixed_text_first", "mixed_ids_first"}) {
        const std::string_view workload(name);
        const bool mixed = workload != "ids";
        const bool text_first = workload == "mixed_text_first";
        for (size_t size : {256, 8192}) {
            json prompt = json::array();
            llama_tokens expected;
            for (size_t i = 0; i < size; ++i) {
                if (mixed && i % 16 == (text_first ? 0 : 15)) {
                    prompt.push_back(text);
                    const auto & tokens = i == 0 ? with_special : ordinary;
                    expected.insert(expected.end(), tokens.begin(), tokens.end());
                } else {
                    prompt.push_back(int(i % 256));
                    expected.push_back(llama_token(i % 256));
                }
            }
            if (tokenize_mixed(vocab, prompt, true, true) != expected) {
                return 1;
            }
            const size_t repeats = std::max<size_t>(4, 4096 / size);
            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const auto start = std::clock();
                for (size_t i = 0; i < repeats; ++i) {
                    observed += tokenize_mixed(vocab, prompt, true, true).size();
                }
                timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
                if (observed != repeats * expected.size()) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%zu,%.3f\n", name, size, timings[samples / 2]);
        }
    }
    return 0;
}

static void test_prompt_shapes(testing & t) {
    const auto opt = mtmd_helper_init_opt_default();
    const auto tokenize = [&](const json & prompt) { return tokenize_input_prompts(nullptr, nullptr, prompt, true, true, opt); };
    const auto flat = tokenize(json::array({1, 3, 2}));
    t.assert_true("flat IDs are one prompt", flat.size() == 1 && flat.front().get_tokens() == llama_tokens({1, 3, 2}));

    const auto batch = tokenize(json::array({json::array(), json::array({4, 5}), json{{"prompt_string", json::array({6})}}}));
    t.assert_true("batch keeps empty, flat and wrapped prompt order", batch.size() == 3 && batch[0].empty() &&
            batch[1].get_tokens() == llama_tokens({4, 5}) && batch[2].get_tokens() == llama_tokens({6}));

    bool empty_rejected = false;
    try {
        tokenize(json::array());
    } catch (const std::invalid_argument & e) {
        empty_rejected = std::string_view(e.what()) == "\"prompt\" must not be empty";
    }
    t.assert_true("empty outer batch rejected", empty_rejected);

    for (const auto & invalid : {json::array({1, 2.5}), json::array({1, json::array({2})}), json{{"prompt", "wrong key"}}}) {
        bool rejected = false;
        try {
            tokenize(invalid);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        t.assert_true("malformed shapes rejected", rejected);
    }
    bool unsupported_media = false;
    try {
        tokenize(json{{"prompt_string", "text"}, {"multimodal_data", json::array()}});
    } catch (const std::runtime_error & e) {
        unsupported_media = std::string_view(e.what()) == "Multimodal data provided, but model does not support multimodal requests.";
    }
    t.assert_true("multimodal wrapper requires a media context", unsupported_media);
}

static int bench_prompt_shapes() {
    constexpr size_t samples = 9;
    const auto opt = mtmd_helper_init_opt_default();
    std::puts("workload,elements,median_us");
    for (const auto & shape : {std::make_pair(size_t(1), size_t(256)), {1, 8192}, {32, 256}, {128, 64}}) {
        const auto [count, length] = shape;
        llama_tokens ids(length);
        for (size_t i = 0; i < length; ++i) {
            ids[i] = llama_token(i % 64);
        }
        const json prompt = count == 1 ? json(ids) : json(std::vector<json>(count, json(ids)));
        const auto tokenize = [&] { return tokenize_input_prompts(nullptr, nullptr, prompt, true, true, opt); };
        const auto check = tokenize();
        if (check.size() != count || !std::all_of(check.begin(), check.end(), [&](const server_tokens & row) { return row.get_tokens() == ids; })) {
            return 1;
        }
        const size_t repeats = std::max<size_t>(8, 4096 / (count * length));
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += tokenize().size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * count) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s_%zu,%zu,%.3f\n", count == 1 ? "flat" : "batch", count, count * length, timings[samples / 2]);
    }
    return 0;
}

static int bench_detokenize(const char * model_path) {
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(model_path, params), llama_model_free);
    if (!model) {
        return 1;
    }
    const auto * vocab = llama_model_get_vocab(model.get());
    const auto ordinary = common_tokenize(vocab, " white space, words and punctuation. \xE2\x82\xAC", false, false);
    if (ordinary.empty()) {
        return 1;
    }
    llama_tokens special = ordinary;
    for (llama_token token : {llama_vocab_bos(vocab), llama_vocab_eos(vocab)}) {
        if (token != LLAMA_TOKEN_NULL) {
            special.insert(special.begin(), token);
        }
    }
    llama_token longest = ordinary.front();
    size_t longest_size = 0;
    llama_tokens bytes;
    for (llama_token token = 0; token < llama_vocab_n_tokens(vocab); ++token) {
        const auto piece = common_token_to_piece(vocab, token);
        if (piece.size() > longest_size) {
            longest = token;
            longest_size = piece.size();
        }
        if (piece.size() == 1 && (piece[0] == '\0' || uint8_t(piece[0]) >= 0x80)) {
            bytes.push_back(token);
        }
    }
    if (bytes.empty()) {
        bytes = ordinary;
    }
    const auto repeat = [](const llama_tokens & seed, size_t count) {
        llama_tokens result(count);
        for (size_t i = 0; i < count; ++i) {
            result[i] = seed[i % seed.size()];
        }
        return result;
    };
    const struct {
        const char * name;
        llama_tokens tokens;
    } workloads[] = {
        {"single", {ordinary.front()}}, {"longest_piece", {longest}}, {"special", repeat(special, 256)},
        {"byte_pieces", repeat(bytes, 4096)}, {"text", repeat(ordinary, 16384)},
    };
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (const auto & work : workloads) {
        std::string expected;
        for (llama_token token : work.tokens) {
            expected += common_token_to_piece(vocab, token);
        }
        if (tokens_to_str(vocab, work.tokens) != expected) {
            return 1;
        }
        const size_t repeats = std::max<size_t>(8, 16384 / work.tokens.size());
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += tokens_to_str(vocab, work.tokens).size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * expected.size()) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", work.name, work.tokens.size(), timings[samples / 2]);
    }
    return 0;
}

static void test_completion_probabilities(testing & t) {
    const completion_token_output token = {42, 0.0f, std::string("a\0\xE2\x82", 4), {
        {7, "\xE2\x82\xAC", 0.5f}, {8, "\xE2\x82", 0.0f}, {9, "", 1.0f},
    }};
    for (bool post : {false, true}) {
        const auto formatted = completion_token_output::probs_vector_to_json({token, {43, 1.0f, "end", {}}}, post);
        const auto reparsed = json::parse(safe_json_to_str(formatted));
        const auto & first = reparsed.at(0);
        const char * prob = post ? "prob" : "logprob";
        const char * top = post ? "top_probs" : "top_logprobs";
        const float zero = post ? 0.0f : std::numeric_limits<float>::lowest();
        t.assert_true("sampled token preserves raw bytes and trims incomplete UTF-8",
                first.at("id") == 42 && first.at("token").get<std::string>() == std::string("a\0", 2) &&
                first.at("bytes").get<std::vector<int>>() == std::vector<int>({97, 0, 226, 130}) && first.at(prob).get<float>() == zero);
        const auto & alternatives = first.at(top);
        t.assert_true("alternatives keep order and probability mode", alternatives.size() == 3 &&
                alternatives.at(0).at("id") == 7 && alternatives.at(0).at("token") == "\xE2\x82\xAC" &&
                alternatives.at(0).at(prob).get<float>() == (post ? 0.5f : std::log(0.5f)) &&
                alternatives.at(1).at("id") == 8 && alternatives.at(1).at("token") == "" &&
                alternatives.at(1).at("bytes").get<std::vector<int>>() == std::vector<int>({226, 130}) &&
                alternatives.at(1).at(prob).get<float>() == zero && alternatives.at(2).at("id") == 9);
        t.assert_true("empty alternatives remain arrays", reparsed.at(1).at(top).is_array() && reparsed.at(1).at(top).empty());
        t.assert_true("empty results remain arrays", completion_token_output::probs_vector_to_json({}, post).dump() == "[]");
    }
}

static int bench_completion_probabilities() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (const auto & shape : {std::make_pair(1, 5), {64, 20}, {128, 0}}) {
        const auto [count, alternatives] = shape;
        std::vector<completion_token_output> tokens;
        for (int i = 0; i < count; ++i) {
            completion_token_output token = {i, 0.5f, " word", {}};
            for (int j = 0; j < alternatives; ++j) {
                token.probs.push_back({j, j % 2 == 0 ? "\xE2\x82\xAC" : "\xE2\x82", 1.0f / (j + 2)});
            }
            tokens.push_back(std::move(token));
        }
        for (bool post : {false, true}) {
            const auto check = completion_token_output::probs_vector_to_json(tokens, post);
            const char * top = post ? "top_probs" : "top_logprobs";
            if (check.size() != size_t(count) || check.at(count - 1).at("id") != count - 1 ||
                    check.at(count - 1).at(top).size() != size_t(alternatives)) {
                return 1;
            }
            const size_t repeats = count == 1 ? 256 : 4;
            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const auto start = std::clock();
                for (size_t i = 0; i < repeats; ++i) {
                    observed += completion_token_output::probs_vector_to_json(tokens, post).size();
                }
                timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
                if (observed != repeats * size_t(count)) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s_top%d,%d,%.3f\n", post ? "prob" : "logprob", alternatives, count, timings[samples / 2]);
        }
    }
    return 0;
}

static server_task_result_metrics make_metrics_fixture(size_t positions) {
    server_task_result_metrics result;
    result.metrics.prompt.count = 12345678;
    result.metrics.prompt.time = 125000;
    result.metrics.predict.count = 42;
    result.metrics.predict.time = 2000000;
    result.metrics.prompt_bucket.steps = 9;
    result.metrics.prompt_bucket.time = 750000;
    result.metrics.n_decode = 4;
    result.metrics.n_busy_slots = 7;
    result.n_processing_slots = 2;
    result.n_tasks_deferred = 3;
    result.metrics.n_accepted_per_pos.resize(positions, 123456789012ULL);
    return result;
}

static void test_prometheus_metrics(testing & t) {
    auto fixture = make_metrics_fixture(2);
    fixture.metrics.n_accepted_per_pos[0] = 0;
    const auto text = fixture.to_metrics();
    // whole numbers are printed in full (metric_value_str), not rounded to 6 digits by the default stream precision
    t.assert_true("counter help, type and whole value preserved", string_starts_with(text,
            "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens\n"
            "# TYPE llamacpp:prompt_tokens_total counter\nllamacpp:prompt_tokens_total 12345678\n"));
    t.assert_true("seconds and fractional gauges retain their formatting", text.find("\nllamacpp:prompt_seconds_total 0.125\n") != std::string::npos &&
            text.find("\nllamacpp:prompt_tokens_seconds 12\n") != std::string::npos &&
            text.find("\nllamacpp:n_busy_slots_per_decode 1.75\n") != std::string::npos);
    t.assert_true("draft positions render exact integer counters", string_ends_with(text,
            "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position\n"
            "# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n"
            "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 0\n"
            "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"1\"} 123456789012\n"));
    fixture.metrics.n_accepted_per_pos.clear();
    const auto without = fixture.to_metrics();
    t.assert_true("position metrics are optional", without.find("_per_pos_total") == std::string::npos && string_starts_with(text, without));
}

static int bench_prometheus_metrics() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (size_t positions : {0, 16, 128}) {
        auto fixture = make_metrics_fixture(positions);
        const auto expected = fixture.to_metrics();
        if (expected.empty() || (expected.find("position=\"0\"") != std::string::npos) != (positions > 0)) {
            return 1;
        }
        const size_t repeats = 256;
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += fixture.to_metrics().size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * expected.size()) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("metrics,%zu,%.3f\n", positions, timings[samples / 2]);
    }
    return 0;
}

static void test_generation_settings(testing & t) {
    task_params params;
    params.n_predict = 17;
    params.sampling.logit_bias = {{7, -0.5f}, {3, 0.25f}, {7, -std::numeric_limits<float>::infinity()}};
    params.sampling.grammar_triggers = {
        {COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN, "", 7}, {COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "abc", LLAMA_TOKEN_NULL},
    };
    params.lora = {{9, 0.5f}, {2, 1.0f}};
    const auto full = json::parse(safe_json_to_str(params.to_json(false)));
    const auto brief = params.to_json(true);
    t.assert_true("biased tokens keep input order, duplicates and null infinity",
            full.at("logit_bias").dump() == R"([{"bias":-0.5,"token":7},{"bias":0.25,"token":3},{"bias":null,"token":7}])");
    const auto & triggers = full.at("grammar_triggers");
    t.assert_true("grammar trigger shape depends on type", triggers.size() == 2 && triggers.at(0).at("token") == 7 &&
            triggers.at(1).at("value") == "abc" && !triggers.at(1).contains("token"));
    t.assert_true("LoRA order and values are shared by both forms", full.at("lora").dump() == R"([{"id":2,"scale":1.0},{"id":9,"scale":0.5}])" &&
            brief.at("lora").dump() == full.at("lora").dump());
    t.assert_true("metrics form retains aliases and omits full fields", brief.at("n_predict") == 17 && brief.at("max_tokens") == 17 &&
            !brief.contains("logit_bias") && !brief.contains("grammar_triggers"));
    const auto empty = task_params().to_json(false);
    t.assert_true("empty settings lists stay arrays", empty.at("logit_bias").dump() == "[]" &&
            empty.at("grammar_triggers").dump() == "[]" && empty.at("lora").dump() == "[]");
}

static int bench_generation_settings() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (const auto & shape : {std::make_pair(0, false), {128, false}, {4096, false}, {4096, true}}) {
        const auto [count, brief] = shape;
        task_params params;
        for (int i = 0; i < count; ++i) {
            params.sampling.logit_bias.push_back({i, -0.5f});
        }
        if (count > 0) {
            params.lora = {{2, 0.5f}, {9, 1.0f}};
            params.sampling.grammar_triggers = {{COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN, "", 7}};
        }
        const auto expected = params.to_json(brief);
        if (brief ? expected.contains("logit_bias") : expected.at("logit_bias").size() != size_t(count)) {
            return 1;
        }
        if (!brief && count > 0 && expected.at("logit_bias").at(count - 1).dump() !=
                "{\"bias\":-0.5,\"token\":" + std::to_string(count - 1) + "}") {
            return 1;
        }
        const size_t repeats = count < 4096 || brief ? 128 : 4;
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += params.to_json(brief).size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * expected.size()) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%d,%.3f\n", brief ? "metrics" : "full", count, timings[samples / 2]);
    }
    return 0;
}

static void test_schema_fields(testing & t) {
    common_params defaults;
    defaults.n_predict = 11;
    const auto evaluate = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, defaults, {}, data);
    };
    const auto primary = evaluate(json{{"n_predict", 3}, {"max_completion_tokens", 5}, {"max_tokens", 7},
            {"top_p", 4.0}, {"stream_options", {{"include_usage", true}}}});
    t.assert_true("primary wins and soft bounds clamp", primary.n_predict == 3 && primary.sampling.top_p == 1.0f && primary.include_usage);
    const auto alias = evaluate(json{{"n_predict", nullptr}, {"max_completion_tokens", 5}, {"max_tokens", 7},
            {"stream_options", false}, {"temperature", nullptr}});
    t.assert_true("null skips to first alias and nonobjects skip nested fields", alias.n_predict == 5 && !alias.include_usage &&
            alias.sampling.temp == defaults.sampling.temp);
    t.assert_true("all-null token limits retain defaults", evaluate(json{{"n_predict", nullptr}, {"max_tokens", nullptr}}).n_predict == 11);
    for (const auto & fixture : {std::make_pair(json{{"max_tokens", -2}}, "Field 'max_tokens': Value must be between"),
                                 std::make_pair(json{{"stream", "true"}}, "Field 'stream':"),
                                 std::make_pair(json{{"stream_options", {{"include_usage", "true"}}}}, "Field 'include_usage':")}) {
        bool rejected = false;
        try {
            evaluate(fixture.first);
        } catch (const std::invalid_argument & e) {
            rejected = string_starts_with(e.what(), fixture.second);
        }
        t.assert_true("invalid value identifies the matching field", rejected);
    }
    server_task speech(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(defaults, speech, json{{"n_predict", nullptr}, {"max_tokens", 9}, {"top_p", -1}, {"speed", 1.25}});
    t.assert_true("speech aliases and bounds remain intact", speech.params.n_predict == 9 && speech.tts_inp.data.top_p == 0.0f &&
            speech.tts_inp.data.speed == 1.25f);
}

static int bench_request_schema() {
    constexpr size_t samples = 9;
    common_params defaults;
    const std::vector<llama_logit_bias> eog;
    const json brief = {{"n_predict", nullptr}, {"max_tokens", 7}, {"temperature", 0.25}};
    json rich = {{"max_tokens", 20}, {"top_k", 10}, {"top_p", 0.75}, {"temperature", 0.25}, {"min_p", 0.125},
        {"n_keep", 2}, {"n_indent", 1}, {"n_discard", 2}, {"stream", true}, {"cache_prompt", false},
        {"return_tokens", true}, {"n_probs", 3}, {"stop", json::array({"stop"})}, {"stream_options", {{"include_usage", true}}}};
    for (int i = 0; i < 64; ++i) {
        rich["client_" + std::to_string(i)] = i;
    }
    const struct {
        const char * name;
        json data;
        int n_predict;
        bool include_usage;
    } workloads[] = {{"defaults", json::object(), defaults.n_predict, false}, {"alias", brief, 7, false}, {"rich", rich, 20, true}};
    std::puts("workload,elements,median_us");
    for (const auto & work : workloads) {
        const auto evaluate = [&] { return server_schema::eval_llama_cmpl_schema(nullptr, defaults, eog, work.data); };
        const auto expected = evaluate();
        if (expected.n_predict != work.n_predict || expected.include_usage != work.include_usage) {
            return 1;
        }
        constexpr size_t repeats = 512;
        double timings[samples];
        for (double & timing : timings) {
            int64_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += evaluate().n_predict;
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != int64_t(repeats) * work.n_predict) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", work.name, work.data.size(), timings[samples / 2]);
    }
    return 0;
}

static void test_dry_breaker_limits(testing & t) {
    const common_params defaults{};
    const auto evaluate = [&](const json & value) {
        return server_schema::eval_llama_cmpl_schema(nullptr, defaults, {}, json{{"dry_sequence_breakers", value}});
    };
    std::vector<std::string> distinct = {"", std::string("x\0y", 3)};
    while (distinct.size() < LLAMA_DRY_MAX_SEQ_BREAKERS) {
        distinct.push_back("breaker_" + std::to_string(distinct.size()) + std::string(48, 'a'));
    }
    std::vector<std::string> duplicates;
    for (const auto & breaker : distinct) {
        duplicates.insert(duplicates.end(), 8, breaker);
    }
    t.assert_true("exact distinct limit preserves order and bytes", evaluate(json(duplicates)).sampling.dry_sequence_breakers == distinct);
    duplicates.insert(duplicates.begin(), "extra");
    const auto rejection = [&](const json & value) {
        try {
            evaluate(value);
        } catch (const std::invalid_argument & e) {
            return std::string(e.what());
        }
        return std::string();
    };
    t.assert_true("one extra distinct breaker is rejected", rejection(json(duplicates)).find("at most 64 distinct entries") != std::string::npos);
    json malformed(duplicates);
    malformed.push_back(5);
    t.assert_true("malformed entry retains the type error before the distinct limit",
            rejection(malformed).find("must be a non-empty array of strings") != std::string::npos);
    t.assert_true("null keeps defaults", evaluate(nullptr).sampling.dry_sequence_breakers == defaults.sampling.dry_sequence_breakers);
}

static int bench_dry_breakers() {
    constexpr size_t samples = 9;
    const common_params defaults{};
    const std::vector<llama_logit_bias> eog;
    std::puts("workload,elements,median_us");
    for (const auto & workload : {std::make_pair(size_t(4), size_t(4)), {64, 64}, {8192, 64}, {8192, 65}}) {
        const auto [count, distinct] = workload;
        const bool valid = distinct <= LLAMA_DRY_MAX_SEQ_BREAKERS;
        std::vector<std::string> expected;
        for (size_t i = 0; i < distinct; ++i) {
            expected.push_back("breaker_" + std::to_string(i) + std::string(count == 4 ? 0 : 48, 'a'));
        }
        std::vector<std::string> values;
        for (size_t i = 0; i < count; ++i) {
            values.push_back(expected[i % distinct]);
        }
        const json input = {{"dry_sequence_breakers", values}};
        const auto evaluate = [&] {
            return server_schema::eval_llama_cmpl_schema(nullptr, defaults, eog, input).sampling.dry_sequence_breakers;
        };
        const auto run = [&]() -> size_t {
            try {
                return evaluate().size();
            } catch (const std::invalid_argument & e) {
                return std::string_view(e.what()).find("at most 64 distinct entries") != std::string_view::npos ? 0 : size_t(-1);
            }
        };
        if (valid ? evaluate() != expected : run() != 0) {
            return 1;
        }
        const size_t repeats = count < 8192 ? 128 : 4;
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += run();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != (valid ? repeats * distinct : 0)) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", valid ? "accepted" : "over_limit", count, timings[samples / 2]);
    }
    return 0;
}

static bool check_logit_bias(const llama_vocab * vocab, const common_params & defaults) {
    const float ban = -std::numeric_limits<float>::infinity();
    const std::string text = " word \xE2\x82\xAC";
    const auto text_ids = common_tokenize(vocab, text, false);
    const auto check = [&](const json & input, const std::vector<llama_logit_bias> & expected) {
        const auto result = server_schema::eval_llama_cmpl_schema(vocab, defaults, {}, json{{"logit_bias", input}});
        const auto & actual = result.sampling.logit_bias;
        return actual.size() == expected.size() && std::equal(actual.begin(), actual.end(), expected.begin(),
                [](const llama_logit_bias & a, const llama_logit_bias & b) { return a.token == b.token && a.bias == b.bias; });
    };
    std::vector<llama_logit_bias> expected = {{7, -0.5f}, {7, ban}};
    for (auto token : text_ids) {
        expected.push_back({token, 0.25f});
    }
    const auto array = json::array({json::array({7, -0.5}), json::array({7, false}), json::array({text, 0.25}),
        json::array({7, true}), json::array({-1, 1}), json::array({llama_vocab_n_tokens(vocab), 1}), json::array({7}), nullptr});
    if (!check(array, expected)) {
        return false;
    }
    const json object = {{"7", -0.5}, {" +7", false}, {text, 0.25}, {"8", true}, {"-1", 1},
        {std::to_string(llama_vocab_n_tokens(vocab)), 1}};
    return check(object, expected) && check(json::array(), {});
}

static int bench_logit_bias(const char * model_path) {
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(model_path, params), llama_model_free);
    if (!model) {
        return 1;
    }
    const auto * vocab = llama_model_get_vocab(model.get());
    common_params defaults;
    defaults.sampling.logit_bias = {{0, 0.25f}};
    if (!check_logit_bias(vocab, defaults)) {
        return 1;
    }
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (bool object : {false, true}) {
        for (int count : {32, 4096}) {
            count = std::min(count, llama_vocab_n_tokens(vocab));
            json bias = object ? json::object() : json::array();
            for (int i = 0; i < count; ++i) {
                const int token = count - 1 - i;
                if (object) {
                    bias[std::to_string(token)] = -0.5;
                } else {
                    bias.push_back(json::array({token, -0.5}));
                }
            }
            const json input = {{"logit_bias", std::move(bias)}};
            const auto evaluate = [&] { return server_schema::eval_llama_cmpl_schema(vocab, defaults, {}, input); };
            const auto check = evaluate();
            if (check.sampling.logit_bias.size() != size_t(count)) {
                return 1;
            }
            for (int i = 0; i < count; ++i) {
                const auto & entry = check.sampling.logit_bias[i];
                if (entry.token != count - 1 - i || entry.bias != -0.5f) {
                    return 1;
                }
            }
            const size_t repeats = std::max<size_t>(4, 4096 / count);
            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const auto start = std::clock();
                for (size_t i = 0; i < repeats; ++i) {
                    observed += evaluate().sampling.logit_bias.size();
                }
                timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
                if (observed != repeats * size_t(count)) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%d,%.3f\n", object ? "object" : "array", count, timings[samples / 2]);
        }
    }
    return 0;
}

static std::string expected_gbnf_literal(const std::string & text) {
    std::string quoted = "\"";
    for (char c : text) {
        if (c == '\r') {
            quoted += "\\r";
        } else if (c == '\n') {
            quoted += "\\n";
        } else {
            if (c == '"' || c == '\\') {
                quoted += '\\';
            }
            quoted += c;
        }
    }
    return quoted + '"';
}

static void test_gbnf_literal_bytes(testing & t) {
    std::string bytes;
    for (int i = 0; i < 256; ++i) {
        bytes.push_back(char(uint8_t(i)));
    }
    const auto value = gbnf_format_literal(bytes);
    t.assert_true("GBNF escapes exactly four byte values", value == expected_gbnf_literal(bytes) && value.size() == 262);
    t.assert_equal("empty literal", std::string("\"\""), gbnf_format_literal(""));
    t.assert_equal("consecutive escapes preserve UTF-8 and range punctuation", std::string("\"\\\"\\\\\\r\\n\xE2\x82\xAC]-\""),
            gbnf_format_literal("\"\\\r\n\xE2\x82\xAC]-"));
}

static int bench_gbnf_literals() {
    constexpr size_t samples = 9;
    std::string dense;
    for (int i = 0; i < 256; ++i) {
        dense += "\r\n\"\\";
    }
    const std::string plain(4096, 'a');
    json values = json::array();
    for (int i = 0; i < 128; ++i) {
        values.push_back("option_" + std::to_string(i) + "\r\n\"\\");
    }
    const json schema = {{"type", "string"}, {"enum", std::move(values)}};
    std::puts("workload,elements,median_us");
    const auto measure = [&](const char * name, size_t size, const auto & render, const std::string & expected, size_t repeats) {
        if (render() != expected) {
            return false;
        }
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += render().size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * expected.size()) {
                return false;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", name, size, timings[samples / 2]);
        return true;
    };
    const auto convert = [&] { return json_schema_to_grammar(schema, true); };
    const auto grammar = convert();
    if (grammar.find(expected_gbnf_literal(json("option_127\r\n\"\\").dump())) == std::string::npos) {
        return 1;
    }
    return !(measure("plain", plain.size(), [&] { return gbnf_format_literal(plain); }, expected_gbnf_literal(plain), 256) &&
             measure("dense", dense.size(), [&] { return gbnf_format_literal(dense); }, expected_gbnf_literal(dense), 128) &&
             measure("schema_enum", 128, convert, grammar, 64));
}

static void test_gbnf_optional_suffixes(testing & t) {
    const auto schema = json::parse(R"({"type":"object","properties":{"head":{"const":1},"x y":{"const":2},
        "tail":{"const":3},"x_y":{"const":4},"last":{"const":5}},"required":["head","tail"],"additionalProperties":false})");
    const auto grammar = json_schema_to_grammar(schema, true);
    t.assert_true("declared and required-first orders remain available", grammar.find(
            R"("{" space head-kv ( "," space x-y-kv )? "," space tail-kv ( "," space x-y-kv0 )? ( "," space last-kv )? space "}" | "{" space head-kv "," space tail-kv)") != std::string::npos);
    t.assert_true("colliding names share the right tail rules", grammar.find(
            R"(x-y-rest0 ::= ( "," space x-y-kv0 )? x-y-rest)") != std::string::npos &&
            grammar.find(R"(x-y-rest ::= ( "," space last-kv )?)") != std::string::npos);
    const auto additional = json_schema_to_grammar(json::parse(R"({"type":"object","properties":{"a":{"const":1}},"additionalProperties":{"type":"integer"}})"), true);
    t.assert_true("additional properties keep a repeating tail", additional.find(
            R"(a-rest ::= ( "," space additional-kv )*)") != std::string::npos);
}

static int bench_gbnf_object_schema() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (const auto & shape : {std::make_pair(128, true), {24, false}, {128, false}}) {
        const auto [count, required] = shape;
        json properties = json::object();
        std::vector<std::string> required_names;
        for (int i = 0; i < count; ++i) {
            const std::string name = "field_" + std::to_string(i);
            properties[name] = json{{"const", i}};
            if (required) {
                required_names.push_back(name);
            }
        }
        const json schema = {{"type", "object"}, {"properties", std::move(properties)}, {"required", required_names}, {"additionalProperties", false}};
        const auto convert = [&] { return json_schema_to_grammar(schema, true); };
        const auto grammar = convert();
        if (grammar.find("field-" + std::to_string(count - 1) + "-kv ::=") == std::string::npos ||
                (grammar.find("-rest ::=") == std::string::npos) != required) {
            return 1;
        }
        const size_t repeats = count == 24 ? 16 : 2;
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += convert().size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * grammar.size()) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%d,%.3f\n", required ? "required" : "optional", count, timings[samples / 2]);
    }
    return 0;
}

static int bench_schema_refs() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (const auto & workload : {std::make_pair(1, 1024), {1, 512}, {16, 128}}) {
        const auto [depth, count] = workload;
        const bool repeated = count == 1024;
        const int distinct = repeated ? 1 : count;
        json definitions = json::array();
        for (int i = 0; i < distinct; ++i) {
            definitions.push_back({{"const", i}});
        }
        const std::string segment = "nested_definitions";
        std::string path = "#/$defs/";
        for (int i = 1; i < depth; ++i) {
            json parent;
            parent[segment] = std::move(definitions);
            definitions = std::move(parent);
            path += segment + "/";
        }
        json alternatives = json::array();
        for (int i = 0; i < count; ++i) {
            alternatives.push_back({{"$ref", path + std::to_string(repeated ? 0 : i)}});
        }
        const json schema = {{"anyOf", std::move(alternatives)}, {"$defs", std::move(definitions)}};
        const auto parse = [&] { return common_chat_schema_from_json(schema); };
        const auto check = parse();
        const auto & children = static_cast<const common_chat_schema_any_of &>(*check.root).children;
        if (children.size() != size_t(count) || check.refs.size() != size_t(distinct)) {
            return 1;
        }
        for (int i = 0; i < count; ++i) {
            const auto & child = static_cast<const common_chat_schema_ref &>(*children[i]);
            const auto & target = static_cast<const common_chat_schema_const &>(*child.target);
            if (target.value != (repeated ? 0 : i) || child.target != check.refs.at(child.ref).get()) {
                return 1;
            }
        }
        constexpr size_t repeats = 16;
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += parse().refs.size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * size_t(distinct)) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%d,%.3f\n", repeated ? "repeated" : depth > 1 ? "deep" : "unique", count, timings[samples / 2]);
    }
    return 0;
}

static int bench_schema_nodes() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (const char * name : {"properties", "nested_properties", "tuple", "alternatives"}) {
        const std::string_view mode(name);
        const bool object = mode == "properties" || mode == "nested_properties";
        const size_t count = mode == "nested_properties" ? 64 : 512;
        json children = object ? json::object() : json::array();
        std::vector<std::string> names;
        std::vector<std::string> required;
        for (size_t i = 0; i < count; ++i) {
            const std::string field = "long_property_name_" + std::to_string(i);
            const json child = {{"type", i % 2 == 0 ? "string" : "integer"}};
            if (object) {
                names.push_back(field);
                children[field] = mode == "nested_properties" ? json{{"properties", {{"nested_value", child}}}} : child;
                if (i % 2 == 0) {
                    required.push_back(field);
                }
            } else {
                children.push_back(child);
            }
        }
        const json schema = object ? json{{"properties", std::move(children)}, {"required", required}} :
                json{{mode == "tuple" ? "items" : "anyOf", std::move(children)}};
        const auto parse = [&] { return common_chat_schema_from_json(schema); };
        const auto check = parse();
        if (object) {
            const auto & items = static_cast<const common_chat_schema_object &>(*check.root).properties;
            if (items.size() != count) return 1;
            for (size_t i = 0; i < count; ++i) {
                if (items[i].name != names[i] || items[i].required != (i % 2 == 0)) return 1;
            }
        } else {
            const auto & items = mode == "tuple" ? static_cast<const common_chat_schema_tuple &>(*check.root).items :
                    static_cast<const common_chat_schema_any_of &>(*check.root).children;
            if (items.size() != count) return 1;
            for (size_t i = 0; i < count; ++i) {
                if (items[i]->kind() != (i % 2 == 0 ? common_chat_schema::KIND_STRING : common_chat_schema::KIND_INTEGER)) return 1;
            }
        }
        constexpr size_t repeats = 24;
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += parse().root->kind() == check.root->kind();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats) {
                return 1;
            }
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", name, count, timings[samples / 2]);
    }
    return 0;
}

static void test_trie_insertion(testing & t) {
    common_trie trie;
    const std::string word = "ab\xC3\xA9";
    const int32_t first = trie.insert(word);
    t.assert_true("UTF-8 and raw codepoints share a terminal", first == 0 &&
            trie.insert(std::vector<common_trie::symbol>{
                common_trie::symbol::codepoint('a'), common_trie::symbol::codepoint('b'), common_trie::symbol::codepoint(0xE9)}) == first);
    t.assert_true("a shorter prefix is partial until inserted", trie.check_at("ab", 0) == common_trie::PARTIAL_MATCH);
    t.assert_true("incomplete sequence keeps the valid prefix", trie.insert("ab\xE2\x82") == 1 &&
            trie.check_at("-ab", 1) == common_trie::COMPLETE_MATCH && trie.insert("ab") == 1);
    t.assert_true("unrelated Unicode text does not match", trie.check_at("a\xE2\x82\xAC", 0) == common_trie::NO_MATCH);
}

static int bench_gbnf_additional_properties() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    const auto measure = [&](const char * name, size_t count, const auto & run, size_t expected, size_t repeats) {
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += run();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * expected) return false;
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", name, count, timings[samples / 2]);
        return true;
    };
    for (size_t count : {64, 256}) {
        std::vector<std::string> names;
        json props = json::object();
        for (size_t i = 0; i < count; ++i) {
            names.push_back("common_prefix_\xC3\xA9_" + std::to_string(i) + "_suffix");
            props[names.back()] = json{{"type", "integer"}};
        }
        const common_trie check(names);
        for (const auto & name : names) {
            if (check.check_at(name, 0) != common_trie::COMPLETE_MATCH) return 1;
        }
        const json schema = {{"type", "object"}, {"properties", std::move(props)}, {"additionalProperties", {{"type", "integer"}}}};
        const auto grammar = json_schema_to_grammar(schema, true);
        if (grammar.find("additional-k ::=") == std::string::npos || grammar.find("[\xC3\xA9]") == std::string::npos) return 1;
        if (!measure("trie", count, [&] { return common_trie(names).nodes.size(); }, check.nodes.size(), 64) ||
                !measure("schema", count, [&] { return json_schema_to_grammar(schema, true).size(); }, grammar.size(), 16)) return 1;
    }
    return 0;
}

static void test_gbnf_pattern_rollback(testing & t) {
    const auto pattern = [](const char * value) {
        return json{{"type", "string"}, {"pattern", value}};
    };
    const auto fallback = json_schema_to_grammar(pattern("^(ab){2}.(?=z)$"), true);
    t.assert_true("unsupported pattern removes the provisional dot and repetition rules",
            fallback.find("root ::= string\n") != std::string::npos &&
            fallback.find("string ::=") != std::string::npos &&
            fallback.find("dot ::=") == std::string::npos &&
            fallback.find("root-1 ::=") == std::string::npos);

    const json schema = {{"type", "object"}, {"properties", {
        {"dot", {{"const", "reserved by the property"}}},
        {"before", pattern("^a.$")},
        {"fallback", pattern("^(ab){2}.(?=z)$")},
        {"after", pattern("^b[0-9]{2}$")},
    }}, {"required", json::array({"dot", "before", "fallback", "after"})}};
    const auto mixed = json_schema_to_grammar(schema, true);
    t.assert_true("fallback preserves shared helpers and removes temporary rules",
            mixed.find("dot ::=") != std::string::npos &&
            mixed.find("dot0 ::= [^\\x0A\\x0D]\n") != std::string::npos &&
            mixed.find("dot1 ::=") == std::string::npos &&
            mixed.find("fallback ::= string\n") != std::string::npos &&
            mixed.find("fallback-1 ::=") == std::string::npos &&
            mixed.find("after-1 ::=") != std::string::npos);

    std::string error;
    try {
        json_schema_to_grammar(pattern("^.)$"), true);
    } catch (const std::invalid_argument & err) {
        error = err.what();
    }
    t.assert_true("invalid pattern reports the parser error",
            error.find("Invalid pattern ^.)$: unbalanced parentheses") != std::string::npos);
}

static int bench_gbnf_patterns() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    for (const size_t count : {24, 128}) {
        const size_t repeats = count == 24 ? 48 : 12;
        for (const bool patterned : {false, true}) {
            std::vector<std::string> required;
            json props = json::object();
            for (size_t i = 0; i < count; ++i) {
                required.push_back("field-" + std::to_string(i));
                props[required.back()] = {{"type", "string"}};
                if (patterned) {
                    props[required.back()]["pattern"] = "^(ab){2}.[0-9]$";
                }
            }
            const json schema = {{"type", "object"}, {"properties", std::move(props)}, {"required", required}};
            const auto grammar = json_schema_to_grammar(schema, true);
            const auto & last = required.back();
            if (grammar.find(last + "-kv ::=") == std::string::npos ||
                    (grammar.find(last + "-1 ::=") != std::string::npos) != patterned ||
                    (grammar.find("dot ::=") != std::string::npos) != patterned) return 1;

            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const auto start = std::clock();
                for (size_t i = 0; i < repeats; ++i) {
                    observed += json_schema_to_grammar(schema, true).size();
                }
                timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
                if (observed != repeats * grammar.size()) return 1;
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%zu,%.3f\n", patterned ? "pattern" : "plain", count, timings[samples / 2]);
        }
    }
    return 0;
}

static void test_message_span_scanning(testing & t) {
    const common_chat_msg_delimiters ordered = {
        {COMMON_CHAT_ROLE_ASSISTANT, "", {10, 11, 10}},
        {COMMON_CHAT_ROLE_USER, "", {10, 11}},
    };
    const auto overlapping = ordered.split({10, 11, 10, 11}).spans;
    t.assert_true("first matching delimiter wins and later overlapping starts are found",
            overlapping.size() == 2 && overlapping[0].role == COMMON_CHAT_ROLE_ASSISTANT &&
            overlapping[0].pos == 0 && overlapping[0].len == 2 &&
            overlapping[1].role == COMMON_CHAT_ROLE_USER && overlapping[1].pos == 2 && overlapping[1].len == 2);

    const common_chat_msg_delimiters shared = {
        {COMMON_CHAT_ROLE_USER, "", {10, 11}},
        {COMMON_CHAT_ROLE_ASSISTANT, "", {10, 12}},
    };
    const auto skipped = shared.split({99, 10, 11, 10, 12, 10, 11, 42, 10}, {{3, 2}, {7, 0}}).spans;
    t.assert_true("skipped delimiters and a truncated tail remain span content",
            skipped.size() == 2 && skipped[0].pos == 1 && skipped[0].len == 4 &&
            skipped[1].pos == 5 && skipped[1].len == 4);

    const common_chat_msg_delimiters mixed = {
        {COMMON_CHAT_ROLE_ASSISTANT, "", {20}},
        {COMMON_CHAT_ROLE_USER, "", {}},
    };
    const auto empty = mixed.split({10, 20, 30}, {{0, 1}}).spans;
    t.assert_true("an empty delimiter keeps its ordered fallback behavior",
            empty.size() == 2 && empty[0].role == COMMON_CHAT_ROLE_ASSISTANT && empty[0].pos == 1 &&
            empty[1].role == COMMON_CHAT_ROLE_USER && empty[1].pos == 2);
}

static int bench_message_span_scanning() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    const auto measure = [&](const char * name, size_t messages, size_t body_size, bool shared, bool media, size_t repeats) {
        const llama_token assistant_start = shared ? 10 : 20;
        const common_chat_msg_delimiters delimiters = {
            {COMMON_CHAT_ROLE_USER, "", {10, 11}},
            {COMMON_CHAT_ROLE_ASSISTANT, "", {assistant_start, 12}},
        };
        llama_tokens tokens;
        std::map<size_t, size_t> skips;
        const size_t span_size = body_size + 2;
        tokens.reserve(messages * span_size);
        for (size_t i = 0; i < messages; ++i) {
            tokens.push_back(i % 2 == 0 ? 10 : assistant_start);
            tokens.push_back(i % 2 == 0 ? 11 : 12);
            const size_t body_start = tokens.size();
            tokens.resize(body_start + body_size, 42);
            if (media) {
                const size_t media_start = body_start + body_size / 2;
                skips.emplace(media_start, 32);
                tokens[media_start + 1] = 10;
                tokens[media_start + 2] = 11;
            }
        }

        const auto check = delimiters.split(tokens, skips);
        if (check.spans.size() != messages) return false;
        for (size_t i = 0; i < messages; ++i) {
            const auto & span = check.spans[i];
            if (span.pos != i * span_size || span.len != span_size ||
                    span.role != (i % 2 == 0 ? COMMON_CHAT_ROLE_USER : COMMON_CHAT_ROLE_ASSISTANT)) return false;
        }
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += delimiters.split(tokens, skips).spans.size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * messages) return false;
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", name, tokens.size(), timings[samples / 2]);
        return true;
    };
    return !(measure("short", 2, 32, true, false, 512) &&
             measure("shared", 64, 1022, true, false, 24) &&
             measure("distinct", 64, 1022, false, false, 24) &&
             measure("media", 64, 1022, true, true, 24));
}

static int bench_server_prefix_hashes() {
    constexpr size_t n_tokens = 16384;
    constexpr size_t iterations = 256;
    llama_tokens tokens(n_tokens);
    for (size_t i = 0; i < n_tokens; ++i) {
        tokens[i] = 100 + (llama_token) i;
    }
    std::puts("workload,tokens,iterations,cpu_seconds,digest_sum");
    for (bool incremental : {false, true}) {
        unsigned digest_sum = 0;
        const std::clock_t start = std::clock();
        for (size_t i = 0; i < iterations; ++i) {
            server_tokens prompt;
            if (incremental) {
                for (llama_token token : tokens) {
                    prompt.push_back(token);
                }
            } else {
                prompt = server_tokens(tokens, false);
            }
            const auto & hashes = prompt.get_prefix_hashes();
            digest_sum += hashes[i % hashes.size()][i % hashes.front().size()];
        }
        const std::clock_t end = std::clock();
        if (start == (std::clock_t) -1 || end == (std::clock_t) -1 || end <= start) {
            return 1;
        }
        std::printf("%s,%zu,%zu,%.6f,%u\n", incremental ? "incremental" : "bulk", n_tokens, iterations,
                    double(end - start) / CLOCKS_PER_SEC, digest_sum);
    }
    return 0;
}

static size_t prefix_lower_binary(const std::vector<server_tokens::prefix_hash> & a,
                                  const std::vector<server_tokens::prefix_hash> & b) {
    size_t lo = 0;
    size_t hi = std::min(a.size(), b.size());
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (a[mid] == b[mid]) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo * server_tokens::hash_block_size;
}

static int bench_prefix_lookup() {
    constexpr size_t iterations = 262144;
    constexpr size_t peers = 8;
    constexpr size_t block = server_tokens::hash_block_size;
    std::puts("workload,tokens,variant,iterations,ns_per_lookup");
    for (size_t size : {512, 8192, 131072}) {
        const llama_tokens tokens(size + 13, 2);
        const server_tokens prompt(tokens, false);
        const struct {
            const char * name;
            size_t lcp;
            size_t peer_size;
        } cases[] = {
            {"exact",   tokens.size(), tokens.size()},
            {"shorter", size - 2 * block + 3, size - 2 * block + 3},
            {"early",   3, tokens.size()},
            {"middle",  size / 2 + 3, tokens.size()},
            {"late",    size - block + 3, tokens.size()},
        };
        for (const auto & scenario : cases) {
            std::vector<server_tokens> candidates;
            candidates.reserve(peers);
            const size_t expected = scenario.lcp / block * block;
            for (size_t i = 0; i < peers; ++i) {
                llama_tokens candidate(tokens.begin(), tokens.begin() + scenario.peer_size);
                if (scenario.lcp < candidate.size()) {
                    candidate[scenario.lcp] = llama_token(100 + i);
                }
                candidates.emplace_back(candidate, false);
                if (prompt.get_common_prefix(candidates.back()) != scenario.lcp) {
                    return 1;
                }
            }
            for (bool probe : {false, true}) {
                size_t total = 0;
                const std::clock_t start = std::clock();
                for (size_t i = 0; i < iterations; ++i) {
                    const auto & hashes = candidates[i % peers].get_prefix_hashes();
                    total += probe ? prompt.get_common_prefix_lower(hashes) : prefix_lower_binary(prompt.get_prefix_hashes(), hashes);
                }
                const std::clock_t end = std::clock();
                if (total != expected * iterations || start == (std::clock_t) -1 || end == (std::clock_t) -1 || end <= start) {
                    return 1;
                }
                const double nanos = 1e9 * double(end - start) / (CLOCKS_PER_SEC * double(iterations));
                std::printf("%s,%zu,%s,%zu,%.3f\n", scenario.name, size, probe ? "probe" : "binary", iterations, nanos);
            }
        }
    }
    return 0;
}

static int bench_token_persistence() {
    constexpr size_t samples = 9;
    constexpr size_t repeats = 8;
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    std::puts("workload,text_tokens,images,samples,median_us");
    for (size_t n_text : {8192, 131072}) {
        for (size_t images : {0, 4, 32}) {
            server_tokens prompt(llama_tokens(n_text / (images + 1), 1), images > 0);
            for (size_t i = 0; i < images; ++i) {
                prompt.push_back(chunks[i % 2 + 1]);
                prompt.insert(llama_tokens(n_text / (images + 1), 2));
            }
            prompt.insert(llama_tokens(n_text % (images + 1), 2));
            const auto serialized = prompt.serialize();
            llama_tokens packed(serialized.size() / sizeof(llama_token));
            std::memcpy(packed.data(), serialized.data(), serialized.size());
            const auto restored = server_tokens::deserialize(packed, images > 0);
            if (restored.get_common_prefix(prompt) != prompt.size() || restored.get_prefix_hashes() != prompt.get_prefix_hashes() ||
                    restored.serialize() != serialized) {
                return 1;
            }
            for (bool load : {false, true}) {
                double timings[samples];
                for (double & timing : timings) {
                    size_t observed = 0;
                    const auto start = std::chrono::steady_clock::now();
                    for (size_t i = 0; i < repeats; ++i) {
                        observed += load ? server_tokens::deserialize(packed, images > 0).size() : prompt.serialize().size();
                    }
                    const auto stop = std::chrono::steady_clock::now();
                    if (observed != repeats * (load ? prompt.size() : serialized.size())) {
                        return 1;
                    }
                    timing = std::chrono::duration<double, std::micro>(stop - start).count() / repeats;
                }
                std::sort(timings, timings + samples);
                std::printf("%s,%zu,%zu,%zu,%.3f\n", load ? "load" : "save", n_text, images, samples, timings[samples / 2]);
            }
        }
    }
    return 0;
}

static int bench_media_positions() {
    enum workload { token_to_pos, pos_to_token, checkpoint_reuse };
    const char * names[] = {"token_to_pos", "pos_to_token", "checkpoint_reuse"};
    constexpr size_t samples = 9;
    constexpr size_t repeats = 64;
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    const auto * image = chunks[2];
    const llama_pos image_positions = mtmd_input_chunk_get_n_pos(image);
    std::puts("workload,text_tokens,images,samples,median_us");
    for (size_t n_text : {8192, 65536}) {
        for (size_t images : {0, 4, 32}) {
            server_prompt prompt;
            prompt.tokens = server_tokens(llama_tokens{}, true);
            const size_t sections = std::max(size_t(2), images);
            const llama_tokens text(n_text / sections, 1);
            llama_pos end_pos = 0;
            llama_pos mid_pos = 0;
            size_t mid_tokens = 0;
            for (size_t i = 0; i < sections; ++i) {
                prompt.tokens.insert(text);
                end_pos += text.size();
                if (images) {
                    prompt.tokens.push_back(image);
                    end_pos += image_positions;
                }
                if (i + 1 == sections / 2 || i + 1 == sections) {
                    auto checkpoint = std::make_shared<common_prompt_checkpoint>();
                    checkpoint->pos_min = end_pos - 1;
                    checkpoint->pos_max = end_pos - 1;
                    checkpoint->n_tokens = prompt.tokens.size();
                    prompt.checkpoints.push_back(std::move(checkpoint));
                    if (i + 1 == sections / 2) {
                        mid_pos = end_pos;
                        mid_tokens = prompt.tokens.size();
                    }
                }
            }
            const auto reused = prompt.get_reuse(prompt.tokens.size(), false, 0, end_pos - 1);
            if (reused.ckpt != prompt.checkpoints.front() || reused.pos_next != mid_pos || reused.n_past != int32_t(mid_tokens)) {
                return 1;
            }
            for (workload mode : {token_to_pos, pos_to_token, checkpoint_reuse}) {
                const size_t expected = mode == token_to_pos ? size_t(end_pos) : mode == pos_to_token ? prompt.tokens.size() : mid_tokens;
                double timings[samples];
                for (double & timing : timings) {
                    size_t observed = 0;
                    const auto start = std::chrono::steady_clock::now();
                    for (size_t i = 0; i < repeats; ++i) {
                        if (mode == token_to_pos) {
                            observed += prompt.tokens.pos_next(prompt.tokens.size());
                        } else if (mode == pos_to_token) {
                            observed += prompt.tokens.size_up_to_pos(end_pos);
                        } else {
                            observed += prompt.get_reuse(prompt.tokens.size(), false, 0, end_pos - 1).n_past;
                        }
                    }
                    const auto stop = std::chrono::steady_clock::now();
                    if (observed != repeats * expected) {
                        return 1;
                    }
                    timing = std::chrono::duration<double, std::micro>(stop - start).count() / repeats;
                }
                std::sort(timings, timings + samples);
                std::printf("%s,%zu,%zu,%zu,%.6f\n", names[mode], n_text, images, samples, timings[samples / 2]);
            }
        }
    }
    return 0;
}

static int bench_chat_parse() {
    constexpr size_t samples = 9;
    constexpr size_t repeats = 8;
    const auto reasoning = build_chat_peg_parser([](common_chat_peg_builder & p) {
        return p.literal("<think>") + p.reasoning(p.until("</think>")) + p.literal("</think>") + p.content(p.rest()) + p.end();
    });
    const auto tool = make_test_tool_parser();
    std::puts("workload,bytes,samples,median_us");
    for (size_t size : {8192, 131072}) {
        const std::string text(size, 'a');
        for (const char * name : {"plain", "reasoning", "tool", "tool_with_replacement"}) {
            const std::string_view mode(name);
            const bool with_reasoning = mode == "reasoning";
            const bool with_tool = mode == "tool" || mode == "tool_with_replacement";
            auto input = common_chat_input(text);
            common_chat_parser_params params;
            if (with_reasoning) {
                params.generation_prompt = common_chat_input("<think>");
                params.parser = reasoning;
                input.append(common_chat_input("</think>answer"));
            } else if (with_tool) {
                params.parser = tool;
                const std::string value = mode == "tool" ? "ok" : "\xEF\xBF\xBD";
                input.append(common_chat_input("<tool>id|lookup|{\"value\":\"" + value + "\"}</tool>"));
            }
            const auto expected = common_chat_parse(input, false, params);
            const auto check = common_chat_parse(input, true, params);
            if (check.content != expected.content || check.reasoning_content != expected.reasoning_content ||
                    check.tool_calls.size() != expected.tool_calls.size() ||
                    (with_reasoning ? check.reasoning_content != text || check.content != "answer" : check.content != text) ||
                    check.tool_calls.size() != size_t(with_tool)) {
                return 1;
            }
            double timings[samples];
            for (double & timing : timings) {
                size_t observed = 0;
                const auto start = std::chrono::steady_clock::now();
                for (size_t i = 0; i < repeats; ++i) {
                    const auto msg = common_chat_parse(input, true, params);
                    observed += msg.content.size() + msg.reasoning_content.size() + msg.tool_calls.size();
                }
                timing = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeats;
                if (observed != repeats * (check.content.size() + check.reasoning_content.size() + check.tool_calls.size())) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%zu,%zu,%.3f\n", name, input.size(), samples, timings[samples / 2]);
        }
    }
    return 0;
}

static int bench_chat_deltas() {
    constexpr size_t samples = 9;
    constexpr size_t repeats = 16;
    const common_chat_input chunk(std::string(64, 'b'));
    std::puts("workload,bytes,samples,median_us");
    for (size_t size : {512, 8192, 131072}) {
        const common_chat_input prefix(std::string(size, 'a'));
        double timings[samples];
        for (double & timing : timings) {
            task_result_state state;
            std::vector<common_chat_msg_diff> diffs;
            state.update_chat_msg(prefix, true, diffs);
            double elapsed = 0.0;
            for (size_t i = 0; i < repeats; ++i) {
                server_task_result_cmpl_partial partial;
                partial.content = chunk;
                const auto start = std::chrono::steady_clock::now();
                partial.update(state);
                elapsed += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                if (partial.oaicompat_msg_diffs.size() != 1 || partial.oaicompat_msg_diffs[0].content_delta != chunk.text ||
                        state.chat_msg.content.size() != size + (i + 1) * chunk.size()) {
                    return 1;
                }
            }
            timing = elapsed / repeats;
        }
        std::sort(timings, timings + samples);
        std::printf("partial,%zu,%zu,%.3f\n", size, samples, timings[samples / 2]);
    }
    return 0;
}

static int bench_stop_matching() {
    struct workload {
        const char * name;
        std::string pending;
        std::vector<std::string> words;
        size_t last_token_size;
    };
    const std::string long_prefix(8192, 'a');
    std::vector<workload> cases = {
        {"no_stops", "abcd", {}, 4},
        {"ordinary_miss", "abcd", {"END", "STOP", "<end>"}, 4},
        {"pending_prefix", long_prefix, {long_prefix + 'Z'}, 1},
        {"many_stops", "STOP", {"STOP"}, 4},
    };
    for (size_t i = 0; i < 127; ++i) {
        cases.back().words.push_back("stop-" + std::to_string(i));
    }
    auto many_words = cases.back().words;
    cases.push_back({"many_misses", "abcd", many_words, 4});
    std::rotate(many_words.begin(), many_words.begin() + 1, many_words.end());
    cases.push_back({"last_stop", "STOP", std::move(many_words), 4});
    cases.push_back({"same_length_late", "STOP", {}, 4});
    for (size_t i = 100; i < 227; ++i) {
        cases.back().words.push_back("M" + std::to_string(i));
    }
    cases.back().words.push_back("STOP");
    constexpr size_t samples = 11;
    constexpr size_t already_sent = 64;
    std::puts("workload,variant,samples,ns_per_check");
    for (const auto & item : cases) {
        const size_t iterations = item.words.size() > 64 ? 16384 : 65536;
        std::vector<std::string> generated;
        for (char c = '0'; c <= '7'; ++c) {
            generated.push_back(std::string(already_sent, c) + item.pending);
        }
        const auto reference = [&](const std::string & text) {
            const std::string pending = text.substr(already_sent);
            const auto full = reference_stop(pending, item.words, item.last_token_size, true);
            return full.word ? full : reference_stop(pending, item.words, item.last_token_size, false);
        };
        const auto optimized = [&](const std::string & text) {
            if (item.words.empty()) {
                return server_stop_match{};
            }
            const auto pending = std::string_view(text).substr(already_sent);
            const auto full = server_find_stop(pending, item.words, item.last_token_size, true);
            return full.word ? full : server_find_stop(pending, item.words, item.last_token_size, false);
        };
        const auto expected = reference(generated.front());
        for (const auto & text : generated) {
            const auto got = optimized(text);
            if (got.pos != expected.pos || got.word != expected.word) {
                return 1;
            }
        }
        for (bool view : {false, true}) {
            double timings[samples];
            for (double & timing : timings) {
                size_t matched = 0;
                const auto start = std::chrono::steady_clock::now();
                for (size_t i = 0; i < iterations; ++i) {
                    const auto & text = generated[i % generated.size()];
                    const auto got = view ? optimized(text) : reference(text);
                    matched += got.word != nullptr;
                }
                timing = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / iterations;
                if (matched != (expected.word ? iterations : 0)) {
                    return 1;
                }
            }
            std::sort(timings, timings + samples);
            std::printf("%s,%s,%zu,%.3f\n", item.name, view ? "view" : "copy", samples, timings[samples / 2]);
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--bench-mixed-tokenize") == 0) {
        return bench_mixed_tokenize(argv[2]);
    }
    if (argc == 3 && std::strcmp(argv[1], "--bench-detokenize") == 0) {
        return bench_detokenize(argv[2]);
    }
    if (argc == 3 && std::strcmp(argv[1], "--bench-logit-bias") == 0) {
        return bench_logit_bias(argv[2]);
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-prefix-hashes") == 0) {
        return bench_server_prefix_hashes();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-prefix-lookup") == 0) {
        return bench_prefix_lookup();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-media-positions") == 0) {
        return bench_media_positions();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-token-persistence") == 0) {
        return bench_token_persistence();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-stop-matching") == 0) {
        return bench_stop_matching();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-chat-parse") == 0) {
        return bench_chat_parse();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-chat-deltas") == 0) {
        return bench_chat_deltas();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-pcm-output") == 0) {
        return bench_pcm_output();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-media-base64") == 0) {
        return bench_media_base64();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-base64-output") == 0) {
        return bench_base64_output();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-embedding-response") == 0) {
        return bench_embedding_response();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-json-arrays") == 0) {
        return bench_json_arrays();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-token-pieces") == 0) {
        return bench_token_pieces();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-sse") == 0) {
        return bench_sse();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-rerank-response") == 0) {
        return bench_rerank_response();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-rerank-prompt") == 0) {
        return bench_rerank_prompt();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-prompt-shapes") == 0) {
        return bench_prompt_shapes();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-response-fields") == 0) {
        return bench_response_fields();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-completion-probabilities") == 0) {
        return bench_completion_probabilities();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-prometheus-metrics") == 0) {
        return bench_prometheus_metrics();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-generation-settings") == 0) {
        return bench_generation_settings();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-request-schema") == 0) {
        return bench_request_schema();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-dry-breakers") == 0) {
        return bench_dry_breakers();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-gbnf-literals") == 0) {
        return bench_gbnf_literals();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-gbnf-object-schema") == 0) {
        return bench_gbnf_object_schema();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-schema-refs") == 0) {
        return bench_schema_refs();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-schema-nodes") == 0) {
        return bench_schema_nodes();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-gbnf-additional-properties") == 0) {
        return bench_gbnf_additional_properties();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-gbnf-patterns") == 0) {
        return bench_gbnf_patterns();
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-message-spans") == 0) {
        return bench_message_span_scanning();
    }
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("server_tokens", test_server_tokens);
    t.test("server_prompt_cache_disk", test_server_prompt_cache_disk);
    t.test("utf8",          test_utf8);
    t.test("sse",           test_sse);
    t.test("json_helpers",  test_json_helpers);
    t.test("numeric_tokenize", test_numeric_tokenize);
    t.test("completion_probabilities", test_completion_probabilities);
    t.test("prometheus_metrics", test_prometheus_metrics);
    t.test("generation_settings", test_generation_settings);
    t.test("schema_fields", test_schema_fields);
    t.test("gbnf_literal_bytes", test_gbnf_literal_bytes);
    t.test("gbnf_optional_suffixes", test_gbnf_optional_suffixes);
    t.test("gbnf_pattern_rollback", test_gbnf_pattern_rollback);
    t.test("message_span_scanning", test_message_span_scanning);
    t.test("trie_insertion", test_trie_insertion);
    t.test("empty_detokenize", [](testing & t) {
        t.assert_true("empty token list yields empty bytes", tokens_to_str(static_cast<const llama_vocab *>(nullptr), {}).empty());
    });
    t.test("prompt_shapes",   test_prompt_shapes);
    t.test("lora_helpers",  test_lora_helpers);
    t.test("server_prompt_reuse", test_server_prompt_reuse);
    t.test("server_pipe",   test_server_pipe);
    t.test("server_response_terminate", test_server_response_terminate);
    t.test("decision_escape", test_decision_escape);
    t.test("rerank_template", test_rerank_template);
    t.test("rerank_response", test_rerank_response);
    t.test("decision_class_scores", test_decision_class_scores);
    t.test("decision_ocr_jev_validation", test_decision_ocr_jev_validation);
    t.test("decision_media_fields", test_decision_media_fields);
    t.test("decision_depth",  test_decision_depth);
    t.test("decision_media_order", test_decision_media_order);
    t.test("glob_match",      test_glob_match);
    t.test("dry_sequence_breakers", test_dry_sequence_breakers);
    t.test("dry_breaker_limits", test_dry_breaker_limits);
    t.test("stop_strings",    test_stop_strings);
    t.test("chat_utf8_tool_fields", test_chat_utf8_tool_fields);
    t.test("chat_result_deltas", test_chat_result_deltas);
    t.test("speech_convert",  test_speech_convert);
    t.test("anthropic_text_content", test_anthropic_text_content);
    t.test("pcm_f32_to_s16",  test_pcm_f32_to_s16);
    t.test("media_base64",    test_media_base64);
    t.test("base64_output",   test_base64_output);
    t.test("embedding_response", test_embedding_response);
    t.test("json_arrays",      test_json_arrays);
    t.test("token_piece_response", test_token_piece_response);

    return t.summary();
}
