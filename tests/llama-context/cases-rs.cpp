// recurrent state cases

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include "../../src/llama-ext.h" // llama_arch_from_string

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

// roll back multiple sequences, then replay them in a single batch whose per-seq token count exceeds n_ubatch: each
// seq's replay spans several ubatches while its rollback restore is still pending. Compared against a reference context
// that never advanced past the rollback point and decodes the identical replay batch. Only the first replayed token of
// each seq is compared.
struct case_multi_seq_split_replay : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "replay"; }

    const char * description() const override {
        return "replay rolled-back sequences in a batch wider than n_ubatch, against a reference context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_seqs     = 2;
        constexpr uint32_t  n_ubatch   = 16;
        constexpr uint32_t  n_prompt   = 20;
        constexpr uint32_t  n_rollback = 3;
        constexpr uint32_t  n_replay   = 40; // > n_ubatch so each seq spans multiple ubatches
        constexpr llama_pos p0         = n_prompt - n_rollback;

        // both contexts have the same layout, only what they decode differs
        const auto make_ctx_multi = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 512;
            opts.n_batch    = 256;
            opts.n_ubatch   = n_ubatch;
            opts.n_seq_max  = n_seqs;
            opts.n_rs_seq   = 8;
            opts.kv_unified = 0;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_roll = make_ctx_multi();
        llama_context_ptr ctx_ref  = make_ctx_multi();
        if (!ctx_roll || !ctx_ref) {
            return case_result::fail();
        }

        if (llama_n_rs_seq(ctx_roll.get()) < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        const auto tok = [&](uint32_t seq, llama_pos pos) {
            return gen_token(n_vocab, (llama_seq_id) seq, pos);
        };

        bool ok = true;

        // keep the anchor at p0 - 1 when rolling back the tail
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);

            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) n_prompt);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) p0);

            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0, -1);

            // a second partial removal while one is pending must be refused
            ok = ok && !llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0 - 1, -1);
        }
        CTX_REQUIRE(ok, "the multi-seq prefill / rollback failed");

        // all seqs replay in a single batch
        const auto decode_replay = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (uint32_t s = 0; s < n_seqs; ++s) {
                for (uint32_t i = 0; i < n_replay; ++i) {
                    const llama_pos pos = p0 + (llama_pos) i;
                    batch.add(tok(s, pos), pos, (llama_seq_id) s, true);
                }
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        ok = decode_replay(ctx_roll.get()) && decode_replay(ctx_ref.get());
        CTX_REQUIRE(ok, "the multi-seq replay decode failed");

        // the first replayed token of each seq reads the state right after the rollback, so its
        //   logits should match; the later tokens are not compared because small state
        //   differences at the start grow with each replayed token
        // random dummy models can still drift up to ~1.7e-5, so the bound is 1e-4
        constexpr float nmse_eps = 1e-4f;

        logits_diff diff;
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t i = s*n_replay; // first replayed token of this seq

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), i);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  i);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing multi-seq logits at index %u\n", __func__, i);
                return case_result::fail();
            }

            diff.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(diff.nmse() <= nmse_eps,
                "multi-seq split replay logits mismatch (max diff " + std::to_string(diff.diff_max) +
                ", nmse " + std::to_string(diff.nmse()) + ", first difference at index " + std::to_string(diff.i_first) + ")");

        TLOG_INF("%s: multi-seq split replay matched (max diff %g, nmse %g)\n", __func__, (double) diff.diff_max, diff.nmse());

        // the replay above can leave the 2 contexts in slightly different states, and the tail
        //   below assumes they start from the same state - so copy the roll state into ref
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            std::vector<uint8_t> state;

            ok = ok && get_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, state);
            ok = ok && set_seq_state(ctx_ref.get(),  (llama_seq_id) s, 0, state);

            // do a second round of state save/load to negate any SWA-positioning effects
            if (ok) {
                std::vector<uint8_t> restored;
                ok = ok && get_seq_state(ctx_ref.get(), (llama_seq_id) s, 0, restored);

                // what was loaded into ref must come back out bit-identical
                CTX_REQUIRE(ok && state == restored,
                        "the seq " + std::to_string(s) + " state did not round-trip bit-exact (sizes " +
                        std::to_string(state.size()) + "/" + std::to_string(restored.size()) + ")");

                ok = ok && set_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, restored);
            }
        }
        CTX_REQUIRE(ok, "the multi-seq state copy failed");

        // seq-1-only decodes must be independent of seq 0's content: diverge seq 0
        //   in ctx_ref only, then compare identical seq-1-only continuations
        constexpr uint32_t n_tail = 4;

        {
            common_batch batch_tail(ctx_ref.get());
            for (uint32_t i = 0; i < n_tail; ++i) {
                const llama_pos pos = p0 + (llama_pos) (n_replay + i);
                batch_tail.add(tok(0, pos + 7), pos, 0, false);
            }
            ok = llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch_tail.get()) == 0;
        }

        logits_diff diff_tail;
        for (uint32_t i = 0; i < n_tail && ok; ++i) {
            const llama_pos pos = p0 + (llama_pos) (n_replay + i);
            ok = decode_one(ctx_roll.get(), tok(1, pos), pos, 1) &&
                 decode_one(ctx_ref.get(),  tok(1, pos), pos, 1);
            if (!ok) {
                break;
            }

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), 0);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  0);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing tail logits at step %u\n", __func__, i);
                return case_result::fail();
            }

            diff_tail.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(ok && diff_tail.nmse() <= 0.0f,
                "a seq-1-only decode leaked the state of seq 0 (nmse " + std::to_string(diff_tail.nmse()) + ")");

        TLOG_INF("%s: seq-1-only decode is independent of seq 0 (max diff %g, nmse %g)\n",
                __func__, (double) diff_tail.diff_max, diff_tail.nmse());

        return case_result::pass();
    }
};

// save a rolled-back single-seq state, restore it into a fresh and into a dirty context, and
// verify exact logit matches on replay
struct case_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback"; }

    const char * description() const override {
        return "a rolled-back recurrent state restores into fresh and dirty contexts with identical replay";
    }

    case_result run(model_run & mr) const override {
        const llama_vocab * vocab   = llama_model_get_vocab(mr.model);
        const int           n_vocab = llama_vocab_n_tokens(vocab);

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_src = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        if (!ctx_src || !ctx_dst) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        constexpr uint32_t n_rollback = 3;
        if (n_rs_seq < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        llama_tokens tokens;
        if (!mr.has_vocab()) {
            tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        } else {
            tokens = common_tokenize(ctx_src.get(), "The quick brown fox jumps over the lazy dog", true);
        }
        if (tokens.empty()) {
            TLOG_ERR("%s: not enough prompt tokens\n", __func__);
            return case_result::fail();
        }
        tokens.resize(n_rs_seq + 1, tokens.back());

        const llama_pos rollback_pos = (llama_pos) tokens.size() - n_rollback;

        // Decode the full prompt on the source, then roll back three positions.
        // Replaying them crosses DSV4's ratio-4 compressor boundary.
        // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
        if (!decode_tokens(ctx_src.get(), tokens)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: rollback failed\n", __func__);
            return case_result::fail();
        }

        // Save the rolled-back state and restore it into a fresh context.
        common_prompt_checkpoint ckpt;
        ckpt.update_tgt(ctx_src.get(), 0, 0);
        ckpt.load_tgt(ctx_dst.get(), 0, 0);

        // exact match - the same context configuration replaying the same tokens
        constexpr float nmse_eps = 0.0;

        std::vector<std::vector<float>> logits_src_replay(n_rollback);
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src.get(), tokens[pos], pos) ||
                !decode_one(ctx_dst.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_src = llama_get_logits_ith(ctx_src.get(), 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            logits_src_replay[i].assign(logits_src, logits_src + n_vocab);

            const logits_diff diff = compare_logits(logits_src, logits_dst, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "replay logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        // the replay ran in single-token ubatches, which hold no snapshot that deep
        CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1) &&
                    !llama_memory_seq_rm(llama_get_memory(ctx_dst.get()), 0, rollback_pos, -1),
                "a rollback past the snapshots of single-token ubatches was accepted");

        // Repeat the load into a context that already has its own rollback state:
        // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
        // non-zero at load time. The restore must wipe that state and still match.
        llama_context_ptr ctx_dirty = make_rs_ctx();
        if (!ctx_dirty) {
            return case_result::fail();
        }

        llama_tokens noise = tokens;
        for (auto & tok : noise) {
            tok = (tok + 1) % n_vocab;
            if (tok < 0) {
                tok = 0;
            }
        }
        if (!decode_tokens(ctx_dirty.get(), noise)) {
            TLOG_ERR("%s: failed to decode the dirty prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: dirty rollback failed\n", __func__);
            return case_result::fail();
        }

        ckpt.load_tgt(ctx_dirty.get(), 0, 0);

        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_dirty.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: dirty replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_dirty = llama_get_logits_ith(ctx_dirty.get(), 0);
            if (logits_dirty == nullptr) {
                TLOG_ERR("%s: missing dirty logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(logits_src_replay[i].data(), logits_dirty, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "dirty-ctx logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        TLOG_INF("%s: recurrent rollback checkpoint restored successfully\n", __func__);

        return case_result::pass();
    }
};

// after a ubatch of n tokens, probe rollbacks from deepest to shallowest: every rollback past the
// snapshots that ubatch guarantees is refused and the deepest guaranteed one is accepted
struct case_rollback_bound : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_bound"; }

    const char * description() const override {
        return "seq_rm accepts exactly the rollbacks whose snapshots the last ubatch wrote";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);

        // the DSV4 cache rebuilds snapshot d from the state before the ubatch, so d <= n is exact;
        // the recurrent memory gets snapshots 0..n-1 from ggml_gated_delta_net, only for n <= n_rs_seq + 1
        const bool from_ubatch_start = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41;

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_batch   = 64;
            opts.n_ubatch  = 64;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx = make_ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        for (const uint32_t n : { 1u, 2u, n_rs_seq + 1, n_rs_seq + 2 }) {
            const uint32_t r_max = from_ubatch_start ? std::min(n, n_rs_seq) : (n <= n_rs_seq + 1 ? n - 1 : 0);

            ctx = make_ctx();
            if (!ctx) {
                return case_result::fail();
            }

            const llama_pos pos_end = n_prefix + (llama_pos) n;

            CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, n_prefix) &&
                        decode_gen(ctx.get(), n_vocab, 0, n_prefix, pos_end),
                    "the prefix / ubatch decode failed");

            for (uint32_t r = n_rs_seq + 1; r > r_max; --r) {
                CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r, -1),
                        "rollback " + std::to_string(r) + " after a " + std::to_string(n) + "-token ubatch was accepted");
            }

            if (r_max > 0) {
                CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r_max, -1),
                        "rollback " + std::to_string(r_max) + " after a " + std::to_string(n) + "-token ubatch was refused");
            }
        }

        TLOG_INF("%s: rollback bounds hold for ubatches of 1, 2, %u and %u tokens\n", __func__, n_rs_seq + 1, n_rs_seq + 2);

        return case_result::pass();
    }
};

// decode a prompt into seq 0, share its cells with a second sequence, then keep decoding both
struct case_shared_seq_reserve : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "shared"; }

    const char * description() const override {
        return "sequences sharing cells keep decoding correctly after a seq_cp";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the shared-seq batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t n_seqs     = 2;
        constexpr uint32_t n_prompt   = 128;
        constexpr uint32_t n_continue = 32;

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_batch    = 256;
        opts.n_ubatch   = 64;
        opts.n_seq_max  = n_seqs;
        opts.kv_unified = 1; // only a unified cache shares cells on seq_cp

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) n_prompt)) {
            TLOG_ERR("%s: prompt decode failed\n", __func__);
            return case_result::fail();
        }

        // this is what llama-batched-bench does for -pps
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);

        for (uint32_t i = 0; i < n_continue; ++i) {
            const llama_pos pos = (llama_pos) (n_prompt + i);

            common_batch batch(ctx.get());
            for (uint32_t s = 0; s < n_seqs; ++s) {
                batch.add(gen_token(n_vocab, (llama_seq_id) s, pos), pos, (llama_seq_id) s, true);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "shared-seq decode failed at step " + std::to_string(i));

            for (uint32_t s = 0; s < n_seqs; ++s) {
                const float * logits = llama_get_logits_ith(ctx.get(), (int) s);
                if (logits == nullptr) {
                    TLOG_ERR("%s: missing shared-seq logits at index %u\n", __func__, s);
                    return case_result::fail();
                }

                bool finite = true;
                for (int t_ = 0; t_ < n_vocab; ++t_) {
                    finite = finite && std::isfinite(logits[t_]);
                }

                CTX_REQUIRE(finite, "non-finite shared-seq logit at step " + std::to_string(i) + ", seq " + std::to_string(s));
            }
        }

        TLOG_INF("%s: shared-seq decode succeeded (%u tokens after seq_cp)\n", __func__, n_continue*n_seqs);

        return case_result::pass();
    }
};

// decode, clear the memory without wiping it and decode again: the first ubatch after the clear reads zeroed states, the
// next ones read the states in place. Compared token by token against a fresh context.
struct case_clear : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "clear"; }

    const char * description() const override {
        return "decoding after a memory clear matches a fresh context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_ctx     = 64;
        opts.n_batch   = 32;
        opts.n_seq_max = 1;

        llama_context_ptr ctx     = mr.ctx(opts);
        llama_context_ptr ctx_ref = mr.ctx(opts);
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }

        CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, 16), "the prompt decode failed");

        llama_memory_clear(llama_get_memory(ctx.get()), false);

        for (llama_pos pos = 0; pos < 4; ++pos) {
            const llama_token tok = gen_token(n_vocab, 0, pos);

            std::vector<float> logits;
            std::vector<float> logits_ref;
            CTX_REQUIRE(decode_one(ctx.get(), tok, pos) && decode_one(ctx_ref.get(), tok, pos) &&
                        get_current_logits(ctx.get(), logits) && get_current_logits(ctx_ref.get(), logits_ref),
                    "the replay decode failed at pos " + std::to_string(pos));

            const logits_diff diff = compare_logits(logits.data(), logits_ref.data(), logits.size());
            CTX_REQUIRE(diff.nmse() <= NMSE_THRESHOLD,
                    "decoding after a clear differs from a fresh context at pos " + std::to_string(pos) +
                    " (nmse " + std::to_string(diff.nmse()) + ")");
        }

        return case_result::pass();
    }
};

// replay with several sequences is off by default outside CUDA: turn it on for the cases that are about it
struct replay_multi_scope {
    const bool was_set = std::getenv("LLAMA_GDN_REPLAY_MULTI") != nullptr;

    static void set(const char * value) {
#if defined(_WIN32)
        _putenv_s("LLAMA_GDN_REPLAY_MULTI", value); // an empty value removes the variable
#else
        if (*value) {
            setenv("LLAMA_GDN_REPLAY_MULTI", value, 1);
        } else {
            unsetenv("LLAMA_GDN_REPLAY_MULTI");
        }
#endif
    }

    replay_multi_scope()  { if (!was_set) { set("1"); } }
    ~replay_multi_scope() { if (!was_set) { set("");  } }
};

// seq_keep drops the other sequences: their pending replay records must not be applied to the states that reuse them
struct case_seq_keep : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "seq_keep"; }

    const char * description() const override {
        return "a sequence dropped by seq_keep restarts like in a fresh context";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "needs two sequences";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        const replay_multi_scope replay_multi;

        ctx_opts opts;
        opts.n_ctx     = 64;
        opts.n_batch   = 32;
        opts.n_seq_max = 2;
        opts.n_rs_seq  = 8; // a rollback needs a last decode of at most n_rs_seq + 1 tokens

        llama_context_ptr ctx     = mr.ctx(opts);
        llama_context_ptr ctx_ref = mr.ctx(opts);
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }

        CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 1, 0, 8), "the prompt decode failed");

        // leave a rollback pending where the model supports one, dropping the sequence has to forget it
        llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, 6, -1);
        llama_memory_seq_keep(llama_get_memory(ctx.get()), 0);

        for (llama_pos pos = 0; pos < 4; ++pos) {
            const llama_token tok = gen_token(n_vocab, 1, pos);

            std::vector<float> logits;
            std::vector<float> logits_ref;
            CTX_REQUIRE(decode_one(ctx.get(), tok, pos, 1) && decode_one(ctx_ref.get(), tok, pos, 1) &&
                        get_current_logits(ctx.get(), logits) && get_current_logits(ctx_ref.get(), logits_ref),
                    "the decode failed at pos " + std::to_string(pos));

            const logits_diff diff = compare_logits(logits.data(), logits_ref.data(), logits.size());
            CTX_REQUIRE(diff.nmse() <= NMSE_THRESHOLD,
                    "the dropped sequence differs from a fresh context at pos " + std::to_string(pos) +
                    " (nmse " + std::to_string(diff.nmse()) + ")");
        }

        return case_result::pass();
    }
};

// decode one batch for two forked sequences at once, so that they share a cell, then continue the second one alone
struct case_shared_batch : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "shared_batch"; }

    const char * description() const override {
        return "a sequence decoded together with another one continues like alone";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "needs two sequences";
        }
        if (llama_model_is_recurrent(mr.model)) {
            return "a purely recurrent memory cannot decode a token shared by two sequences";
        }
        char arch_name[64] = {0};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        if (llama_arch_from_string(arch_name) == LLM_ARCH_QWEN4EXP) {
            return "the PLE n-gram embeddings cannot take a token shared by two sequences";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        const replay_multi_scope replay_multi;

        ctx_opts opts;
        opts.n_ctx      = 64;
        opts.n_batch    = 32;
        opts.n_seq_max  = 2;
        opts.n_rs_seq   = 8; // a rollback needs a last decode of at most n_rs_seq + 1 tokens
        opts.kv_unified = 1;

        llama_context_ptr ctx     = mr.ctx(opts);
        llama_context_ptr ctx_ref = mr.ctx(opts);
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }

        common_batch batch(ctx.get());
        common_batch batch_ref(ctx_ref.get());
        for (llama_pos pos = 0; pos < 8; ++pos) {
            batch.add(gen_token(n_vocab, 0, pos), pos, 0, false);
            batch_ref.add(gen_token(n_vocab, 0, pos), pos, 1, false);
        }
        CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 &&
                    llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch_ref.get()) == 0,
                "the prompt decode failed");

        // fork while a rollback is pending, then one token for both sequences at once: it has to consume the rollback
        // and leave the replay records to both of them
        llama_memory_t mem = llama_get_memory(ctx.get());
        const bool rolled_back = llama_memory_seq_rm(mem, 0, 6, -1); // false: the model cannot roll back
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        if (rolled_back) {
            CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 1, 6, -1), "the rollback failed");
        }
        const llama_pos next = rolled_back ? 6 : 8;

        common_batch shared(ctx.get());
        common_batch shared_ref(ctx_ref.get());
        shared.add(gen_token(n_vocab, 1, next), next, 0, true);
        shared.add_seq(shared.size() - 1, 1);
        shared_ref.add(gen_token(n_vocab, 1, next), next, 1, true);
        CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, shared.get()) == 0 &&
                    llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, shared_ref.get()) == 0,
                "the shared decode after the rollback failed");

        for (llama_pos pos = next + 1; pos < next + 5; ++pos) {
            const llama_token tok = gen_token(n_vocab, 1, pos);

            std::vector<float> logits;
            std::vector<float> logits_ref;
            CTX_REQUIRE(decode_one(ctx.get(), tok, pos, 1) && decode_one(ctx_ref.get(), tok, pos, 1) &&
                        get_current_logits(ctx.get(), logits) && get_current_logits(ctx_ref.get(), logits_ref),
                    "the decode failed at pos " + std::to_string(pos));

            const logits_diff diff = compare_logits(logits.data(), logits_ref.data(), logits.size());
            // both contexts run the same computation here, and a lost replay record is off by less than NMSE_THRESHOLD
            CTX_REQUIRE(diff.nmse() <= 1e-9,
                    "the second sequence differs from one decoded alone at pos " + std::to_string(pos) +
                    " (nmse " + std::to_string(diff.nmse()) + ")");
        }

        return case_result::pass();
    }
};

// a later decode of two other sequences moves the cell of a sequence that can still roll back: the rollback window and
// its snapshots have to move with it. If a rollback is pending, that decode applies it and closes the window
struct case_moved_rollback : ctx_test {
    const bool pending;

    explicit case_moved_rollback(bool pending) : pending(pending) {}

    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return pending ? "moved_pending_rollback" : "moved_rollback"; }

    const char * description() const override {
        return pending ? "a sequence moved while a rollback is pending refuses a second one"
                       : "a sequence moved to another cell can still roll back";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "needs three sequences";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        const replay_multi_scope replay_multi;

        ctx_opts opts;
        opts.n_ctx      = 128;
        opts.n_batch    = 32;
        opts.n_seq_max  = 3;
        opts.n_rs_seq   = 8;
        opts.kv_unified = 1;

        llama_context_ptr ctx     = mr.ctx(opts);
        llama_context_ptr ctx_ref = mr.ctx(opts);
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }

        // cells 0, 1, 2 hold sequences 1, 0, 2
        CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 1, 0, 4) && decode_gen(ctx.get(), n_vocab, 0, 0, 4) &&
                    decode_gen(ctx.get(), n_vocab, 2, 0, 4),
                "the prompt decodes failed");
        // 8 tokens in one ubatch, so that this cell can roll back further than the cells it moves through
        common_batch last(ctx.get());
        common_batch last_ref(ctx_ref.get());
        for (llama_pos pos = 4; pos < 12; ++pos) {
            last.add(gen_token(n_vocab, 0, pos), pos, 0, false);
            last_ref.add(gen_token(n_vocab, 0, pos), pos, 0, false);
        }
        CTX_REQUIRE(decode_gen(ctx_ref.get(), n_vocab, 0, 0, 4) &&
                    llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, last.get()) == 0 &&
                    llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, last_ref.get()) == 0,
                "the decode to roll back failed");

        // the next position of sequence 0
        const llama_pos p0 = pending ? 10 : 6;
        if (pending) {
            if (!llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, p0, -1)) {
                return case_result::skip("the model cannot roll back");
            }
            CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, p0, -1), "the rollback failed");
        }

        // one token for sequences 2 and 1: they become neighbors and sequence 0 moves out of their way
        common_batch batch(ctx.get());
        batch.add(gen_token(n_vocab, 2, 4), 4, 2, true);
        batch.add(gen_token(n_vocab, 1, 4), 4, 1, true);
        CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "the decode failed");

        if (pending) {
            // the snapshots are still counted from the position before the first rollback
            CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, p0 - 2, -1),
                    "a second rollback was accepted after the first one was applied");
        } else {
            if (!llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), 0, p0, -1)) {
                return case_result::skip("the model cannot roll back");
            }
            CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, p0, -1), "the moved sequence cannot roll back");
        }

        for (llama_pos pos = p0; pos < p0 + 4; ++pos) {
            const llama_token tok = gen_token(n_vocab, 0, pos);

            std::vector<float> logits;
            std::vector<float> logits_ref;
            CTX_REQUIRE(decode_one(ctx.get(), tok, pos, 0) && decode_one(ctx_ref.get(), tok, pos, 0) &&
                        get_current_logits(ctx.get(), logits) && get_current_logits(ctx_ref.get(), logits_ref),
                    "the decode failed at pos " + std::to_string(pos));

            const logits_diff diff = compare_logits(logits.data(), logits_ref.data(), logits.size());
            CTX_REQUIRE(diff.nmse() <= 1e-9,
                    "the moved sequence differs from one that stayed at pos " + std::to_string(pos) +
                    " (nmse " + std::to_string(diff.nmse()) + ")");
        }

        return case_result::pass();
    }
};

// decode draft-sized batches of changing groups of sequences with a partial rollback after most of them, fork one
// sequence while its rollback is pending, and move everything to a new context through the whole state. Every sequence
// must then match a context that only ever decoded the kept tokens of this sequence.
struct case_multi_seq_mix : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "mix"; }

    const char * description() const override {
        return "sequences that change batches, roll back, fork and move to a new context match separate contexts";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the mixed batches are multi-seq graphs";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        struct step {
            std::vector<llama_seq_id> seqs;
            int                       n_tokens;
            std::vector<int>          rollback; // per entry of seqs
            bool                      fork = false; // seq 0 -> seq 1
            bool                      save = false;
        };

        const std::vector<step> steps = {
            { { 0, 1 },    20, { 0, 0 } },
            { { 0, 1 },    4,  { 2, 1 } },
            { { 1, 0 },    4,  { 3, 0 } },
            { { 2 },       17, { 0 } },
            { { 0, 2 },    4,  { 1, 2 } },
            { { 0 },       3,  { 1 }, true },
            { { 0, 1 },    4,  { 0, 1 } },
            { { 1, 2 },    4,  { 0, 1 } },
            { { 2, 0, 1 }, 4,  { 3, 2, 1 } },
            { { 1 },       5,  { 4 } },
            { { 0, 1 },    4,  { 1, 1 }, false, true },
            { { 1, 0 },    4,  { 2, 0 } },
            { { 0, 1 },    1,  { 0, 0 } },
        };

        constexpr uint32_t n_seqs = 3;

        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_ctx      = 512;
        opts.n_batch    = 64;
        opts.n_ubatch   = 64;
        opts.n_seq_max  = n_seqs;
        opts.n_rs_seq   = 4;
        opts.kv_unified = 1;

        llama_context_ptr ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (llama_n_rs_seq(ctx.get()) < opts.n_rs_seq) {
            return case_result::skip("n_rs_seq is too small");
        }

        std::vector<llama_tokens> kept(n_seqs);

        for (size_t i = 0; i < steps.size(); ++i) {
            const step & st = steps[i];

            // the tokens depend on the step, so a rejected token is never decoded again at its position
            common_batch batch(ctx.get());
            for (const llama_seq_id s : st.seqs) {
                for (int j = 0; j < st.n_tokens; ++j) {
                    const llama_pos   pos = (llama_pos) kept[s].size();
                    const llama_token tok = gen_token(n_vocab, s + (llama_seq_id) (n_seqs * i), pos);
                    batch.add(tok, pos, s, false);
                    kept[s].push_back(tok);
                }
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "decode failed at step " + std::to_string(i));

            for (size_t k = 0; k < st.seqs.size(); ++k) {
                if (st.rollback[k] > 0) {
                    auto & tokens = kept[st.seqs[k]];
                    tokens.resize(tokens.size() - st.rollback[k]);
                    CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), st.seqs[k], (llama_pos) tokens.size(), -1),
                            "rollback refused at step " + std::to_string(i));
                }
            }

            if (st.fork) {
                CTX_REQUIRE(seq_rm(ctx.get(), 1), "seq 1 was not removed");
                llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
                kept[1] = kept[0];
            }

            if (st.save) {
                std::vector<uint8_t> state(llama_state_get_size(ctx.get()));
                CTX_REQUIRE(llama_state_get_data(ctx.get(), state.data(), state.size()) == state.size(), "state save failed");
                ctx = mr.ctx(opts);
                CTX_REQUIRE(ctx && llama_state_set_data(ctx.get(), state.data(), state.size()) == state.size(), "state load failed");
            }
        }

        const llama_token tok_last = gen_token(n_vocab, 0, 0);

        common_batch batch(ctx.get());
        for (uint32_t s = 0; s < n_seqs; ++s) {
            batch.add(tok_last, (llama_pos) kept[s].size(), (llama_seq_id) s, true);
        }
        CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "the last decode failed");

        for (uint32_t s = 0; s < n_seqs; ++s) {
            opts.n_seq_max = 1;

            llama_context_ptr  ctx_ref = mr.ctx(opts);
            std::vector<float> logits_ref;
            CTX_REQUIRE(ctx_ref && decode_seq(ctx_ref.get(), kept[s], 0, (llama_pos) kept[s].size(), 0, false) &&
                        decode_one(ctx_ref.get(), tok_last, (llama_pos) kept[s].size()) &&
                        get_current_logits(ctx_ref.get(), logits_ref), "the reference decode failed");

            const logits_diff diff = compare_logits(llama_get_logits_ith(ctx.get(), (int) s), logits_ref.data(), logits_ref.size());
            TLOG_INF("%s: seq %u, %zu tokens, nmse %g\n", __func__, s, kept[s].size(), diff.nmse());

            // other batch shapes than the reference: 2e-5 on CUDA, a lost or doubled update gives more than 1e-3
            CTX_REQUIRE(diff.nmse() <= 10*NMSE_THRESHOLD,
                    "seq " + std::to_string(s) + " differs from its own context (nmse " + std::to_string(diff.nmse()) + ")");
        }

        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_rs_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_rollback>());
    cases.push_back(std::make_unique<case_rollback_bound>());
    cases.push_back(std::make_unique<case_multi_seq_split_replay>());
    cases.push_back(std::make_unique<case_multi_seq_mix>());
    cases.push_back(std::make_unique<case_shared_seq_reserve>());
    cases.push_back(std::make_unique<case_clear>());
    cases.push_back(std::make_unique<case_seq_keep>());
    cases.push_back(std::make_unique<case_shared_batch>());
    cases.push_back(std::make_unique<case_moved_rollback>(false));
    cases.push_back(std::make_unique<case_moved_rollback>(true));

    return cases;
}
