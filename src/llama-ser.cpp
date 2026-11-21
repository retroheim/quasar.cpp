#include "llama-ser.h"

#include "llama-impl.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>

llama_ser_result llama_ser_build(ggml_context * ctx, ggml_tensor * scores, ggml_tensor * weights, ggml_tensor * ids,
        ggml_tensor * sorted, int min_experts, float thresh, llama_ser_ids mode) {
    GGML_ASSERT(mode != LLAMA_SER_IDS_OFF);

    const int64_t k        = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    if (!ggml_is_contiguous(scores)) {
        scores = ggml_cont(ctx, scores);
    }
    ggml_tensor * s  = ggml_reshape_2d(ctx, scores, k, n_tokens);
    ggml_tensor * s0 = ggml_cont(ctx, ggml_view_2d(ctx, s, 1, n_tokens, s->nb[1], 0));

    // drop slot i if s[i] < thresh*s[0] and s[i] < s[min_experts-1] (scores are sorted, so the second test is i >= min_experts)
    ggml_tensor * drop = ggml_step(ctx, ggml_neg(ctx, ggml_sub(ctx, s, ggml_scale(ctx, s0, thresh))));
    if (min_experts > 0) {
        ggml_tensor * sk = ggml_cont(ctx, ggml_view_2d(ctx, s, 1, n_tokens, s->nb[1], (min_experts - 1)*s->nb[0]));
        drop = ggml_mul(ctx, drop, ggml_step(ctx, ggml_neg(ctx, ggml_sub(ctx, s, sk))));
    }
    ggml_tensor * keep = ggml_scale_bias(ctx, drop, -1.0f, 1.0f); // [k, n_tokens], 1 = keep

    llama_ser_result res;
    res.weights = ggml_mul(ctx, weights, ggml_reshape_3d(ctx, keep, 1, k, n_tokens));

    // ids are small integers, exact in F32
    ggml_tensor * idf = ggml_cast(ctx, ids, GGML_TYPE_F32);
    if (mode == LLAMA_SER_IDS_SKIP) {
        res.ids = ggml_cast(ctx, ggml_scale_bias(ctx, ggml_mul(ctx, ggml_scale_bias(ctx, idf, 1.0f, 1.0f), keep), 1.0f, -1.0f), GGML_TYPE_I32);
    } else if (mode == LLAMA_SER_IDS_UNIQUE) {
        GGML_ASSERT(sorted != nullptr && sorted->ne[0] >= 2*k && sorted->ne[1] == n_tokens);
        // ranks k..2k-1 of the sort: experts that are not selected, all different
        ggml_tensor * spare = ggml_cast(ctx, ggml_view_2d(ctx, sorted, k, n_tokens, sorted->nb[1], k*sorted->nb[0]), GGML_TYPE_F32);
        res.ids = ggml_cast(ctx, ggml_add(ctx, ggml_mul(ctx, ggml_sub(ctx, idf, spare), keep), spare), GGML_TYPE_I32);
    } else {
        ggml_tensor * id0 = ggml_cont(ctx, ggml_view_2d(ctx, idf, 1, n_tokens, idf->nb[1], 0));
        res.ids = ggml_cast(ctx, ggml_add(ctx, ggml_mul(ctx, ggml_sub(ctx, idf, id0), keep), id0), GGML_TYPE_I32);
    }
    return res;
}

llama_ser_caps llama_ser_backend_caps(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return { false, false };
    }
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
    if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
        return { true, true }; // ggml-cpu.c, repack.cpp: a negative id writes a zero row, rows are grouped per slot
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg != nullptr && ggml_backend_reg_get_proc_address(reg, "ggml_backend_mul_mat_id_skip_ids") != nullptr) {
        return { true, true };
    }
    if (reg != nullptr && ggml_backend_reg_get_proc_address(reg, "ggml_backend_mul_mat_id_dup_ids") != nullptr) {
        return { false, true }; // CUDA/HIP/MUSA since the linear MoE tiles of the MMQ (upstream #31047)
    }
    return { false, false };
}

llama_ser_ids llama_ser_pick_ids(const std::vector<llama_ser_caps> & caps, bool has_offload, bool can_unique, const char ** why) {
    bool all_skip = !caps.empty();
    bool all_dup  = !caps.empty();
    for (const llama_ser_caps & c : caps) {
        all_skip = all_skip && c.skip_ids;
        all_dup  = all_dup  && c.dup_ids;
    }
    if (!has_offload && all_skip) {
        return LLAMA_SER_IDS_SKIP;
    }
    // a repeated id re-reads an expert the token already uses, a spare expert costs one more (CUDA, Qwen3-30B-A3B: DUP
    // decodes 6% faster than UNIQUE), so DUP goes first when every backend takes it
    if (all_dup) {
        return LLAMA_SER_IDS_DUP;
    }
    if (!has_offload && !caps.empty() && can_unique) {
        return LLAMA_SER_IDS_UNIQUE;
    }
    if (why != nullptr) {
        *why = has_offload ?
            "the MoE cache / expert residency need valid expert ids without spare experts, and a backend cannot take a repeated expert id" :
            "a backend cannot skip expert ids and cannot take a repeated expert id, and the sorted expert ids are not available";
    }
    return LLAMA_SER_IDS_OFF;
}

llama_ser_ids llama_ser_plan(ggml_backend_sched_t sched, bool has_offload, bool can_unique) {
    std::vector<llama_ser_caps> caps;
    std::string unfit; // the first backend that takes neither -1 nor repeated ids
    if (sched != nullptr) {
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
            const llama_ser_caps c = llama_ser_backend_caps(backend ? ggml_backend_get_device(backend) : nullptr);
            caps.push_back(c);
            if (unfit.empty() && !c.skip_ids && !c.dup_ids) {
                unfit = backend ? ggml_backend_name(backend) : "unknown";
            }
        }
    }

    llama_ser_ids forced = LLAMA_SER_IDS_OFF;
    const char * env = std::getenv("LLAMA_SER_IDS");
    if (env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "skip") == 0) {
            forced = LLAMA_SER_IDS_SKIP;
        } else if (std::strcmp(env, "dup") == 0) {
            forced = LLAMA_SER_IDS_DUP;
        } else if (std::strcmp(env, "unique") == 0 && can_unique) {
            forced = LLAMA_SER_IDS_UNIQUE;
        }
    } else if ((env = std::getenv("LLAMA_SER_SKIP_IDS")) != nullptr && env[0] != '\0') {
        forced = std::atoi(env) != 0 ? LLAMA_SER_IDS_SKIP : LLAMA_SER_IDS_DUP;
    }
    if (forced != LLAMA_SER_IDS_OFF) {
        bool unsafe = false;
        for (const llama_ser_caps & c : caps) {
            unsafe = unsafe || (forced == LLAMA_SER_IDS_SKIP && !c.skip_ids) || (forced == LLAMA_SER_IDS_DUP && !c.dup_ids);
        }
        static std::atomic<bool> warned_forced(false);
        if (unsafe && !warned_forced.exchange(true)) {
            LLAMA_LOG_WARN("%s: LLAMA_SER_IDS forces a mode that a backend of the schedule (%s) does not take, expect wrong output\n",
                    __func__, unfit.empty() ? "mixed" : unfit.c_str());
        }
        return forced;
    }

    const char * why = nullptr;
    const llama_ser_ids mode = llama_ser_pick_ids(caps, has_offload, can_unique, &why);
    if (mode == LLAMA_SER_IDS_OFF) {
        static std::atomic<bool> warned(false);
        if (!warned.exchange(true)) {
            LLAMA_LOG_WARN("%s: smart expert reduction (-ser) is OFF: %s (backend: %s)\n", __func__, why,
                    unfit.empty() ? "mixed" : unfit.c_str());
        }
    }
    return mode;
}
