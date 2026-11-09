#include "llama-ser.h"

#include <cstdlib>

llama_ser_result llama_ser_build(ggml_context * ctx, ggml_tensor * scores, ggml_tensor * weights, ggml_tensor * ids,
        int min_experts, float thresh, bool skip_ids) {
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
    ggml_tensor * id0 = ggml_cont(ctx, ggml_view_2d(ctx, idf, 1, n_tokens, idf->nb[1], 0));
    res.ids_reuse = ggml_cast(ctx, ggml_add(ctx, ggml_mul(ctx, ggml_sub(ctx, idf, id0), keep), id0), GGML_TYPE_I32);
    if (skip_ids) {
        res.ids_skip = ggml_cast(ctx, ggml_scale_bias(ctx, ggml_mul(ctx, ggml_scale_bias(ctx, idf, 1.0f, 1.0f), keep), 1.0f, -1.0f), GGML_TYPE_I32);
    }
    return res;
}

bool llama_ser_sched_skips_ids(ggml_backend_sched_t sched) {
    if (const char * env = std::getenv("LLAMA_SER_SKIP_IDS")) {
        if (env[0] != '\0') {
            return std::atoi(env) != 0;
        }
    }
    if (sched == nullptr) {
        return false;
    }
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_sched_get_backend(sched, i));
        if (dev == nullptr) {
            return false;
        }
        // CPU and accelerator devices run MUL_MAT_ID in ggml-cpu, which writes zero rows for -1 (ggml-cpu.c, repack.cpp)
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg == nullptr || ggml_backend_reg_get_proc_address(reg, "ggml_backend_mul_mat_id_skip_ids") == nullptr) {
            return false;
        }
    }
    return true;
}
