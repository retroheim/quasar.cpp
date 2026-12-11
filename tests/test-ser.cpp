// smart expert reduction graph (src/llama-ser.cpp) on the CPU backend:
// weights and ids of the dropped slots, the weighted MoE sum with skipped (-1), repeated and spare ids,
// and the choice of the id mode per backend

#include "llama-ser.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <vector>

// llama-ser.cpp logs through llama_log_internal, which lives in libllama; this test links only ggml
void llama_log_internal(ggml_log_level, const char * format, ...);
void llama_log_internal(ggml_log_level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    va_end(args);
}

static constexpr int64_t K        = 8;
static constexpr int64_t N_TOKENS = 4;
static constexpr int64_t N_EXPERT = 16; // 2K: the last spare rank is the last expert
static constexpr int64_t N_IN     = 12;
static constexpr int64_t N_OUT    = 6;

struct ser_case {
    int   min_experts;
    float thresh;
};

// the router scores of the experts of one token; the shape of the top-K differs per token
static float router_score(int64_t t, int64_t e) {
    const int64_t i = (e * 5 + t * 3) % N_EXPERT; // a rank-like index, a different expert order per token
    if (i >= K) {
        return 0.002f + 0.0001f * (float) (N_EXPERT - i);
    }
    switch (t) {
        case 0:  return 0.40f * std::pow(0.6f, (float) i);            // steep
        case 1:  return 0.20f - 0.01f * (float) i;                    // flat
        case 2:  return i == 0 ? 0.90f : 0.001f / (float) (i + 1);    // one dominant expert
        default: return 0.125f;                                       // all equal
    }
}

static int run_case(ggml_backend_t backend, const ser_case & c, llama_ser_ids mode) {
    const char * mode_name = mode == LLAMA_SER_IDS_SKIP ? "skip" : mode == LLAMA_SER_IDS_DUP ? "dup" : "unique";

    ggml_init_params ip = { 64*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    // the graph of build_moe_ffn: sort the router scores, take the first K, gather their scores
    ggml_tensor * probs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EXPERT, N_TOKENS);
    ggml_tensor * as    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_IN, N_OUT, N_EXPERT);
    ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_IN, 1, N_TOKENS);
    for (ggml_tensor * t : { probs, as, x }) {
        ggml_set_input(t);
    }

    ggml_tensor * ids    = ggml_argsort_top_k(ctx, probs, K);
    ggml_tensor * sorted = ids->src[0];
    ggml_tensor * scores = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, N_EXPERT, N_TOKENS), ids);

    const llama_ser_result r = llama_ser_build(ctx, scores, scores, ids, sorted, c.min_experts, c.thresh, mode);
    ggml_tensor * out = ggml_mul_mat_id(ctx, as, x, r.ids);   // [N_OUT, K, N_TOKENS]
    out = ggml_mul(ctx, out, r.weights);
    out = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, out, 1, 0, 2, 3))); // [1, N_OUT, N_TOKENS]

    // read back after the compute: keep the allocator from reusing their memory
    for (ggml_tensor * t : { out, r.weights, r.ids, scores, ids, sorted }) {
        ggml_set_output(t);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf, r.weights);
    ggml_build_forward_expand(gf, r.ids);
    ggml_build_forward_expand(gf, scores);
    ggml_build_forward_expand(gf, ids);
    ggml_build_forward_expand(gf, sorted);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "alloc failed\n");
        ggml_free(ctx);
        return 1;
    }

    std::vector<float> pv(N_EXPERT*N_TOKENS), av(N_IN*N_OUT*N_EXPERT), xv(N_IN*N_TOKENS);
    for (int64_t t = 0; t < N_TOKENS; ++t) {
        for (int64_t e = 0; e < N_EXPERT; ++e) {
            pv[t*N_EXPERT + e] = router_score(t, e);
        }
    }
    for (size_t i = 0; i < av.size(); ++i) av[i] = std::sin(0.37f*i) * 0.5f;
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(0.53f*i);
    ggml_backend_tensor_set(probs, pv.data(), 0, ggml_nbytes(probs));
    ggml_backend_tensor_set(as,    av.data(), 0, ggml_nbytes(as));
    ggml_backend_tensor_set(x,     xv.data(), 0, ggml_nbytes(x));

    ggml_backend_graph_compute(backend, gf);

    std::vector<float>   sv(K*N_TOKENS), wv(K*N_TOKENS), ov(N_OUT*N_TOKENS);
    std::vector<int32_t> iv(K*N_TOKENS), mv(K*N_TOKENS), srt(N_EXPERT*N_TOKENS);
    ggml_backend_tensor_get(scores,    sv.data(),  0, ggml_nbytes(scores));
    for (int64_t t = 0; t < N_TOKENS; ++t) { // ids is a strided view of the sort
        ggml_backend_tensor_get(ids, iv.data() + t*K, t*ids->nb[1], K*sizeof(int32_t));
    }
    ggml_backend_tensor_get(sorted,    srt.data(), 0, ggml_nbytes(sorted));
    ggml_backend_tensor_get(r.weights, wv.data(),  0, ggml_nbytes(r.weights));
    ggml_backend_tensor_get(r.ids,     mv.data(),  0, ggml_nbytes(r.ids));
    ggml_backend_tensor_get(out,       ov.data(), 0, ggml_nbytes(out));

    int rc = 0;
    bool any_dup = false;
    for (int64_t t = 0; t < N_TOKENS; ++t) {
        std::vector<float> ref(N_OUT, 0.0f);
        int n_dropped = 0;
        for (int64_t i = 0; i < K; ++i) {
            const float s0   = sv[t*K];
            const bool  keep = i < c.min_experts || sv[t*K + i] >= c.thresh*s0;
            n_dropped += keep ? 0 : 1;
            const float want_w = keep ? sv[t*K + i] : 0.0f;
            int32_t want_id = iv[t*K + i];
            if (!keep) {
                want_id = mode == LLAMA_SER_IDS_SKIP ? -1 : mode == LLAMA_SER_IDS_DUP ? iv[t*K] : srt[t*N_EXPERT + K + i];
            }
            if (wv[t*K + i] != want_w || mv[t*K + i] != want_id) {
                fprintf(stderr, "  FAIL min=%d t=%g %s token %d slot %d: weight %g (want %g) id %d (want %d)\n",
                        c.min_experts, c.thresh, mode_name, (int) t, (int) i, wv[t*K + i], want_w, mv[t*K + i], want_id);
                rc = 1;
            }
            if (keep) {
                for (int64_t o = 0; o < N_OUT; ++o) {
                    float dot = 0.0f;
                    for (int64_t j = 0; j < N_IN; ++j) {
                        dot += av[(iv[t*K + i]*N_OUT + o)*N_IN + j] * xv[t*N_IN + j];
                    }
                    ref[o] += want_w*dot;
                }
            }
        }
        for (int64_t o = 0; o < N_OUT; ++o) {
            if (std::fabs(ov[t*N_OUT + o] - ref[o]) > 1e-5f*(1.0f + std::fabs(ref[o]))) {
                fprintf(stderr, "  FAIL min=%d t=%g %s token %d out %d: %g (want %g)\n",
                        c.min_experts, c.thresh, mode_name, (int) t, (int) o, ov[t*N_OUT + o], ref[o]);
                rc = 1;
            }
        }

        // a backend that keeps one slot per expert and token (CUDA mm_ids_helper) needs ids that never repeat
        std::vector<int32_t> row(mv.begin() + t*K, mv.begin() + (t + 1)*K);
        std::sort(row.begin(), row.end());
        const bool has_dup = std::adjacent_find(row.begin(), row.end(), [](int32_t a, int32_t b) { return a == b && a >= 0; }) != row.end();
        any_dup = any_dup || has_dup;
        if (mode == LLAMA_SER_IDS_UNIQUE && (has_dup || row.front() < 0 || row.back() >= N_EXPERT)) {
            fprintf(stderr, "  FAIL min=%d t=%g unique: token %d has a repeated or invalid id\n", c.min_experts, c.thresh, (int) t);
            rc = 1;
        }
        if (mode == LLAMA_SER_IDS_DUP && n_dropped > 0 && !has_dup) {
            fprintf(stderr, "  FAIL min=%d t=%g dup: token %d dropped %d slots but has no repeated id\n", c.min_experts, c.thresh, (int) t, n_dropped);
            rc = 1;
        }
    }
    if (mode == LLAMA_SER_IDS_DUP && !any_dup && c.thresh < 0.5f) {
        // sanity of the emulation: with this data the dup mode must produce repeated ids for some token
        fprintf(stderr, "  FAIL min=%d t=%g dup: no token produced a repeated id\n", c.min_experts, c.thresh);
        rc = 1;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return rc;
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) {
        fprintf(stderr, "no CPU backend\n");
        return 1;
    }

    const ser_case cases[] = { { 4, 0.2f }, { 6, 0.1f }, { 5, 0.3f }, { 0, 0.5f }, { 2, 0.88f }, { 7, 0.5f } };
    int n_fail = 0;
    int n_run  = 0;
    for (const ser_case & c : cases) {
        for (llama_ser_ids mode : { LLAMA_SER_IDS_DUP, LLAMA_SER_IDS_SKIP, LLAMA_SER_IDS_UNIQUE }) {
            n_fail += run_case(backend, c, mode);
            n_run++;
        }
    }

    // the mode follows what the backends of the schedule can do with the ids
    {
        const llama_ser_caps cpu = llama_ser_backend_caps(ggml_backend_get_device(backend));
        const llama_ser_caps cuda_like = { false, true  }; // a backend that takes repeated ids but not -1
        const llama_ser_caps no_ids    = { false, false }; // a backend that takes neither (Metal, SYCL, ... as far as is known)
        struct { const char * name; std::vector<llama_ser_caps> caps; bool offload; bool can_unique; llama_ser_ids want; } plan_cases[] = {
            { "cpu",                         { cpu },            false, true,  LLAMA_SER_IDS_SKIP   },
            { "cpu + vulkan-like",           { cpu, cpu },       false, true,  LLAMA_SER_IDS_SKIP   },
            { "cpu, offload",                { cpu },            true,  true,  LLAMA_SER_IDS_DUP    },
            { "cuda-like",                   { cuda_like },      false, true,  LLAMA_SER_IDS_DUP    },
            { "cuda-like + cpu",             { cuda_like, cpu }, false, true,  LLAMA_SER_IDS_DUP    },
            { "cuda-like, no sorted ids",    { cuda_like },      false, false, LLAMA_SER_IDS_DUP    },
            { "cuda-like, offload",          { cuda_like },      true,  true,  LLAMA_SER_IDS_DUP    },
            { "cuda-like + cpu, offload",    { cuda_like, cpu }, true,  true,  LLAMA_SER_IDS_DUP    },
            { "no-ids",                      { no_ids },         false, true,  LLAMA_SER_IDS_UNIQUE },
            { "no-ids + cpu",                { no_ids, cpu },    false, true,  LLAMA_SER_IDS_UNIQUE },
            { "no-ids, no sorted ids",       { no_ids },         false, false, LLAMA_SER_IDS_OFF    },
            { "no-ids, offload",             { no_ids },         true,  true,  LLAMA_SER_IDS_OFF    },
            { "no-ids + cpu, offload",       { no_ids, cpu },    true,  true,  LLAMA_SER_IDS_OFF    },
            { "no backend",                  { },                false, true,  LLAMA_SER_IDS_OFF    },
        };
        for (const auto & pc : plan_cases) {
            const llama_ser_ids got = llama_ser_pick_ids(pc.caps, pc.offload, pc.can_unique);
            n_run++;
            if (got != pc.want) {
                fprintf(stderr, "  FAIL plan %s: mode %d (want %d)\n", pc.name, (int) got, (int) pc.want);
                n_fail++;
            }
        }
        n_run++;
        if (!cpu.skip_ids || !cpu.dup_ids) {
            fprintf(stderr, "  FAIL the CPU backend must take -1 and repeated ids\n");
            n_fail++;
        }
        // the CUDA/HIP/MUSA builds advertise repeated and -1 ids
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            const char * rn = reg ? ggml_backend_reg_name(reg) : "";
            if (strcmp(rn, "CUDA") == 0 || strcmp(rn, "ROCm") == 0 || strcmp(rn, "MUSA") == 0) {
                n_run++;
                if (!llama_ser_backend_caps(dev).dup_ids || !llama_ser_backend_caps(dev).skip_ids) {
                    fprintf(stderr, "  FAIL %s must take repeated and -1 ids\n", ggml_backend_dev_name(dev));
                    n_fail++;
                }
            }
        }
    }
    ggml_backend_free(backend);

    printf("test-ser: %d/%d cases passed\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}
