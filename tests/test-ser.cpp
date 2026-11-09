// smart expert reduction graph (src/llama-ser.cpp) on the CPU backend:
// weights and ids of the dropped slots, and the weighted MoE sum with skipped (-1) and reused ids

#include "llama-ser.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <vector>

static constexpr int64_t K        = 8;
static constexpr int64_t N_TOKENS = 4;
static constexpr int64_t N_EXPERT = 16;
static constexpr int64_t N_IN     = 12;
static constexpr int64_t N_OUT    = 6;

struct ser_case {
    int   min_experts;
    float thresh;
};

static int run_case(ggml_backend_t backend, const ser_case & c, bool skip_ids) {
    ggml_init_params ip = { 64*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * scores = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K, N_TOKENS);
    ggml_tensor * ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, N_TOKENS);
    ggml_tensor * as     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_IN, N_OUT, N_EXPERT);
    ggml_tensor * x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_IN, 1, N_TOKENS);
    for (ggml_tensor * t : { scores, ids, as, x }) {
        ggml_set_input(t);
    }

    const llama_ser_result r = llama_ser_build(ctx, scores, scores, ids, c.min_experts, c.thresh, skip_ids);
    ggml_tensor * ids_mm = skip_ids ? r.ids_skip : r.ids_reuse;
    ggml_tensor * out = ggml_mul_mat_id(ctx, as, x, ids_mm);   // [N_OUT, K, N_TOKENS]
    out = ggml_mul(ctx, out, r.weights);
    out = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, out, 1, 0, 2, 3))); // [1, N_OUT, N_TOKENS]

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf, r.weights);
    ggml_build_forward_expand(gf, ids_mm);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "alloc failed\n");
        ggml_free(ctx);
        return 1;
    }

    // scores are sorted per token, with different shapes of the tail
    std::vector<float>   sv(K*N_TOKENS);
    std::vector<int32_t> iv(K*N_TOKENS);
    for (int64_t t = 0; t < N_TOKENS; ++t) {
        for (int64_t i = 0; i < K; ++i) {
            float s;
            switch (t) {
                case 0:  s = 0.40f*std::pow(0.6f, (float) i); break;  // steep
                case 1:  s = 0.20f - 0.01f*i;                 break;  // flat
                case 2:  s = i == 0 ? 0.90f : 0.001f/(i + 1); break;  // one dominant expert
                default: s = 0.125f;                          break;  // all equal
            }
            sv[t*K + i] = s;
            iv[t*K + i] = (int32_t) ((t*5 + i*3 + 1) % N_EXPERT); // distinct per token
        }
    }
    std::vector<float> av(N_IN*N_OUT*N_EXPERT), xv(N_IN*N_TOKENS);
    for (size_t i = 0; i < av.size(); ++i) av[i] = std::sin(0.37f*i) * 0.5f;
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(0.53f*i);
    ggml_backend_tensor_set(scores, sv.data(), 0, ggml_nbytes(scores));
    ggml_backend_tensor_set(ids,    iv.data(), 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(as,     av.data(), 0, ggml_nbytes(as));
    ggml_backend_tensor_set(x,      xv.data(), 0, ggml_nbytes(x));

    ggml_backend_graph_compute(backend, gf);

    std::vector<float>   wv(K*N_TOKENS), ov(N_OUT*N_TOKENS);
    std::vector<int32_t> mv(K*N_TOKENS);
    ggml_backend_tensor_get(r.weights, wv.data(), 0, ggml_nbytes(r.weights));
    ggml_backend_tensor_get(ids_mm,    mv.data(), 0, ggml_nbytes(ids_mm));
    ggml_backend_tensor_get(out,       ov.data(), 0, ggml_nbytes(out));

    int rc = 0;
    for (int64_t t = 0; t < N_TOKENS; ++t) {
        std::vector<float> ref(N_OUT, 0.0f);
        for (int64_t i = 0; i < K; ++i) {
            const float s0   = sv[t*K];
            const bool  keep = i < c.min_experts || sv[t*K + i] >= c.thresh*s0;
            const float want_w = keep ? sv[t*K + i] : 0.0f;
            const int32_t want_id = keep ? iv[t*K + i] : (skip_ids ? -1 : iv[t*K]);
            if (wv[t*K + i] != want_w || mv[t*K + i] != want_id) {
                fprintf(stderr, "  FAIL min=%d t=%g skip=%d token %d slot %d: weight %g (want %g) id %d (want %d)\n",
                        c.min_experts, c.thresh, (int) skip_ids, (int) t, (int) i, wv[t*K + i], want_w, mv[t*K + i], want_id);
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
                fprintf(stderr, "  FAIL min=%d t=%g skip=%d token %d out %d: %g (want %g)\n",
                        c.min_experts, c.thresh, (int) skip_ids, (int) t, (int) o, ov[t*N_OUT + o], ref[o]);
                rc = 1;
            }
        }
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
        for (bool skip : { false, true }) {
            n_fail += run_case(backend, c, skip);
            n_run++;
        }
    }
    ggml_backend_free(backend);

    printf("test-ser: %d/%d cases passed\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}
