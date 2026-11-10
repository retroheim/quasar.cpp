// ggml_cpu_iqk_mul_mat_moe (ik_llama.cpp iqk MoE kernel) against one vec_dot per (row, token, slot)
//
// Covers skipped slots (negative ids, NULL experts), partial row ranges, top_k > 1 with repeated experts within a
// token, more tokens than one 16-column tile, and the ik_llama.cpp types plus the k-quants and i-quants that use the
// tile path. The tile kernel runs at every column count here, whatever its IQK_MIN_COLS threshold.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static bool run(ggml_type type, int n_expert, int n_rows, int n_tokens, int top_k, int ir0, int ir1, std::mt19937 & rng) {
    const int K = 512;
    const auto * tc = ggml_get_type_traits_cpu(type);
    const ggml_type vt = tc->vec_dot_type;
    const size_t rs  = ggml_row_size(type, K);
    const size_t ars = ggml_row_size(vt, K);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w((size_t) n_rows*K);
    std::vector<std::vector<uint8_t>> experts(n_expert);
    std::vector<const void *> as(n_expert);
    const std::vector<float> imatrix(K, 1.0f);
    const float * qw = ggml_quantize_requires_imatrix(type) ? imatrix.data() : nullptr;
    for (int e = 0; e < n_expert; ++e) {
        for (auto & v : w) v = nd(rng);
        experts[e].resize(rs*n_rows);
        ggml_quantize_chunk(type, w.data(), experts[e].data(), 0, n_rows, K, qw);
        as[e] = (e % 5 == 3) ? nullptr : experts[e].data(); // some experts are not resident
    }

    std::vector<float> a((size_t) n_tokens*K);
    for (auto & v : a) v = nd(rng);
    std::vector<uint8_t> aq(ars*n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        ggml_get_type_traits_cpu(vt)->from_float(a.data() + (size_t) t*K, aq.data() + t*ars, K);
    }

    std::uniform_int_distribution<int> pick(-1, n_expert - 1);
    std::vector<int32_t> ids((size_t) n_tokens*top_k);
    for (auto & id : ids) id = pick(rng);

    const float sentinel = 12345.0f;
    std::vector<float> out((size_t) n_tokens*top_k*n_rows, sentinel);
    const size_t dst_k = n_rows*sizeof(float);
    const size_t dst_t = top_k*dst_k;
    if (!ggml_cpu_iqk_mul_mat_moe(type, K, rs, ir0, ir1, as.data(), n_expert, ids.data(), n_tokens, top_k, top_k,
                aq.data(), ars, out.data(), dst_t, dst_k)) {
        printf("  %-8s: no iqk MoE kernel in this build, skipped\n", ggml_type_name(type));
        return true;
    }

    double max_err = 0.0;
    int bad = 0;
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int e = ids[t*top_k + k];
            const bool active = e >= 0 && as[e] != nullptr;
            for (int r = 0; r < n_rows; ++r) {
                const float got = out[((size_t) t*top_k + k)*n_rows + r];
                if (!active || r < ir0 || r >= ir1) {
                    if (got != sentinel) {
                        ++bad;
                    }
                    continue;
                }
                float ref;
                tc->vec_dot(K, &ref, 0, (const char *) as[e] + r*rs, 0, aq.data() + t*ars, 0, 1);
                const double err = std::fabs(got - ref) / (1.0 + std::fabs(ref));
                max_err = std::max(max_err, err);
                if (err > 1e-4) {
                    ++bad;
                }
            }
        }
    }
    printf("  %-8s experts=%d tokens=%d top_k=%d rows=[%d,%d): max rel err %.2e, %s\n", ggml_type_name(type),
            n_expert, n_tokens, top_k, ir0, ir1, max_err, bad ? "FAIL" : "ok");
    return bad == 0;
}

int main() {
    ggml_cpu_init();
    std::mt19937 rng(1234);

    const ggml_type types[] = {
        GGML_TYPE_Q6_0, GGML_TYPE_IQ2_K, GGML_TYPE_IQ3_K, GGML_TYPE_IQ4_K, GGML_TYPE_IQ5_K, GGML_TYPE_IQ6_K,
        GGML_TYPE_IQ4_KS, GGML_TYPE_IQ2_KS, GGML_TYPE_IQ4_KSS, GGML_TYPE_IQ5_KS, GGML_TYPE_IQ3_KS, GGML_TYPE_IQ2_KL,
        GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS,
        GGML_TYPE_Q3_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,
    };

    bool ok = true;
    for (ggml_type type : types) {
        ok &= run(type, 8, 40, 37, 2, 0, 40, rng);  // > one 16-token tile per expert, partial last row tile
        ok &= run(type, 6, 33, 5, 4, 7, 29, rng);   // partial row range, wide top_k (repeated experts)
        ok &= run(type, 3, 16, 1, 1, 0, 16, rng);   // single token decode
    }

    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
