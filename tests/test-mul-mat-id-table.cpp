// MUL_MAT_ID with a per-expert pointer table (ggml_mul_mat_id_set_expert_table) must give bit-identical results to the
// plain op on the CPU backend: the experts are copied into a pool at shuffled positions, the table points at them and
// the placeholder `as` is a view of unrelated memory. A table that points at the wrong experts must change the result.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

struct case_params {
    ggml_type type;
    int       n_expert;
    int       n_used;
    int64_t   k;       // columns
    int64_t   m;       // rows
    int64_t   n_tok;
    bool      bcast;   // broadcast b
};

static std::vector<uint8_t> make_matrix_bytes(ggml_type type, int64_t k, int64_t m, int n, std::default_random_engine & rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> f(k*m*n);
    for (auto & x : f) {
        x = dist(rng);
    }
    const size_t row_size = ggml_row_size(type, k);
    std::vector<uint8_t> q(row_size*m*n);
    if (type == GGML_TYPE_F32) {
        memcpy(q.data(), f.data(), q.size());
    } else {
        ggml_quantize_init(type);
        ggml_quantize_chunk(type, f.data(), q.data(), 0, m*n, k, nullptr);
    }
    return q;
}

// returns 0 on success
static int run_case(ggml_backend_t backend, const case_params & p, int seed) {
    std::default_random_engine rng(seed);

    const size_t expert_bytes = ggml_row_size(p.type, p.k)*p.m;

    ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * as_plain = ggml_new_tensor_3d(ctx, p.type, p.k, p.m, p.n_expert);
    ggml_tensor * pool     = ggml_new_tensor_3d(ctx, p.type, p.k, p.m, 2*p.n_expert);
    ggml_tensor * decoy    = ggml_new_tensor_3d(ctx, p.type, p.k, p.m, p.n_expert); // what `as` points at, never the experts
    ggml_tensor * ids      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.n_used, p.n_tok);
    ggml_tensor * b        = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.k, p.bcast ? 1 : p.n_used, p.n_tok);
    ggml_tensor * table    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, p.n_expert);
    ggml_tensor * table_bad = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, p.n_expert);

    ggml_tensor * out_plain = ggml_mul_mat_id(ctx, as_plain, b, ids);
    ggml_tensor * out_table = ggml_mul_mat_id(ctx, decoy, b, ids);
    ggml_mul_mat_id_set_expert_table(out_table, table);
    ggml_tensor * out_bad   = ggml_mul_mat_id(ctx, decoy, b, ids);
    ggml_mul_mat_id_set_expert_table(out_bad, table_bad);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_plain);
    ggml_build_forward_expand(gf, out_table);
    ggml_build_forward_expand(gf, out_bad);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "failed to allocate\n");
        ggml_free(ctx);
        return 1;
    }

    // experts
    const std::vector<uint8_t> experts = make_matrix_bytes(p.type, p.k, p.m, p.n_expert, rng);
    ggml_backend_tensor_set(as_plain, experts.data(), 0, experts.size());

    const std::vector<uint8_t> noise = make_matrix_bytes(p.type, p.k, p.m, 2*p.n_expert, rng);
    ggml_backend_tensor_set(pool, noise.data(), 0, noise.size());
    ggml_backend_tensor_set(decoy, noise.data(), 0, ggml_nbytes(decoy));

    std::vector<int64_t> slot(2*p.n_expert);
    std::iota(slot.begin(), slot.end(), 0);
    std::shuffle(slot.begin(), slot.end(), rng);

    std::vector<int64_t> entries(p.n_expert);
    std::vector<int64_t> entries_bad(p.n_expert);
    for (int e = 0; e < p.n_expert; e++) {
        ggml_backend_tensor_set(pool, experts.data() + e*expert_bytes, slot[e]*pool->nb[2], expert_bytes);
        entries[e]     = (int64_t) (uintptr_t) ((char *) pool->data + slot[e]*pool->nb[2]);
        entries_bad[e] = (int64_t) (uintptr_t) ((char *) pool->data + slot[(e + 1) % p.n_expert]*pool->nb[2]);
    }
    ggml_backend_tensor_set(table,     entries.data(),     0, ggml_nbytes(table));
    ggml_backend_tensor_set(table_bad, entries_bad.data(), 0, ggml_nbytes(table_bad));

    // ids: distinct experts per token
    std::vector<int32_t> idv(p.n_used*p.n_tok);
    std::vector<int32_t> perm(p.n_expert);
    std::iota(perm.begin(), perm.end(), 0);
    for (int64_t t = 0; t < p.n_tok; t++) {
        std::shuffle(perm.begin(), perm.end(), rng);
        std::copy(perm.begin(), perm.begin() + p.n_used, idv.begin() + t*p.n_used);
    }
    ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> bv(ggml_nelements(b));
    for (auto & x : bv) {
        x = dist(rng);
    }
    ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "compute failed\n");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return 1;
    }

    std::vector<float> r_plain(ggml_nelements(out_plain));
    std::vector<float> r_table(ggml_nelements(out_table));
    std::vector<float> r_bad  (ggml_nelements(out_bad));
    ggml_backend_tensor_get(out_plain, r_plain.data(), 0, ggml_nbytes(out_plain));
    ggml_backend_tensor_get(out_table, r_table.data(), 0, ggml_nbytes(out_table));
    ggml_backend_tensor_get(out_bad,   r_bad.data(),   0, ggml_nbytes(out_bad));

    int rc = 0;
    if (memcmp(r_plain.data(), r_table.data(), r_plain.size()*sizeof(float)) != 0) {
        fprintf(stderr, "  FAIL %s n_tok=%lld: table result differs from the plain op\n", ggml_type_name(p.type), (long long) p.n_tok);
        rc = 1;
    }
    if (memcmp(r_plain.data(), r_bad.data(), r_plain.size()*sizeof(float)) == 0) {
        fprintf(stderr, "  FAIL %s n_tok=%lld: a wrong table did not change the result\n", ggml_type_name(p.type), (long long) p.n_tok);
        rc = 1;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return rc;
}

// the CPU miss branch of the expert residency: NULL table entries make an expert's rows zero, and an external
// per-expert kernel (ggml_cpu_set_mmid_expert_kernel) replaces the built-in ones for table nodes
static std::atomic<int> g_kernel_calls{0};

static bool ref_expert_kernel(
        ggml_type type_a, int64_t ne00, int64_t ne01, const void * a, size_t nb01,
        ggml_type type_b, const void * b, size_t row_size_b, int64_t ne11,
        float * dst, size_t nb1, size_t nb2,
        const int32_t * row_mapping, int64_t n_rows,
        int ith, int nth) {
    const ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(type_a);
    if (tr->vec_dot == nullptr || tr->vec_dot_type != type_b) {
        return false;
    }
    if (ith == 0) {
        g_kernel_calls++;
    }
    for (int64_t r = ith; r < n_rows; r += nth) {
        const int32_t i1 = row_mapping[2*r + 0];
        const int32_t i2 = row_mapping[2*r + 1];
        const char * brow = (const char *) b + ((i1 % ne11) + i2*ne11)*row_size_b;
        float * drow = (float *) ((char *) dst + i1*nb1 + i2*nb2);
        for (int64_t i = 0; i < ne01; ++i) {
            tr->vec_dot(ne00, &drow[i], 0, (const char *) a + i*nb01, 0, brow, 0, 1);
        }
    }
    return true;
}

static int run_case_null_and_kernel(ggml_backend_t backend, ggml_type type, int seed) {
    std::default_random_engine rng(seed);
    const int64_t k = 256, m = 64, n_expert = 8, n_used = 4, n_tok = 16;
    const size_t expert_bytes = ggml_row_size(type, k)*m;

    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * as    = ggml_new_tensor_3d(ctx, type, k, m, n_expert);
    ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * b     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n_tok);
    ggml_tensor * table = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_expert);
    ggml_tensor * out_plain = ggml_mul_mat_id(ctx, as, b, ids);
    ggml_tensor * out_null  = ggml_mul_mat_id(ctx, as, b, ids);
    ggml_mul_mat_id_set_expert_table(out_null, table);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_plain);
    ggml_build_forward_expand(gf, out_null);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    const std::vector<uint8_t> experts = make_matrix_bytes(type, k, m, n_expert, rng);
    ggml_backend_tensor_set(as, experts.data(), 0, experts.size());
    // odd experts are computed elsewhere: NULL
    std::vector<int64_t> entries(n_expert);
    for (int e = 0; e < n_expert; e++) {
        entries[e] = (e % 2) ? 0 : (int64_t) (uintptr_t) ((char *) as->data + e*expert_bytes);
    }
    ggml_backend_tensor_set(table, entries.data(), 0, ggml_nbytes(table));
    std::vector<int32_t> idv(n_used*n_tok);
    std::vector<int32_t> perm(n_expert);
    std::iota(perm.begin(), perm.end(), 0);
    for (int64_t t = 0; t < n_tok; t++) {
        std::shuffle(perm.begin(), perm.end(), rng);
        std::copy(perm.begin(), perm.begin() + n_used, idv.begin() + t*n_used);
    }
    ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> bv(ggml_nelements(b));
    for (auto & x : bv) {
        x = dist(rng);
    }
    ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));

    int rc = 0;
    for (int with_kernel = 0; with_kernel < 2; ++with_kernel) {
        g_kernel_calls = 0;
        ggml_cpu_set_mmid_expert_kernel(with_kernel ? ref_expert_kernel : nullptr);
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            rc = 1;
            break;
        }
        std::vector<float> rp(ggml_nelements(out_plain)), rn(ggml_nelements(out_null));
        ggml_backend_tensor_get(out_plain, rp.data(), 0, ggml_nbytes(out_plain));
        ggml_backend_tensor_get(out_null,  rn.data(), 0, ggml_nbytes(out_null));
        for (int64_t t = 0; t < n_tok; t++) {
            for (int64_t s = 0; s < n_used; s++) {
                const bool null_e = idv[t*n_used + s] % 2;
                for (int64_t i = 0; i < m; i++) {
                    const size_t o = (t*n_used + s)*m + i;
                    const float want = null_e ? 0.0f : rp[o];
                    // the external kernel may sum in another order than the built-in one
                    const float tol = with_kernel ? 1e-4f*(1.0f + std::fabs(want)) : 0.0f;
                    if (std::fabs(rn[o] - want) > tol) {
                        rc = 1;
                    }
                }
            }
        }
        if (with_kernel && g_kernel_calls == 0) {
            fprintf(stderr, "  FAIL %s: the external expert kernel was not called\n", ggml_type_name(type));
            rc = 1;
        }
        if (rc) {
            fprintf(stderr, "  FAIL %s: NULL entries%s\n", ggml_type_name(type), with_kernel ? " with the external kernel" : "");
            break;
        }
    }
    ggml_cpu_set_mmid_expert_kernel(nullptr);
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
    ggml_backend_cpu_set_n_threads(backend, 4);

    const ggml_type types[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
        GGML_TYPE_PQ2_0, GGML_TYPE_TQ4_1S,
        // ik_llama.cpp types (AVX2 iqk tiles on AVX2 builds, through the built-in per-expert kernel)
        GGML_TYPE_Q6_0, GGML_TYPE_IQ4_K, GGML_TYPE_IQ4_KS, GGML_TYPE_IQ2_KS, GGML_TYPE_IQ3_K, GGML_TYPE_IQ2_KL,
    };

    int n_fail = 0;
    int n_run  = 0;
    int seed   = 1;
    for (ggml_type type : types) {
        for (int64_t n_tok : {1, 4, 32, 128}) {
            for (bool bcast : {false, true}) {
                const case_params p = { type, 16, 4, 256, 64, n_tok, bcast };
                n_fail += run_case(backend, p, seed++);
                n_run++;
            }
        }
    }

    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_PQ2_0, GGML_TYPE_IQ4_KS }) {
        n_fail += run_case_null_and_kernel(backend, type, seed++);
        n_run++;
    }

    ggml_backend_free(backend);

    printf("test-mul-mat-id-table: %d/%d cases passed\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}
