// MUL_MAT_ID with a per-expert pointer table (ggml_mul_mat_id_set_expert_table) must give bit-identical results to the
// plain op on the CPU backend: the experts are copied into a pool at shuffled positions, the table points at them and
// the placeholder `as` is a view of unrelated memory. A table that points at the wrong experts must change the result.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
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

    ggml_backend_free(backend);

    printf("test-mul-mat-id-table: %d/%d cases passed\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}
