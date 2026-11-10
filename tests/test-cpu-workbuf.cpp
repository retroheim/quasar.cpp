// The CPU work buffer planned by ggml_graph_plan() must cover what MUL_MAT and MUL_MAT_ID write into it.
//
// Each graph runs with a work buffer of exactly cplan.work_size (rounded down to the 64 byte alignment ggml assumes)
// that ends at a PROT_NONE page, so a write past the planned size crashes. ik_llama.cpp PR 2871 found such an
// under-sized buffer for its fused up/gate op (the F32 -> vec_dot_type conversion of the activations was sized from the
// wrong source); this guards the same property for the ops of this tree, over the weight types with the different
// vec_dot types (F32, F16, BF16, Q8_0, Q8_K, ...), merged or plain experts, one to many activation rows.
//
// Negative control: TEST_WORKBUF_SHRINK=<bytes> moves the guard page that many bytes before the end of the planned
// work buffer, so the test must crash (a ggml work buffer is always used up to its last cache lines).
//
// Linux only (mmap/mprotect); other systems skip.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

static int n_failed = 0;
static int n_run    = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); n_failed++; } } while (0)

#if defined(__linux__)

// a work buffer that ends at a guard page
struct guarded_buffer {
    uint8_t * map  = nullptr;
    size_t    size = 0;
    uint8_t * data = nullptr;

    bool alloc(size_t work_size, size_t shrink = 0) {
        work_size = work_size > shrink ? work_size - shrink : 0;
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        const size_t pages = (work_size + 63 + page - 1)/page + 1;
        size = pages*page;
        void * m = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) {
            return false;
        }
        map = (uint8_t *) m;
        if (mprotect(map + size - page, page, PROT_NONE) != 0) {
            return false;
        }
        uintptr_t start = (uintptr_t) (map + size - page) - work_size;
        start &= ~(uintptr_t) 63;
        data = (uint8_t *) start;
        return true;
    }
    ~guarded_buffer() {
        if (map) {
            munmap(map, size);
        }
    }
};

static void fill_weights(ggml_tensor * w, std::mt19937 & rng) {
    const int64_t k = w->ne[0];
    const int64_t n_rows = ggml_nrows(w);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> f(k*n_rows);
    for (auto & x : f) {
        x = dist(rng);
    }
    if (w->type == GGML_TYPE_F32) {
        memcpy(w->data, f.data(), ggml_nbytes(w));
    } else if (w->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) w->data, f.size());
    } else if (w->type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) w->data, f.size());
    } else {
        ggml_quantize_init(w->type);
        std::vector<float> imatrix(k, 1.0f);
        ggml_quantize_chunk(w->type, f.data(), w->data, 0, n_rows, k, ggml_quantize_requires_imatrix(w->type) ? imatrix.data() : nullptr);
    }
}

static bool finite(const ggml_tensor * t) {
    const float * p = (const float *) t->data;
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

static void run_graph(ggml_context * ctx, ggml_tensor * out, int n_threads, const char * what) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_cplan plan = ggml_graph_plan(gf, n_threads, nullptr);
    guarded_buffer buf;
    if (plan.work_size > 0) {
        const char * shrink = getenv("TEST_WORKBUF_SHRINK");
        CHECK(buf.alloc(plan.work_size, shrink ? (size_t) atoll(shrink) : 0));
        plan.work_data = buf.data;
    }
    const ggml_status st = ggml_graph_compute(gf, &plan);
    CHECK(st == GGML_STATUS_SUCCESS);
    CHECK(finite(out));
    n_run++;
    (void) what;
}

static void test_type(ggml_type type, int n_threads) {
    const ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(type);
    if (tr == nullptr || tr->vec_dot == nullptr) {
        return;
    }
    const int64_t blck = ggml_blck_size(type);
    const int64_t k = 256 % blck == 0 ? 256 : blck*2; // columns, a multiple of every block size used here
    const int64_t m = 48;                              // rows per expert
    const int n_expert = 6;
    const int n_used   = 2;

    for (int64_t n_tok : { 1, 7, 33 }) {
        ggml_init_params ip = { 256ull*1024*1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        std::mt19937 rng(1234 + (int) type);

        // MUL_MAT_ID: the experts, one activation row per (token, used expert) or one per token (broadcast)
        ggml_tensor * as  = ggml_new_tensor_3d(ctx, type, k, m, n_expert);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        fill_weights(as, rng);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int j = 0; j < n_used; ++j) {
                ((int32_t *) ids->data)[t*n_used + j] = (int32_t) ((t*3 + j*2) % n_expert);
            }
        }
        for (bool bcast : { false, true }) {
            ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, bcast ? 1 : n_used, n_tok);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (int64_t i = 0; i < ggml_nelements(b); ++i) {
                ((float *) b->data)[i] = dist(rng);
            }
            run_graph(ctx, ggml_mul_mat_id(ctx, as, b, ids), n_threads, "mul_mat_id");
        }

        // MUL_MAT with n_tok activation columns
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, k, m);
        fill_weights(w, rng);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) {
            ((float *) x->data)[i] = (float) (i % 17) / 17.0f - 0.5f;
        }
        run_graph(ctx, ggml_mul_mat(ctx, w, x), n_threads, "mul_mat");

        ggml_free(ctx);
    }
}

int main() {
    const ggml_type types[] = {
        GGML_TYPE_F32,    GGML_TYPE_F16,    GGML_TYPE_BF16,   GGML_TYPE_Q4_0,   GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_K,   GGML_TYPE_Q6_K,   GGML_TYPE_Q3_K,   GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL,
        GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_S,  GGML_TYPE_IQ1_S,  GGML_TYPE_IQ4_KS,
        GGML_TYPE_IQ2_KS,  GGML_TYPE_IQ3_K,
    };
    for (ggml_type type : types) {
        for (int n_threads : { 1, 3 }) {
            test_type(type, n_threads);
        }
    }
    if (n_run == 0) {
        fprintf(stderr, "no graph ran\n");
        return 1;
    }
    printf("%d graphs ran inside a work buffer of exactly the planned size%s\n", n_run, n_failed ? ", FAILED" : "");
    return n_failed ? 1 : 0;
}

#else

int main() {
    printf("skipped: needs mmap/mprotect\n");
    return 0;
}

#endif
