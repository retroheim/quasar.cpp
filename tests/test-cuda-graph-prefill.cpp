// prefill capture-always CUDA graphs: graph classification and env parsing (CPU-only, no CUDA needed)

#include "ggml.h"
#include "../ggml/src/ggml-cuda/graph-prefill.h"

#include <cstdio>
#include <cstdlib>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

static ggml_cgraph * build_mul_mat(ggml_context * ctx, int64_t n_tokens) {
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 32);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, n_tokens);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ggml_mul_mat(ctx, w, x));
    return gf;
}

static ggml_cgraph * build_mul_mat_id(ggml_context * ctx, int64_t n_tokens) {
    const int64_t n_expert = 8, n_used = 2;
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 32, n_expert);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, n_used, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    // a decode-sized dense matmul next to the expert matmul: the expert matmul alone decides
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 32);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);
    ggml_build_forward_expand(gf, ggml_mul_mat(ctx, w, x));
    ggml_build_forward_expand(gf, ggml_mul_mat_id(ctx, as, b, ids));
    return gf;
}

int main() {
    // env parsing
    CHECK(ggml_cuda_prefill_graphs_parse_min_tokens(nullptr) == 0);
    CHECK(ggml_cuda_prefill_graphs_parse_min_tokens("")     == 0);
    CHECK(ggml_cuda_prefill_graphs_parse_min_tokens("0")    == 0);
    CHECK(ggml_cuda_prefill_graphs_parse_min_tokens("-3")   == 0);
    CHECK(ggml_cuda_prefill_graphs_parse_min_tokens("1")    == 64);
    CHECK(ggml_cuda_prefill_graphs_parse_min_tokens("256")  == 256);

    ggml_init_params params = { 16*1024*1024, nullptr, /*no_alloc =*/ true };
    ggml_context * ctx = ggml_init(params);

    // dense matmul: n_tokens is ne[1] of the result
    CHECK(!ggml_cuda_graph_is_prefill(build_mul_mat(ctx, 1),   64));
    CHECK(!ggml_cuda_graph_is_prefill(build_mul_mat(ctx, 63),  64));
    CHECK( ggml_cuda_graph_is_prefill(build_mul_mat(ctx, 64),  64));
    CHECK( ggml_cuda_graph_is_prefill(build_mul_mat(ctx, 512), 64));
    CHECK(!ggml_cuda_graph_is_prefill(build_mul_mat(ctx, 512), 1024));

    // expert matmul: n_tokens is ne[2] of the result
    CHECK(!ggml_cuda_graph_is_prefill(build_mul_mat_id(ctx, 1),   64));
    CHECK(!ggml_cuda_graph_is_prefill(build_mul_mat_id(ctx, 32),  64));
    CHECK( ggml_cuda_graph_is_prefill(build_mul_mat_id(ctx, 128), 64));

    // disabled
    CHECK(!ggml_cuda_graph_is_prefill(build_mul_mat(ctx, 512), 0));

    // reserved prefill key: real keys are a 64-bit hash of nodes[0] and its shape (0 for an empty graph)
    CHECK(GGML_CUDA_GRAPH_KEY_PREFILL == 1);

    ggml_free(ctx);

    if (n_fail == 0) {
        printf("test-cuda-graph-prefill: OK\n");
        return 0;
    }
    fprintf(stderr, "test-cuda-graph-prefill: %d check(s) failed\n", n_fail);
    return 1;
}
