// CPU SET_ROWS into TURBO3_0 / TURBO2_0 quantizes with the WHT group size of its op params, not with the
// process-wide turbo3_cpu_wht_group_size (which another graph may set at the same time)

// asserts must stay active in Release builds
#undef NDEBUG

#include "ggml.h"
#include "ggml-cpu.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
GGML_API int  turbo3_cpu_wht_group_size;
GGML_API void quantize_row_turbo3_0_ref_g(const float * x, void * y, int64_t k, int group_size);
GGML_API void quantize_row_turbo2_0_ref_g(const float * x, void * y, int64_t k, int group_size);
}

static std::vector<uint8_t> set_rows_bytes(ggml_type type, int group_size, const std::vector<float> & row) {
    const int64_t n = (int64_t) row.size();

    ggml_init_params ip = { 16*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * dst = ggml_new_tensor_2d(ctx, type, n, 2);
    memset(dst->data, 0, ggml_nbytes(dst));
    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
    memcpy(src->data, row.data(), n*sizeof(float));
    ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    ((int64_t *) idx->data)[0] = 1;

    ggml_tensor * out = ggml_set_rows(ctx, dst, src, idx);
    const int32_t gs = group_size;
    memcpy(out->op_params, &gs, sizeof(gs)); // as llama_kv_cache::cpy_k / cpy_v do

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    // a stale value from another graph: the op must not use it
    turbo3_cpu_wht_group_size = group_size == 64 ? 128 : 64;
    const ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, 2);
    assert(st == GGML_STATUS_SUCCESS);

    const size_t rs = ggml_row_size(type, n);
    std::vector<uint8_t> res((const uint8_t *) dst->data + rs, (const uint8_t *) dst->data + 2*rs);

    ggml_free(ctx);
    return res;
}

static std::vector<uint8_t> ref_bytes(ggml_type type, int group_size, const std::vector<float> & row) {
    std::vector<uint8_t> res(ggml_row_size(type, (int64_t) row.size()));
    if (type == GGML_TYPE_TURBO3_0) {
        quantize_row_turbo3_0_ref_g(row.data(), res.data(), (int64_t) row.size(), group_size);
    } else {
        quantize_row_turbo2_0_ref_g(row.data(), res.data(), (int64_t) row.size(), group_size);
    }
    return res;
}

int main(void) {
    std::vector<float> row(256);
    for (size_t i = 0; i < row.size(); ++i) {
        row[i] = std::sin(0.37f*i) + 0.25f*std::cos(1.9f*i + 0.5f);
    }

    for (ggml_type type : { GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO2_0 }) {
        const auto g64  = set_rows_bytes(type, 64,  row);
        const auto g128 = set_rows_bytes(type, 128, row);

        assert(g64  == ref_bytes(type, 64,  row));
        assert(g128 == ref_bytes(type, 128, row));
        // the two group sizes rotate differently, so the op params really chose the group
        assert(g64 != g128);
    }

    printf("test-turbo-set-rows: all tests OK\n");
    return 0;
}
