// Load-time repacks of the upstream ternary types into the Prism group-128 codecs must be lossless:
//   TQ1_0 (base-3, group 256) -> PTQ1_0 (base-3, group 128)
//   TQ2_0 (2-bit,  group 256) -> PQ2_0  (2-bit,  group 128)
// The model loader converts through f32 (to_float of the source, ggml_quantize_chunk of the target);
// this test runs the same conversion and requires the dequantized values to be bit-identical.

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> make_row(std::mt19937 & rng, int64_t n, int pattern) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> x(n);
    for (int64_t i = 0; i < n; ++i) {
        switch (pattern) {
            case 0:  x[i] = u(rng); break;                                     // dense random
            case 1:  x[i] = (i / 128) % 2 ? 0.0f : u(rng); break;              // every other 128-half all zero
            case 2:  x[i] = 0.0f; break;                                       // all zero
            case 3:  x[i] = u(rng) * 1e-6f; break;                             // tiny scale
            case 4:  x[i] = (i % 256 < 128) ? u(rng) * 1e3f : u(rng) * 1e-3f; break; // halves with very different scales
            case 5:  x[i] = (i % 128 == 7) ? 1.0f : 0.0f; break;               // one nonzero per half
            default: x[i] = (u(rng) > 0.5f) ? -0.75f : 0.25f; break;           // two-valued
        }
    }
    return x;
}

static int check(ggml_type src_type, ggml_type dst_type) {
    std::mt19937 rng(1234);
    const ggml_type_traits * src_tr = ggml_get_type_traits(src_type);
    const ggml_type_traits * dst_tr = ggml_get_type_traits(dst_type);
    int failures = 0;

    for (int64_t ne0 : {256, 512, 4096}) {
        for (int pattern = 0; pattern < 7; ++pattern) {
            const int64_t nrows = 3;
            std::vector<uint8_t> src(ggml_row_size(src_type, ne0) * nrows);
            std::vector<uint8_t> dst(ggml_row_size(dst_type, ne0) * nrows);
            std::vector<float>   a(ne0), b(ne0), row(ne0);

            for (int64_t r = 0; r < nrows; ++r) {
                const std::vector<float> x = make_row(rng, ne0, pattern);
                ggml_quantize_chunk(src_type, x.data(), src.data() + r * ggml_row_size(src_type, ne0), 0, 1, ne0, nullptr);
            }
            // the loader's conversion (llama_repack_rows)
            for (int64_t r = 0; r < nrows; ++r) {
                src_tr->to_float(src.data() + r * ggml_row_size(src_type, ne0), row.data(), ne0);
                ggml_quantize_chunk(dst_type, row.data(), dst.data() + r * ggml_row_size(dst_type, ne0), 0, 1, ne0, nullptr);
            }
            for (int64_t r = 0; r < nrows; ++r) {
                src_tr->to_float(src.data() + r * ggml_row_size(src_type, ne0), a.data(), ne0);
                dst_tr->to_float(dst.data() + r * ggml_row_size(dst_type, ne0), b.data(), ne0);
                for (int64_t i = 0; i < ne0; ++i) {
                    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0 && !(a[i] == 0.0f && b[i] == 0.0f)) {
                        if (failures < 5) {
                            fprintf(stderr, "  %s -> %s ne0=%lld pattern=%d row=%lld i=%lld: %.9g != %.9g\n",
                                    ggml_type_name(src_type), ggml_type_name(dst_type), (long long) ne0, pattern,
                                    (long long) r, (long long) i, a[i], b[i]);
                        }
                        failures++;
                    }
                }
            }
        }
    }
    printf("%s -> %s: %s\n", ggml_type_name(src_type), ggml_type_name(dst_type), failures ? "FAIL" : "OK (bit-exact)");
    return failures;
}

int main() {
    int failures = 0;
    failures += check(GGML_TYPE_TQ1_0, GGML_TYPE_PTQ1_0);
    failures += check(GGML_TYPE_TQ2_0, GGML_TYPE_PQ2_0);
    return failures ? 1 : 0;
}
